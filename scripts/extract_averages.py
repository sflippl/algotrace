#!/usr/bin/env python3
"""
Attention Head Activation Extraction Script (Version 2)

This script extracts attention head activations across all layers from reasoning traces by:
1. Loading responses from JSONL files
2. Finding tokens in the thinking section and clustering them
3. Computing attention head activations for all layers
4. Maintaining running averages for each cluster and overall
5. Saving the final averaged tensors

Author: Generated for function vector analysis
"""

import json
import logging
import pandas as pd
import torch
import argparse
import random
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from baukit import TraceDict
import gc
from datetime import datetime

# Allow importing the project meta-clustering model loader
import sys, os
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.clustering import KMeansTemporalMetaClustering  # noqa: E402
from src.data_loading import FILES, MODEL_OUTPUT_COLUMN, PHI_SYSTEM_MESSAGE, load_responses  # noqa: E402

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AttentionHeadExtractor:
    """Main class for extracting attention head activations across all layers from reasoning traces.
    """

    def __init__(
        self,
        model_name: str = "microsoft/phi-4",
        kmeans_model_dir: str = 'outputs/kmeans/aime_5_phi4_reasoning',
        cluster_ids: List[int] = None,
        layer: int = 17,
        task: str = 'aime',
        model_variant: str = 'phi-4-reasoning',
        use_system_message: bool = True,
        activation_model_name: str = None,
    ):
        """Initializer.

        Args:
            activation_model_name: HuggingFace model name for activation extraction in cross-model
                mode. When None, the same model_name is used for both clustering and extraction.
        """
        # Basic settings
        self.model_name = model_name
        self.activation_model_name = activation_model_name
        self.kmeans_model_dir = kmeans_model_dir
        self.cluster_ids = cluster_ids if cluster_ids is not None else [35]
        self.task = task.lower()
        self.model_variant = model_variant.lower()
        self.use_system_message = use_system_message
        if self.task not in FILES:
            raise ValueError(f"Unsupported task '{task}'. Expected one of {list(FILES.keys())}.")
        if self.model_variant not in FILES[self.task]:
            raise ValueError(
                f"Unsupported model_variant '{model_variant}' for task '{task}'. Expected one of {list(FILES[self.task].keys())}."
            )
        self.model_output_column = MODEL_OUTPUT_COLUMN[self.task]

        # Model configuration – defaults for Phi-4; overridden from model.config in extract mode
        self.n_layers = 40
        self.n_heads = 40
        self.hidden_size = 5120
        self.head_dim = self.hidden_size // self.n_heads

        self.phi_system_message = PHI_SYSTEM_MESSAGE

        self.phi4_file = None
        self.phi4r_file = None

        self.tokenizer = None
        self.model = None
        self.df_phi4 = None
        self.df_phi4r = None
        self.response_df = None
        self.kmeans_model = None  # underlying sklearn KMeans
        self.meta_model = None  # full KMeansTemporalMetaClustering wrapper

        self.layer = layer

        # Running average tracking
        self.overall_running_average = None  # For all tokens
        self.overall_total_weight = 0
        self.processed_responses = 0
        self.total_tokens_extracted = 0
        self.successful_responses = 0
        self.dataset_total_assistant_tokens = 0  # total assistant tokens across ALL responses in dataset (variant)
        self.dataset_total_tokens = 0  # total tokens (full prompt+assistant sequences) across dataset variant

        # Per-cluster averages
        self.cluster_running_averages = {cid: None for cid in self.cluster_ids}
        self.cluster_weights = {cid: 0 for cid in self.cluster_ids}
        
    def extract_thinking_section_info(self, response_data: dict) -> Tuple[Optional[torch.Tensor], Optional[np.ndarray], Optional[List[int]]]:
        """
        Extract cluster labels and token indices for thinking section.
        False
        Returns:
            Tuple of (cluster_labels, token_indices) or (None, None) if failed
        """
        try:
            data_point_id = response_data['data_point_id']
            prompt_entry = self.df_phi4[
                (self.df_phi4['data_point_id'] == data_point_id) & 
                (self.df_phi4['data_repeat_id'] == 'repeat_0')
            ]
            
            if len(prompt_entry) == 0:
                logger.warning(f"No prompt found for data point {data_point_id}")
                return None, None, None
            
            prompt = prompt_entry['prompt'].iloc[0]
            # Column for model output depends on task
            try:
                raw_output = response_data[self.model_output_column]
            except KeyError:
                logger.warning(
                    f"Expected output column '{self.model_output_column}' missing for data_point_id={data_point_id}. Skipping."
                )
                return None, None, None
            
            # Create tokenized input
            chat_messages = []
            if self.use_system_message:
                chat_messages.append({"role": "system", "content": self.phi_system_message})
            chat_messages.append({"role": "user", "content": prompt})
            chat_messages.append({"role": "assistant", "content": raw_output})
            input_ids = self.tokenizer.apply_chat_template(chat_messages)
            
            # Find thinking section boundaries
            txt_input = self.tokenizer.decode(input_ids)
            assistant_start_position = txt_input.find('<|im_start|>assistant<|im_sep|>')
            if assistant_start_position == -1:
                logger.warning(f"Could not find assistant section in response {data_point_id}")
                return None, None, None
            
            end = assistant_start_position + len('<|im_start|>assistant<|im_sep|>')
            # New behavior: take everything after the assistant header to the end of the generated output
            thinking_end_position = len(txt_input)
            
            # Get cluster labels using layer 20 representations
            pt_input = torch.tensor(input_ids).cuda().unsqueeze(0)
            layer_name = f'model.layers.{self.layer}'
            with torch.no_grad():
                with TraceDict(self.model, layers=[layer_name], retain_input=False, retain_output=True) as td:
                    self.model(pt_input)
            
            activations = td[layer_name].output[0].cpu()  # (n_tokens, hidden_size)
            cluster_labels = self.kmeans_model.predict(activations)
            
            # Get token indices within thinking section
            tokenized_input = self.tokenizer.batch_decode(input_ids)
            token_ids = sum([[i]*len(txt) for i, txt in enumerate(tokenized_input)], start=[])
            
            thinking_start_token = token_ids[end] if end < len(token_ids) else 0
            # Since we now extend to the end, just take until last available activation
            thinking_end_token = len(cluster_labels)
            token_indices = list(range(thinking_start_token, thinking_end_token))
            
            return input_ids, cluster_labels, token_indices
            
        except Exception as e:
            logger.warning(f"Error extracting thinking section info for response {response_data.get('data_point_id', 'unknown')}: {e}")
            return None, None, None
    
    def extract_all_attention_heads_raw(self, input_ids: List[int]):
        try:
            pt_input = torch.tensor(input_ids).cuda().unsqueeze(0)
            
            # Define layers to trace (all attention output projections)
            layers = [f'model.layers.{layer}.self_attn.o_proj' for layer in range(self.n_layers)]
            
            # Extract activations
            with torch.no_grad():
                with TraceDict(self.model, layers=layers, retain_input=True, retain_output=False) as td:
                    self.model(pt_input)
            return td
        
        except Exception as e:
            logger.warning(f"Error extracting activations: {e}")
            return None
    
    def extract_all_layer_attention_heads(self, td, token_indices: List[int]) -> Optional[torch.Tensor]:
        """
        Extract attention head activations from all layers for specified tokens.
        
        Returns:
            Tensor of shape (n_layers, n_heads, head_dim) averaged over specified tokens, or None if failed
        """
        try:
            if not token_indices:
                return None
            
            
            # Process activations by layer and head
            layers = [f'model.layers.{layer}.self_attn.o_proj' for layer in range(self.n_layers)]
            layer_activations = []
            for layer in layers:
                # Get activations and split by head
                activations = td[layer].input  # Shape: (batch_size, n_tokens, hidden_size)
                # Reshape to (batch_size, n_tokens, n_heads, head_dim)
                head_activations = activations.view(activations.size(0), activations.size(1), self.n_heads, self.head_dim)
                
                # Extract activations for specified tokens and average
                relevant_activations = head_activations[0, token_indices, :, :]  # (n_relevant_tokens, n_heads, head_dim)
                mean_activations = relevant_activations.mean(dim=0).cpu()  # (n_heads, head_dim)
                
                layer_activations.append(mean_activations)
            
            # Stack all layers
            result = torch.stack(layer_activations)  # (n_layers, n_heads, head_dim)
            return result
            
        except Exception as e:
            logger.warning(f"Error extracting activations: {e}")
            return None
    
    def update_running_average(self, avg_dict: Dict, weight_dict: Dict, new_activations: torch.Tensor, 
                             key: str, weight: int):
        """Update running average for a specific key (cluster ID or 'overall')."""
        if avg_dict[key] is None:
            avg_dict[key] = new_activations.clone()
            weight_dict[key] = weight
        else:
            old_weight = weight_dict[key]
            total_weight = old_weight + weight
            
            avg_dict[key] = (
                avg_dict[key] * (old_weight / total_weight) + 
                new_activations * (weight / total_weight)
            )
            weight_dict[key] = total_weight
    
    def initialize_models(self):
        """Initialize tokenizer, LM, and load project KMeans meta-clustering model directory."""
        logger.info("Initializing tokenizer and language model ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map='auto', torch_dtype=torch.float16)

        logger.info(f"Loading KMeans meta model from directory: {self.kmeans_model_dir}")
        try:
            self.meta_model = KMeansTemporalMetaClustering.load(self.kmeans_model_dir)
            if self.meta_model.kmeans is None:
                raise RuntimeError("Loaded meta model missing underlying kmeans")
            self.kmeans_model = self.meta_model.kmeans
            logger.info(
                f"Loaded meta model (clusters={self.meta_model.config.n_clusters}, meta={self.meta_model.n_metaclusters_})"
            )
        except Exception as e:
            raise Exception(f"Failed to load project KMeans model dir '{self.kmeans_model_dir}': {e}")

        logger.info("Models initialized successfully")

    def initialize_cluster_model(self):
        """Initialize only the cluster-assignment model (phase 1 of cross-model pipeline).

        Loads the LM used for layer-17 representation extraction and the KMeans model.
        """
        logger.info("Initializing cluster model ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map='auto', torch_dtype=torch.float16)

        logger.info(f"Loading KMeans meta model from directory: {self.kmeans_model_dir}")
        try:
            self.meta_model = KMeansTemporalMetaClustering.load(self.kmeans_model_dir)
            if self.meta_model.kmeans is None:
                raise RuntimeError("Loaded meta model missing underlying kmeans")
            self.kmeans_model = self.meta_model.kmeans
            logger.info(
                f"Loaded meta model (clusters={self.meta_model.config.n_clusters}, meta={self.meta_model.n_metaclusters_})"
            )
        except Exception as e:
            raise Exception(f"Failed to load project KMeans model dir '{self.kmeans_model_dir}': {e}")

        logger.info("Cluster model initialized successfully")

    def unload_model(self):
        """Unload the current LM from GPU to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Model unloaded, GPU memory freed")

    def initialize_activation_model(self):
        """Initialize the activation-extraction model (phase 2 of cross-model pipeline).

        Loads a (potentially different) LM and auto-detects its architecture from model.config.
        """
        act_model_name = self.activation_model_name or self.model_name
        logger.info(f"Initializing activation model: {act_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(act_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(act_model_name, device_map='auto', torch_dtype=torch.float16)

        # Auto-detect architecture from model config
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.hidden_size = cfg.hidden_size
        self.head_dim = self.hidden_size // self.n_heads
        logger.info(
            f"Activation model architecture: {self.n_layers} layers, {self.n_heads} heads, "
            f"hidden_size={self.hidden_size}, head_dim={self.head_dim}"
        )

        # Verify expected layer names exist
        test_layer = f'model.layers.0.self_attn.o_proj'
        found = False
        for name, _ in self.model.named_modules():
            if name == test_layer:
                found = True
                break
        if not found:
            raise RuntimeError(
                f"Activation model does not have expected layer naming '{test_layer}'. "
                f"Cross-model extraction requires LLaMA-family layer names (model.layers.N.self_attn.o_proj)."
            )

        logger.info("Activation model initialized successfully")
    
    def load_data(self):
        """Load data files for selected task.

        We always load both the base (phi-4) and reasoning variant so that prompts can be
        resolved from the base dataset if needed and responses sampled from the chosen variant.
        TSP datasets are additionally filtered to category == 'level 1'.
        """
        logger.info(f"Loading data files for task='{self.task}' variant='{self.model_variant}' ...")
        self.phi4_file = FILES[self.task]['phi-4']
        self.phi4r_file = FILES[self.task]['phi-4-reasoning']

        self.df_phi4 = load_responses(self.task, 'phi-4')
        self.df_phi4r = load_responses(self.task, 'phi-4-reasoning')

        if self.task == 'tsp':
            before_phi4 = len(self.df_phi4)
            before_phi4r = len(self.df_phi4r)
            self.df_phi4 = self.df_phi4[self.df_phi4['category'] == 'level 1']
            self.df_phi4r = self.df_phi4r[self.df_phi4r['category'] == 'level 1']
            logger.info(
                f"Applied TSP level filter (category=='level 1'): phi-4 {before_phi4}->{len(self.df_phi4)}, reasoning {before_phi4r}->{len(self.df_phi4r)}"
            )
        # Decide which dataframe supplies responses
        self.response_df = self.df_phi4r if self.model_variant == 'phi-4-reasoning' else self.df_phi4
        # NOTE: We defer computing dataset-wide assistant token totals until after tokenizer/model
        # initialization (initialize_models) because tokenizer is required.

    def _compute_dataset_total_assistant_tokens(self):
        """Compute total assistant section token count across all responses for selected variant.

        Uses same boundary logic (everything after assistant header) without clustering.
        """
        if self.response_df is None:
            return
        total = 0
        total_all_tokens = 0
        header = '<|im_start|>assistant<|im_sep|>'
        for _, row in self.response_df.iterrows():
            try:
                prompt_entry = self.df_phi4[
                    (self.df_phi4['data_point_id'] == row['data_point_id']) &
                    (self.df_phi4['data_repeat_id'] == 'repeat_0')
                ]
                if len(prompt_entry) == 0:
                    continue
                prompt = prompt_entry['prompt'].iloc[0]
                output_col = self.model_output_column
                if output_col not in row:
                    continue
                raw_output = row[output_col]
                chat_messages = []
                if self.use_system_message:
                    chat_messages.append({"role": "system", "content": self.phi_system_message})
                chat_messages.append({"role": "user", "content": prompt})
                chat_messages.append({"role": "assistant", "content": raw_output})
                input_ids = self.tokenizer.apply_chat_template(chat_messages)
                total_all_tokens += len(input_ids)
                txt_input = self.tokenizer.decode(input_ids)
                start_pos = txt_input.find(header)
                if start_pos == -1:
                    continue
                end = start_pos + len(header)
                # All remaining tokens after header
                tokenized_input = self.tokenizer.batch_decode([input_ids])[0]
                # Approximate: count characters after header vs tokens; fallback simple length difference
                assistant_token_count = len(input_ids)  # upper bound
                if assistant_token_count > 0:
                    total += assistant_token_count
            except Exception:
                continue
        self.dataset_total_assistant_tokens = total
        self.dataset_total_tokens = total_all_tokens
        logger.info(
            f"Total assistant tokens across full dataset (variant={self.model_variant}): {total}; total tokens overall: {total_all_tokens}"
        )
    
    def process_responses(self, n_responses: int = 100, seed: int = 42):
        """
        Process multiple responses to build running averages of attention head activations.
        
        Args:
            n_responses: Number of responses to process
            seed: Random seed for reproducibility
        """
        # Set random seed
        random.seed(seed)
        torch.manual_seed(seed)
        
        # Sample responses
        available = len(self.response_df)
        if available < n_responses:
            logger.warning(f"Only {available} responses available, processing all of them")
            n_responses = available

        sampled_responses = self.response_df.sample(n=n_responses, random_state=seed)
        logger.info(f"Processing {n_responses} randomly sampled responses")
        
        # Initialize overall tracking
        overall_dict = {'overall': None}
        overall_weights = {'overall': 0}
        
        for idx, (_, response_data) in enumerate(sampled_responses.iterrows()):
            self.processed_responses += 1
            logger.info(f"Processing response {self.processed_responses}/{n_responses}: "
                       f"data_point_id={response_data['data_point_id']}, "
                       f"repeat_id={response_data['data_repeat_id']}")
            
            try:
                # Extract thinking section info and cluster labels
                input_ids, cluster_labels, token_indices = self.extract_thinking_section_info(response_data)
                
                if input_ids is None or cluster_labels is None or not token_indices:
                    logger.info(f"  Skipping response {self.processed_responses} - no valid tokens found")
                    continue
                
                logger.info(f"  Found {len(token_indices)} tokens in thinking section")

                td = self.extract_all_attention_heads_raw(input_ids)
                
                # Extract activations for all tokens once
                all_activations = self.extract_all_layer_attention_heads(td, token_indices)
                
                if all_activations is None:
                    logger.warning(f"  Failed to extract activations for response {self.processed_responses}")
                    continue
                
                # Update overall average
                self.update_running_average(
                    overall_dict, overall_weights, 
                    all_activations, 'overall', len(token_indices)
                )
                
                # Update per-cluster averages
                for cid in self.cluster_ids:
                    cluster_token_indices = [i for i in token_indices if cluster_labels[i] == cid]
                    
                    if cluster_token_indices:
                        # Extract activations for this cluster
                        cluster_activations = self.extract_all_layer_attention_heads(td, cluster_token_indices)
                        
                        if cluster_activations is not None:
                            self.update_running_average(
                                self.cluster_running_averages, self.cluster_weights,
                                cluster_activations, cid, len(cluster_token_indices)
                            )
                            logger.info(f"    Updated cluster {cid} with {len(cluster_token_indices)} tokens")
                
                self.total_tokens_extracted += len(token_indices)
                self.successful_responses += 1
                self.overall_running_average = overall_dict['overall']
                self.overall_total_weight = overall_weights['overall']
                
                logger.info(f"  Successfully processed response {self.processed_responses}")
                
                # Memory cleanup
                if idx % 10 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                logger.warning(f"  Error processing response {self.processed_responses}: {e}")
                continue
        
        logger.info(f"Processing complete: {self.successful_responses}/{self.processed_responses} responses successful")
        logger.info(f"Total tokens extracted: {self.total_tokens_extracted}")
    
    def save_results(self, output_dir: str = None):
        """Save the final averaged tensors for each cluster and overall."""
        # Generate cluster specification for filename
        cluster_spec = "_".join(map(str, sorted(self.cluster_ids)))
        
        # Create output directory - use timestamp if no output_dir provided
        if output_dir:
            output_dir = Path(output_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path(f"attention_head_results_{timestamp}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving results to directory: {output_dir}")
        
        # Save per-cluster averages
        for cid, avg in self.cluster_running_averages.items():
            if avg is not None:
                out_file = output_dir / f"cluster{cid}.pt"
                torch.save(avg, str(out_file))
                
                metadata = {
                    'n_layers': self.n_layers,
                    'n_heads': self.n_heads,
                    'head_dim': self.head_dim,
                    'total_responses_processed': self.processed_responses,
                    'successful_responses': self.successful_responses,
                    'total_tokens_extracted': self.total_tokens_extracted,
                    'dataset_total_assistant_tokens': self.dataset_total_assistant_tokens,
                    'cluster_weight': self.cluster_weights[cid],
                    'model_name': self.model_name,
                    'cluster_id': cid,
                    'kmeans_model_dir': self.kmeans_model_dir,
                    'task': self.task,
                    'model_variant': self.model_variant,
                    'dataset_total_tokens': self.dataset_total_tokens,
                    'tensor_shape': list(avg.shape),
                    'use_system_message': self.use_system_message,
                }
                if self.activation_model_name:
                    metadata['cluster_model_name'] = self.model_name
                    metadata['activation_model_name'] = self.activation_model_name
                
                metadata_file = output_dir / f"cluster{cid}_metadata.json"
                with open(str(metadata_file), 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                logger.info(f"Saved cluster {cid} average to {out_file}")
                logger.info(f"  Shape: {avg.shape}, Weight: {self.cluster_weights[cid]}")
        
        # Save overall average
        if self.overall_running_average is not None:
            out_file = output_dir / "overall.pt"
            torch.save(self.overall_running_average, str(out_file))
            
            metadata = {
                'n_layers': self.n_layers,
                'n_heads': self.n_heads,
                'head_dim': self.head_dim,
                'total_responses_processed': self.processed_responses,
                'successful_responses': self.successful_responses,
                'total_tokens_extracted': self.total_tokens_extracted,
                'dataset_total_assistant_tokens': self.dataset_total_assistant_tokens,
                'overall_weight': self.overall_total_weight,
                'model_name': self.model_name,
                'cluster_id': 'overall',
                'cluster_ids_processed': self.cluster_ids,
                'kmeans_model_dir': self.kmeans_model_dir,
                'task': self.task,
                'model_variant': self.model_variant,
                'dataset_total_tokens': self.dataset_total_tokens,
                'tensor_shape': list(self.overall_running_average.shape),
                'use_system_message': self.use_system_message,
            }
            if self.activation_model_name:
                metadata['cluster_model_name'] = self.model_name
                metadata['activation_model_name'] = self.activation_model_name
            
            metadata_file = output_dir / "overall_metadata.json"
            with open(str(metadata_file), 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Saved overall average to {out_file}")
            logger.info(f"  Shape: {self.overall_running_average.shape}, Weight: {self.overall_total_weight}")

    # ------------------------------------------------------------------
    # Cross-model pipeline: phase 1 (assign) and phase 2 (extract)
    # ------------------------------------------------------------------

    def _get_prompt_and_output(self, response_data: dict) -> Tuple[Optional[str], Optional[str]]:
        """Retrieve the prompt and raw model output for a response entry."""
        data_point_id = response_data['data_point_id']
        prompt_entry = self.df_phi4[
            (self.df_phi4['data_point_id'] == data_point_id) &
            (self.df_phi4['data_repeat_id'] == 'repeat_0')
        ]
        if len(prompt_entry) == 0:
            logger.warning(f"No prompt found for data point {data_point_id}")
            return None, None
        prompt = prompt_entry['prompt'].iloc[0]
        try:
            raw_output = response_data[self.model_output_column]
        except KeyError:
            logger.warning(
                f"Expected output column '{self.model_output_column}' missing for data_point_id={data_point_id}. Skipping."
            )
            return None, None
        return prompt, raw_output

    def _build_chat_input_ids(self, prompt: str, raw_output: str) -> List[int]:
        """Build tokenized input IDs from (prompt, output) using the current tokenizer."""
        chat_messages = []
        if self.use_system_message:
            chat_messages.append({"role": "system", "content": self.phi_system_message})
        chat_messages.append({"role": "user", "content": prompt})
        chat_messages.append({"role": "assistant", "content": raw_output})
        return self.tokenizer.apply_chat_template(chat_messages)

    def _find_thinking_start_token(self, input_ids: List[int]) -> Optional[int]:
        """Return the token index where the assistant thinking section begins.

        Tries multiple known assistant header markers to support different chat
        template formats (Phi-4, Qwen/ChatML, etc.).
        """
        txt_input = self.tokenizer.decode(input_ids)

        headers = [
            '<|im_start|>assistant<|im_sep|>',  # Phi-4
            '<|im_start|>assistant\n',           # Qwen / ChatML
        ]
        for header in headers:
            pos = txt_input.find(header)
            if pos != -1:
                end = pos + len(header)
                tokenized_input = self.tokenizer.batch_decode(input_ids)
                token_ids = sum([[i] * len(txt) for i, txt in enumerate(tokenized_input)], start=[])
                if end >= len(token_ids):
                    return 0
                return token_ids[end]

        logger.warning("No known assistant header marker found in decoded text")
        return None

    def _compute_char_spans_in_raw_output(self, raw_output: str, input_ids: List[int], token_indices: List[int]) -> List[Tuple[int, int]]:
        """Compute character offset spans within *raw_output* for thinking-section tokens.

        Tokenizes *raw_output* standalone with ``return_offsets_mapping=True`` to get
        reliable character offsets, then aligns the standalone token IDs to the
        thinking-section token IDs from the full chat template.

        Returns a list of ``(char_start, char_end)`` tuples (one per *token_indices*
        entry) where offsets refer to positions in *raw_output*.
        """
        # Tokenize raw_output standalone to get offset mapping
        encoding = self.tokenizer(
            raw_output,
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        standalone_ids = encoding['input_ids']
        offset_mapping = encoding['offset_mapping']  # list of (start, end) per token

        # Extract the thinking-section token IDs from the full template
        thinking_ids = [input_ids[ti] for ti in token_indices]

        # Align: find where thinking_ids appear inside standalone_ids.
        # Because raw_output is embedded verbatim in the chat template, the
        # tokenization of raw_output standalone should match the thinking-section
        # tokens in the full template (BPE is deterministic).  There may be a
        # small mismatch at the very start due to boundary effects, so we search
        # for the best alignment.
        best_offset = 0
        best_match = 0
        for start in range(max(1, len(standalone_ids) - len(thinking_ids) + 1)):
            match_count = sum(
                1 for i, tid in enumerate(thinking_ids)
                if start + i < len(standalone_ids) and standalone_ids[start + i] == tid
            )
            if match_count > best_match:
                best_match = match_count
                best_offset = start
                if match_count == len(thinking_ids):
                    break

        if best_match < len(thinking_ids) * 0.8:
            logger.warning(
                f"Token alignment quality low: {best_match}/{len(thinking_ids)} tokens matched "
                f"(standalone has {len(standalone_ids)} tokens, thinking section has {len(thinking_ids)})"
            )

        if best_offset > 3:
            logger.warning(
                f"Token alignment offset is {best_offset} (expected ≤3) — "
                f"thinking_ids may not start near the beginning of raw_output. "
                f"Character spans may be systematically shifted."
            )

        # Build spans from offset_mapping
        spans = []
        for i in range(len(thinking_ids)):
            mapped_idx = best_offset + i
            if mapped_idx < len(offset_mapping):
                spans.append(offset_mapping[mapped_idx])
            else:
                # Beyond standalone tokens — use end of raw_output
                end = len(raw_output)
                spans.append((end, end))

        return spans

    def run_assign(self, assignments_file: str, n_responses: int = 100, seed: int = 42):
        """Phase 1: cluster assignment.

        Loads the cluster model, iterates responses, extracts cluster labels, and writes
        character-level cluster spans to *assignments_file* (JSONL).
        """
        logger.info("=== Cross-model phase 1: cluster assignment ===")
        self.load_data()
        self.initialize_cluster_model()

        random.seed(seed)
        torch.manual_seed(seed)

        available = len(self.response_df)
        if available < n_responses:
            logger.warning(f"Only {available} responses available, processing all of them")
            n_responses = available
        sampled_responses = self.response_df.sample(n=n_responses, random_state=seed)

        assignments_path = Path(assignments_file)
        assignments_path.parent.mkdir(parents=True, exist_ok=True)

        written = 0
        with open(assignments_path, 'w', encoding='utf-8') as f:
            for idx, (_, response_data) in enumerate(sampled_responses.iterrows()):
                try:
                    input_ids, cluster_labels, token_indices = self.extract_thinking_section_info(response_data)
                    if input_ids is None or cluster_labels is None or not token_indices:
                        continue

                    # Get the raw output text (tokenizer-independent coordinate system)
                    _, raw_output = self._get_prompt_and_output(response_data)
                    if raw_output is None:
                        continue

                    # Compute character spans relative to raw_output
                    char_spans = self._compute_char_spans_in_raw_output(raw_output, input_ids, token_indices)

                    # Build cluster_spans: [[char_start, char_end, cluster_label], ...]
                    cluster_spans = [
                        [cs[0], cs[1], int(cluster_labels[tidx])]
                        for cs, tidx in zip(char_spans, token_indices)
                    ]

                    record = {
                        'data_point_id': response_data['data_point_id'],
                        'data_repeat_id': response_data['data_repeat_id'],
                        'cluster_spans': cluster_spans,
                        'n_thinking_tokens': len(token_indices),
                        'raw_output_length': len(raw_output),
                        'task': self.task,
                        'model_variant': self.model_variant,
                    }
                    f.write(json.dumps(record) + '\n')
                    written += 1

                    if idx % 10 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()

                except Exception as e:
                    logger.warning(f"Error assigning clusters for response {response_data.get('data_point_id', '?')}: {e}")
                    continue

        logger.info(f"Phase 1 complete: wrote {written} assignment records to {assignments_path}")

        # Unload cluster model
        self.unload_model()

    @staticmethod
    def _map_cluster_labels(source_spans: List[List[int]], target_char_spans: List[Tuple[int, int]]) -> List[int]:
        """Map cluster labels from source character spans to target character spans.

        Uses the character midpoint of each target span to find the overlapping source span.

        Args:
            source_spans: [[char_start, char_end, cluster_label], ...] from the assignment file.
            target_char_spans: [(char_start, char_end), ...] for the activation model's tokens.

        Returns:
            List of cluster labels, one per target token.
        """
        labels = []
        src_idx = 0
        for t_start, t_end in target_char_spans:
            midpoint = (t_start + t_end) / 2.0
            # Advance src_idx to the span that covers the midpoint
            while src_idx < len(source_spans) - 1 and source_spans[src_idx][1] <= midpoint:
                src_idx += 1
            labels.append(source_spans[src_idx][2])
        return labels

    def run_extract(self, assignments_file: str, output_dir: str = None):
        """Phase 2: activation extraction using a (potentially different) model.

        Loads assignment records from *assignments_file*, initialises the activation model,
        re-tokenises each response with the activation model's tokenizer, maps cluster labels
        via character-span overlap, and computes running-average attention head activations.
        """
        logger.info("=== Cross-model phase 2: activation extraction ===")
        self.load_data()
        self.initialize_activation_model()

        assignments_path = Path(assignments_file)
        if not assignments_path.exists():
            raise FileNotFoundError(f"Assignments file not found: {assignments_file}")

        # Read all assignment records
        records = []
        with open(assignments_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        logger.info(f"Loaded {len(records)} assignment records from {assignments_path}")

        # Build lookup for response data
        response_lookup = {}
        for _, row in self.response_df.iterrows():
            key = (row['data_point_id'], row['data_repeat_id'])
            response_lookup[key] = row

        overall_dict = {'overall': None}
        overall_weights = {'overall': 0}

        for idx, record in enumerate(records):
            self.processed_responses += 1
            dpid = record['data_point_id']
            drid = record['data_repeat_id']
            logger.info(f"Processing response {self.processed_responses}/{len(records)}: data_point_id={dpid}")

            try:
                key = (dpid, drid)
                if key not in response_lookup:
                    logger.warning(f"  Response {key} not found in dataset, skipping")
                    continue
                response_data = response_lookup[key]

                prompt, raw_output = self._get_prompt_and_output(response_data)
                if prompt is None:
                    continue

                # Tokenize with activation model's tokenizer
                input_ids = self._build_chat_input_ids(prompt, raw_output)
                thinking_start = self._find_thinking_start_token(input_ids)
                if thinking_start is None:
                    logger.warning(f"  Could not find thinking section for {dpid}")
                    continue
                token_indices = list(range(thinking_start, len(input_ids)))
                if not token_indices:
                    continue

                # Compute character spans relative to raw_output (same coordinate system as phase 1)
                target_char_spans = self._compute_char_spans_in_raw_output(raw_output, input_ids, token_indices)

                # Verify raw_output length matches what was recorded in phase 1
                expected_len = record.get('raw_output_length')
                if expected_len is not None and expected_len != len(raw_output):
                    logger.warning(
                        f"  raw_output length mismatch for {dpid}: expected {expected_len}, got {len(raw_output)}"
                    )

                # Map cluster labels from source spans to activation model tokens
                source_spans = record['cluster_spans']
                cluster_labels_mapped = self._map_cluster_labels(source_spans, target_char_spans)

                # Extract activations
                td = self.extract_all_attention_heads_raw(input_ids)
                if td is None:
                    continue

                all_activations = self.extract_all_layer_attention_heads(td, token_indices)
                if all_activations is None:
                    continue

                # Update overall average
                self.update_running_average(
                    overall_dict, overall_weights,
                    all_activations, 'overall', len(token_indices)
                )

                # Update per-cluster averages
                for cid in self.cluster_ids:
                    cluster_token_indices = [
                        ti for ti, cl in zip(token_indices, cluster_labels_mapped) if cl == cid
                    ]
                    if cluster_token_indices:
                        cluster_activations = self.extract_all_layer_attention_heads(td, cluster_token_indices)
                        if cluster_activations is not None:
                            self.update_running_average(
                                self.cluster_running_averages, self.cluster_weights,
                                cluster_activations, cid, len(cluster_token_indices)
                            )
                            logger.info(f"    Updated cluster {cid} with {len(cluster_token_indices)} tokens")

                self.total_tokens_extracted += len(token_indices)
                self.successful_responses += 1
                self.overall_running_average = overall_dict['overall']
                self.overall_total_weight = overall_weights['overall']

                if idx % 10 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

            except Exception as e:
                logger.warning(f"  Error extracting activations for {dpid}: {e}")
                continue

        logger.info(f"Phase 2 complete: {self.successful_responses}/{self.processed_responses} responses successful")
        logger.info(f"Total tokens extracted: {self.total_tokens_extracted}")

        self.save_results(output_dir)
    
    def run(self, output_dir: str = None, n_responses: int = 100, seed: int = 42):
        """Run the complete extraction pipeline."""
        logger.info("Starting attention head activation extraction pipeline (Version 2)")
        logger.info(f"Target responses: {n_responses}")
        logger.info(f"Cluster IDs: {self.cluster_ids}")
        if output_dir:
            logger.info(f"Output directory: {output_dir}")
        else:
            logger.info("Output directory: Will be generated with timestamp")
        
        try:
            # Initialize everything
            self.load_data()
            self.initialize_models()
            
            # Compute dataset-wide assistant token totals now that tokenizer is ready
            self._compute_dataset_total_assistant_tokens()

            # Process responses
            self.process_responses(n_responses, seed)
            
            # Save results
            self.save_results(output_dir)
            
            logger.info("Pipeline completed successfully")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


def parse_cluster_ids(cluster_ids_str: str) -> List[int]:
    """
    Parse cluster IDs from string, supporting both comma-separated values and range notation.
    
    Examples:
        "35,42,17" -> [35, 42, 17]
        "range(50)" -> [0, 1, 2, ..., 49]
        "range(10,20)" -> [10, 11, 12, ..., 19]
        "35,range(5),42" -> [35, 0, 1, 2, 3, 4, 42]
    
    Args:
        cluster_ids_str: String containing cluster IDs and/or range expressions
        
    Returns:
        List of cluster IDs
    """
    cluster_ids = []
    parts = cluster_ids_str.split(",")
    
    for part in parts:
        part = part.strip()
        if part.startswith("range(") and part.endswith(")"):
            # Parse range expression
            range_content = part[6:-1]  # Remove "range(" and ")"
            if "," in range_content:
                # range(start, end)
                start, end = map(int, range_content.split(","))
                cluster_ids.extend(list(range(start, end)))
            else:
                # range(end)
                end = int(range_content)
                cluster_ids.extend(list(range(end)))
        else:
            # Regular integer
            cluster_ids.append(int(part))
    
    return sorted(list(set(cluster_ids)))  # Remove duplicates and sort


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Extract attention head activations across all layers from reasoning traces"
    )

    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for all generated files (optional, defaults to timestamp-based directory)')
    parser.add_argument('--n_responses', type=int, default=100,
                        help='Number of responses to process (default: 100)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--model_name', type=str, default='microsoft/phi-4',
                        help='HuggingFace model name (default: microsoft/phi-4)')
    parser.add_argument('--kmeans_model_dir', type=str, required=True,
                        help='Directory of saved KMeans meta model (contains model.joblib & config.json)')
    parser.add_argument('--cluster_ids', type=str, required=True,
                        help='Comma-separated list of cluster IDs to extract. Supports range notation: "35,42,17" or "range(50)" or "range(10,20)" or "35,range(5),42"')
    parser.add_argument('--layer', type=int, required=False, default=20)
    parser.add_argument('--task', type=str, required=True, choices=['aime', 'tsp', 'sat'],
                        help='Task to extract from: aime | tsp | sat')
    parser.add_argument('--model_variant', type=str, required=True, choices=['phi-4', 'phi-4-reasoning'],
                        help='Model variant whose responses to sample (phi-4 or phi-4-reasoning)')
    parser.add_argument('--no_system_message', action='store_true', help='Omit system message when building chat template')

    # Cross-model arguments
    parser.add_argument('--mode', type=str, default='full', choices=['full', 'assign', 'extract'],
                        help='Pipeline mode. full: single-model (default). '
                             'assign: phase 1 — extract cluster assignments and save to --assignments_file. '
                             'extract: phase 2 — load assignments and extract activations from --activation_model_name.')
    parser.add_argument('--assignments_file', type=str, default=None,
                        help='Path to intermediate JSONL file. Written in assign mode, read in extract mode.')
    parser.add_argument('--activation_model_name', type=str, default=None,
                        help='HuggingFace model name for activation extraction (extract mode). '
                             'Defaults to --model_name if not provided.')

    args = parser.parse_args()

    # Validate mode-specific arguments
    if args.mode in ('assign', 'extract') and not args.assignments_file:
        parser.error(f"--assignments_file is required when --mode={args.mode}")

    # Parse cluster IDs
    cluster_ids = parse_cluster_ids(args.cluster_ids)
    logger.info(f"Parsed cluster IDs: {cluster_ids}")

    extractor = AttentionHeadExtractor(
        model_name=args.model_name,
        kmeans_model_dir=args.kmeans_model_dir,
        cluster_ids=cluster_ids,
        layer=args.layer,
        task=args.task,
        model_variant=args.model_variant,
        use_system_message=not args.no_system_message,
        activation_model_name=args.activation_model_name,
    )

    if args.mode == 'full':
        extractor.run(
            output_dir=args.output_dir,
            n_responses=args.n_responses,
            seed=args.seed,
        )
    elif args.mode == 'assign':
        extractor.run_assign(
            assignments_file=args.assignments_file,
            n_responses=args.n_responses,
            seed=args.seed,
        )
    elif args.mode == 'extract':
        extractor.run_extract(
            assignments_file=args.assignments_file,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
