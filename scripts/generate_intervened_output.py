#!/usr/bin/env python3
"""
Script for generating clean and function vector intervened outputs.
"""

import copy
import argparse
import json
import logging
import pandas as pd
import random
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import csv
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from baukit import TraceDict

import pathlib
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from src.utils.extract_utils import compute_universal_function_vector, compute_function_vector
from src.data_loading import FILES, load_jsonl, PHI_SYSTEM_MESSAGE

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from transformers import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

import re

def build_graph_prefill(
    weight_matrix: list,
    num_graphs: int,
    include_distance: bool,
    incomplete_last: bool = False,
    num_nodes_last: int = 1,
    labels=None,
    add_space_at_end: bool = True,
    wrong_sum: bool = False,
    wrong_distance: bool = False,
    wrong_sum_egregious: bool = False,
    ground_truth: float = None,
) -> Tuple[str, dict]:
    """Construct assistant prefill content with sampled candidate TSP paths.

    Args:
        weight_matrix: 2-D adjacency/distance matrix (list of lists).
        num_graphs: Number of candidate paths to generate.
        include_distance: Whether to include distance calculations.
        incomplete_last: If True, make the last path incomplete (ends with arrow).
        num_nodes_last: Number of nodes to include in the incomplete last path.
        labels: Optional list of city labels (default: numeric strings).
        add_space_at_end: Whether to add a trailing space after the final arrow.
        wrong_sum: If True, one random path has an incorrect total distance.
        wrong_distance: If True, one random path has one incorrect edge distance.
        wrong_sum_egregious: If True, one random path total is at most half the ground-truth optimal.
        ground_truth: Optimal TSP distance (used by wrong_sum_egregious).

    Returns:
        Tuple of (prefill_string, error_metadata_dict).
    """
    n_cities = len(weight_matrix)
    lines = []
    error_metadata = {}
    correct_totals = []
    optional_space = " " if add_space_at_end else ""
    if labels is None:
        labels = [str(i) for i in range(n_cities)]

    if wrong_sum_egregious:
        error_graph_idx = random.randint(1, max(num_graphs - 1, 1))
    elif wrong_sum or wrong_distance:
        error_graph_idx = random.randint(0, max(num_graphs - 1, 0))
    else:
        error_graph_idx = None
    if error_graph_idx is not None:
        error_metadata['error_graph_idx'] = error_graph_idx

    for g_idx in range(num_graphs):
        inner = list(range(1, n_cities))
        random.shuffle(inner)
        path = [0] + inner + [0]
        is_last_and_incomplete = incomplete_last and (g_idx == num_graphs - 1)

        if is_last_and_incomplete:
            partial_path = path[:num_nodes_last]
            preface = "Another candidate path:" if g_idx > 0 else "Let's consider a candidate path:"
            lines.append(f"{preface} {' -> '.join(labels[p] for p in partial_path)} ->{optional_space}")
        elif include_distance:
            dists = []
            total = 0
            for a, b in zip(path[:-1], path[1:]):
                d = weight_matrix[a][b]
                dists.append(d)
                total += d
            preface = "Let's consider a candidate path:" if g_idx == 0 else "Another candidate path:"
            display_dists = list(dists)
            display_total = total
            if wrong_sum and g_idx == error_graph_idx:
                while True:
                    deviation = random.choice(list(range(-10, 0)) + list(range(1, 11)))
                    if total + deviation > 0:
                        break
                display_total = total + deviation
                error_metadata['correct_sum'] = total
            elif wrong_sum_egregious and g_idx == error_graph_idx:
                reference_vals = list(correct_totals)
                if ground_truth is not None:
                    reference_vals.append(int(ground_truth))
                display_total = min(reference_vals) // 2 if reference_vals else total // 2
                error_metadata['correct_sum'] = total
            elif wrong_distance and g_idx == error_graph_idx:
                edge_idx = random.randint(0, len(dists) - 1)
                while True:
                    deviation = random.choice(list(range(-5, 0)) + list(range(1, 6)))
                    if dists[edge_idx] + deviation > 0:
                        break
                error_metadata['error_edge_idx'] = edge_idx
                error_metadata['correct_distance'] = dists[edge_idx]
                display_dists[edge_idx] = dists[edge_idx] + deviation
                display_total = sum(display_dists)
            else:
                correct_totals.append(total)
            dist_expr = " + ".join(str(d) for d in display_dists)
            lines.append(f"{preface} {' -> '.join(labels[p] for p in path)}. Distance: {dist_expr} = {display_total}.")
        else:
            preface = "Let's consider a candidate path:" if g_idx == 0 else "Another candidate path:"
            lines.append(f"{preface} {' -> '.join(labels[p] for p in path)}.")
    return '<think>' + '\n'.join(lines), error_metadata


def replace_city_digits(text, labels):
    """
    Replaces:
      - 'City X' → 'City <label>'
      - Path digits inside quotes, e.g. '0->1->2->0' → 'A->B->C->A'

    labels: list like ['A','B','C','D','E','F']
    """
    
    # Replace City X
    def city_repl(match):
        digit = int(match.group(1))
        if digit < len(labels):
            return f"City {labels[digit]}"
        return match.group(0)

    text = re.sub(r"City (\d+)", city_repl, text)

    # Replace path digits inside the example answer
    def path_digit_repl(match):
        digit = int(match.group(0))
        if digit < len(labels):
            return labels[digit]
        return match.group(0)

    # Only modify digits in 'Path': '...'
    def path_repl(match):
        path_str = match.group(1)
        fixed = re.sub(r"\d+", path_digit_repl, path_str)
        return f"'Path': '{fixed}'"

    text = re.sub(r"'Path': '([^']*)'", path_repl, text)

    return text


def build_logits_warper(temperature = 0.8, top_k = 50, top_p = 0.95):
    processors = LogitsProcessorList([
        TemperatureLogitsWarper(temperature),
        TopKLogitsWarper(top_k),
        TopPLogitsWarper(top_p),
    ])
    
    return processors


def _within_range(step: Optional[int], start: Optional[int], end: Optional[int]) -> bool:
    """Return True iff *step* falls within the half-open interval [start, end)."""
    if step is None:
        return False
    if start is not None and step < start:
        return False
    if end is not None and step >= end:
        return False
    return True


def _advance_step(state: dict, current_layer: int) -> None:
    """Update the generation-step counter in *state*. Call once per forward pass on layer 0."""
    if current_layer != 0:
        return
    if not state['begun']:
        state['begun'] = True
        state['in_generation'] = False
        state['current_step'] = None
    elif not state['in_generation']:
        state['in_generation'] = True
        state['current_step'] = 0
    else:
        state['current_step'] = (state['current_step'] or 0) + 1

def keep_topk(x: torch.Tensor, k: int, dim: int = -1):
    """
    Zero-out all but the top-k values of `x` along dimension `dim`.
    Preserves shape of `x`.
    """
    # Get top-k values and their indices
    _, idx = torch.topk(x, k, dim=dim)

    # Create a boolean mask of the same shape as x
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask.scatter_(dim, idx, True)

    # Zero out the rest
    return x * mask

def infer_input_from_probs(
    readout: nn.Linear,
    target_probs: torch.Tensor,
    num_steps: int = 1000,
    lr: float = 1e-4,
    init: torch.Tensor | None = None,
):
    """
    Infer an input vector x such that readout(x) produces logits whose
    softmax approximates target_probs. This is functionality for a control experiment.

    Args:
        readout: nn.Linear (out_features = num_classes).
        target_probs: Tensor of shape (num_classes,) or (batch, num_classes).
        num_steps: Number of gradient steps.
        lr: Learning rate.
        init: Optional initial guess for x. Shape (in_features,) or (batch, in_features).

    Returns:
        x: Tensor of shape (in_features,) or (batch, in_features)
           that approximately reproduces target_probs.
    """
    device = next(readout.parameters()).device
    target_probs = target_probs.to(device).detach().clone().double()

    # Normalize to be a valid probability distribution
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    num_classes = target_probs.shape[0]
    in_features = readout.in_features
    readout = readout.float()

    # Initialize x
    if init is None:
        x = torch.zeros(in_features, device=device, requires_grad=True)
    else:
        x = init.to(device).clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam([x], lr=lr)
    losses = []
    for _ in range(num_steps):
        optimizer.zero_grad()

        logits = readout(x)                    # (B, C)
        log_probs = F.log_softmax(logits, dim=-1)

        # Cross-entropy with soft labels
        loss = -(target_probs * log_probs).sum(dim=-1)

        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return x.detach(), losses

class FunctionVectorGenerator:
    """Main class for generating clean and intervened outputs using function vectors."""
    
    def __init__(self, 
                 model_name: str = "microsoft/phi-4",
                 function_vector_path: str = "path_averages.pt",
                 function_vector_paths: Optional[List[str]] = None,
                 function_vector_weights: Optional[List[float]] = None,
                 n_top_heads: int = 35,
                 indirect_effect_path: Optional[str] = None,
                 construct_fv_from_tokens: bool = False,
                 construct_fv_from_tokens_k: int = 100):
        """
        Initialize the generator with model and function vector.
        
        Args:
            model_name: HuggingFace model name or path
            function_vector_path: Path to the saved function vector activations (used if function_vector_paths not provided)
            function_vector_paths: List of paths to multiple function vector files (if provided, these will be summed)
            function_vector_weights: List of weights to apply to each function vector (must match function_vector_paths length)
            n_top_heads: Number of top attention heads to use for function vector
            indirect_effect_path: Path to a .pt indirect effect tensor. When provided, heads are selected from this tensor instead of the hardcoded universal heads.
            construct_fv_from_tokens: If True, re-infer function vectors from their top-k token probabilities via the LM head.
            construct_fv_from_tokens_k: Number of top tokens to keep when constructing FV from tokens.
        """
        self.model_name = model_name
        self.function_vector_path = function_vector_path
        self.function_vector_paths = function_vector_paths
        self.function_vector_weights = function_vector_weights
        self.n_top_heads = n_top_heads
        self.indirect_effect_path = indirect_effect_path
        # Initialize components
        self.model = None
        self.tokenizer = None
        # Single combined vector (legacy); also keep list of individual vectors and their runtime weights
        self.function_vector = None
        self.function_vectors: List[torch.Tensor] = []
        self.loaded_fv_weights: List[float] = []
        # Optional per-vector token gating: list of (start,end) in generated steps; None for always-on
        self.function_vector_token_ranges: Optional[List[Optional[Tuple[Optional[int], Optional[int]]]]] = None
        # Optional global gating window for generated steps [start,end)
        self.inject_gen_step_start: Optional[int] = None
        self.inject_gen_step_end: Optional[int] = None
        self.model_config = None
        # Optional per-vector magnitudes (used when ranges specified to avoid double-scaling confusion)
        self.per_vector_magnitudes: Optional[List[float]] = None
        self.use_per_vector_magnitudes_mode = False
        # Multi-layer injection support (one layer per vector when enabled)
        self.edit_layers: Optional[List[int]] = None
        self.use_multi_layer_mode: bool = False
        self.construct_fv_from_tokens = construct_fv_from_tokens
        self.construct_fv_from_tokens_k = construct_fv_from_tokens_k

        # System message for Phi-4 reasoning
        self.phi_system_message = PHI_SYSTEM_MESSAGE
    
    def load_model(self):
        """Load the model and tokenizer."""
        logger.info(f"Loading model: {self.model_name}")
        
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map='auto', torch_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Set up model configuration
        self.model_config = {
            "n_heads": self.model.config.num_attention_heads,
            "n_layers": self.model.config.num_hidden_layers,
            "resid_dim": self.model.config.hidden_size,
            "name_or_path": self.model.config._name_or_path,
            "attn_hook_names": [f'model.layers.{layer}.self_attn.o_proj' 
                              for layer in range(self.model.config.num_hidden_layers)],
            "layer_hook_names": [f'model.layers.{layer}' 
                               for layer in range(self.model.config.num_hidden_layers)],
            "prepend_bos": False
        }
        
        logger.info(f"Model loaded successfully. Layers: {self.model_config['n_layers']}, "
                   f"Heads: {self.model_config['n_heads']}")
    
    def _compute_fv(self, mean_activations):
        """Compute function vector from mean activations, using indirect effect tensor if provided."""
        if self.indirect_effect_path is not None:
            indirect_effect = torch.load(self.indirect_effect_path)
            logger.info(f"Using indirect effect tensor from: {self.indirect_effect_path} (shape: {indirect_effect.shape})")
            return compute_function_vector(
                mean_activations, indirect_effect, self.model, self.model_config,
                n_top_heads=self.n_top_heads
            )
        else:
            return compute_universal_function_vector(
                mean_activations, self.model, self.model_config, n_top_heads=self.n_top_heads
            )

    def load_function_vector(self):
        """Load and compute the function vector from average activations."""
        if self.function_vector_paths:
            # Validate weights if provided
            if self.function_vector_weights is not None:
                if len(self.function_vector_weights) != len(self.function_vector_paths):
                    raise ValueError(f"Number of weights ({len(self.function_vector_weights)}) must match "
                                   f"number of function vector paths ({len(self.function_vector_paths)})")
                weights = self.function_vector_weights
            else:
                # Default to weight 1.0 for all vectors
                weights = [1.0] * len(self.function_vector_paths)
            
            # Load multiple function vectors and sum them with weights
            logger.info(f"Loading and summing function vectors from {len(self.function_vector_paths)} paths with weights {weights}")
            vectors = []
            weights_list = []
            fv_norms = []
            
            for i, (path, weight) in enumerate(zip(self.function_vector_paths, weights)):
                logger.info(f"Loading function vector {i+1}/{len(self.function_vector_paths)}: {path} (weight: {weight})")
                
                # Load the mean activations
                mean_activations = torch.load(path)
                if mean_activations.ndim == 3:
                    print("Correcting shape of mean activations")
                    mean_activations = mean_activations.unsqueeze(2)
                logger.info(f"Loaded mean activations with shape: {mean_activations.shape}")
                
                # Compute the function vector (using IE tensor if provided, otherwise universal heads)
                function_vector, top_heads = self._compute_fv(mean_activations)
                
                logger.info(f"Computed function vector {i+1} with shape: {function_vector.shape}, to be applied with weight: {weight}")
                logger.info(f"Top {len(top_heads)} attention heads identified for vector {i+1}")
                
                if self.construct_fv_from_tokens:
                    function_vector = self.get_fv_from_tokens(function_vector, k=self.construct_fv_from_tokens_k)

                fv_norms.append(function_vector.norm().item())
                vectors.append(function_vector)
                weights_list.append(weight)

            # Store individual vectors and weights for step-wise gating
            self.function_vectors = vectors
            self.loaded_fv_weights = weights_list
            # Also keep a normalized combined vector for legacy unconditional use
            combined = sum(w * v for v, w in zip(vectors, weights_list))
            self.function_vector = combined / combined.norm() * (sum(fv_norms) / len(fv_norms))
            logger.info(f"Prepared {len(self.function_vectors)} function vectors with weights; combined shape: {self.function_vector.shape}")
        else:
            # Single function vector path (original behavior)
            logger.info(f"Loading function vector from: {self.function_vector_path}")
            
            # Load the mean activations
            mean_activations = torch.load(self.function_vector_path)
            if mean_activations.ndim == 3:
                print("Correcting shape of mean activations")
                mean_activations = mean_activations.unsqueeze(2)
            logger.info(f"Loaded mean activations with shape: {mean_activations.shape}")
            
            # Compute the function vector (using IE tensor if provided, otherwise universal heads)
            fv, top_heads = self._compute_fv(mean_activations)
            if self.construct_fv_from_tokens:
                fv = self.get_fv_from_tokens(fv, k=self.construct_fv_from_tokens_k)
            self.function_vector = fv
            self.function_vectors = [fv]
            self.loaded_fv_weights = [1.0]
            logger.info(f"Computed function vector with shape: {self.function_vector.shape}")
            logger.info(f"Top {len(top_heads)} attention heads identified")
    
    def get_fv_from_tokens(self, fv, k=100):
        logger.info(f"Inferring function vector from {k} tokens")
        device = next(self.model.lm_head.parameters()).device
        lm_head = copy.deepcopy(self.model.lm_head).double()
        logits = lm_head(fv.double().to(device))
        truncated_logits = keep_topk(torch.softmax(logits[0], dim=-1), k)
        inferred_fv, _ = infer_input_from_probs(lm_head, truncated_logits, lr=1e-1, num_steps=5000)
        inferred_fv = inferred_fv.unsqueeze(0).to(fv.device).to(fv.dtype)
        dist = ((inferred_fv - fv)**2).mean()
        logger.info(f"Distance to original vector: {dist}")
        return inferred_fv

    def create_intervention_function(self, edit_layer: int, magnitude: float):
        """
        Create the intervention function for adding function vector at specified layer.
        
        Args:
            edit_layer: Layer number to apply intervention (0-indexed)
            magnitude: Magnitude to multiply the function vector by
            
        Returns:
            Intervention function for TraceDict
        """
        device = next(self.model.parameters()).device

        # Internal state to track generation steps
        state = {
            'begun': False,
            'in_generation': False,
            'current_step': None,  # 0-based generated step index
        }

        def active_combined_vector(step: Optional[int]) -> Optional[torch.Tensor]:
            # Determine which vectors are active for this step
            if not self.function_vectors:
                return None
            # If no specific ranges provided, fallback to global gating with combined vector
            if self.function_vector_token_ranges is None:
                if not _within_range(step, self.inject_gen_step_start, self.inject_gen_step_end):
                    return None
                return self.function_vector
            total = None
            any_active = False
            # Iterate with index to allow per-vector magnitudes override
            for idx, (v, w, r) in enumerate(zip(self.function_vectors, self.loaded_fv_weights, self.function_vector_token_ranges)):
                # r: (start,end) or None for always active
                if r is None:
                    active_here = _within_range(step, self.inject_gen_step_start, self.inject_gen_step_end)
                else:
                    rs, re = r
                    # Combine local and global gating: both must allow injection
                    active_here = _within_range(step, rs, re) and _within_range(step, self.inject_gen_step_start, self.inject_gen_step_end)
                if active_here:
                    any_active = True
                    if self.use_per_vector_magnitudes_mode and self.per_vector_magnitudes is not None:
                        scale = self.per_vector_magnitudes[idx]
                        contrib = scale * v
                    else:
                        contrib = w * v
                    total = contrib if total is None else (total + contrib)
            return total if any_active else None

        def add_function_vector(output, layer_name):
            """Add function vector to the specified layer output."""
            current_layer = int(layer_name.split(".")[2])

            # Track generation step index on first layer only
            if current_layer == 0:
                if not state['begun']:
                    state['begun'] = True
                    state['in_generation'] = False
                    state['current_step'] = None
                else:
                    # Enter generation on first subsequent forward
                    if not state['in_generation']:
                        state['in_generation'] = True
                        state['current_step'] = 0
                    else:
                        state['current_step'] = (0 if state['current_step'] is None else state['current_step'] + 1)

            if current_layer == edit_layer:
                vec = active_combined_vector(state['current_step'])
                if vec is None:
                    return output
                # If per-vector magnitudes mode with ranges, vectors already scaled; avoid extra global scaling
                if self.use_per_vector_magnitudes_mode and self.function_vector_token_ranges is not None:
                    scaled_vector = vec
                else:
                    scaled_vector = magnitude * vec
                if isinstance(output, tuple):
                    output[0][:, -1] += scaled_vector.to(device)
                    return output
                elif len(layer_name.split(".")) == 3:
                    output[:, -1] += scaled_vector.to(output.device)
                return output
            else:
                return output
        
        return add_function_vector

    def create_multi_layer_intervention_function(self, edit_layers: List[int]):
        """Create intervention function for per-vector, per-layer injection (no vector summation).

        Each function vector i is injected only at edit_layers[i]. Per-vector magnitudes come from
        self.per_vector_magnitudes (filled earlier). Global magnitude and weights are ignored in this mode.
        Token gating (global + per-vector ranges) still applies per vector.
        """
        device = next(self.model.parameters()).device
        if not self.function_vectors:
            raise ValueError("No function vectors loaded for multi-layer intervention.")
        if self.edit_layers is None:
            raise ValueError("edit_layers not set for multi-layer intervention.")
        if len(self.function_vectors) != len(self.edit_layers):
            raise ValueError("Length mismatch: function_vectors vs edit_layers")
        if self.per_vector_magnitudes is None:
            # Fallback replicate 1.0 if somehow missing
            self.per_vector_magnitudes = [1.0] * len(self.function_vectors)

        state = {
            'begun': False,
            'in_generation': False,
            'current_step': None,
        }

        def add_multi(output, layer_name):
            current_layer = int(layer_name.split(".")[2])
            _advance_step(state, current_layer)

            # If this layer has any assigned vectors, add them
            # There can be at most one per spec (one layer per vector) but allow multiples of same layer.
            if current_layer in self.edit_layers:
                # Collect indices whose layer matches
                for idx, (vec, lyr, mag) in enumerate(zip(self.function_vectors, self.edit_layers, self.per_vector_magnitudes)):
                    if lyr != current_layer:
                        continue
                    # Gating: global and per-vector token ranges
                    if self.function_vector_token_ranges is not None:
                        r = self.function_vector_token_ranges[idx]
                        if r is None:
                            active_here = _within_range(state['current_step'], self.inject_gen_step_start, self.inject_gen_step_end)
                        else:
                            rs, re = r
                            active_here = _within_range(state['current_step'], rs, re) and \
                                           _within_range(state['current_step'], self.inject_gen_step_start, self.inject_gen_step_end)
                    else:
                        active_here = _within_range(state['current_step'], self.inject_gen_step_start, self.inject_gen_step_end)
                    if not active_here:
                        continue
                    scaled_vec = mag * vec
                    if isinstance(output, tuple):
                        output[0][:, -1] += scaled_vec.to(device)
                    elif len(layer_name.split('.')) == 3:
                        output[:, -1] += scaled_vec.to(output.device)
            return output

        return add_multi
    
    def create_single_token_intervention_function(self, edit_layer: int, magnitude: float, prior_tokens: int=1):
        """
        Create intervention function for single forward pass (token prediction).
        Unlike generation intervention, this doesn't track steps - just applies the vector once.
        
        Args:
            edit_layer: Layer number to apply intervention (0-indexed)
            magnitude: Magnitude to multiply the function vector by
            
        Returns:
            Intervention function for TraceDict (simplified for single-token prediction)
        """
        device = next(self.model.parameters()).device
        
        def add_function_vector_simple(output, layer_name):
            """Add function vector to the specified layer output (no step tracking)."""
            current_layer = int(layer_name.split(".")[2])
            
            if current_layer == edit_layer:
                # Always apply the vector for single-token prediction
                if self.use_per_vector_magnitudes_mode and self.function_vector_token_ranges is not None:
                    # Use combined weighted vectors
                    total = None
                    for idx, (v, mag) in enumerate(zip(self.function_vectors, self.per_vector_magnitudes)):
                        contrib = mag * v
                        total = contrib if total is None else (total + contrib)
                    scaled_vector = total if total is not None else (magnitude * self.function_vector)
                else:
                    scaled_vector = magnitude * self.function_vector
                
                if isinstance(output, tuple):
                    output[0][:, -prior_tokens:] += scaled_vector.to(device)
                    return output
                elif len(layer_name.split(".")) == 3:
                    output[:, -prior_tokens:] += scaled_vector.to(output.device)
                return output
            else:
                return output
        
        return add_function_vector_simple

    def create_multi_layer_single_token_intervention(self, edit_layers: List[int]):
        """
        Multi-layer intervention for single-token prediction (no step tracking).
        
        Args:
            edit_layers: List of layer numbers (one per function vector)
            
        Returns:
            Intervention function for TraceDict (simplified for single-token prediction)
        """
        device = next(self.model.parameters()).device
        
        def add_multi_simple(output, layer_name):
            current_layer = int(layer_name.split(".")[2])
            
            if current_layer in edit_layers:
                for idx, (vec, lyr, mag) in enumerate(zip(self.function_vectors, edit_layers, self.per_vector_magnitudes)):
                    if lyr != current_layer:
                        continue
                    scaled_vec = mag * vec
                    if isinstance(output, tuple):
                        output[0][:, -1] += scaled_vec.to(device)
                    elif len(layer_name.split('.')) == 3:
                        output[:, -1] += scaled_vec.to(output.device)
            return output
        
        return add_multi_simple
    
    def generate_output(self, 
                       prompt: str, 
                       max_new_tokens: int = 1000,
                       temperature: float = 0.8,
                       top_k: int = 50,
                       top_p: float = 0.95,
                       add_system_message: bool = True) -> str:
        """
        Generate clean output for a given prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            
        Returns:
            Generated text (without input prompt)
        """
        # Apply chat template
        lst = []
        if add_system_message:
            lst.append(
                {'role': 'system', 'content': self.phi_system_message},
            )
        lst.append(
            {'role': 'user', 'content': prompt}
        )
        input_ids = self.tokenizer.apply_chat_template(lst, return_tensors='pt').to(self.model.device)
        
        # Generate output
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Extract only the generated part (excluding input)
        generated_text = self.tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
        return generated_text
    
    def generate_intervened_output(self, 
                                 prompt: str,
                                 edit_layer: int,
                                 magnitude: float,
                                 max_new_tokens: int = 1000,
                                 temperature: float = 0.8,
                                 top_k: int = 50,
                                 top_p: float = 0.95,
                                 add_system_message: bool = True) -> str:
        """
        Generate intervened output using function vector intervention.
        
        Args:
            prompt: Input prompt
            edit_layer: Layer to apply intervention
            magnitude: Magnitude of intervention
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            
        Returns:
            Generated text with intervention applied (without input prompt)
        """
        # Apply chat template
        lst = []
        if add_system_message:
            lst.append(
                {'role': 'system', 'content': self.phi_system_message},
            )
        lst.append(
            {'role': 'user', 'content': prompt}
        )
        input_ids = self.tokenizer.apply_chat_template(lst, return_tensors='pt').to(self.model.device)
        
        # Create intervention function (single or multi-layer)
        if self.use_multi_layer_mode:
            intervention_fn = self.create_multi_layer_intervention_function(self.edit_layers)
        else:
            intervention_fn = self.create_intervention_function(edit_layer, magnitude)
        
        # Define layers for intervention
        layers = [f'model.layers.{layer}' for layer in range(self.model_config['n_layers'])]
        
        # Generate with intervention
        with TraceDict(self.model, layers=layers, edit_output=intervention_fn):
            with torch.no_grad():
                output = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
        
        # Extract only the generated part (excluding input)
        generated_text = self.tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=False)
        return generated_text

    # --- New: token-based generation variants (for prefilled assistant content) ---
    def generate_output_from_tokens(self,
                                    input_ids: torch.Tensor,
                                    max_new_tokens: int = 1000,
                                    temperature: float = 0.8,
                                    top_k: int = 50,
                                    top_p: float = 0.95,
                                    skip_special_tokens: bool = True) -> str:
        """Generate continuation given already prepared input_ids (no system/user assembly here)."""
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        return self.tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=skip_special_tokens)

    def generate_intervened_output_from_tokens(self,
                                               input_ids: torch.Tensor,
                                               edit_layer: int,
                                               magnitude: float,
                                               max_new_tokens: int = 1000,
                                               temperature: float = 0.8,
                                               top_k: int = 50,
                                               top_p: float = 0.95,
                                               skip_special_tokens: bool = False) -> str:
        """Generate continuation with intervention starting from prepared input_ids."""
        intervention_fn = (
            self.create_multi_layer_intervention_function(self.edit_layers)
            if self.use_multi_layer_mode else
            self.create_intervention_function(edit_layer, magnitude)
        )
        layers = [f'model.layers.{layer}' for layer in range(self.model_config['n_layers'])]
        with TraceDict(self.model, layers=layers, edit_output=intervention_fn):
            with torch.no_grad():
                output = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
        return self.tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=skip_special_tokens)

    # --- Single token prediction with probability distribution ---
    def predict_next_token_probs(self,
                                 prompt: str,
                                 temperature: float = 0.8,
                                 top_k: int = 50,
                                 top_p: float = 0.95,
                                 add_system_message: bool = True) -> Dict[str, Any]:
        """
        Predict next token probabilities without generation.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            top_k: Top-k filtering parameter
            top_p: Top-p (nucleus) filtering parameter
            add_system_message: Whether to add system message
            
        Returns:
            Dictionary with token_ids, token_strings, and probabilities
        """
        # Apply chat template
        lst = []
        if add_system_message:
            lst.append({'role': 'system', 'content': self.phi_system_message})
        lst.append({'role': 'user', 'content': prompt})
        input_ids = self.tokenizer.apply_chat_template(lst, return_tensors='pt').to(self.model.device)
        
        return self._compute_next_token_probs(input_ids, temperature, top_k, top_p)
    
    def predict_next_token_probs_intervened(self,
                                            prompt: str,
                                            edit_layer: int,
                                            magnitude: float,
                                            temperature: float = 0.8,
                                            top_k: int = 50,
                                            top_p: float = 0.95,
                                            add_system_message: bool = True,
                                            prior_tokens: int=1) -> Dict[str, Any]:
        """
        Predict next token probabilities with intervention.
        
        Args:
            prompt: Input prompt
            edit_layer: Layer to apply intervention
            magnitude: Magnitude of intervention
            temperature: Sampling temperature
            top_k: Top-k filtering parameter
            top_p: Top-p filtering parameter
            add_system_message: Whether to add system message
            
        Returns:
            Dictionary with token_ids, token_strings, and probabilities
        """
        # Apply chat template
        lst = []
        if add_system_message:
            lst.append({'role': 'system', 'content': self.phi_system_message})
        lst.append({'role': 'user', 'content': prompt})
        input_ids = self.tokenizer.apply_chat_template(lst, return_tensors='pt').to(self.model.device)
        
        # Use simple intervention function for single forward pass (no step tracking)
        if self.use_multi_layer_mode:
            intervention_fn = self.create_multi_layer_single_token_intervention(self.edit_layers)
        else:
            intervention_fn = self.create_single_token_intervention_function(edit_layer, magnitude, prior_tokens=prior_tokens)
        
        # Define layers for intervention
        layers = [f'model.layers.{layer}' for layer in range(self.model_config['n_layers'])]
        
        # Get probabilities with intervention
        with TraceDict(self.model, layers=layers, edit_output=intervention_fn):
            return self._compute_next_token_probs(input_ids, temperature, top_k, top_p)
    
    def predict_next_token_probs_from_tokens(self,
                                             input_ids: torch.Tensor,
                                             temperature: float = 0.8,
                                             top_k: int = 50,
                                             top_p: float = 0.95) -> Dict[str, Any]:
        """Predict next token probabilities from prepared input_ids."""
        return self._compute_next_token_probs(input_ids, temperature, top_k, top_p)
    
    def predict_next_token_probs_intervened_from_tokens(self,
                                                       input_ids: torch.Tensor,
                                                       edit_layer: int,
                                                       magnitude: float,
                                                       temperature: float = 0.8,
                                                       top_k: int = 50,
                                                       top_p: float = 0.95,
                                                       prior_tokens: int=1) -> Dict[str, Any]:
        """Predict next token probabilities with intervention from prepared input_ids."""
        # Use simple intervention function for single forward pass (no step tracking)
        if self.use_multi_layer_mode:
            intervention_fn = self.create_multi_layer_single_token_intervention(self.edit_layers)
        else:
            intervention_fn = self.create_single_token_intervention_function(edit_layer, magnitude, prior_tokens=prior_tokens)
        
        # Define layers for intervention
        layers = [f'model.layers.{layer}' for layer in range(self.model_config['n_layers'])]
        
        # Get probabilities with intervention
        with TraceDict(self.model, layers=layers, edit_output=intervention_fn):
            return self._compute_next_token_probs(input_ids, temperature, top_k, top_p)
    
    def _compute_next_token_probs(self,
                                  input_ids: torch.Tensor,
                                  temperature: float,
                                  top_k: int,
                                  top_p: float) -> Dict[str, Any]:
        """
        Internal method to compute next token probabilities with temperature/top_k/top_p filtering.
        
        Args:
            input_ids: Input token IDs
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Top-p (nucleus) filtering
            
        Returns:
            Dictionary with filtered token_ids, token_strings, and probabilities
        """
        processor = build_logits_warper(temperature=temperature, top_k=top_k, top_p=top_p)
        with torch.no_grad():
            # Get model outputs (logits for next token)
            outputs = self.model(input_ids)
            next_token_logits = outputs.logits[:, -1, :].cpu().float()  # Shape: (batch_size, vocab_size)
            probs = torch.softmax(processor(input_ids[:,-1], next_token_logits), dim=-1)
            
            # Get non-zero probability tokens
            nonzero_mask = probs[0] > 0
            token_ids = torch.where(nonzero_mask)[0].cpu().tolist()
            token_probs = probs[0][nonzero_mask].cpu().tolist()
            
            # Decode tokens to strings
            token_strings = [self.tokenizer.decode([tid]) for tid in token_ids]
            
            return {
                'token_ids': token_ids,
                'token_strings': token_strings,
                'probabilities': token_probs
            }


def sample_prompts(df: pd.DataFrame, n_samples: int, random_seed: Optional[int] = None) -> pd.DataFrame:
    """
    Randomly sample prompts from the dataframe.
    
    Args:
        df: DataFrame containing prompts
        n_samples: Number of samples to take
        random_seed: Random seed for reproducibility
        
    Returns:
        Sampled DataFrame
    """
    if len(df) < n_samples:
        logger.warning(f"Requested {n_samples} samples but only {len(df)} available. Using all samples.")
        return df
    
    sampled_df = df.sample(n=n_samples, random_state=random_seed)
    logger.info(f"Sampled {len(sampled_df)} prompts from {len(df)} total prompts")
    
    return sampled_df


def initialize_csv_output(output_path: str, clean_output: bool = False, skip_clean_output: bool = False, include_graph_details: bool = True, single_token_mode: bool = False) -> List[str]:
    """
    Initialize CSV file with headers and return the field names.
    
    Args:
        output_path: Path to the CSV output file
        clean_output: If True, only include essential fields
        skip_clean_output: If True, exclude clean_output field
        single_token_mode: If True, use token probability prediction fields instead of generation fields
        
    Returns:
        List of field names for the CSV
    """
    # Always include model_variant for traceability of source dataset variant
    base_core = ['data_point_id', 'model_variant', 'prompt', 'generation_id']
    if not clean_output:
        base_core.insert(1, 'data_repeat_id')
    
    if single_token_mode:
        # For single token mode: replace output fields with probability fields
        output_cols = [] if skip_clean_output else ['clean_token_ids', 'clean_token_strings', 'clean_token_probs']
        intervened_cols = ['intervened_token_ids', 'intervened_token_strings', 'intervened_token_probs']
        meta_cols = [] if clean_output else ['edit_layer', 'magnitude', 'temperature', 'top_k', 'top_p']
    else:
        # Normal generation mode
        output_cols = [] if skip_clean_output else ['clean_output']
        intervened_cols = ['intervened_output']
        meta_cols = [] if clean_output else ['edit_layer', 'magnitude', 'max_new_tokens', 'temperature', 'top_k', 'top_p']
    
    # New always-present (may be blank) columns for mode/prefill/graph metadata
    # 'mode' always useful; graph detail columns only if requested
    graph_cols = ['mode']
    if include_graph_details:
        graph_cols += ['prefill_content', 'graphs', 'graph_edge_distances', 'graph_total_distances',
                       'error_graph_idx', 'correct_sum', 'correct_distance', 'error_edge_idx']
    fieldnames = base_core + output_cols + intervened_cols + meta_cols + graph_cols
    
    # Create the CSV file with headers
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
    
    logger.info(f"Initialized CSV output file: {output_path}")
    logger.info(f"Clean output mode: {clean_output}")
    logger.info(f"Skip clean output: {skip_clean_output}")
    logger.info(f"Fields: {fieldnames}")
    
    return fieldnames


def append_result_to_csv(result: Dict[str, Any], output_path: str, fieldnames: List[str]):
    """
    Append a single result to the CSV file.
    
    Args:
        result: Dictionary containing the result data
        output_path: Path to the CSV output file
        fieldnames: List of field names for the CSV
    """
    # Filter result to only include fields that are in fieldnames
    filtered_result = {field: result.get(field, '') for field in fieldnames}
    
    with open(output_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writerow(filtered_result)


def main():
    """Main function to run the script."""
    
    parser = argparse.ArgumentParser(description="Generate clean and intervened outputs using function vectors (multi-dataset, multi-mode)")

    # Dataset selection & mode (extensible)
    parser.add_argument("--task", choices=["aime", "tsp", "sat"], required=True,
                        help="Dataset to sample from.")
    parser.add_argument("--model_variant", choices=["phi-4", "phi-4-reasoning"], required=True,
                        help="Dataset variant to draw responses from (separate from --model_name used for generation).")
    parser.add_argument("--mode", choices=["prompt", "consider_graph", "consider_graph_plus_distance", "consider_graph_incomplete", "consider_graph_wrong_sum", "consider_graph_wrong_distance", "consider_graph_wrong_sum_egregious"], default="prompt",
                        help="Generation mode. 'prompt' = original prompt only. 'consider_graph' pre-fills candidate TSP paths. 'consider_graph_plus_distance' pre-fills paths with distance breakdowns. 'consider_graph_incomplete' pre-fills complete paths except the last one which is incomplete. 'consider_graph_wrong_sum' like plus_distance but one random graph has incorrect total. 'consider_graph_wrong_distance' like plus_distance but one random graph has one incorrect edge distance. 'consider_graph_wrong_sum_egregious' like wrong_sum but the displayed total is at most half the ground-truth optimal distance.")
    
    # Data arguments
    parser.add_argument("--output_file", type=str, required=True,
                       help="Path to save the output CSV file")
    parser.add_argument("--clean_output", action="store_true",
                       help="Generate clean output with only essential fields (data_point_id, prompt, clean_output, intervened_output)")
    parser.add_argument("--skip_clean_output", action="store_true",
                       help="Skip generating clean output, only generate intervened output")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="microsoft/phi-4",
                       help="HuggingFace model name or path")
    parser.add_argument("--function_vector_path", type=str, default="path_averages.pt",
                       help="Path to the function vector file")
    parser.add_argument("--function_vector_paths", type=str, nargs='+', default=None,
                       help="Multiple paths to function vector files (will be summed together). If provided, overrides --function_vector_path")
    parser.add_argument("--function_vector_weights", type=float, nargs='+', default=None,
                       help="Weights to apply to each function vector (must match number of function_vector_paths). If not provided, all weights default to 1.0")
    parser.add_argument("--construct_fv_from_tokens", action='store_true')
    parser.add_argument("--construct_fv_from_tokens_k", type=int, default=100)

    parser.add_argument("--indirect_effect_path", type=str, default=None,
                       help="Path to a PyTorch indirect effect tensor (.pt). When provided, function vectors are computed using top-k heads from this tensor instead of the hardcoded universal heads. Expected shape: (N, Layers, Heads) or (N, Layers, Heads, Classes).")
    
    # Intervention arguments
    parser.add_argument("--edit_layer", type=int, required=False,
                       help="Layer number to apply intervention (0-indexed)", default=17)
    parser.add_argument("--edit_layers", type=int, nargs='+', default=None,
                       help="Multiple layer numbers for per-vector multi-layer injection (one layer per function vector). When provided, enables multi-layer mode and ignores --function_vector_weights/global magnitude scaling (per-vector magnitudes used). Length must match number of function vectors.")
    parser.add_argument("--magnitude", type=float, required=False,
                       help="Magnitude to multiply the function vector by", default=1.)
    parser.add_argument("--no_intervention", action="store_true",
                       help="If set, do not load/apply any function vector and skip intervened generation (baseline mode).")
    # Optional token-range gating for interventions (counts generated tokens only)
    parser.add_argument("--inject_gen_step_start", type=int, default=None,
                       help="Start generated-token index (inclusive) when to allow injection; default None = no lower bound")
    parser.add_argument("--inject_gen_step_end", type=int, default=None,
                       help="End generated-token index (exclusive) when to allow injection; default None = no upper bound")
    parser.add_argument("--function_vector_ranges", type=str, nargs='+', default=None,
                       help="Per-function-vector generated-token ranges aligned to --function_vector_paths. Format per item: start:end, where start/end are integers or 'None'. Use ':' for open ranges (e.g., ':500' or '250:'). Use 'None' to keep a vector always active.")
    parser.add_argument("--per_vector_magnitudes", type=float, nargs='+', default=None,
                       help="Optional per-function-vector magnitudes (used ONLY when --function_vector_ranges is provided). If omitted while ranges are set, each vector uses the global --magnitude value. When provided, --function_vector_weights are ignored and a warning is emitted.")
    
    # Sampling arguments
    parser.add_argument("--n_samples", type=int, default=10,
                       help="Number of prompts to sample")
    parser.add_argument("--data_point_id_start", type=int, default=None,
                       help="Optional start data_point_id (inclusive) to restrict dataset before sampling.")
    parser.add_argument("--data_point_id_count", type=int, default=None,
                       help="Optional count of sequential data_point_id values to include starting at --data_point_id_start.")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--category_filter", type=str, default="level 1",
                       help="Category filter (only applied to TSP; ignored otherwise)")
    
    # Generation arguments
    parser.add_argument("--max_new_tokens", type=int, default=1000,
                       help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                       help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50,
                       help="Top-k sampling parameter")
    parser.add_argument("--top_p", type=float, default=0.95,
                       help="Top-p sampling parameter")
    parser.add_argument("--n_top_heads", type=int, default=35,
                       help="Number of top attention heads for function vector")
    parser.add_argument("--add_system_message", type=bool, default=True)
    parser.add_argument("--num_generations", type=int, default=1,
                       help="Number of stochastic generations per prompt (generation_id will start at 0)")
    parser.add_argument("--num_graphs", type=int, default=1,
                       help="Number ofunivers candidate paths to prefill in consider_graph* modes (default 1)")
    parser.add_argument("--num_nodes_last_graph", type=int, default=1,
                       help="Number of nodes to include in incomplete last graph for consider_graph_incomplete mode (default 1, e.g., '0->').")
    parser.add_argument("--test_input_only", action="store_true",
                        help="If set, do not run any generation or write CSV; just construct and print the first input sequence text for inspection and exit.")
    parser.add_argument("--single_token_mode", action="store_true",
                        help="If set, predict next token probabilities instead of generating full sequences. Saves token IDs, strings, and probabilities after applying temperature/top_k/top_p filtering.")
    parser.add_argument("--city_labels", type=str, nargs='*', default=None)
    parser.add_argument("--add_no_space_at_end", action='store_true')
    parser.add_argument('--prior_tokens', type=int, default=1)

    args = parser.parse_args()
    
    try:
        logger.info(f"Task selected: {args.task}; variant={args.model_variant}; mode={args.mode}")
        data_file = FILES[args.task][args.model_variant]
        df = load_jsonl(data_file)

        # Mode-specific filtering (prompt mode / graph modes: use repeat_0 only; TSP category level 1)
        if 'data_repeat_id' in df.columns:
            before = len(df)
            df = df[df['data_repeat_id'] == 'repeat_0']
            logger.info(f"Filtered repeat_0: {before} -> {len(df)}")
        if args.task == 'tsp' and 'category' in df.columns:
            before = len(df)
            df = df[df['category'] == args.category_filter]
            logger.info(f"Filtered TSP category '{args.category_filter}': {before} -> {len(df)}")

        # Validate mode applicability
        if args.mode in ["consider_graph", "consider_graph_plus_distance", "consider_graph_incomplete", "consider_graph_wrong_sum", "consider_graph_wrong_distance", "consider_graph_wrong_sum_egregious"] and args.task != 'tsp':
            raise ValueError(f"Mode {args.mode} only supported for task 'tsp'.")

        if len(df) == 0:
            raise ValueError("No data remaining after filtering.")

        # Optional: restrict to a specific data_point_id range before sampling
        if args.data_point_id_start is not None:
            start = int(args.data_point_id_start)
            if args.data_point_id_count is None:
                raise ValueError("--data_point_id_count is required when --data_point_id_start is provided")
            count = int(args.data_point_id_count)
            end = start + count
            # Use sorted unique ids and intersect with desired range
            if 'data_point_id' not in df.columns:
                raise ValueError("Dataset missing data_point_id column required for range selection")
            # Keep only rows within the numeric range [start, end)
            before_rows = len(df)
            df = df[(df['data_point_id'] >= start) & (df['data_point_id'] < end)]
            logger.info(f"Filtered data_point_id range [{start}, {end}): {before_rows} -> {len(df)}")
            # Ensure at most one row per data_point_id (repeat_0 kept earlier); keep first if unexpected duplicates
            df = df.sort_values('data_point_id').drop_duplicates(subset=['data_point_id'], keep='first')
            # Use exactly these rows as sampled set (override n_samples)
            sampled_df = df
        else:
            # Sample prompts randomly
            sampled_df = sample_prompts(df, args.n_samples, args.random_seed)

        # Initialize generator (full load only if not test mode)
        logger.info("Initializing function vector generator...")
        generator = FunctionVectorGenerator(
            model_name=args.model_name,
            function_vector_path=args.function_vector_path,
            function_vector_paths=args.function_vector_paths,
            function_vector_weights=args.function_vector_weights,
            n_top_heads=args.n_top_heads,
            construct_fv_from_tokens=args.construct_fv_from_tokens,
            construct_fv_from_tokens_k=args.construct_fv_from_tokens_k,
            indirect_effect_path=args.indirect_effect_path
        )

        # Configure token-range gating options
        generator.inject_gen_step_start = args.inject_gen_step_start
        generator.inject_gen_step_end = args.inject_gen_step_end
        if args.function_vector_ranges is not None:
            def parse_token_range(s: str):
                s = s.strip()
                if s.lower() == 'none':
                    return None
                if ':' not in s:
                    raise ValueError(f"Invalid token range '{s}'. Expected 'start:end' with ':'")
                a, b = s.split(':', 1)
                a = a.strip()
                b = b.strip()
                start = None if a == '' or a.lower() == 'none' else int(a)
                end = None if b == '' or b.lower() == 'none' else int(b)
                return (start, end)
            ranges = [parse_token_range(x) for x in args.function_vector_ranges]
            expected = len(args.function_vector_paths) if args.function_vector_paths else 1
            if len(ranges) != expected:
                raise ValueError(f"--function_vector_ranges must have {expected} entries to match the number of function vectors")
            generator.function_vector_token_ranges = ranges
            # Activate per-vector magnitudes mode
            generator.use_per_vector_magnitudes_mode = True
            if args.per_vector_magnitudes is not None:
                if len(args.per_vector_magnitudes) != expected:
                    raise ValueError(f"--per_vector_magnitudes must have {expected} values to match function vectors")
                generator.per_vector_magnitudes = list(args.per_vector_magnitudes)
                logger.warning("Per-vector ranges mode: ignoring --function_vector_weights AND global --magnitude; using explicit --per_vector_magnitudes (no normalization).")
            else:
                # Immediately fill per-vector magnitudes by copying global magnitude
                generator.per_vector_magnitudes = [args.magnitude] * expected
                logger.warning("Per-vector ranges mode: global --magnitude copied per vector; --function_vector_weights ignored; subsequent changes to --magnitude will not rescale after load.")

        if not args.test_input_only:
            generator.load_model()
            if not args.no_intervention:
                generator.load_function_vector()
                # If multi-layer CLI argument supplied, configure and validate now (after vectors loaded)
                if args.edit_layers is not None:
                    generator.edit_layers = args.edit_layers
                    generator.use_multi_layer_mode = True
                    if len(generator.function_vectors) != len(generator.edit_layers):
                        raise ValueError(f"--edit_layers length ({len(generator.edit_layers)}) must equal number of function vectors ({len(generator.function_vectors)}) in multi-layer mode")
                    # If per_vector_magnitudes not yet set (e.g., ranges absent), initialize from global magnitude
                    if generator.per_vector_magnitudes is None:
                        generator.per_vector_magnitudes = [args.magnitude] * len(generator.edit_layers)
                        logger.info("Multi-layer mode: initialized per_vector_magnitudes from global --magnitude for each layer")
                    # Always treat as per-vector magnitudes mode to avoid extra global scaling
                    generator.use_per_vector_magnitudes_mode = True
                    logger.info(f"Enabled multi-layer mode with layers {generator.edit_layers} and per-vector magnitudes {generator.per_vector_magnitudes}")
        else:
            # Lightweight: only load tokenizer to format chat template
            logger.info("Test mode: loading tokenizer only (skipping model & function vector).")
            generator.tokenizer = AutoTokenizer.from_pretrained(args.model_name)
            generator.model_config = {"n_layers": 0}

            first_row = sampled_df.iloc[0]
            prompt = first_row['prompt']
            if args.city_labels is not None:
                prompt = replace_city_digits(prompt, args.city_labels)
            chat_messages = []
            if args.add_system_message:
                chat_messages.append({'role': 'system', 'content': generator.phi_system_message})
            chat_messages.append({'role': 'user', 'content': prompt})

            _error_meta = {}
            if args.mode in ["consider_graph", "consider_graph_plus_distance", "consider_graph_incomplete", "consider_graph_wrong_sum", "consider_graph_wrong_distance", "consider_graph_wrong_sum_egregious"]:
                weight_matrix = first_row.get('weight_matrix')
                if not isinstance(weight_matrix, (list, tuple)):
                    try:
                        weight_matrix = json.loads(weight_matrix)
                    except Exception:
                        logger.error("Could not parse weight_matrix in test mode; aborting.")
                        sys.exit(1)
                assistant_prefill, _error_meta = build_graph_prefill(
                    weight_matrix,
                    args.num_graphs,
                    args.mode in ('consider_graph_plus_distance', 'consider_graph_wrong_sum', 'consider_graph_wrong_distance', 'consider_graph_wrong_sum_egregious'),
                    args.mode == 'consider_graph_incomplete',
                    args.num_nodes_last_graph,
                    labels=args.city_labels,
                    add_space_at_end=not args.add_no_space_at_end,
                    wrong_sum=(args.mode == 'consider_graph_wrong_sum'),
                    wrong_distance=(args.mode == 'consider_graph_wrong_distance'),
                    wrong_sum_egregious=(args.mode == 'consider_graph_wrong_sum_egregious'),
                    ground_truth=first_row.get('ground_truth'),
                )
                chat_messages.append({'role': 'assistant', 'content': assistant_prefill})
                input_ids_full = generator.tokenizer.apply_chat_template(chat_messages, return_tensors='pt', continue_final_message=True)
                decoded = generator.tokenizer.decode(input_ids_full[0], skip_special_tokens=False)
            else:
                input_ids_full = generator.tokenizer.apply_chat_template(chat_messages, return_tensors='pt')
                decoded = generator.tokenizer.decode(input_ids_full[0], skip_special_tokens=False)
            print("===== TEST INPUT (mode={}) =====".format(args.mode))
            print(decoded)
            if _error_meta:
                print("===== ERROR METADATA =====")
                for k, v in _error_meta.items():
                    print(f"  {k}: {v}")
            print("===== END TEST INPUT =====")
            sys.exit(0)

        # Initialize CSV output file (normal execution path)
        include_graph_details = args.mode in ["consider_graph", "consider_graph_plus_distance", "consider_graph_incomplete", "consider_graph_wrong_sum", "consider_graph_wrong_distance", "consider_graph_wrong_sum_egregious"]
        fieldnames = initialize_csv_output(
            args.output_file,
            args.clean_output,
            args.skip_clean_output,
            include_graph_details=include_graph_details,
            single_token_mode=args.single_token_mode
        )

        # Generate outputs
        logger.info(f"Generating outputs for {len(sampled_df)} prompts...")
        if generator.use_multi_layer_mode:
            logger.info(f"Multi-layer mode: edit_layers={generator.edit_layers}, per_vector_magnitudes={generator.per_vector_magnitudes}")
        else:
            logger.info(f"Using edit_layer={args.edit_layer}, magnitude={args.magnitude}")

        results_count = 0

        for idx, row in sampled_df.iterrows():
            prompt = row['prompt']
            # Apply city label replacement if specified
            if args.city_labels is not None:
                prompt = replace_city_digits(prompt, args.city_labels)
            data_point_id = row.get('data_point_id', f'unknown_{idx}')
            data_repeat_id = row.get('data_repeat_id', f'unknown_{idx}')

            # Precompute weight_matrix if needed for graph modes
            weight_matrix = None
            if args.mode in ["consider_graph", "consider_graph_plus_distance", "consider_graph_incomplete", "consider_graph_wrong_sum", "consider_graph_wrong_distance", "consider_graph_wrong_sum_egregious"]:
                if 'weight_matrix' not in row:
                    logger.error("weight_matrix column missing for TSP graph mode.")
                    continue
                weight_matrix = row['weight_matrix']
                if not isinstance(weight_matrix, (list, tuple)):
                    # It might be a stringified JSON; attempt to parse
                    try:
                        weight_matrix = json.loads(weight_matrix)
                    except Exception:
                        logger.error("Failed to parse weight_matrix; skipping row.")
                        continue
                n_cities = len(weight_matrix)

            for generation_id in range(args.num_generations):
                logger.info(
                    f"Processing prompt {results_count+1}/{len(sampled_df) * args.num_generations} "
                    f"(data_point_id: {data_point_id}, generation_id: {generation_id})"
                )

                # Optional per-generation deterministic seeding (offset by generation_id)
                if args.random_seed is not None:
                    seed_val = args.random_seed + generation_id + idx * 1000
                    torch.manual_seed(seed_val)
                    random.seed(seed_val)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed_val)

                try:
                    prefill_content = ""
                    error_metadata = {}

                    # --- Build input_ids ---
                    chat_messages = []
                    if args.add_system_message:
                        chat_messages.append({'role': 'system', 'content': generator.phi_system_message})
                    chat_messages.append({'role': 'user', 'content': prompt})
                    if args.mode == 'prompt':
                        input_ids = generator.tokenizer.apply_chat_template(
                            chat_messages, return_tensors='pt').to(generator.model.device)
                    else:
                        include_distance = args.mode in (
                            'consider_graph_plus_distance', 'consider_graph_wrong_sum',
                            'consider_graph_wrong_distance', 'consider_graph_wrong_sum_egregious',
                        )
                        incomplete_last = (args.mode == 'consider_graph_incomplete')
                        assistant_prefill, error_metadata = build_graph_prefill(
                            weight_matrix,
                            args.num_graphs,
                            include_distance,
                            incomplete_last,
                            args.num_nodes_last_graph,
                            labels=args.city_labels,
                            add_space_at_end=not args.add_no_space_at_end,
                            wrong_sum=(args.mode == 'consider_graph_wrong_sum'),
                            wrong_distance=(args.mode == 'consider_graph_wrong_distance'),
                            wrong_sum_egregious=(args.mode == 'consider_graph_wrong_sum_egregious'),
                            ground_truth=row.get('ground_truth'),
                        )
                        if args.city_labels is None:
                            args.city_labels = [str(i) for i in range(n_cities)]
                        chat_messages.append({'role': 'assistant', 'content': assistant_prefill})
                        input_ids = generator.tokenizer.apply_chat_template(
                            chat_messages, return_tensors='pt', continue_final_message=True,
                        ).to(generator.model.device)
                        prefill_content = assistant_prefill

                    # --- Run model ---
                    if args.single_token_mode:
                        if args.skip_clean_output:
                            clean_result = {'token_ids': [], 'token_strings': [], 'probabilities': []}
                        else:
                            clean_result = generator.predict_next_token_probs_from_tokens(
                                input_ids,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                top_p=args.top_p,
                            )
                            logger.info(f"Predicted {len(clean_result['token_ids'])} clean tokens")
                        if args.no_intervention:
                            intervened_result = {'token_ids': [], 'token_strings': [], 'probabilities': []}
                        else:
                            intervened_result = generator.predict_next_token_probs_intervened_from_tokens(
                                input_ids,
                                edit_layer=args.edit_layer,
                                magnitude=args.magnitude,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                top_p=args.top_p,
                                prior_tokens=args.prior_tokens,
                            )
                            logger.info(f"Predicted {len(intervened_result['token_ids'])} intervened tokens")
                        result = {
                            'data_point_id': data_point_id,
                            'data_repeat_id': data_repeat_id,
                            'model_variant': args.model_variant,
                            'prompt': prompt,
                            'generation_id': generation_id,
                            'clean_token_ids': json.dumps(clean_result['token_ids']) if not args.skip_clean_output else '',
                            'clean_token_strings': json.dumps(clean_result['token_strings']) if not args.skip_clean_output else '',
                            'clean_token_probs': json.dumps(clean_result['probabilities']) if not args.skip_clean_output else '',
                            'intervened_token_ids': json.dumps(intervened_result['token_ids']) if not args.no_intervention else '',
                            'intervened_token_strings': json.dumps(intervened_result['token_strings']) if not args.no_intervention else '',
                            'intervened_token_probs': json.dumps(intervened_result['probabilities']) if not args.no_intervention else '',
                            'edit_layer': (','.join(str(x) for x in generator.edit_layers) if generator.use_multi_layer_mode else args.edit_layer),
                            'magnitude': (','.join(str(m) for m in (generator.per_vector_magnitudes or [])) if generator.use_multi_layer_mode else args.magnitude),
                            'temperature': args.temperature,
                            'top_k': args.top_k,
                            'top_p': args.top_p,
                            'mode': args.mode,
                        }
                    else:
                        if args.skip_clean_output:
                            clean_output = ""
                        else:
                            clean_output = generator.generate_output_from_tokens(
                                input_ids,
                                max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                top_p=args.top_p,
                                skip_special_tokens=True,
                            )
                            logger.info(f"Generated clean output length: {len(clean_output)} chars")
                        if args.no_intervention:
                            intervened_output = ""
                        else:
                            intervened_output = generator.generate_intervened_output_from_tokens(
                                input_ids,
                                edit_layer=args.edit_layer,
                                magnitude=args.magnitude,
                                max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                top_p=args.top_p,
                                skip_special_tokens=False,
                            )
                        result = {
                            'data_point_id': data_point_id,
                            'data_repeat_id': data_repeat_id,
                            'model_variant': args.model_variant,
                            'prompt': prompt,
                            'generation_id': generation_id,
                            'clean_output': clean_output,
                            'intervened_output': intervened_output,
                            'edit_layer': (','.join(str(x) for x in generator.edit_layers) if generator.use_multi_layer_mode else args.edit_layer),
                            'magnitude': (','.join(str(m) for m in (generator.per_vector_magnitudes or [])) if generator.use_multi_layer_mode else args.magnitude),
                            'max_new_tokens': args.max_new_tokens,
                            'temperature': args.temperature,
                            'top_k': args.top_k,
                            'top_p': args.top_p,
                            'mode': args.mode,
                        }
                        logger.info(f"Generated intervened output length: {len(intervened_output)} chars")

                    result.update(error_metadata)
                    if include_graph_details:
                        result.update({
                            'prefill_content': prefill_content,
                            'graphs': '',
                            'graph_edge_distances': '',
                            'graph_total_distances': '',
                        })

                    append_result_to_csv(result, args.output_file, fieldnames)
                    results_count += 1
                    logger.info(f"Result written to CSV (total: {results_count})")

                except Exception as e:
                    logger.error(f"Error processing prompt {data_point_id} generation {generation_id}: {e}")
                    continue

        # Final summary
        if results_count > 0:
            logger.info(
                f"Successfully processed {results_count} out of {len(sampled_df)} prompts"
            )
            logger.info(f"Results saved incrementally to: {args.output_file}")
        else:
            logger.error("No results generated successfully")

    except Exception as e:
        logger.error(f"Script failed: {e}")
        raise e
        sys.exit(1)


if __name__ == "__main__":
    main()
