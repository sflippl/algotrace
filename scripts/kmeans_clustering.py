#!/usr/bin/env python3
"""CLI script for fitting the KMeans temporal meta-clustering model.

To add a novel dataset, add a new entry to FILES with the appropriate paths. Additionally specify the output column in MODEL_OUTPUT_COLUMN if it differs from the default 'raw_output'.
By default, the script expects a jsonl file with 'prompt', 'raw_output', 'data_point_id', and 'data_repeat_id' columns (the latter two used for selection/filtering).
For CSV datasets like GraphNav and Qwen baselines, the loading functions ensure schema normalization to extract necessary fields. If your added file also does not conform to this format,
you should add a corresponding extraction function.

Example:
    python scripts/kmeans_clustering.py \
        --n-clusters 50 \
        --tasks tsp \
        --model-variants phi-4 phi-4-reasoning \
        --output-dir trained_model \
        --adjacency-plot adjacency_sorted.png
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional
import numpy as np
import json
import pandas as pd
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from baukit import TraceDict
import torch
import gc
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Allow running from repo root without installation
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clustering import MetaClusteringConfig, KMeansTemporalMetaClustering  # noqa: E402
from src.data_loading import FILES, MODEL_OUTPUT_COLUMN, PHI_SYSTEM_MESSAGE, load_jsonl, load_graphnav_csv, load_qwen_csv  # noqa: E402


def load_representation(rep_dir: str, rep_file: str = "layer_17.npy") -> np.ndarray:
    """Load representation array from directory.
    """
    path = os.path.join(rep_dir, rep_file)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Representation file not found: {path}")
    rep = np.load(path)
    return rep




def iter_task_variant_sequences(tasks: List[str],
                                variants: List[str],
                                responses_per_variant: Optional[int],
                                layer: int,
                                model_name: str,
                                use_system_message: bool,
                                data_point_selections: Optional[dict[str, Optional[List[int]]]] = None,
                                category_filter: str = "level 1") -> List[np.ndarray]:
    """Extract layer representations (assistant portion) sequentially for each task+variant.

    Returns list of np.ndarrays (T_i, hidden_size) preserving temporal order within each response.
    Joint clustering achieved by concatenating list.
    """

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', torch_dtype=torch.float16)
    hidden_size = model.config.hidden_size

    sequences: List[np.ndarray] = []
    if 'qwen' in model_name.lower():
        header = '<|im_start|>assistant\n'
    else:  # phi models
        header = '<|im_start|>assistant<|im_sep|>'

    skipped = 0
    for task in tasks:
        logger.info(f"Processing task {task}")
        
        # Load base_df (for prompts)
        if task == 'graphnav':
            base_df = load_graphnav_csv(FILES[task]['phi-4'])
        else:
            base_df = load_jsonl(FILES[task]['phi-4'])
        
        if task == 'tsp':
            before_base = len(base_df)
            base_df = base_df[base_df['category'] == category_filter]
            logger.info(f"TSP filter '{category_filter}': base {before_base}->{len(base_df)}")

        # Determine task-level selection (list of dp ids) if provided
        task_selection = None
        if data_point_selections is not None:
            task_selection = data_point_selections.get(task)

        for variant in variants:
            logger.info(f"  Variant {variant}")
            
            # Load variant_df based on type
            if variant in ('qwen', 'qwen-thinking'):
                variant_df = load_qwen_csv(FILES[task][variant], task)
            elif variant == 'phi-4-reasoning':
                if task == 'graphnav':
                    variant_df = load_graphnav_csv(FILES[task]['phi-4-reasoning'])
                else:
                    variant_df = load_jsonl(FILES[task]['phi-4-reasoning'])
            else:  # phi-4
                variant_df = base_df.copy()
            
            # Filter TSP reasoning data if needed
            if task == 'tsp' and variant == 'phi-4-reasoning':
                before_reason = len(variant_df)
                variant_df = variant_df[variant_df['category'] == category_filter]
            
            # Sort by data_point_id for sequential deterministic order
            if 'data_point_id' not in variant_df.columns:
                logger.warning(f"    Missing data_point_id column for {task} {variant}, skipping variant")
                continue
            variant_df = variant_df.sort_values('data_point_id')
            
            # Build iterable rows according to selection semantics
            rows_iter = []
            if task_selection is not None:
                # For each requested dp id, select exactly one row (prefer repeat_0)
                for dp_id in task_selection:
                    subset = variant_df[variant_df['data_point_id'] == dp_id]
                    if subset.empty:
                        logger.warning(f"    Task {task} variant {variant}: data_point_id {dp_id} not found; skipping")
                        continue
                    chosen = subset
                    if 'data_repeat_id' in subset.columns:
                        repeat0 = subset[subset['data_repeat_id'] == 'repeat_0']
                        if not repeat0.empty:
                            chosen = repeat0
                    rows_iter.append(chosen.iloc[0])
            else:
                use_df = variant_df
                if responses_per_variant is not None:
                    use_df = use_df.head(responses_per_variant)
                rows_iter = list(use_df.itertuples(index=False))
            
            # Determine output column based on variant (qwen variants use different column)
            if variant in ('qwen', 'qwen-thinking'):
                output_col = 'output'
            else:
                output_col = MODEL_OUTPUT_COLUMN[task]
            
            total_rows = len(rows_iter)
            logger.info(f"    Extracting {total_rows} responses (selection {'on' if task_selection is not None else 'off'})")

            for idx, row in enumerate(rows_iter):
                data_point_id = getattr(row, 'data_point_id', None)
                repeat_id = getattr(row, 'data_repeat_id', None)
                if data_point_id is None:
                    continue
                
                # Find prompt in base df (repeat_0)
                if task == 'graphnav':
                    prompt_entry = base_df[base_df['data_point_id'] == data_point_id]
                else:
                    prompt_entry = base_df[(base_df['data_point_id'] == data_point_id) & (base_df['data_repeat_id'] == 'repeat_0')]
                if len(prompt_entry) == 0:
                    logger.debug(f"      No prompt for data_point_id={data_point_id}")
                    continue
                prompt = prompt_entry['prompt'].iloc[0]
                if output_col not in variant_df.columns:
                    logger.debug(f"      Missing output column {output_col} for task {task}")
                    continue
                raw_output = getattr(row, output_col, None)
                if raw_output is None:
                    continue
                chat_messages = []
                if use_system_message:
                    chat_messages.append({"role": "system", "content": PHI_SYSTEM_MESSAGE})
                chat_messages.append({"role": "user", "content": prompt})
                chat_messages.append({"role": "assistant", "content": raw_output})
                try:
                    input_ids = tokenizer.apply_chat_template(chat_messages, add_generation_prompt=False)
                    pt_input = torch.tensor(input_ids).unsqueeze(0).to(model.device)
                    layer_name = f'model.layers.{layer}'
                    with torch.no_grad():
                        with TraceDict(model, layers=[layer_name], retain_input=False, retain_output=True) as td:
                            model(pt_input)
                    acts = td[layer_name].output[0].cpu()  # (n_tokens, hidden_size)
                    del td
                    del pt_input
                    torch.cuda.empty_cache()
                    gc.collect()
                    txt_input = tokenizer.decode(input_ids)
                    start_pos = txt_input.find(header)
                    if start_pos == -1:
                        logger.debug(f"      Assistant header not found for data_point_id={data_point_id}")
                        skipped += 1
                        continue
                    end_header = start_pos + len(header)
                    seq_np = acts.numpy()
                    sequences.append(seq_np)
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"      OOM at task={task} variant={variant} data_point_id={data_point_id}; skipping")
                    torch.cuda.empty_cache()
                    gc.collect()
                    skipped += 1
                    continue
                except Exception as e:
                    logger.warning(f"      Error processing data_point_id={data_point_id}: {e}")
                    skipped += 1
                    continue
                if (idx + 1) % 25 == 0:
                    logger.info(f"      Processed {idx+1}/{total_rows} responses for {task} {variant}")
            logger.info(f"    Completed variant {variant}: collected {sum(1 for _ in sequences)} sequences total so far")
    logger.info(f"Total sequences collected across tasks & variants: {len(sequences)} (skipped={skipped})")
    return sequences


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit KMeans temporal meta-clustering model.")
    p.add_argument("--root-dir", default="", help="Root directory prepended to each rep-dir (optional).")
    p.add_argument("--rep-dirs", nargs="+", help="List of relative or absolute directories containing representation .npy files.")
    p.add_argument("--rep-file", default="layer_17.npy", help="Representation filename inside each directory (default: layer_17.npy)")

    p.add_argument("--tasks", nargs="+", choices=["aime", "tsp", "sat", "graphnav"], help="Tasks to include when extracting directly from model (joint clustering across all).")
    p.add_argument("--model-variants", nargs="+", choices=["phi-4", "phi-4-reasoning", "qwen", "qwen-thinking"], help="Model variants whose responses to include.")
    p.add_argument("--responses-per-variant", type=int, default=None, help="Limit of sequential data_point_ids per task+variant (None = all).")
    p.add_argument("--data_point_selection", type=str, default=None,
                   help=("JSON list matching --tasks length; each element is either a list of integers (data_point_id) or null. "
                         "Example: --tasks aime tsp --data_point_selection '[[1,4,5], null]' selects those AIME ids and default selection for TSP. "
                         "When provided for a task, exactly one response per listed id (preferring repeat_0) is used and --responses-per-variant is ignored for that task."))
    p.add_argument("--layer", type=int, default=17, help="Model layer to extract (default: 17).")
    p.add_argument("--model-name", default="microsoft/phi-4", help="HuggingFace model name (default: microsoft/phi-4)")
    p.add_argument("--no-system-message", action="store_true", help="Omit Phi system message in chat template for direct extraction mode.")
    p.add_argument("--category_filter", type=str, default="level 1",
                   help="Category filter for TSP task (default: 'level 1'; ignored for non-TSP tasks)")

    # Common clustering args
    p.add_argument("--n-clusters", type=int, required=True, help="Number of KMeans clusters.")
    p.add_argument("--random-state", type=int, default=None, help="Random state for reproducibility.")
    p.add_argument("--output-dir", required=True, help="Directory to save the fitted model.")
    p.add_argument("--adjacency-plot", default=None, help="Optional filename (within output-dir) to save sorted adjacency plot.")
    p.add_argument("--eigengap-start", type=int, default=4, help="Eigengap search start index (default: 4).")
    p.add_argument("--eigengap-end-fraction", type=int, default=4, help="Search end = n_clusters / fraction (default: 4).")
    p.add_argument("--min-metaclusters", type=int, default=2, help="Minimum meta-clusters (default: 2).")
    p.add_argument("--max-metaclusters", type=int, default=None, help="Optional maximum meta-clusters.")

    return p.parse_args(argv)


def main(argv: List[str]) -> None:
    args = parse_args(argv)
    sequences: List[np.ndarray] = []

    direct_mode = args.tasks is not None or args.model_variants is not None
    precomputed_mode = args.rep_dirs is not None

    if direct_mode and precomputed_mode:
        raise SystemExit("Cannot specify both --rep-dirs and direct extraction arguments (--tasks/--model-variants).")
    if not direct_mode and not precomputed_mode:
        raise SystemExit("Must specify either --rep-dirs (precomputed mode) or --tasks/--model-variants (direct mode).")

    if precomputed_mode:
        root = args.root_dir
        for d in args.rep_dirs:
            full_dir = os.path.join(root, d) if root and not os.path.isabs(d) else d
            rep = load_representation(full_dir, rep_file=args.rep_file)
            if rep.ndim != 2:
                raise ValueError(f"Representation array must be 2D (T, D). Got shape {rep.shape} from {full_dir}")
            sequences.append(rep)
        logger.info(f"Loaded {len(sequences)} precomputed sequences for clustering.")
    else:
        if args.tasks is None or args.model_variants is None:
            raise SystemExit("Direct mode requires both --tasks and --model-variants arguments.")
        # Parse optional per-task selection
        data_point_selections = None
        if args.data_point_selection is not None:
            try:
                parsed = json.loads(args.data_point_selection)
            except Exception as e:
                raise SystemExit(f"Failed to parse --data_point_selection JSON: {e}")
            if not isinstance(parsed, list):
                raise SystemExit("--data_point_selection must be a JSON list")
            if len(parsed) != len(args.tasks):
                raise SystemExit("--data_point_selection length must match number of --tasks")
            data_point_selections = {}
            for t, sel in zip(args.tasks, parsed):
                if sel is None:
                    data_point_selections[t] = None
                else:
                    if not isinstance(sel, list) or not all(isinstance(x, int) for x in sel):
                        raise SystemExit("Each non-null selection must be a list of integers")
                    data_point_selections[t] = sel

        sequences = iter_task_variant_sequences(
            tasks=args.tasks,
            variants=args.model_variants,
            responses_per_variant=args.responses_per_variant,
            layer=args.layer,
            model_name=args.model_name,
            use_system_message=not args.no_system_message,
            data_point_selections=data_point_selections,
            category_filter=args.category_filter,
        )
        if len(sequences) == 0:
            raise SystemExit("No sequences collected from direct extraction; aborting clustering.")

    config = MetaClusteringConfig(
        n_clusters=args.n_clusters,
        random_state=args.random_state,
        eigengap_start=args.eigengap_start,
        eigengap_end_fraction=args.eigengap_end_fraction,
        min_metaclusters=args.min_metaclusters,
        max_metaclusters=args.max_metaclusters,
    )

    model = KMeansTemporalMetaClustering(config)
    adjacency_plot_path = None
    if args.adjacency_plot:
        os.makedirs(args.output_dir, exist_ok=True)
        adjacency_plot_path = os.path.join(args.output_dir, args.adjacency_plot)
    start = time.perf_counter()
    model.fit(sequences, adjacency_plot_path=adjacency_plot_path)
    end = time.perf_counter()
    model.save(args.output_dir)
    print(f"Model saved to {args.output_dir}")
    if adjacency_plot_path:
        print(f"Adjacency plot saved to {adjacency_plot_path}")
    print(f"Discovered meta-clusters: {model.n_metaclusters_}")
    print(f"Total sequences clustered: {len(sequences)}")
    total_tokens = sum(seq.shape[0] for seq in sequences)
    print(f"Total tokens across sequences: {total_tokens}")
    
    elapsed = end-start
    file_path = os.path.join(args.output_dir, 'elapsed_time.txt')
    with open(file_path, "w") as f:
        f.write(str(elapsed))
    print(f"Total tokens across sequences: {total_tokens}")
    



if __name__ == "__main__":
    main(sys.argv[1:])
