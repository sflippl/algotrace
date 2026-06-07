#!/usr/bin/env python3
"""Visualize clustered sequences with meta-cluster tabs.

All sequences are passed through the loaded KMeansTemporalMetaClustering model to obtain cluster
    labels, then rendered into an interactive HTML (print_metacluster_tabs).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple, Dict, Any, Union
import numpy as np
import json
import pandas as pd
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from baukit import TraceDict
import gc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.clustering import KMeansTemporalMetaClustering  # noqa: E402
from src.clustering_visualization import print_metacluster_tabs  # noqa: E402
from src.data_loading import FILES, MODEL_OUTPUT_COLUMN, PHI_SYSTEM_MESSAGE, load_jsonl, load_graphnav_csv, load_qwen_csv  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_rep_and_tokens(rep_dir: str, rep_file: str = "layer_17.npy"):
    rep_path = os.path.join(rep_dir, rep_file)
    detok_path = os.path.join(rep_dir, "detokenized.npy")
    if not os.path.isfile(rep_path):
        raise FileNotFoundError(f"Missing representation file: {rep_path}")
    if not os.path.isfile(detok_path):
        raise FileNotFoundError(f"Missing detokenized file: {detok_path}")
    rep = np.load(rep_path)
    detok = np.load(detok_path)
    # Mirror notebook truncation logic: remove initial system/user sections if markers exist
    try:
        ends = np.argwhere(detok == '<|im_end|>')[:, 0]
        if len(ends) >= 2:  # system, user, assistant assumed
            _, user_end, _ = ends[:3]
            rep = rep[(user_end + 1):]
            detok = detok[(user_end + 1):]
    except Exception:
        pass
    return rep, detok


def parse_args(argv: List[str]):
    p = argparse.ArgumentParser(description="Visualize meta-cluster assignments for sequences (precomputed or direct mode).")
    p.add_argument('--model-dir', required=True, help='Path to trained model directory.')
    # Precomputed mode
    p.add_argument('--rep-root', default='', help='Optional root prepended to each relative rep dir.')
    p.add_argument('--rep-dirs', nargs='+', help='Representation directories (relative to root or absolute).')
    p.add_argument('--rep-file', default='layer_17.npy', help='Representation file name (default: layer_17.npy).')
    # Direct mode
    p.add_argument('--tasks', nargs='+', choices=['aime', 'tsp', 'sat', 'graphnav'], help='Tasks to extract directly.')
    p.add_argument('--model-variants', nargs='+', choices=['phi-4', 'phi-4-reasoning', 'qwen', 'qwen-thinking'], help='Model variants for direct extraction.')
    p.add_argument('--responses-per-variant', type=int, default=None, help='Sequential responses per task+variant (default all).')
    p.add_argument('--data_point_selection', type=str, default=None,
                   help=('Optional JSON list matching --tasks length; each element either a list of data_point_id integers or null. '\
                         'Example: --tasks aime tsp --data_point_selection "[[1,4,5,6,7], null]" means use only those AIME data_point_ids '\
                         'and default selection for TSP. When provided for a task, exactly one response (preferring repeat_0 if available) '\
                         'is taken per listed data_point_id, ignoring --responses-per-variant for that task. Selection applies across all model variants.'))
    p.add_argument('--layer', type=int, default=17, help='Layer to capture (fixed to 17 if different).')
    p.add_argument('--model-name', default='microsoft/phi-4', help='HF model name for direct extraction.')
    p.add_argument('--no-system-message', action='store_true', help='Omit system message in chat template (direct mode).')
    p.add_argument('--category_filter', type=str, default='level 1',
                   help="Category filter for TSP task (default: 'level 1'; ignored for non-TSP tasks)")
    p.add_argument('--save-all-layers', action='store_true', help='If set, save per-response ALL token activations for every layer (shape: T,n_layers,hidden).')
    p.add_argument('--save-layers', type=int, nargs='+', default=None, help='Specific layer indices to save (e.g. --save-layers 17 25). Implies layer saving mode. Output shape: (T, len(save_layers), hidden).')
    p.add_argument('--max-responses-per-group', type=int, default=None, help='Hard cap on number of responses saved per (task,variant) group for layer saving (independent of --responses-per-variant used for clustering).')
    p.add_argument('--layer-output-dir', default=None, help='Directory to write per-response layer activation .npy files (defaults to model_dir if not provided).')
    p.add_argument('--all-layer-output-dir', default=None, help='Deprecated alias for --layer-output-dir.')
    # Common
    p.add_argument('--output', required=True, help='Output HTML file.')
    p.add_argument('--title', default='Meta-Cluster Visualization', help='Title for HTML header.')
    
    p.add_argument('--detok-list-output', default=None, help='Path to write JSON list of detokenized token sequences. Default: <output>.detoks.json (disable with empty string).')
    p.add_argument('--cluster-list-output', default=None, help='Path to write JSON list of per-token cluster id sequences. Default: <output>.clusters.json (disable with empty string).')
    return p.parse_args(argv)


def clean_token(tok: str) -> str:
    """Convert model/subword token to a more human-readable form.

    Handles common patterns:
    - GPT-style byte fallback / leading space marker: 'Ġword' -> ' word'
    - SentencePiece-style underline: '▁word' -> ' word'
    - BPE continuation markers like '##ing' -> 'ing' (WordPiece)
    - Isolated special tokens remain unchanged (<|im_end|>, etc.)
    - Collapse multiple spaces resulting from joins.
    """
    if tok is None:
        return ''
    # Leave obvious special tokens untouched
    if tok.startswith('<|') and tok.endswith('|>'):
        return tok
    original = tok
    # Replace common leading-space indicators
    if tok.startswith('Ġ'):
        tok = ' ' + tok[1:]
    if tok.startswith('▁'):
        tok = ' ' + tok[1:]
    # Strip WordPiece continuation marker
    if tok.startswith('##') and len(tok) > 2:
        tok = tok[2:]
    # For standalone punctuation like ' ,' ensure preceding space
    if len(tok) == 1 and tok in {',', '.', ';', ':', '?', '!', ')', ']', '}', '%'}:
        tok = tok
    # Normalize tabs but preserve explicit newlines as literal \n token (handled in HTML phase)
    if '\n' in tok:
        # If token is exactly a newline or contains newline, map each newline to explicit marker
        # Keep only the marker; multi-newline sequences will appear as repeated '\n' tokens
        nl_count = tok.count('\n')
        if tok.strip() == '' or tok.replace('\n', '') == '':
            # pure newline(s)
            tok = '\n' * nl_count
        else:
            tok = tok.replace('\n', '\n')  # leave markers inline
    tok = tok.replace('\t', ' ')
    # Collapse double spaces
    while '  ' in tok:
        tok = tok.replace('  ', ' ')
    return tok

def postprocess_tokens(tokens: np.ndarray) -> np.ndarray:
    cleaned = [clean_token(t) for t in tokens]
    # Join then split is risky; instead we keep list but merge obvious space duplication
    return np.array(cleaned)

def collect_direct_sequences(tasks: List[str],
                             variants: List[str],
                             responses_per_variant: Optional[int],
                             data_point_selections: Optional[Dict[str, Optional[List[int]]]],
                             layer: int,
                             model_name: str,
                             use_system_message: bool,
                             save_layers: Union[None, List[int], str] = None,
                             max_responses_per_group: Optional[int] = None,
                             layer_output_dir: Optional[str] = None,
                             kmeans_model = None,
                             category_filter: str = 'level 1') -> Tuple[List[np.ndarray], List[np.ndarray]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', torch_dtype=torch.float16)
    n_model_layers = model.config.num_hidden_layers
    logger.info(f"Model {model_name} has {n_model_layers} layers.")
    rep_list: List[np.ndarray] = []
    detok_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []

    header = '<|im_start|>assistant<|im_sep|>'
    # Determine which layers to save
    if save_layers == 'all':
        layers_to_save = list(range(n_model_layers))
    elif save_layers is not None:
        # Validate requested layers against model
        for sl in save_layers:
            if sl < 0 or sl >= n_model_layers:
                raise ValueError(f"Requested save layer {sl} out of range for model with {n_model_layers} layers.")
        layers_to_save = sorted(save_layers)
    else:
        layers_to_save = []

    if layers_to_save and layer_output_dir is None:
        layer_output_dir = os.path.join(REPO_ROOT, 'outputs', 'layer_activations')
    if layers_to_save:
        os.makedirs(layer_output_dir, exist_ok=True)  # type: ignore[arg-type]

    layer_names_to_save = [f'model.layers.{l}' for l in layers_to_save]

    for task in tasks:
        logger.info(f"Task {task}")
        if task == 'graphnav':
            base_df = load_graphnav_csv(FILES[task]['phi-4'])
            reason_df = load_graphnav_csv(FILES[task]['phi-4-reasoning'])
        else:
            base_df = load_jsonl(FILES[task]['phi-4'])
            reason_df = load_jsonl(FILES[task]['phi-4-reasoning'])
        if task == 'tsp':
            base_df = base_df[base_df['category'] == category_filter]
            reason_df = reason_df[reason_df['category'] == category_filter]
        task_selection = None
        if data_point_selections is not None:
            task_selection = data_point_selections.get(task)
        for variant in variants:
            if variant in ('qwen', 'qwen-thinking'):
                df = load_qwen_csv(FILES[task][variant], task)
            elif variant == 'phi-4-reasoning':
                if task == 'graphnav':
                    df = load_graphnav_csv(FILES[task]['phi-4-reasoning'])
                else:
                    df = load_jsonl(FILES[task]['phi-4-reasoning'])
            else:  # phi-4
                df = base_df.copy()
            if 'data_point_id' not in df.columns:
                continue
            df = df.sort_values('data_point_id')
            # Determine iteration rows based on optional task-specific selection
            rows_iter = []
            if task_selection is not None:
                # For each requested data_point_id pick exactly one row (prefer repeat_0 if present)
                for dp_id in task_selection:
                    subset = df[df['data_point_id'] == dp_id]
                    if subset.empty:
                        logger.warning(f"Task {task} variant {variant}: data_point_id {dp_id} not found; skipping")
                        continue
                    chosen = subset
                    if 'data_repeat_id' in subset.columns:
                        repeat0 = subset[subset['data_repeat_id'] == 'repeat_0']
                        if not repeat0.empty:
                            chosen = repeat0
                    # take first row deterministically
                    rows_iter.append(chosen.iloc[0])
            else:
                use_df = df
                if responses_per_variant is not None:
                    use_df = use_df.head(responses_per_variant)
                rows_iter = list(use_df.itertuples(index=False))
            # For saving all layers we may need a separate cap (max_responses_per_group)
            save_counter = 0
            if variant in ('qwen', 'qwen-thinking'):
                output_col = 'output'
            else:
                output_col = MODEL_OUTPUT_COLUMN[task]
            for row in rows_iter:
                dp = getattr(row, 'data_point_id', None)
                if dp is None:
                    continue
                if task == 'graphnav':
                    # For graphnav each row already has prompt; no repeats concept beyond synthetic repeat_0
                    prompt_entry = base_df[base_df['data_point_id'] == dp]
                    if len(prompt_entry) == 0:
                        continue
                    prompt = prompt_entry['prompt'].iloc[0]
                else:
                    prompt_entry = base_df[(base_df['data_point_id'] == dp) & (base_df['data_repeat_id'] == 'repeat_0')]
                    if len(prompt_entry) == 0:
                        continue
                    prompt = prompt_entry['prompt'].iloc[0]
                if output_col not in df.columns:
                    continue
                raw_output = getattr(row, output_col, None)
                if raw_output is None:
                    continue
                chat = []

                if use_system_message:
                    chat.append({"role": "system", "content": PHI_SYSTEM_MESSAGE})
                chat.append({"role": "user", "content": prompt})
                chat.append({"role": "assistant", "content": raw_output})
                try:
                    input_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=False)
                    pt_input = torch.tensor(input_ids).unsqueeze(0).to(model.device)
                    layer_name = f'model.layers.{layer}'
                    capture_layers = [layer_name]
                    if layers_to_save:
                        # Merge layer-17 (for clustering) with requested save layers
                        capture_layers = list(set([layer_name] + layer_names_to_save))
                    with torch.no_grad():
                        with TraceDict(model, layers=capture_layers, retain_input=False, retain_output=True) as td:
                            model(pt_input)
                    acts = td[layer_name].output[0].cpu().numpy()
                    # Decode each token id individually to reduce artifacts / odd prefix characters
                    decoded_token_list: List[str] = []
                    special_ids = set(getattr(tokenizer, 'all_special_ids', []) or [])
                    for tid in input_ids:
                        # Per-id decode preserves spacing markers better than batch convert_ids_to_tokens
                        piece = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
                        if piece == '' and tid in special_ids:
                            # Fallback to original representation for special tokens
                            piece = tokenizer.convert_ids_to_tokens(tid)
                        decoded_token_list.append(piece)
                    tokens = np.array(decoded_token_list)
                    # Match legacy truncation: cut after system & user (<|im_end|> markers)
                    user_end = None
                    try:
                        ends = np.argwhere(tokens == '<|im_end|>')[:, 0]
                        if len(ends) >= 2:
                            if use_system_message:
                                user_end = ends[1]
                            else:
                                user_end = ends[0]
                            acts = acts[(user_end + 1):]
                            tokens = tokens[(user_end + 1):]
                    except Exception:
                        pass
                    rep_list.append(acts)
                    detok_list.append(postprocess_tokens(tokens))

                    # Collect metadata (prompt already captured; add correctness / ground truth)
                    meta: Dict[str, Any] = {
                        'task': task,
                        'variant': variant,
                        'data_point_id': dp,
                        'prompt': prompt,
                    }
                    # Task-specific correctness / ground truth
                    try:
                        if task == 'tsp':
                            val = getattr(row, 'NPHardTSPMetric_result', None)
                            if isinstance(val, str) and val.lower() in {'correct', 'incorrect'}:
                                meta['correctness'] = val.lower()
                        elif task == 'sat':
                            val = getattr(row, 'NPHardSATMetric_result', None)
                            if isinstance(val, str) and val.lower() in {'correct', 'incorrect'}:
                                meta['correctness'] = val.lower()
                        elif task == 'aime':
                            gt = getattr(row, 'ground_truth', None)
                            if gt is not None:
                                meta['ground_truth'] = gt
                    except Exception:
                        pass
                    meta_list.append(meta)

                    # Optionally save layer activations (all tokens)
                    if layers_to_save:
                        T = acts.shape[0]
                        hidden_size = acts.shape[1]
                        n_save = len(layers_to_save)
                        saved_layers_array = np.zeros((T, n_save, hidden_size), dtype=np.float32)
                        for l_idx, lname in enumerate(layer_names_to_save):
                            try:
                                layer_out = td[lname].output[0].cpu().numpy()  # (orig_T, hidden)
                                if user_end is not None:
                                    layer_out = layer_out[(user_end + 1):]
                                # Align length (safety)
                                if layer_out.shape[0] != T:
                                    min_t = min(layer_out.shape[0], T)
                                    saved_layers_array[:min_t, l_idx, :] = layer_out[:min_t]
                                else:
                                    saved_layers_array[:, l_idx, :] = layer_out
                            except Exception:
                                continue
                        # File naming schema: task={task}--variant={variant}--response={response}.npy
                        response_id = getattr(row, 'data_point_id', f'idx{save_counter}')
                        layers_tag = '_'.join(str(l) for l in layers_to_save)
                        base_fname = f"task={task}--variant={variant}--response={response_id}--layers={layers_tag}"
                        np.save(os.path.join(layer_output_dir, base_fname + '.npy'), saved_layers_array)  # type: ignore[arg-type]

                        # Also save per-token cluster labels using the trained model's inference on layer-17 activations (acts variable)
                        try:
                            token_clusters, _ = kmeans_model.infer(acts)
                            np.save(os.path.join(layer_output_dir, base_fname + '--clusters.npy'), token_clusters.astype(np.int16))  # type: ignore[arg-type]
                        except Exception as ce:
                            logger.warning(f"Failed to compute/save clusters for response {response_id}: {ce}")
                        save_counter += 1
                        if max_responses_per_group is not None and save_counter >= max_responses_per_group:
                            logger.info(f"Reached max_responses_per_group={max_responses_per_group} for task={task} variant={variant}; stopping saves.")
                            break
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"OOM extracting dp={dp} task={task} variant={variant}; skipping")
                    torch.cuda.empty_cache(); gc.collect()
                    continue
                except Exception as e:
                    logger.warning(f"Error dp={dp} task={task} variant={variant}: {e}")
                    continue
    logger.info(f"Collected {len(rep_list)} sequences (direct mode).")
    return rep_list, detok_list, meta_list


def main(argv: List[str]):
    args = parse_args(argv)

    # Mode resolution
    direct_mode = args.tasks is not None or args.model_variants is not None
    precomputed_mode = args.rep_dirs is not None
    if direct_mode and precomputed_mode:
        raise SystemExit("Cannot mix precomputed and direct modes. Provide only one set of inputs.")
    if not direct_mode and not precomputed_mode:
        raise SystemExit("Provide either --rep-dirs (precomputed) or --tasks/--model-variants (direct mode).")

    model = KMeansTemporalMetaClustering.load(args.model_dir)

    if direct_mode:
        if args.tasks is None or args.model_variants is None:
            raise SystemExit("Direct mode requires --tasks and --model-variants.")
        # Parse optional per-task data point selection
        data_point_selections: Optional[Dict[str, Optional[List[int]]]] = None
        if args.data_point_selection is not None:
            try:
                parsed = json.loads(args.data_point_selection)
            except Exception as e:
                raise SystemExit(f"Failed to parse --data_point_selection JSON: {e}")
            if not isinstance(parsed, list):
                raise SystemExit("--data_point_selection must be a JSON list matching length of --tasks")
            if len(parsed) != len(args.tasks):
                raise SystemExit("--data_point_selection length must match number of --tasks")
            data_point_selections = {}
            for task, sel in zip(args.tasks, parsed):
                if sel is None:
                    data_point_selections[task] = None
                else:
                    if not isinstance(sel, list) or not all(isinstance(x, int) for x in sel):
                        raise SystemExit("Each non-null selection must be a list of integers")
                    data_point_selections[task] = sel
        # Resolve which layers to save
        if args.save_layers is not None:
            resolved_save_layers = args.save_layers
        elif args.save_all_layers:
            # Defer to collect_direct_sequences which will read n_layers from model
            resolved_save_layers = 'all'
        else:
            resolved_save_layers = None

        # Resolve output dir (--layer-output-dir takes precedence over deprecated --all-layer-output-dir)
        resolved_output_dir = args.layer_output_dir or args.all_layer_output_dir or args.model_dir

        reps, detoks, metas = collect_direct_sequences(
            tasks=args.tasks,
            variants=args.model_variants,
            responses_per_variant=args.responses_per_variant,
            data_point_selections=data_point_selections,
            layer=args.layer,
            model_name=args.model_name,
            use_system_message=not args.no_system_message,
            save_layers=resolved_save_layers,
            max_responses_per_group=args.max_responses_per_group,
            layer_output_dir=resolved_output_dir,
            kmeans_model=model,
            category_filter=args.category_filter,
        )
    else:
        reps = []
        detoks = []
        metas = []
        for d in args.rep_dirs:  # type: ignore[arg-type]
            full_dir = os.path.join(args.rep_root, d) if args.rep_root and not os.path.isabs(d) else d
            rep, detok = load_rep_and_tokens(full_dir, rep_file=args.rep_file)
            reps.append(rep)
            detoks.append(detok)
            metas.append({'task': None, 'variant': None, 'data_point_id': None, 'prompt': None})

    cluster_label_seqs = []
    for rep in reps:
        clusters, _ = model.infer(rep)
        cluster_label_seqs.append(clusters)

    # Resolve default output paths if not explicitly provided (empty string disables)
    if args.detok_list_output is None:
        args.detok_list_output = args.output + '.detoks.json'
    if args.cluster_list_output is None:
        args.cluster_list_output = args.output + '.clusters.json'

    # Optional: write detokenized sequences (skip if explicitly set to empty string)
    if getattr(args, 'detok_list_output', None):
        try:
            with open(args.detok_list_output, 'w', encoding='utf-8') as f_out:
                json.dump([seq.tolist() for seq in detoks], f_out, ensure_ascii=False, indent=2)
            logger.info(f"Wrote detokenized token sequences JSON to {args.detok_list_output}")
        except Exception as e:
            logger.warning(f"Failed writing detok list output: {e}")
    # Optional: write cluster sequences (skip if explicitly set to empty string)
    if getattr(args, 'cluster_list_output', None):
        try:
            with open(args.cluster_list_output, 'w', encoding='utf-8') as f_out:
                json.dump([seq.tolist() for seq in cluster_label_seqs], f_out, ensure_ascii=False, indent=2)
            logger.info(f"Wrote cluster id sequences JSON to {args.cluster_list_output}")
        except Exception as e:
            logger.warning(f"Failed writing cluster list output: {e}")

    meta_map = model.meta_clusters_ordered_
    if meta_map is None:
        raise RuntimeError('Loaded model missing meta_clusters_ordered_.')

    html_body = print_metacluster_tabs(
        cluster_label_seqs,
        meta_map,
        detoks,
        title=args.title,
        return_html=True,
        display_inline=False,
        response_meta=metas,
    )
    full_html = f"<html><head><meta charset='utf-8'><title>{args.title}</title></head><body>{html_body}</body></html>"
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(full_html)
    print(f"Wrote interactive meta-cluster HTML to {args.output}")


if __name__ == '__main__':
    main(sys.argv[1:])
