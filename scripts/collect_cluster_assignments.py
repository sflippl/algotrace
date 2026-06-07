#!/usr/bin/env python3
"""Collect per-token (or per-step) cluster assignments for selected model responses.

Usage examples:
  Collect first 50 tsp phi-4 reasoning responses:
    python scripts/collect_cluster_assignments.py \
        --tasks tsp --variant phi-4-reasoning \
        --num-responses 50 --model-dir path/to/model --output-json outputs/tsp_clusters.json

  Collect all repeats for specific AIME data points:
    python scripts/collect_cluster_assignments.py \
        --tasks aime --variant phi-4 \
        --data-point-ids "[1,4,7,11]" --model-dir path/to/model --output-json outputs/aime_subset_clusters.json

  Collect assignments for the exact responses kmeans was fit on:
    python scripts/collect_cluster_assignments.py \
        --tasks aime tsp --variant phi-4 --variant phi-4-reasoning \
        --num-responses 10 --category_filter "level 1" \
        --model-dir outputs/kmeans/my_model --output-json outputs/assignments.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Dict, Any, Optional, Tuple
import logging
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from baukit import TraceDict
import gc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_loading import FILES, MODEL_OUTPUT_COLUMN, PHI_SYSTEM_MESSAGE, load_responses  # noqa: E402
from src.kmeans_analysis import KMeansTemporalMetaClustering  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

ALL_VARIANTS = ['phi-4', 'phi-4-reasoning', 'qwen', 'qwen-thinking']


def parse_args(argv: List[str]):
    p = argparse.ArgumentParser(description="Collect cluster assignments for selected data points.")
    p.add_argument('--model-dir', required=True, help='Path to trained KMeansTemporalMetaClustering model directory.')
    p.add_argument('--tasks', nargs='+', required=True, choices=list(FILES.keys()), help='Tasks to include.')
    # New flexible variant argument: repeatable --variant flags; default to both
    p.add_argument('--variant', dest='variants', action='append', choices=['phi-4','phi-4-reasoning'],
                   help='tsp5 variant to include (can be given multiple times). Defaults to both if omitted.')
    # Backward-compatible alias: --variants (space separated) if users still rely on it.
    p.add_argument('--variants', nargs='+', dest='variants_legacy', choices=ALL_VARIANTS,
                   help=argparse.SUPPRESS)
    p.add_argument('--layer', type=int, default=17, help='Layer to extract (will force to 17).')
    p.add_argument('--category_filter', type=str, default='level 1',
                   help="Category filter for TSP task (default: 'level 1'; ignored for non-TSP tasks)")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--num-responses', type=int, help='Number of responses per (task, variant) to include (head).')
    selection.add_argument('--data-point-ids', type=str, help='JSON list of data_point_id integers; include ALL repeats for each.')
    selection.add_argument('--data_point_selection', type=str,
                           help=('Per-task JSON list matching --tasks length; each element is a list of '
                                 'data_point_ids or null. Matches kmeans_analysis.py selection semantics '
                                 '(prefers repeat_0, one row per id). '
                                 'Example: --tasks aime tsp --data_point_selection \'[[1,4,5], null]\''))
    p.add_argument('--model-name', default='microsoft/phi-4', help='HF model name for tokenizer/model (direct extraction).')
    p.add_argument('--no-system-message', action='store_true', help='Remove system message from chat template.')
    p.add_argument('--output-json', required=True, help='Path to write combined JSON output.')
    p.add_argument('--clusters-json', default=None, help='Optional path to write only cluster sequences (list[list[int]]).')
    return p.parse_args(argv)


def _load_variant_rows(task: str, variant: str) -> List[Dict[str, Any]]:
    """Load data rows for a given task + variant."""
    return load_responses(task, variant).to_dict(orient='records')


def select_rows(task: str, variant: str, rows: List[Dict[str, Any]],
                num_responses: Optional[int], data_point_ids: Optional[List[int]],
                category_filter: str = 'level 1'):
    if task == 'tsp':
        rows = [r for r in rows if r.get('category', 'level 1') == category_filter]
    rows.sort(key=lambda r: r.get('data_point_id'))
    if data_point_ids is not None:
        id_set = set(data_point_ids)
        filtered = [r for r in rows if r.get('data_point_id') in id_set]
        return filtered
    if num_responses is not None:
        return rows[:num_responses]
    return rows


def select_rows_kmeans_style(task: str, variant: str, rows: List[Dict[str, Any]],
                              task_selection: List[int],
                              category_filter: str = 'level 1') -> List[Dict[str, Any]]:
    """Select rows matching kmeans_analysis.py semantics: one row per data_point_id, prefer repeat_0."""
    if task == 'tsp':
        rows = [r for r in rows if r.get('category') == category_filter]
    rows.sort(key=lambda r: r.get('data_point_id'))
    selected = []
    for dp_id in task_selection:
        candidates = [r for r in rows if r.get('data_point_id') == dp_id]
        if not candidates:
            logger.warning(f"    Task {task} variant {variant}: data_point_id {dp_id} not found; skipping")
            continue
        # Prefer repeat_0
        repeat0 = [r for r in candidates if r.get('data_repeat_id') == 'repeat_0']
        chosen = repeat0[0] if repeat0 else candidates[0]
        selected.append(chosen)
    return selected

def clean_token(tok: str) -> str:
    if tok is None:
        return ''
    # Preserve special tokens verbatim
    if tok.startswith('<|') and tok.endswith('|>'):
        return tok
    if tok.startswith('Ġ'):
        tok = ' ' + tok[1:]
    if tok.startswith('▁'):
        tok = ' ' + tok[1:]
    if tok.startswith('##') and len(tok) > 2:
        tok = tok[2:]
    tok = tok.replace('\t', ' ')
    while '  ' in tok:
        tok = tok.replace('  ', ' ')
    return tok


def postprocess_tokens(tokens: List[str]) -> List[str]:
    return [clean_token(t) for t in tokens]


def extract_acts_and_tokens(model, tokenizer, text_triplet: Tuple[str,str,str], layer: int = 17):
    system_msg, user_prompt, assistant_output = text_triplet
    chat = []
    num_non_assistant = 0
    if system_msg:
        chat.append({"role": "system", "content": system_msg})
        num_non_assistant += 1
    chat.append({"role": "user", "content": user_prompt})
    num_non_assistant += 1
    chat.append({"role": "assistant", "content": assistant_output})
    input_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=False)
    pt_input = torch.tensor(input_ids).unsqueeze(0).to(model.device)
    layer_name = f'model.layers.{layer}'
    with torch.no_grad():
        with TraceDict(model, layers=[layer_name], retain_input=False, retain_output=True) as td:
            model(pt_input)
    acts = td[layer_name].output[0].cpu().numpy()
    decoded = []
    special_ids = set(getattr(tokenizer, 'all_special_ids', []) or [])
    for tid in input_ids:
        piece = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if piece == '' and tid in special_ids:
            piece = tokenizer.convert_ids_to_tokens(tid)
        decoded.append(piece)
    tokens = np.array(decoded)
    # Robust truncation: find the <|im_end|> after the last non-assistant message
    try:
        ends = np.argwhere(tokens == '<|im_end|>')[:, 0]
        if len(ends) >= num_non_assistant:
            user_end = ends[num_non_assistant - 1]
            acts = acts[(user_end + 1):]
            tokens = tokens[(user_end + 1):]
        else:
            logger.warning(f"Not enough <|im_end|> markers (found {len(ends)}, expected {num_non_assistant}) for truncation; skipping truncation.")
    except Exception as e:
        logger.warning(f"Exception during <|im_end|> truncation: {e}")
    del td
    del pt_input
    torch.cuda.empty_cache()
    gc.collect()
    return acts, postprocess_tokens(tokens.tolist())


def main(argv: List[str]):
    args = parse_args(argv)
    # Consolidate variants: prefer new --variant flags; fall back to legacy --variants
    if args.variants is None and getattr(args, 'variants_legacy', None):
        args.variants = args.variants_legacy
    if args.variants is None:
        args.variants = ['phi-4','phi-4-reasoning']

    layer = args.layer
    # Parse data_point_ids if provided
    data_point_ids: Optional[List[int]] = None
    if args.data_point_ids is not None:
        try:
            parsed = json.loads(args.data_point_ids)
        except Exception as e:
            raise SystemExit(f"Failed to parse --data-point-ids JSON: {e}")
        if not isinstance(parsed, list) or not all(isinstance(x, int) for x in parsed):
            raise SystemExit('--data-point-ids must be JSON list of integers')
        data_point_ids = parsed

    # Parse per-task data_point_selection if provided
    data_point_selections: Optional[Dict[str, Optional[List[int]]]] = None
    if args.data_point_selection is not None:
        try:
            parsed_sel = json.loads(args.data_point_selection)
        except Exception as e:
            raise SystemExit(f"Failed to parse --data_point_selection JSON: {e}")
        if not isinstance(parsed_sel, list) or len(parsed_sel) != len(args.tasks):
            raise SystemExit(f"--data_point_selection must be a JSON list of length {len(args.tasks)} (matching --tasks)")
        data_point_selections = {}
        for task_name, sel in zip(args.tasks, parsed_sel):
            if sel is None:
                data_point_selections[task_name] = None
            elif isinstance(sel, list) and all(isinstance(x, int) for x in sel):
                data_point_selections[task_name] = sel
            else:
                raise SystemExit(f"Each element in --data_point_selection must be null or a list of integers; got {sel!r} for task {task_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model_llm = AutoModelForCausalLM.from_pretrained(args.model_name, device_map='auto', torch_dtype=torch.float16)
    cluster_model = KMeansTemporalMetaClustering.load(args.model_dir)

    results_sequences: List[List[int]] = []
    results_tokens: List[List[str]] = []
    results_metadata: List[Dict[str, Any]] = []

    for task in args.tasks:
        # Always load phi-4 base rows for prompt lookup
        base_rows = load_responses(task, 'phi-4', verbose=False).to_dict(orient='records')

        # Apply TSP category filter to base rows for prompt lookup
        if task == 'tsp':
            base_rows = [r for r in base_rows if r.get('category') == args.category_filter]

        for variant in args.variants:
            # Check variant exists in FILES for this task
            if variant not in FILES.get(task, {}):
                logger.warning(f"Variant {variant} not available for task {task}; skipping")
                continue

            # Load variant-specific rows
            variant_rows = _load_variant_rows(task, variant)

            # Determine output column
            if variant in ('qwen', 'qwen-thinking'):
                output_col = 'output'
            else:
                output_col = MODEL_OUTPUT_COLUMN[task]

            # Select rows based on selection mode
            if data_point_selections is not None:
                task_sel = data_point_selections.get(task)
                if task_sel is not None:
                    chosen_rows = select_rows_kmeans_style(
                        task, variant, variant_rows, task_sel,
                        category_filter=args.category_filter)
                else:
                    # null means use all rows (no filtering beyond category)
                    chosen_rows = select_rows(task, variant, variant_rows, None, None,
                                              category_filter=args.category_filter)
            else:
                chosen_rows = select_rows(task, variant, variant_rows,
                                          args.num_responses, data_point_ids,
                                          category_filter=args.category_filter)

            logger.info(f"Task {task} variant {variant}: {len(chosen_rows)} rows selected")

            for r in chosen_rows:
                dp_id = r.get('data_point_id')
                if dp_id is None:
                    continue

                # Find prompt: qwen variants have their own prompt column; phi variants look up from base
                prompt_candidate = None
                if variant in ('qwen', 'qwen-thinking'):
                    prompt_candidate = r.get('prompt')
                else:
                    if task == 'graphnav':
                        for cand in base_rows:
                            if cand.get('data_point_id') == dp_id:
                                prompt_candidate = cand.get('prompt')
                                break
                    else:
                        for cand in base_rows:
                            if cand.get('data_point_id') == dp_id and cand.get('data_repeat_id') == 'repeat_0':
                                prompt_candidate = cand.get('prompt')
                                break
                if prompt_candidate is None:
                    continue

                raw_output = r.get(output_col)
                if raw_output is None:
                    continue

                system_msg = '' if args.no_system_message else PHI_SYSTEM_MESSAGE
                try:
                    acts, tokens = extract_acts_and_tokens(
                        model_llm, tokenizer, (system_msg, prompt_candidate, raw_output), layer=layer
                    )
                    clusters, _ = cluster_model.infer(acts)
                    results_sequences.append(clusters.tolist())
                    results_tokens.append(tokens)
                    results_metadata.append({
                        'task': task,
                        'variant': variant,
                        'data_point_id': dp_id,
                        'data_repeat_id': r.get('data_repeat_id'),
                        'num_tokens': len(tokens),
                        'num_clusters': len(clusters)
                    })
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"OOM for data_point_id={dp_id} task={task} variant={variant}; skipping")
                    torch.cuda.empty_cache(); gc.collect()
                except Exception as e:
                    logger.warning(f"Error processing data_point_id={dp_id}: {e}")

    # --- Ensure JSON serializable meta info (convert numpy arrays recursively) ---
    def _jsonable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(x) for x in obj]
        return obj

    meta_raw = getattr(cluster_model, 'meta_clusters_ordered_', None)
    meta_json = _jsonable(meta_raw)

    output_payload = {
        'classified_data_points': results_metadata,
        'cluster_sequences': results_sequences,
        'token_sequences': results_tokens,
        'cluster_model_meta': meta_json
    }

    # Final safety: convert any residual numpy scalar types
    def _conv_scalar(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        return x
    output_payload['cluster_sequences'] = [ [_conv_scalar(v) for v in seq] for seq in output_payload['cluster_sequences'] ]

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f_out:
        json.dump(output_payload, f_out, ensure_ascii=False, indent=2)
    logger.info(f"Wrote cluster assignment JSON to {args.output_json} (sequences={len(results_sequences)})")

    if args.clusters_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.clusters_json)), exist_ok=True)
        with open(args.clusters_json, 'w', encoding='utf-8') as f_out:
            json.dump(results_sequences, f_out, ensure_ascii=False, indent=2)
        logger.info(f"Wrote raw cluster sequences to {args.clusters_json}")


if __name__ == '__main__':
    main(sys.argv[1:])
