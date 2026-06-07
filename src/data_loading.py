"""Data-loading utilities.

To add a novel dataset, add a new entry to FILES with the appropriate paths. Additionally specify the output column in MODEL_OUTPUT_COLUMN if it differs from the default 'raw_output'.
By default, the script expects a jsonl file with 'prompt', 'raw_output', 'data_point_id', and 'data_repeat_id' columns (the latter two used for selection/filtering).
For CSV datasets like GraphNav and Qwen baselines, the loading functions ensure schema normalization to extract necessary fields. If your added file also does not conform to this format,
you should add a corresponding extraction function.

Typical usage::

    from src.data_loading import FILES, MODEL_OUTPUT_COLUMN, PHI_SYSTEM_MESSAGE
    from src.data_loading import load_jsonl, load_graphnav_csv, load_qwen_csv, load_responses
"""
from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset path mappings
# ---------------------------------------------------------------------------

FILES: dict = {
    'tsp': {
        'phi-4': "_data/TSP/Phi/Phi-4_temp08/2025-04-10-00-53-28.446901/posteval_data_post_processing_output/transformed_data.jsonl",
        'phi-4-reasoning': "_data/TSP/Phi/Phi-4_reasoning/2025-04-09-23-23-45.057159/posteval_data_post_processing_output/transformed_data.jsonl",
        'qwen': "outputs/baseline/qwen/tsp/qwen3_8b_temp06_0_100.csv",
        'qwen-thinking': "outputs/baseline/qwen/tsp/qwen3_8b_thinking_temp06_0_100.csv",
    },
    'aime': {
        'phi-4': "_data/AIME/Phi/Phi-4_temp08/2025-04-17-00-06-30.830822/data_post_processing_output/transformed_data.jsonl",
        'phi-4-reasoning': "_data/AIME/Phi/Phi-4-Reasoning-32k/2025-04-16-22-27-36.166651/data_post_processing_output/transformed_data.jsonl",
        'qwen': "outputs/baseline/qwen/aime/qwen3_8b_temp06_0_100.csv",
        'qwen-thinking': "outputs/baseline/qwen/aime/qwen3_8b_thinking_temp06_0_100.csv",
    },
    'sat': {
        'phi-4': "_data/SAT/Phi/nphard_sat_level_phi4_0-8/2025-04-12-02-49-27.318434/data_post_processing_mv/transformed_data.jsonl",
        'phi-4-reasoning': "_data/SAT/Phi/Phi-4_reasoning/2025-04-12-01-59-12.549359/data_post_processing_mv/transformed_data.jsonl",
        'qwen': "outputs/baseline/qwen/sat/qwen3_8b_temp06_0_100.csv",
        'qwen-thinking': "outputs/baseline/qwen/sat/qwen3_8b_thinking_temp06_0_100.csv",
    },
    'graphnav': {
        'phi-4': "_data/GraphNav/combined_data_Phi4base.csv",
        'phi-4-reasoning': "_data/GraphNav/combined_data_Phi4R.csv",
        'qwen': "outputs/baseline/qwen/graphnav/qwen3_8b_temp06_0_100.csv",
        'qwen-thinking': "outputs/baseline/qwen/graphnav/qwen3_8b_thinking_temp06_0_100.csv",
    },
}

MODEL_OUTPUT_COLUMN: dict = {
    'tsp': 'raw_output',
    'aime': 'raw_model_output',
    'sat': 'raw_model_output',
    'graphnav': 'response_only',
}

PHI_SYSTEM_MESSAGE: str = (
    "You are Phi, a language model trained by Microsoft to help users. Your role as an assistant involves "
    "thoroughly exploring questions through a systematic thinking process before providing the final precise "
    "and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, "
    "exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking "
    "process. Please structure your response into two main sections: Thought and Solution using the specified "
    "format:<think>{Thought section}</think>{Solution section}. In the Thought section, detail your reasoning "
    "process in steps. Each step should include detailed considerations such as analysing questions, "
    "summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, "
    "refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, "
    "explorations, and reflections from the Thought section, systematically present the final solution that you "
    "deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps "
    "needed to reach the conclusion. Now, try to solve the following question through the above guidelines:"
)

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_jsonl(path: str, verbose: bool = True) -> pd.DataFrame:
    """Load a JSONL file into a DataFrame.

    Args:
        path: Path to the JSONL file.
        verbose: When True (default), log a loading summary and per-line skip warnings
                 with line numbers. When False, only errors are logged.
    """
    rows = []
    total_lines = 0
    skipped_lines = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            total_lines += 1
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                skipped_lines += 1
                if verbose:
                    logger.warning(f"Could not parse line {line_num} in {path}")
    if verbose:
        msg = f"Loaded {len(rows)} records from {Path(path).name}"
        if skipped_lines:
            msg += f" ({skipped_lines} malformed lines skipped out of {total_lines} total)"
        logger.info(msg)
    return pd.DataFrame(rows)


def load_graphnav_csv(path: str, verbose: bool = True) -> pd.DataFrame:
    """Load a GraphNav CSV and normalize to the expected schema.

    Synthesizes ``data_point_id`` (incremental integer) and ``data_repeat_id``
    (``'repeat_0'``) if those columns are absent.

    Required downstream columns: ``prompt``, ``response_only``,
    ``data_point_id``, ``data_repeat_id``.
    """
    df = pd.read_csv(path)
    required = {'prompt', 'response_only'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GraphNav CSV {path} missing required columns: {missing}")
    df = df.copy()
    if 'data_point_id' not in df.columns:
        df['data_point_id'] = np.arange(len(df), dtype=int)
    if 'data_repeat_id' not in df.columns:
        df['data_repeat_id'] = 'repeat_0'
    if verbose:
        logger.info(f"Loaded GraphNav CSV {Path(path).name}: {len(df)} rows")
    return df


def load_qwen_csv(path: str, task: str, verbose: bool = True) -> pd.DataFrame:
    """Load a Qwen baseline CSV and validate its schema.

    Expected columns (from ``generate_baseline_output.py``):
    ``data_point_id``, ``data_repeat_id``, ``prompt``, ``output``.
    """
    df = pd.read_csv(path)
    required = {'data_point_id', 'data_repeat_id', 'prompt', 'output'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Qwen CSV {path} missing required columns: {missing}")
    if verbose:
        logger.info(f"Loaded Qwen CSV {Path(path).name} (task='{task}'): {len(df)} rows")
    return df


def load_responses(task: str, variant: str, verbose: bool = True) -> pd.DataFrame:
    """Load the response DataFrame for a given task/variant pair.

    Dispatches to the appropriate loader based on the variant name and file
    extension registered in :data:`FILES`.

    Args:
        task: One of ``'aime'``, ``'tsp'``, ``'sat'``, ``'graphnav'``.
        variant: One of ``'phi-4'``, ``'phi-4-reasoning'``, ``'qwen'``,
                 ``'qwen-thinking'``.
        verbose: Passed through to the underlying loader.

    Raises:
        KeyError: If *task* or *variant* is not present in :data:`FILES`.
    """
    path = FILES[task][variant]
    if variant in ('qwen', 'qwen-thinking'):
        return load_qwen_csv(path, task, verbose=verbose)
    if task == 'graphnav':
        return load_graphnav_csv(path, verbose=verbose)
    return load_jsonl(path, verbose=verbose)
