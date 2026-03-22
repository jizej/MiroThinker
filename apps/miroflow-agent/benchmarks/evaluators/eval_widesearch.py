# Copyright (c) 2025 MiroMind
# This source code is licensed under the MIT License.

"""
WideSearch benchmark evaluator.

Bridges MiroThinker's artifact workspace output with WideSearch's table-based
evaluation pipeline. Reads CSV/markdown files from the artifact workspace and
evaluates them against WideSearch's ground truth using WideSearch's own
evaluate_single_query function.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Add WideSearch to path
WIDESEARCH_ROOT = Path(__file__).resolve().parents[2] / "data" / "WideSearch"
if str(WIDESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(WIDESEARCH_ROOT))


def _load_widesearch_query(instance_id: str, data_dir: str):
    """Load a WideSearch query by instance_id.

    Tries HuggingFace loader first, falls back to local file loader.
    """
    try:
        from src.evaluation.data_loader import WideSearchDataLoaderHF

        loader = WideSearchDataLoaderHF()
        return loader.load_query_by_instance_id(instance_id)
    except Exception:
        # Fall back to local data if HF is unavailable
        from src.evaluation.data_loader import WideSearchDataLoader

        data_path = os.path.join(data_dir, "widesearch.jsonl")
        answer_root = os.path.join(data_dir, "widesearch_gold")
        loader = WideSearchDataLoader(data_path, answer_root)
        return loader.load_query_by_instance_id(instance_id)


def evaluate_widesearch_artifact(
    artifacts_dir: str,
    instance_id: str,
    data_dir: str,
    eval_model_config_name: str = "default_eval_config",
) -> Tuple[str, str, Optional[Dict[str, Any]]]:
    """
    Evaluate a WideSearch task by reading the artifact workspace.

    Looks for CSV or markdown table files in the artifacts directory,
    constructs a WideSearchResponse, and runs WideSearch's evaluation.

    Args:
        artifacts_dir: Path to the artifact workspace directory.
        instance_id: WideSearch instance ID (e.g., "ws_en_001").
        data_dir: Path to the WideSearch data directory.
        eval_model_config_name: Model config name for LLM-judge evaluation.

    Returns:
        Tuple of (result, judge_type, details_dict):
        - result: "CORRECT", "INCORRECT", or "NOT_ATTEMPTED"
        - judge_type: "widesearch_judge"
        - details_dict: Dict with precision/recall/F1 metrics
    """
    from src.evaluation.data_loader import WideSearchResponse
    from src.evaluation.evaluation import evaluate_single_query

    artifacts_path = Path(artifacts_dir)

    if not artifacts_path.exists() or not any(artifacts_path.iterdir()):
        return "NOT_ATTEMPTED", "widesearch_judge", {"msg": "empty artifact workspace"}

    # Load the WideSearch query (ground truth)
    try:
        query = _load_widesearch_query(instance_id, data_dir)
    except Exception as e:
        return (
            "NOT_ATTEMPTED",
            "widesearch_judge",
            {"msg": f"failed to load query: {e}"},
        )

    # Find the response content from artifacts
    # Priority: .csv files first, then .md files, then any text file
    response_text = _extract_response_from_artifacts(artifacts_path)

    if not response_text:
        return (
            "NOT_ATTEMPTED",
            "widesearch_judge",
            {"msg": "no table found in artifacts"},
        )

    # Create WideSearchResponse
    response = WideSearchResponse(
        instance_id=instance_id,
        response=response_text,
    )

    # Run WideSearch's evaluation
    try:
        eval_result = evaluate_single_query(
            query=query,
            response=response,
            eval_model_config_name=eval_model_config_name,
        )

        details = {
            "score": eval_result.score,
            "precision_by_row": eval_result.precision_by_row,
            "recall_by_row": eval_result.recall_by_row,
            "f1_by_row": eval_result.f1_by_row,
            "precision_by_item": eval_result.precision_by_item,
            "recall_by_item": eval_result.recall_by_item,
            "f1_by_item": eval_result.f1_by_item,
            "msg": eval_result.msg,
        }

        # Determine pass/fail
        # WideSearch uses F1 by row as primary metric; score=1 means exact match
        if eval_result.score == 1.0:
            result = "CORRECT"
        elif eval_result.f1_by_row > 0:
            # Partial credit — report as INCORRECT but include metrics
            result = "INCORRECT"
        else:
            result = "INCORRECT"

        return result, "widesearch_judge", details

    except Exception as e:
        return "NOT_ATTEMPTED", "widesearch_judge", {"msg": f"evaluation error: {e}"}


def _extract_response_from_artifacts(artifacts_path: Path) -> str:
    """Extract a markdown-table response string from artifact files.

    WideSearch's evaluator expects the response to contain a markdown table
    (either in ```markdown``` blocks or raw pipe-delimited text).

    Strategy:
    1. If a .csv file exists, convert it to a markdown table string
    2. If a .md file exists, read it as-is (should contain markdown table)
    3. Otherwise, try reading any text file
    """
    import csv

    # Look for CSV files first
    csv_files = sorted(artifacts_path.glob("**/*.csv"))
    if csv_files:
        csv_path = csv_files[0]  # Use the first CSV found
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)

            if len(rows) < 2:
                return ""

            # Convert CSV to markdown table
            header = rows[0]
            md_lines = []
            md_lines.append("| " + " | ".join(header) + " |")
            md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
            for row in rows[1:]:
                # Pad row if needed
                padded = row + [""] * (len(header) - len(row))
                md_lines.append("| " + " | ".join(padded[: len(header)]) + " |")

            return "\n".join(md_lines)
        except Exception:
            pass

    # Look for markdown files
    md_files = sorted(artifacts_path.glob("**/*.md"))
    if md_files:
        try:
            return md_files[0].read_text(encoding="utf-8")
        except Exception:
            pass

    # Try any text file
    for ext in ("*.txt", "*.tsv", "*.json"):
        text_files = sorted(artifacts_path.glob(f"**/{ext}"))
        if text_files:
            try:
                return text_files[0].read_text(encoding="utf-8")
            except Exception:
                pass

    return ""
