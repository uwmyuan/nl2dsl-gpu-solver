#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse solver output, classify the outcome, and extract key metrics.

Usage:
  python parse_result.py --stdout <stdout> --stderr <stderr> --exit-code <code>
      [--problem-type LP|MILP|VRP|TSP] [--timed-out]
"""

import sys
import os
import re
import json
import argparse
from typing import Dict, Any, Optional, List


# ── Error Classification ──────────────────────────────────────────────────────

# Error patterns checked in order (first match wins)
ERROR_PATTERNS: List[Dict[str, Any]] = [
    {
        "category": "syntax_error",
        "stderr_patterns": [r"SyntaxError", r"IndentationError", r"TabError",
                           r"unexpected indent", r"unmatched"],
    },
    {
        "category": "import_error",
        "stderr_patterns": [r"ImportError", r"ModuleNotFoundError",
                           r"No module named"],
    },
    {
        "category": "api_error",
        "stderr_patterns": [r"AttributeError.*has no attribute",
                           r"TypeError.*unexpected keyword",
                           r"TypeError.*got an unexpected",
                           r"TypeError.*missing.*required"],
    },
    {
        "category": "dimension_mismatch",
        "stderr_patterns": [r"shape.*not aligned", r"shapes.*mismatch",
                           r"size mismatch", r"dimension.*mismatch",
                           r"broadcast", r"IndexError.*index.*out of range",
                           r"ValueError.*shape"],
    },
    {
        "category": "value_error",
        "stderr_patterns": [r"ValueError.*invalid", r"ValueError.*could not convert",
                           r"KeyError"],
    },
    {
        "category": "runtime_error",
        "stderr_patterns": [r"RuntimeError", r"Exception", r"Error:"],
    },
]


def classify_outcome(
    exit_code: int,
    stdout: str,
    stderr: str,
    timed_out: bool = False
) -> str:
    """Classify the execution outcome into a category.

    Returns one of: success, success_suboptimal, model_infeasible,
    model_unbounded, syntax_error, import_error, api_error,
    dimension_mismatch, value_error, runtime_error, timeout, unknown_error
    """
    # Check timeout first
    if timed_out:
        return "timeout"

    # Check for time_limit status in output
    if exit_code == 0:
        result_json = _extract_json(stdout)
        if result_json:
            status = result_json.get("status", "").lower()
            if status == "time_limit":
                return "timeout"
            if status in ("optimal", "feasible", "solved"):
                return "success"
            if status in ("suboptimal", "gap_exceeded"):
                return "success_suboptimal"
            if status == "infeasible":
                return "model_infeasible"
            if status == "unbounded":
                return "model_unbounded"

    # Error cases - check stderr patterns
    if exit_code != 0 or stderr:
        for pattern_info in ERROR_PATTERNS:
            for pattern in pattern_info["stderr_patterns"]:
                if re.search(pattern, stderr, re.IGNORECASE):
                    return pattern_info["category"]

    # Check stdout for error indicators even with exit_code 0
    if exit_code == 0 and not _extract_json(stdout):
        if stderr:
            return "unknown_error"

    if exit_code != 0:
        return "unknown_error"

    return "success"


# ── JSON Extraction ───────────────────────────────────────────────────────────

def _extract_json(stdout: str) -> Optional[Dict[str, Any]]:
    """Extract the last JSON object from stdout.

    Searches for the last {...} block in case there is debug output before it.
    """
    if not stdout:
        return None

    # Try direct parse first
    try:
        return json.loads(stdout.strip())
    except json.JSONDecodeError:
        pass

    # Search for JSON blocks using regex
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, stdout, re.DOTALL)
    if matches:
        # Try the last match
        for match in reversed(matches):
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

    # Try finding JSON between markers
    lines = stdout.strip().split("\n")
    json_lines = []
    in_json = False
    brace_count = 0

    for line in lines:
        if "{" in line and not in_json:
            in_json = True
            brace_count = 0
        if in_json:
            json_lines.append(line)
            brace_count += line.count("{") - line.count("}")
            if brace_count <= 0:
                in_json = False
                try:
                    return json.loads("\n".join(json_lines))
                except json.JSONDecodeError:
                    json_lines = []

    return None


# ── Metrics Extraction ────────────────────────────────────────────────────────

def extract_metrics(
    result_json: Dict[str, Any],
    problem_type: Optional[str] = None
) -> Dict[str, Any]:
    """Extract key metrics from the result JSON based on problem type.

    For LP/MILP: {objective, solution, variables, iterations, backend}
    For VRP/TSP: {total_cost, routes, route_costs, num_routes, backend}
    """
    metrics = {}

    if not result_json:
        return metrics

    # Detect problem type from result structure
    if problem_type is None:
        if "total_cost" in result_json or "routes" in result_json:
            problem_type = "VRP"
        elif "objective" in result_json:
            problem_type = "LP"

    if problem_type in ("VRP", "TSP"):
        metrics = {
            "total_cost": result_json.get("total_cost"),
            "num_routes": result_json.get("num_routes"),
            "routes": result_json.get("routes"),
            "route_costs": result_json.get("route_costs"),
            "status": result_json.get("status"),
            "backend": result_json.get("_backend"),
        }
    else:  # LP, MILP, Knapsack, Assignment
        metrics = {
            "objective": result_json.get("objective"),
            "solution": result_json.get("solution"),
            "variables": result_json.get("variables"),
            "iterations": result_json.get("iterations"),
            "nodes": result_json.get("nodes"),
            "mip_gap": result_json.get("mip_gap"),
            "status": result_json.get("status"),
            "backend": result_json.get("_backend"),
        }

    return metrics


# ── Main Parsing Function ─────────────────────────────────────────────────────

def parse_result(
    stdout: str,
    stderr: str,
    exit_code: int,
    problem_type: Optional[str] = None,
    timed_out: bool = False
) -> Dict[str, Any]:
    """Main parsing function.

    Returns:
        {
            category: str,
            metrics: dict (if success),
            error_message: str (if error),
            raw_stdout: str,
            raw_stderr: str,
            raw_result: dict (parsed JSON if available),
        }
    """
    category = classify_outcome(exit_code, stdout, stderr, timed_out)
    result_json = _extract_json(stdout)
    metrics = extract_metrics(result_json, problem_type) if result_json else {}

    # Determine if this is an error category
    error_categories = {
        "syntax_error", "import_error", "api_error",
        "dimension_mismatch", "value_error", "runtime_error",
        "timeout", "unknown_error"
    }
    is_error = category in error_categories

    # Extract the most relevant error message
    error_message = ""
    if is_error and stderr:
        # Get the last few lines of stderr (most relevant)
        stderr_lines = stderr.strip().split("\n")
        # Find the actual error line
        error_lines = [
            line for line in stderr_lines
            if any(keyword in line for keyword in
                   ["Error", "error", "Exception", "Traceback"])
        ]
        if error_lines:
            error_message = error_lines[-1].strip()
        else:
            error_message = stderr_lines[-1].strip() if stderr_lines else ""

    return {
        "category": category,
        "is_error": is_error,
        "metrics": metrics,
        "error_message": error_message,
        "raw_stdout": stdout,
        "raw_stderr": stderr,
        "raw_result": result_json,
        "exit_code": exit_code,
        "timed_out": timed_out,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parse and classify solver output"
    )
    parser.add_argument(
        "--stdout",
        required=True,
        help="Captured stdout from the solver"
    )
    parser.add_argument(
        "--stderr",
        required=True,
        help="Captured stderr from the solver"
    )
    parser.add_argument(
        "--exit-code",
        type=int,
        required=True,
        help="Exit code from the solver"
    )
    parser.add_argument(
        "--problem-type",
        choices=["LP", "MILP", "VRP", "TSP", "Knapsack", "Assignment"],
        default=None,
        help="Problem type (auto-detected if not specified)"
    )
    parser.add_argument(
        "--timed-out",
        action="store_true",
        help="Indicates the process was killed due to timeout"
    )
    parser.add_argument(
        "--stdout-file",
        default=None,
        help="Read stdout from file instead of --stdout argument"
    )
    parser.add_argument(
        "--stderr-file",
        default=None,
        help="Read stderr from file instead of --stderr argument"
    )

    args = parser.parse_args()

    # Read from files if specified
    stdout = args.stdout
    stderr = args.stderr
    if args.stdout_file:
        with open(args.stdout_file, "r", encoding="utf-8") as f:
            stdout = f.read()
    if args.stderr_file:
        with open(args.stderr_file, "r", encoding="utf-8") as f:
            stderr = f.read()

    result = parse_result(
        stdout=stdout,
        stderr=stderr,
        exit_code=args.exit_code,
        problem_type=args.problem_type,
        timed_out=args.timed_out
    )

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    # Exit with 0 for success/infeasible/unbounded, 1 for errors
    sys.exit(0 if not result["is_error"] else 1)


if __name__ == "__main__":
    main()
