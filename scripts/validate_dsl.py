#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-execution validator for generated DSL scripts.

Checks:
  1. Environment detection (--check-env)
  2. Python syntax validation (ast.parse)
  3. Import correctness
  4. API usage patterns (method names, parameter names, dimensions)

Usage:
  python validate_dsl.py --check-env
  python validate_dsl.py <script_path>
"""

import sys
import os
import ast
import subprocess
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# ── Constants ─────────────────────────────────────────────────────────────────

CUOPT_SRC_DIR = os.path.join(
    "C:", "Users", "admin", "WorkBuddy", "gpusolverdsl",
    "ORMDSL", "ormdsl-cuopt", "src"
)
CUOPT_ROOT_DIR = os.path.join(
    "C:", "Users", "admin", "WorkBuddy", "gpusolverdsl",
    "ORMDSL", "ormdsl-cuopt"
)
DOCKER_IMAGE = "nvidia/cuopt:25.5.0-cuda12.8-py312"

VALID_SOLVER_CLASSES = {"LPSolver", "MILPSolver", "VRPSolver"}
VALID_VTYPES = {"C", "B", "I"}
VALID_SENSES = {"<=", ">=", "=="}
VALID_OBJECTIVE_SENSES = {"minimize", "maximize"}


# ── Environment Detection ─────────────────────────────────────────────────────

def _check_docker_gpu() -> bool:
    """Check if Docker is available and the cuOpt image exists."""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True, timeout=10
        )
        if result.returncode != 0:
            return False
        result = subprocess.run(
            ["docker", "images", "-q", DOCKER_IMAGE],
            capture_output=True, timeout=10
        )
        return result.stdout.strip() != b""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _check_cuopt_local() -> bool:
    """Check if cuOpt is installed locally."""
    try:
        subprocess.run(
            [sys.executable, "-c",
             "from cuopt.linear_programming import problem"],
            capture_output=True, timeout=10
        )
        # Check return code
        result = subprocess.run(
            [sys.executable, "-c",
             "from cuopt.linear_programming import problem; print('OK')"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0 and b"OK" in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _check_torch_gpu() -> bool:
    """Check if PyTorch with CUDA is available."""
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "import torch; print(torch.cuda.is_available())"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0 and b"True" in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _check_scipy() -> bool:
    """Check if scipy is available."""
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from scipy.optimize import linprog; print('OK')"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0 and b"OK" in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def check_env() -> Dict[str, Any]:
    """Check all available execution environments.

    Returns:
        {
            docker_gpu: bool,
            cuopt_local: bool,
            torch_gpu: bool,
            scipy_cpu: bool,
            recommended_mode: str,
        }
    """
    docker_gpu = _check_docker_gpu()
    cuopt_local = _check_cuopt_local()
    torch_gpu = _check_torch_gpu()
    scipy_cpu = _check_scipy()

    if docker_gpu:
        mode = "docker-gpu"
    elif cuopt_local:
        mode = "local-gpu"
    elif torch_gpu:
        mode = "local-gpu"
    elif scipy_cpu:
        mode = "local-cpu"
    else:
        mode = "none"

    return {
        "docker_gpu": docker_gpu,
        "cuopt_local": cuopt_local,
        "torch_gpu": torch_gpu,
        "scipy_cpu": scipy_cpu,
        "recommended_mode": mode,
    }


# ── Syntax Validation ─────────────────────────────────────────────────────────

def validate_syntax(script_path: str) -> List[str]:
    """Check Python syntax using ast.parse().

    Returns:
        List of error messages (empty if OK).
    """
    errors = []
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()
        ast.parse(source, filename=script_path)
    except SyntaxError as e:
        errors.append(f"SyntaxError at line {e.lineno}: {e.msg}")
    except FileNotFoundError:
        errors.append(f"File not found: {script_path}")
    except Exception as e:
        errors.append(f"Parse error: {e}")
    return errors


# ── Import Validation ─────────────────────────────────────────────────────────

def validate_imports(script_path: str) -> List[str]:
    """Check that imports are correct.

    - Warn if importing from src.cuopt_solver (should be cuopt_solver)
    - Check that numpy is imported if np is used
    - Check that json is imported if json.dumps is used

    Returns:
        List of error messages.
    """
    errors = []
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source, filename=script_path)
    except Exception:
        return ["Cannot parse file for import validation"]

    imports = set()
    from_imports = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                from_imports[alias.asname or alias.name] = module

    # Check for wrong import path
    for name, module in from_imports.items():
        if module == "src.cuopt_solver":
            errors.append(
                f"Import from 'src.cuopt_solver' - use 'from cuopt_solver import {name}' "
                f"and ensure sys.path includes the ormdsl-cuopt src directory"
            )

    # Check numpy usage
    if "np" in imports or "np" in from_imports:
        pass  # OK
    elif "np." in source:
        if "numpy" not in imports and "numpy" not in from_imports:
            errors.append("Uses 'np.' but does not import numpy")

    # Check json usage
    if "json." in source:
        if "json" not in imports and "json" not in from_imports:
            errors.append("Uses 'json.' but does not import json")

    return errors


# ── API Usage Validation ──────────────────────────────────────────────────────

def _extract_call_chain(node: ast.Call) -> str:
    """Extract the method name from a call like solver.add_variable(...)."""
    func = node.func
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name):
            return f"{func.value.id}.{func.attr}"
        return func.attr
    return ""


def validate_api_usage(script_path: str) -> List[str]:
    """Check for common API usage errors by AST inspection.

    Returns:
        List of error messages.
    """
    errors = []
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source, filename=script_path)
    except Exception:
        return ["Cannot parse file for API validation"]

    # Track variables and solver usage
    var_count = 0
    has_set_objective = False
    has_solve = False
    has_set_cost_matrix = False
    solver_class = None
    constraint_senses = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            chain = _extract_call_chain(node)

            # Detect solver class from constructor
            if chain in VALID_SOLVER_CLASSES or any(
                sc in chain for sc in VALID_SOLVER_CLASSES
            ):
                for sc in VALID_SOLVER_CLASSES:
                    if sc in chain:
                        solver_class = sc
                        break

            # Count add_variable calls
            if "add_variable" in chain:
                var_count += 1
                # Check vtype parameter
                for kw in node.keywords:
                    if kw.arg == "vtype":
                        if isinstance(kw.value, ast.Constant):
                            vtype = kw.value.value
                            if vtype not in VALID_VTYPES:
                                errors.append(
                                    f"Invalid vtype '{vtype}'. "
                                    f"Must be one of: {VALID_VTYPES}"
                                )
                    if kw.arg == "lower_bound":
                        errors.append(
                            "Parameter 'lower_bound' - use 'lb' instead"
                        )
                    if kw.arg == "upper_bound":
                        errors.append(
                            "Parameter 'upper_bound' - use 'ub' instead"
                        )
                    if kw.arg == "var_type":
                        errors.append(
                            "Parameter 'var_type' - use 'vtype' instead"
                        )

            # Check for add_variables (plural - wrong)
            if "add_variables" in chain:
                errors.append(
                    "Method 'add_variables' does not exist. Use 'add_variable' (singular)."
                )

            # Track set_objective
            if "set_objective" in chain:
                has_set_objective = True
                # Check sense parameter
                for kw in node.keywords:
                    if kw.arg == "sense":
                        if isinstance(kw.value, ast.Constant):
                            sense = kw.value.value
                            if sense not in VALID_OBJECTIVE_SENSES:
                                errors.append(
                                    f"Invalid objective sense '{sense}'. "
                                    f"Must be one of: {VALID_OBJECTIVE_SENSES}"
                                )

            # Track add_constraint and check sense
            if "add_constraint" in chain:
                for kw in node.keywords:
                    if kw.arg == "sense":
                        if isinstance(kw.value, ast.Constant):
                            sense = kw.value.value
                            constraint_senses.append(sense)
                            if sense not in VALID_SENSES:
                                errors.append(
                                    f"Invalid constraint sense '{sense}'. "
                                    f"Must be one of: {VALID_SENSES}"
                                )

            # Track set_cost_matrix
            if "set_cost_matrix" in chain:
                has_set_cost_matrix = True

            # Track solve
            if ".solve" in chain:
                has_solve = True

    # Cross-checks
    if solver_class and solver_class in ("LPSolver", "MILPSolver"):
        if var_count == 0:
            errors.append(
                f"{solver_class}: No add_variable calls detected. "
                f"Variables must be added before solving."
            )
        if not has_set_objective:
            errors.append(
                f"{solver_class}: No set_objective call detected. "
                f"Objective must be set before solving."
            )

    if solver_class == "VRPSolver":
        if not has_set_cost_matrix:
            errors.append(
                "VRPSolver: No set_cost_matrix call detected. "
                "Cost matrix must be set before solving."
            )

    if solver_class and not has_solve:
        errors.append(
            f"{solver_class}: No solve() call detected."
        )

    return errors


# ── Main Validation ───────────────────────────────────────────────────────────

def validate_dsl(script_path: str) -> Dict[str, Any]:
    """Run all validations on a generated DSL script.

    Returns:
        {
            valid: bool,
            errors: list[str],
            warnings: list[str],
        }
    """
    errors = []
    warnings = []

    # Syntax check
    syntax_errors = validate_syntax(script_path)
    errors.extend(syntax_errors)

    # If syntax is broken, skip further checks
    if syntax_errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    # Import check
    import_errors = validate_imports(script_path)
    errors.extend(import_errors)

    # API usage check
    api_errors = validate_api_usage(script_path)
    errors.extend(api_errors)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate generated DSL scripts"
    )
    parser.add_argument(
        "script_path",
        nargs="?",
        help="Path to the generated Python script to validate"
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Check available execution environments"
    )

    args = parser.parse_args()

    if args.check_env:
        env = check_env()
        print("Environment Detection Results:")
        print(f"  Docker GPU  : {'OK' if env['docker_gpu'] else 'Not available'}")
        print(f"  cuOpt local : {'OK' if env['cuopt_local'] else 'Not available'}")
        print(f"  PyTorch GPU : {'OK' if env['torch_gpu'] else 'Not available'}")
        print(f"  scipy CPU   : {'OK' if env['scipy_cpu'] else 'Not available'}")
        print(f"  Recommended : {env['recommended_mode']}")

        # Output as JSON for programmatic use
        print("\n" + json.dumps(env, indent=2))
        return

    if not args.script_path:
        parser.error("script_path is required (or use --check-env)")

    result = validate_dsl(args.script_path)

    if result["valid"]:
        print(f"VALIDATION PASSED: {args.script_path}")
    else:
        print(f"VALIDATION FAILED: {args.script_path}")
        for err in result["errors"]:
            print(f"  ERROR: {err}")
        for warn in result["warnings"]:
            print(f"  WARN: {warn}")

    # JSON output
    print("\n" + json.dumps(result, indent=2))

    sys.exit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
