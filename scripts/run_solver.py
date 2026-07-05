#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Universal execution runner for generated solver scripts.

Executes scripts in Docker GPU or locally, captures structured output.

Usage:
  python run_solver.py <script_path> [--mode docker-gpu|local-gpu|local-cpu] [--time-limit 3600]
"""

import sys
import os
import time
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

# ── Constants ─────────────────────────────────────────────────────────────────

CUOPT_ROOT_DIR = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt"
CUOPT_SRC_DIR = os.path.join(CUOPT_ROOT_DIR, "src")
DOCKER_IMAGE = "nvidia/cuopt:25.5.0-cuda12.8-py312"


# ── Execution Mode Detection ──────────────────────────────────────────────────

def detect_execution_mode() -> str:
    """Detect the best available execution mode.

    Returns: 'docker-gpu' | 'local-gpu' | 'local-cpu'
    Priority: docker-gpu > local-gpu > local-cpu
    """
    # Check Docker GPU
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True, timeout=10
        )
        if result.returncode == 0:
            result = subprocess.run(
                ["docker", "images", "-q", DOCKER_IMAGE],
                capture_output=True, timeout=10
            )
            if result.stdout.strip() != b"":
                return "docker-gpu"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check local cuOpt
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from cuopt.linear_programming import problem; print('OK')"],
            capture_output=True, timeout=10
        )
        if result.returncode == 0 and b"OK" in result.stdout:
            return "local-gpu"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check PyTorch GPU
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "import torch; assert torch.cuda.is_available(); print('OK')"],
            capture_output=True, timeout=10
        )
        if result.returncode == 0 and b"OK" in result.stdout:
            return "local-gpu"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check scipy
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from scipy.optimize import linprog; print('OK')"],
            capture_output=True, timeout=10
        )
        if result.returncode == 0 and b"OK" in result.stdout:
            return "local-cpu"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return "none"


# ── Docker GPU Execution ──────────────────────────────────────────────────────

def run_docker_gpu(
    script_path: str,
    workspace: str = CUOPT_ROOT_DIR,
    time_limit: float = 3600.0
) -> Dict[str, Any]:
    """Execute script in Docker GPU container.

    Uses image nvidia/cuopt:25.5.0-cuda12.8-py312.
    Mounts workspace dir, runs: python /workspace/<script_name>

    Returns: {stdout, stderr, exit_code, elapsed, mode, timed_out}
    """
    script_path = Path(script_path).resolve()
    script_name = script_path.name

    # Compute the path relative to workspace
    try:
        rel_path = script_path.relative_to(Path(workspace).resolve())
        container_script = f"/workspace/{rel_path.as_posix()}"
    except ValueError:
        # Script is outside workspace; copy it in
        import shutil
        dest = Path(workspace) / script_name
        shutil.copy2(script_path, dest)
        container_script = f"/workspace/{script_name}"

    # Convert Windows path to Docker-compatible format
    workspace_win = str(Path(workspace).resolve())
    # Docker on Windows accepts C:\path or /c/path
    workspace_mount = workspace_win.replace("\\", "/")

    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{workspace_mount}:/workspace:rw",
        "-w", "/workspace",
        DOCKER_IMAGE,
        "python", container_script
    ]

    timeout = time_limit + 30  # grace period

    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        elapsed = time.perf_counter() - t0
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
            "elapsed": elapsed,
            "mode": "docker-gpu",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return {
            "stdout": "",
            "stderr": f"Process timed out after {timeout}s",
            "exit_code": -1,
            "elapsed": elapsed,
            "mode": "docker-gpu",
            "timed_out": True,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return {
            "stdout": "",
            "stderr": f"Docker execution error: {e}",
            "exit_code": -1,
            "elapsed": elapsed,
            "mode": "docker-gpu",
            "timed_out": False,
        }


# ── Local Execution ───────────────────────────────────────────────────────────

def run_local(
    script_path: str,
    time_limit: float = 3600.0
) -> Dict[str, Any]:
    """Execute script locally (GPU or CPU auto-selected by cuopt_solver.py).

    Sets PYTHONPATH to include the ormdsl-cuopt src directory.

    Returns: {stdout, stderr, exit_code, elapsed, mode, timed_out}
    """
    env = os.environ.copy()
    # Add cuopt_solver paths to PYTHONPATH
    pythonpath_parts = [
        CUOPT_SRC_DIR,
        CUOPT_ROOT_DIR,
        env.get("PYTHONPATH", "")
    ]
    env["PYTHONPATH"] = os.pathsep.join(p for p in pythonpath_parts if p)

    cmd = [sys.executable, str(script_path)]
    timeout = time_limit + 30  # grace period

    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env
        )
        elapsed = time.perf_counter() - t0
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
            "elapsed": elapsed,
            "mode": "local",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return {
            "stdout": "",
            "stderr": f"Process timed out after {timeout}s",
            "exit_code": -1,
            "elapsed": elapsed,
            "mode": "local",
            "timed_out": True,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return {
            "stdout": "",
            "stderr": f"Local execution error: {e}",
            "exit_code": -1,
            "elapsed": elapsed,
            "mode": "local",
            "timed_out": False,
        }


# ── Main Entry Point ──────────────────────────────────────────────────────────

def run_solver(
    script_path: str,
    mode: Optional[str] = None,
    time_limit: float = 3600.0
) -> Dict[str, Any]:
    """Main entry point. Auto-detects mode if not specified.

    Returns: {stdout, stderr, exit_code, elapsed, mode, timed_out}
    """
    if mode is None or mode == "auto":
        mode = detect_execution_mode()

    if mode == "docker-gpu":
        return run_docker_gpu(script_path, time_limit=time_limit)
    elif mode in ("local-gpu", "local-cpu", "local"):
        return run_local(script_path, time_limit=time_limit)
    elif mode == "none":
        return {
            "stdout": "",
            "stderr": "No execution backend available. Install cuOpt, PyTorch, or scipy.",
            "exit_code": -1,
            "elapsed": 0.0,
            "mode": "none",
            "timed_out": False,
        }
    else:
        return {
            "stdout": "",
            "stderr": f"Unknown execution mode: {mode}",
            "exit_code": -1,
            "elapsed": 0.0,
            "mode": mode,
            "timed_out": False,
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run a generated solver script"
    )
    parser.add_argument(
        "script_path",
        help="Path to the generated Python solver script"
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "docker-gpu", "local-gpu", "local-cpu", "local"],
        help="Execution mode (default: auto-detect)"
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=3600.0,
        help="Solver time limit in seconds (default: 3600)"
    )

    args = parser.parse_args()

    result = run_solver(
        args.script_path,
        mode=args.mode,
        time_limit=args.time_limit
    )

    # Print structured output
    print(json.dumps(result, indent=2, ensure_ascii=False))

    sys.exit(0 if result["exit_code"] == 0 else 1)


if __name__ == "__main__":
    main()
