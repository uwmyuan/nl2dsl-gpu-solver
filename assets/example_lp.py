#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Example LP: Maximize 3x + 2y
Subject to:
    x + 2y <= 10
    2x + y <= 8
    x, y >= 0
Expected: x=2, y=4, objective=14
"""
import sys
import os
import json
import numpy as np

# Path setup for cuopt_solver
CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import LPSolver


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)


def main():
    print("=" * 60)
    print("Example LP: Maximize 3x + 2y")
    print("Subject to: x + 2y <= 10, 2x + y <= 8, x,y >= 0")
    print("Expected: x=2, y=4, objective=14")
    print("=" * 60)

    solver = LPSolver(sense="maximize")
    solver.add_variable("x", lb=0)
    solver.add_variable("y", lb=0)
    solver.set_objective(np.array([3.0, 2.0]))
    solver.add_constraint(
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([10.0, 8.0])
    )

    result = solver.solve(time_limit=30.0)

    print(f"\nStatus    : {result['status']}")
    print(f"Objective : {result['objective']:.6g}")
    print(f"Backend   : {result.get('_backend', 'unknown')}")
    print(f"Iterations: {result.get('iterations', 'N/A')}")

    if "variables" in result:
        print("\nVariable Values:")
        for name, val in result["variables"].items():
            print(f"  {name} = {val:.6g}")

    # Output as JSON for parsing
    print("\n--- JSON OUTPUT ---")
    print(json.dumps(result, indent=2, cls=NumpyEncoder))


if __name__ == "__main__":
    main()
