#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Example VRP: 5 customers + 1 depot, 2 vehicles, capacity=15
Cost matrix and demands as in benchmark_test.py

Expected: feasible solution with all customers visited,
total_cost > 0, capacity constraints satisfied.
"""
import sys
import os
import json
import numpy as np

# Path setup for cuopt_solver
CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import VRPSolver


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
    print("Example VRP: 5 customers + 1 depot, 2 vehicles, cap=15")
    print("=" * 60)

    costs = np.array([
        [0, 10, 15, 20, 12,  8],
        [10,  0, 18, 25, 14,  9],
        [15, 18,  0, 22, 16, 11],
        [20, 25, 22,  0, 19, 15],
        [12, 14, 16, 19,  0, 13],
        [ 8,  9, 11, 15, 13,  0],
    ], dtype=float)
    demands = np.array([0, 5, 3, 6, 4, 2], dtype=float)
    capacities = np.array([15.0, 15.0])

    solver = VRPSolver(n_locations=6, n_vehicles=2)
    solver.set_cost_matrix(costs)
    solver.set_demands(demands)
    solver.set_capacities(capacities)

    result = solver.solve(max_runtime=30.0)

    print(f"\nStatus     : {result['status']}")
    print(f"Total cost : {result['total_cost']:.4f}")
    print(f"Num routes : {result['num_routes']}")
    print(f"Backend    : {result.get('_backend', 'unknown')}")

    if result.get("routes"):
        print("\nRoutes:")
        for i, route in enumerate(result["routes"]):
            route_str = " -> ".join(
                ["Depot"] + [f"Customer {c}" for c in route] + ["Depot"]
            )
            cost = result.get("route_costs", [0])[i] if i < len(result.get("route_costs", [])) else 0
            load = sum(demands[c] for c in route)
            cap = capacities[i] if i < len(capacities) else capacities[-1]
            print(f"  Vehicle {i+1}: {route_str}")
            print(f"    Cost: {cost:.2f}, Load: {load}/{cap}")

    # Output as JSON for parsing
    print("\n--- JSON OUTPUT ---")
    print(json.dumps(result, indent=2, cls=NumpyEncoder))


if __name__ == "__main__":
    main()
