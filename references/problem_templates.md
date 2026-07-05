# Problem Templates

Code templates for common optimization problem types. Each template is based on verified test cases from `benchmark_test.py`.

## Table of Contents

1. [LP: Minimize (with >= constraint)](#1-lp-minimize-with--constraint)
2. [LP: Maximize](#2-lp-maximize)
3. [LP: Equality Constraint](#3-lp-equality-constraint)
4. [MILP: 0-1 Knapsack](#4-milp-0-1-knapsack)
5. [MILP: Assignment Problem](#5-milp-assignment-problem)
6. [MILP: General Integer](#6-milp-general-integer)
7. [VRP: Capacitated VRP](#7-vrp-capacitated-vrp)
8. [TSP: Single Vehicle](#8-tsp-single-vehicle)
9. [VRPTW: VRP with Time Windows](#9-vrptw-vrp-with-time-windows)
10. [Large-scale LP](#10-large-scale-lp)

---

## 1. LP: Minimize (with >= constraint)

**Problem**: min x + 2y s.t. x + y >= 4, 2x + y <= 10, x,y >= 0
**Expected**: x=4, y=0, objective=4

```python
#!/usr/bin/env python3
import sys, os, json, numpy as np

CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import LPSolver

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

def main():
    solver = LPSolver(sense="minimize")
    solver.add_variable("x", lb=0)
    solver.add_variable("y", lb=0)
    solver.set_objective(np.array([1.0, 2.0]))
    # x + y >= 4  ->  -(x+y) <= -4
    solver.add_constraint(
        np.array([[-1.0, -1.0], [2.0, 1.0]]),
        np.array([-4.0, 10.0])
    )
    result = solver.solve(time_limit=30.0)
    print(json.dumps(result, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    main()
```

---

## 2. LP: Maximize

**Problem**: max 3x + 2y s.t. x + 2y <= 10, 2x + y <= 8, x,y >= 0
**Expected**: x=2, y=4, objective=14

```python
#!/usr/bin/env python3
import sys, os, json, numpy as np

CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import LPSolver

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

def main():
    solver = LPSolver(sense="maximize")
    solver.add_variable("x", lb=0)
    solver.add_variable("y", lb=0)
    solver.set_objective(np.array([3.0, 2.0]))
    solver.add_constraint(
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([10.0, 8.0])
    )
    result = solver.solve(time_limit=30.0)
    print(json.dumps(result, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    main()
```

---

## 3. LP: Equality Constraint

**Problem**: min x + y s.t. x + y == 5, x,y >= 0
**Expected**: objective=5

```python
solver = LPSolver(sense="minimize")
solver.add_variable("x", lb=0)
solver.add_variable("y", lb=0)
solver.set_objective(np.array([1.0, 1.0]))
solver.add_constraint(
    np.array([[1.0, 1.0]]),
    np.array([5.0]),
    sense="=="
)
result = solver.solve(time_limit=30.0)
```

---

## 4. MILP: 0-1 Knapsack

**Problem**: Select items to maximize value within weight capacity.
**Expected**: items {1,2}, value=220, weight=50

```python
#!/usr/bin/env python3
import sys, os, json, numpy as np

CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import MILPSolver

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

def main():
    values   = np.array([60.0, 100.0, 120.0, 80.0, 50.0])
    weights  = np.array([10.0,  20.0,  30.0, 40.0, 50.0])
    capacity = 50.0
    n = len(values)

    solver = MILPSolver()
    for i in range(n):
        solver.add_variable(f"x{i}", lb=0, ub=1, vtype="B")
    # max values -> min -values
    solver.set_objective(-values, sense="minimize")
    solver.add_constraint(
        weights.reshape(1, -1),
        np.array([capacity])
    )
    result = solver.solve(time_limit=30.0, mip_gap=1e-6)
    print(json.dumps(result, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    main()
```

**Common Pitfall**: cuOpt GPU backend uses LP relaxation for binary variables. The solution may be fractional. Check `_backend` field.

---

## 5. MILP: Assignment Problem

**Problem**: Assign N workers to N jobs, minimize total cost.
**Expected**: objective=6.0

```python
#!/usr/bin/env python3
import sys, os, json, numpy as np

CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import MILPSolver

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

def main():
    cost = np.array([
        [9, 2, 7],
        [3, 6, 3],
        [5, 8, 1],
    ], dtype=np.float64)
    n = 3

    solver = MILPSolver()
    for i in range(n):
        for j in range(n):
            solver.add_variable(f"x_{i}_{j}", lb=0, ub=1, vtype="B")

    solver.set_objective(cost.flatten(), sense="minimize")

    # Each row: exactly one assignment
    for i in range(n):
        row = np.zeros(n * n)
        for j in range(n):
            row[i * n + j] = 1.0
        solver.add_constraint(row.reshape(1, -1), np.array([1.0]), sense="==")

    # Each column: exactly one assignment
    for j in range(n):
        col = np.zeros(n * n)
        for i in range(n):
            col[i * n + j] = 1.0
        solver.add_constraint(col.reshape(1, -1), np.array([1.0]), sense="==")

    result = solver.solve(time_limit=30.0, mip_gap=1e-6)
    print(json.dumps(result, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    main()
```

---

## 6. MILP: General Integer

**Problem**: 10 integer variables y0..y9 in [0,10], 5 constraints.
**Expected**: all variables are integers (fractional part < 1e-4)

```python
solver = MILPSolver()
n = 10
for i in range(n):
    solver.add_variable(f"y{i}", lb=0, ub=10, vtype="I")

rng = np.random.default_rng(99)
c = rng.uniform(1, 5, n)
solver.set_objective(c, sense="minimize")
A = rng.uniform(0, 1, (5, n))
b = rng.uniform(10, 30, 5)
solver.add_constraint(A, b)

result = solver.solve(time_limit=60.0)
```

---

## 7. VRP: Capacitated VRP

**Problem**: 5 customers + 1 depot, 2 vehicles, capacity=15
**Expected**: total_cost > 0, all customers visited

```python
#!/usr/bin/env python3
import sys, os, json, numpy as np

CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import VRPSolver

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

def main():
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
    print(json.dumps(result, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    main()
```

---

## 8. TSP: Single Vehicle

**Problem**: 4-city TSP, find optimal tour.
**Expected**: total_cost <= 80, tour visits all cities

```python
costs = np.array([
    [ 0, 10, 15, 20],
    [10,  0, 35, 25],
    [15, 35,  0, 30],
    [20, 25, 30,  0],
], dtype=float)

solver = VRPSolver(n_locations=4, n_vehicles=1)
solver.set_cost_matrix(costs)
result = solver.solve(max_runtime=30.0)
# Expected: total_cost <= 80, routes[0] covers {1, 2, 3}
```

---

## 9. VRPTW: VRP with Time Windows

**Problem**: VRP with time windows and service times.
**Expected**: all time windows satisfied

```python
costs = np.array([
    [ 0, 10, 15, 20],
    [10,  0, 18, 25],
    [15, 18,  0, 22],
    [20, 25, 22,  0],
], dtype=float)
demands = np.array([0.0, 3.0, 5.0, 4.0])
capacities = np.array([20.0])
time_windows = np.array([
    [0,  100],   # depot
    [5,   30],   # c1
    [15,  50],   # c2
    [25,  60],   # c3
], dtype=float)
service_times = np.array([0.0, 5.0, 5.0, 5.0])

solver = VRPSolver(n_locations=4, n_vehicles=1)
solver.set_cost_matrix(costs)
solver.set_demands(demands)
solver.set_capacities(capacities)
solver.set_time_windows(time_windows)
solver.set_service_times(service_times)

result = solver.solve(max_runtime=30.0)
```

---

## 10. Large-scale LP

**Problem**: 1000 variables, 500 constraints, guaranteed feasible.

```python
n, m = 1000, 500
rng = np.random.default_rng(7)

c  = rng.uniform(-1, 1, n)
A  = rng.uniform(0, 1, (m, n))
x0 = rng.uniform(0, 1, n)
b  = A @ x0 + rng.uniform(0.5, 2.0, m)  # b > A*x0 ensures feasibility

solver = LPSolver(sense="minimize")
for i in range(n):
    solver.add_variable(f"x{i}", lb=0)
solver.set_objective(c)
solver.add_constraint(A, b)

result = solver.solve(time_limit=300.0)
```

**Pitfall**: For large problems, use a longer time_limit. GPU acceleration provides significant speedup at n > 1000.
