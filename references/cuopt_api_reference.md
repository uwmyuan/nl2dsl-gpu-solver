# cuopt_solver.py API Reference

Complete API documentation for the GPU-accelerated optimization solver wrapper at `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src\cuopt_solver.py`.

## Overview & Backend Selection

The solver uses a backend priority chain for automatic fallback:

```
cuOpt GPU  ->  PyTorch GPU (PDLP)  ->  PyTorch CPU  ->  scipy CPU (HiGHS)
```

### Utility Functions

```python
from cuopt_solver import get_backend, get_device

get_backend()  # Returns: "cuopt-gpu" | "torch-gpu<version>" | "torch-cpu" | "scipy-cpu"
get_device()   # Returns: "cuda:0" | "cpu"
```

---

## LPSolver Class

Linear Programming solver. Uses cuOpt GPU when available, falls back to scipy HiGHS.

### Constructor

```python
from cuopt_solver import LPSolver

solver = LPSolver(sense="minimize")
# sense: "minimize" (default) or "maximize"
```

### Methods

#### `add_variable(name, lb=0.0, ub=float('inf'), vtype="C") -> int`

Add a decision variable.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | str | required | Variable name |
| `lb` | float | 0.0 | Lower bound |
| `ub` | float | inf | Upper bound |
| `vtype` | str | "C" | Variable type: "C" (continuous), "B" (binary), "I" (integer) |

Returns: variable index (0-based).

#### `set_objective(coefficients, sense=None)`

Set the objective function coefficients.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `coefficients` | np.ndarray | required | Objective coefficients, length = n_variables |
| `sense` | str | None | Override sense: "minimize" or "maximize" |

#### `add_constraint(A, b, sense="<=", names=None)`

Add one or more constraints.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `A` | np.ndarray | required | Constraint matrix (n_constraints x n_variables) |
| `b` | np.ndarray | required | RHS vector (length = n_constraints) |
| `sense` | str | "<=" | Constraint sense: "<=", ">=", or "==" |
| `names` | list | None | Optional constraint names |

**Important**: For `>=` constraints, pass `sense=">="`. The API handles the negation internally.

#### `solve(time_limit=3600.0) -> dict`

Solve the LP and return results.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time_limit` | float | 3600.0 | Time limit in seconds |

Returns:
```python
{
    "status": "optimal",       # optimal | suboptimal | infeasible | unbounded | unknown
    "objective": 4.0,          # objective value
    "solution": np.array([...]),  # variable values
    "iterations": 5,           # solver iterations
    "variables": {"x": 4.0, "y": 0.0},  # named variable dict
    "_backend": "cuopt-gpu",   # backend used
}
```

### Example (minimize with >= constraint)

```python
import numpy as np
from cuopt_solver import LPSolver

solver = LPSolver(sense="minimize")
solver.add_variable("x", lb=0)
solver.add_variable("y", lb=0)
solver.set_objective(np.array([1.0, 2.0]))

# x + y >= 4  ->  -(x+y) <= -4  (or use sense=">=")
solver.add_constraint(
    np.array([[-1.0, -1.0], [2.0, 1.0]]),
    np.array([-4.0, 10.0])
)

result = solver.solve(time_limit=30.0)
# Expected: status=optimal, objective=4.0, x=4, y=0
```

### Example (maximize)

```python
solver = LPSolver(sense="maximize")
solver.add_variable("x", lb=0)
solver.add_variable("y", lb=0)
solver.set_objective(np.array([3.0, 2.0]))
solver.add_constraint(
    np.array([[1.0, 2.0], [2.0, 1.0]]),
    np.array([10.0, 8.0])
)
result = solver.solve(time_limit=30.0)
# Expected: status=optimal, objective=14.0, x=2, y=4
```

### Example (equality constraint)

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
# Expected: status=optimal, objective=5.0
```

---

## MILPSolver Class

Mixed-Integer Linear Programming solver. Uses cuOpt GPU (with LP relaxation) or scipy MILP.

**Important**: cuOpt does NOT support true integer variables. When using the cuOpt backend, binary and integer variables are relaxed to continuous. For true integer solutions, the scipy backend is used automatically when cuOpt is not available.

### Constructor

```python
from cuopt_solver import MILPSolver

solver = MILPSolver()
```

### Methods

Same as LPSolver, plus:

#### `solve(time_limit=3600.0, mip_gap=1e-4) -> dict`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time_limit` | float | 3600.0 | Time limit in seconds |
| `mip_gap` | float | 1e-4 | MIP gap tolerance |

Returns (adds `nodes` and `mip_gap` to LP result):
```python
{
    "status": "optimal",
    "objective": 220.0,
    "solution": np.array([...]),
    "iterations": 10,
    "nodes": 5,
    "mip_gap": 0.0,
    "variables": {"x0": 0.0, "x1": 1.0, "x2": 1.0, ...},
    "_backend": "scipy-cpu",
}
```

### Example (0-1 Knapsack)

```python
import numpy as np
from cuopt_solver import MILPSolver

values   = np.array([60.0, 100.0, 120.0, 80.0, 50.0])
weights  = np.array([10.0,  20.0,  30.0, 40.0, 50.0])
capacity = 50.0
n = len(values)

solver = MILPSolver()
for i in range(n):
    solver.add_variable(f"x{i}", lb=0, ub=1, vtype="B")

# Maximize values -> Minimize -values
solver.set_objective(-values, sense="minimize")
solver.add_constraint(
    weights.reshape(1, -1),
    np.array([capacity])
)

result = solver.solve(time_limit=30.0, mip_gap=1e-6)
# Expected: status=optimal, objective=-220.0 (i.e., max value=220)
# Selected: x1=1, x2=1 (items 1 and 2)
```

### Example (Assignment Problem)

```python
cost = np.array([[9, 2, 7], [3, 6, 3], [5, 8, 1]], dtype=np.float64)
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
# Expected: status=optimal, objective=6.0
```

---

## VRPSolver Class

Vehicle Routing Problem solver. Uses cuOpt GPU routing when available, falls back to greedy CPU heuristic.

Node 0 is always the depot. Customers are nodes 1 through n_locations-1.

### Constructor

```python
from cuopt_solver import VRPSolver

solver = VRPSolver(n_locations=6, n_vehicles=2)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `n_locations` | int | Total nodes including depot (depot = node 0) |
| `n_vehicles` | int | Number of vehicles |

### Methods

#### `set_cost_matrix(costs)`

Set the travel cost matrix.

| Parameter | Type | Description |
|-----------|------|-------------|
| `costs` | np.ndarray | NxN matrix where N = n_locations. costs[i][j] = cost from node i to node j. |

#### `set_demands(demands)`

Set customer demands.

| Parameter | Type | Description |
|-----------|------|-------------|
| `demands` | np.ndarray | Length N array. demands[0] = 0 (depot has no demand). |

#### `set_capacities(capacities)`

Set vehicle capacities.

| Parameter | Type | Description |
|-----------|------|-------------|
| `capacities` | np.ndarray | Length n_vehicles array. |

#### `set_time_windows(windows)`

Set time windows for each location.

| Parameter | Type | Description |
|-----------|------|-------------|
| `windows` | np.ndarray | Nx2 array. windows[i] = [start, end] for node i. |

#### `set_service_times(service_times)`

Set service times for each location.

| Parameter | Type | Description |
|-----------|------|-------------|
| `service_times` | np.ndarray | Length N array. service_times[0] = 0 (depot). |

#### `solve(max_runtime=30.0, n_climbers=None) -> dict`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_runtime` | float | 30.0 | Maximum runtime in seconds |
| `n_climbers` | int | None | Number of climbers (cuOpt specific) |

Returns:
```python
{
    "status": "feasible",      # optimal | feasible | solved
    "total_cost": 80.0,        # total route cost
    "num_routes": 1,           # number of routes used
    "routes": [[1, 3, 2]],     # list of routes (each route is a list of customer nodes)
    "route_costs": [80.0],     # cost per route
    "_backend": "cuopt-gpu",   # backend used
}
```

### Example (CVRP)

```python
import numpy as np
from cuopt_solver import VRPSolver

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
# Expected: status=feasible, total_cost>0, num_routes>0
```

### Example (TSP - single vehicle)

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
# Expected: status=feasible, total_cost<=80, routes cover customers 1,2,3
```

---

## cuOpt Direct API (Docker GPU only)

When running inside Docker with `nvidia/cuopt:25.5.0-cuda12.8-py312`, the direct cuOpt API is available.

### LP Direct API

```python
from cuopt.linear_programming import DataModel, Solve, SolverSettings

data = DataModel(n_vars, n_constraints)

# Set variable bounds
for i in range(n_vars):
    data.set_variable_lower_bound(i, lb)
    data.set_variable_upper_bound(i, ub)

# Set objective
for i in range(n_vars):
    data.set_objective_coefficient(i, c[i])

# Set constraints in CSR format
data.set_csr_constraint_matrix(A_values, A_indices, A_offsets)

# Set constraint bounds
for i in range(n_constraints):
    if sense == "==":
        data.set_constraint_lower_bound(i, b[i])
        data.set_constraint_upper_bound(i, b[i])
    elif sense == "<=":
        data.set_constraint_upper_bound(i, b[i])
    elif sense == ">=":
        data.set_constraint_lower_bound(i, b[i])

settings = SolverSettings()
settings.set_time_limit(time_limit)

result = Solve(data, settings)
status = result.get_status()
objective = result.get_objective_value()
solution = result.get_solution()
```

### CSR Format

- `A_values`: flat array of non-zero coefficient values
- `A_indices`: column index for each non-zero value
- `A_offsets`: row offsets, length = n_constraints + 1
  - `A_offsets[0] = 0`
  - `A_offsets[i]` = index of first non-zero in row i
  - `A_offsets[-1] = len(A_values)`

### Status Mapping (cuOpt 25.5.0)

| cuOpt Status | Mapped Status |
|-------------|---------------|
| Optimal | optimal |
| Suboptimal | suboptimal (LP) / gap_exceeded (MILP) |
| PrimalInfeasible | infeasible |
| DualInfeasible | unbounded |
| TimeLimit | time_limit |

---

## Constraint Sense Handling

The API accepts three sense values:
- `"<="` (default): A*x <= b
- `">="`: A*x >= b (internally converted to -A*x <= -b)
- `"=="`: A*x == b

For LP with mixed constraint types, use separate `add_constraint` calls:
```python
# <= constraints
solver.add_constraint(A_leq, b_leq, sense="<=")
# >= constraints
solver.add_constraint(A_geq, b_geq, sense=">=")
# == constraints
solver.add_constraint(A_eq, b_eq, sense="==")
```
