# Error Catalog

Catalog of common errors in generated DSL scripts and their fix strategies.

## Table of Contents

1. [Syntax Errors](#1-syntax-errors)
2. [Import Errors](#2-import-errors)
3. [API Usage Errors](#3-api-usage-errors)
4. [Dimension Mismatch Errors](#4-dimension-mismatch-errors)
5. [Constraint Sense Errors](#5-constraint-sense-errors)
6. [Infeasible Model (valid result)](#6-infeasible-model-valid-result)
7. [Unbounded Model (valid result)](#7-unbounded-model-valid-result)
8. [Timeout](#8-timeout)
9. [CSR Format Errors](#9-csr-format-errors)
10. [MILP Integer Relaxation](#10-milp-integer-relaxation)
11. [JSON Serialization Errors](#11-json-serialization-errors)

---

## 1. Syntax Errors

**Detection**: stderr contains `SyntaxError`, `IndentationError`, `TabError`

### Common Causes

| Cause | Example | Fix |
|-------|---------|-----|
| Mixed tabs and spaces | `TabError: inconsistent use of tabs and spaces` | Use consistent 4-space indentation |
| Missing colon | `SyntaxError: invalid syntax` after `if`/`for`/`def` | Add `:` at end of statement |
| Unmatched brackets | `SyntaxError: unexpected EOF` | Count opening/closing brackets |
| Unclosed string | `SyntaxError: EOL while scanning string literal` | Close all string quotes |
| Incorrect indentation | `IndentationError: unexpected indent` | Match indentation level |

### Fix Strategy

Re-generate the entire script with correct Python syntax. Use consistent 4-space indentation throughout. Verify with `ast.parse` before execution.

---

## 2. Import Errors

**Detection**: stderr contains `ImportError`, `ModuleNotFoundError`

### Common Causes

| Error Message | Cause | Fix |
|--------------|-------|-----|
| `No module named 'cuopt_solver'` | sys.path not set up | Add `sys.path.insert(0, r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src")` |
| `No module named 'cuopt'` | cuOpt not installed | Use Docker GPU mode or ensure scipy is available |
| `No module named 'scipy'` | scipy not installed | `pip install scipy` |
| `No module named 'numpy'` | numpy not installed | `pip install numpy` |
| `No module named 'torch'` | PyTorch not installed | Optional; scipy fallback works without it |

### Correct Import Pattern

```python
import sys, os
CUOPT_SRC = r"C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src"
if CUOPT_SRC not in sys.path:
    sys.path.insert(0, CUOPT_SRC)

from cuopt_solver import LPSolver  # NOT "from src.cuopt_solver import ..."
```

### Fix Strategy

1. Check if `sys.path` includes the ormdsl-cuopt src directory.
2. If using `from src.cuopt_solver import ...`, change to `from cuopt_solver import ...`.
3. If cuOpt is not installed locally, switch to Docker GPU mode.

---

## 3. API Usage Errors

**Detection**: stderr contains `AttributeError`, `TypeError` on solver methods

### Common API Mistakes

| Wrong | Correct | Description |
|-------|---------|-------------|
| `add_variables(...)` | `add_variable(...)` | Method is singular |
| `lower_bound=0` | `lb=0` | Parameter is `lb`, not `lower_bound` |
| `upper_bound=1` | `ub=1` | Parameter is `ub`, not `upper_bound` |
| `var_type="B"` | `vtype="B"` | Parameter is `vtype`, not `var_type` |
| `set_objective(c, "min")` | `set_objective(c, sense="minimize")` | Sense must be "minimize" or "maximize" |
| `solve(timeout=30)` | `solve(time_limit=30.0)` | Parameter is `time_limit`, not `timeout` |
| `solver.constraints.add(...)` | `solver.add_constraint(...)` | Use top-level method |
| `RoutingSolver()` | `VRPSolver(n_locations, n_vehicles)` | Class name is `VRPSolver` |

### Fix Strategy

Consult `references/cuopt_api_reference.md` for exact method signatures. Verify parameter names against the API documentation.

---

## 4. Dimension Mismatch Errors

**Detection**: stderr contains `shape`, `size`, `dimension`, `broadcast`, `IndexError`

### Common Causes

| Error | Cause | Fix |
|-------|-------|-----|
| `shapes (2,3) and (4,) not aligned` | Objective coefficients length != number of variables | Ensure `len(c) == n_variables` |
| `shapes (3,2) and (3,) not aligned` | A matrix columns != b vector length | Ensure `A.shape[0] == len(b)` and `A.shape[1] == n_variables` |
| `IndexError: index out of range` | Array access beyond bounds | Check array shapes before indexing |
| Single constraint not 2D | `A` is 1D when API expects 2D | Use `A.reshape(1, -1)` or `np.atleast_2d(A)` |

### Dimension Checklist

Before running, verify:
1. `len(objective_coefficients) == n_variables` (count of `add_variable` calls)
2. `A.shape[1] == n_variables` for each `add_constraint`
3. `A.shape[0] == len(b)` for each `add_constraint`
4. For VRP: `cost_matrix.shape == (n_locations, n_locations)`
5. For VRP: `len(demands) == n_locations`
6. For VRP: `len(capacities) == n_vehicles`

### Fix Strategy

Count the number of `add_variable` calls (N). Ensure `set_objective` array has length N. Ensure each `add_constraint` A matrix has N columns. Use `np.atleast_2d(A)` for single-constraint cases.

---

## 5. Constraint Sense Errors

**Detection**: stderr contains `KeyError` with sense value, or `ValueError` with invalid sense

### Valid Sense Values

| Context | Valid Values |
|---------|-------------|
| `add_constraint(sense=...)` | `"<="`, `">="`, `"=="` |
| `LPSolver(sense=...)` | `"minimize"`, `"maximize"` |
| `set_objective(sense=...)` | `"minimize"`, `"maximize"` |

### Common Mistakes

| Wrong | Correct |
|-------|---------|
| `sense="<"` | `sense="<="` |
| `sense=">"` | `sense=">="` |
| `sense="="` | `sense="=="` |
| `sense="leq"` | `sense="<="` |
| `sense="geq"` | `sense=">="` |
| `sense="eq"` | `sense="=="` |
| `sense="less_equal"` | `sense="<="` |
| `sense="min"` | `sense="minimize"` |
| `sense="max"` | `sense="maximize"` |

### Fix Strategy

Ensure sense strings are exactly as specified above. The API does string comparison, not fuzzy matching.

---

## 6. Infeasible Model (valid result)

**Detection**: exit_code=0, status="infeasible"

This is NOT an error. It is a valid solver result indicating the constraints are contradictory.

### Common Causes

- `x >= 5` AND `x <= 3` (contradictory bounds)
- Resource demands exceed total capacity
- Assignment constraints that cannot all be satisfied

### Action

Report to user. Suggest:
1. Relaxing constraints (increase RHS of <= or decrease RHS of >=)
2. Removing conflicting constraints
3. Adding more variables or resources

---

## 7. Unbounded Model (valid result)

**Detection**: exit_code=0, status="unbounded"

This is NOT an error. It means the objective can improve without limit.

### Common Causes

- Missing variable upper bounds in a maximization problem
- Missing constraints that would bound the objective
- Incorrect objective direction (minimizing when should maximize)

### Action

Report to user. Suggest:
1. Adding upper bounds to variables
2. Adding capacity or resource constraints
3. Checking if the objective direction is correct

---

## 8. Timeout

**Detection**: process killed, or status="time_limit"

### Common Causes

- Problem too large for the given time_limit
- Solver stuck in a difficult region
- VRP with too many locations for the runtime

### Fix Strategy

| Problem Type | Fix |
|-------------|-----|
| LP | Increase `time_limit`. For n > 1000, GPU provides significant speedup. |
| MILP | Increase `time_limit` and/or relax `mip_gap` tolerance |
| VRP | Increase `max_runtime`. Reduce `n_locations` if possible. |
| Large LP | Use Docker GPU mode for cuOpt acceleration |

---

## 9. CSR Format Errors

**Detection**: Only when using cuOpt direct API (Docker GPU mode)

### CSR Format Requirements

- `A_offsets[0]` must be 0
- `A_offsets[-1]` must equal `len(A_values)`
- `A_offsets` length must be `n_constraints + 1`
- `A_offsets[i]` = index of first non-zero element in row i

### Example

For constraint matrix:
```
Row 0: [1, 0, 3]  ->  non-zeros at columns 0, 2
Row 1: [0, 2, 0]  ->  non-zero at column 1
```

Correct CSR:
```python
A_values  = [1, 3, 2]       # non-zero values
A_indices = [0, 2, 1]       # column indices
A_offsets = [0, 2, 3]       # row offsets (length = n_rows + 1 = 3)
```

### Common Mistake

Adding `A_offsets` entries per element instead of per row. Each row contributes exactly one entry to `A_offsets`.

---

## 10. MILP Integer Relaxation

**Issue**: cuOpt GPU backend does not support true integer variables.

When `MILPSolver` uses the cuOpt backend:
- Binary variables (vtype="B") are relaxed to [0, 1] continuous
- Integer variables (vtype="I") are relaxed to continuous

### Detection

Check the `_backend` field in the result:
- `"cuopt-gpu"`: LP relaxation used (values may be fractional)
- `"scipy-cpu"`: True integer solving (values are integers)

### Handling

1. If `_backend == "cuopt-gpu"` and problem is MILP, add a warning in the report.
2. If true integer solutions are required, ensure scipy is available (it provides the MILP backend).
3. The solver auto-selects scipy when cuOpt is not available.

---

## 11. JSON Serialization Errors

**Detection**: stderr contains `TypeError: Object of type ... is not JSON serializable`

### Cause

`json.dumps` cannot serialize numpy types: `np.float64`, `np.int64`, `np.ndarray`.

### Fix

Always include a numpy-aware JSON encoder in generated scripts:

```python
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
            return obj.item()
        return super().default(obj)

# Usage:
print(json.dumps(result, indent=2, cls=NumpyEncoder))
```

Or convert manually before serialization:
```python
result["solution"] = result["solution"].tolist()
```
