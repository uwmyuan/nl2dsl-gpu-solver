---
name: nl2dsl-gpu-solver
description: >-
  This skill implements a closed-loop natural-language-to-DSL workflow for
  GPU-accelerated optimization problem solving. It should be used when users
  describe optimization problems in natural language (e.g., "minimize cost
  subject to...", "solve a vehicle routing problem with 5 trucks", "find the
  optimal production plan") and want them solved using the cuopt_solver.py API
  with GPU acceleration. The skill handles problem type identification (LP,
  MILP, VRP, TSP), code generation, Docker/local execution, error-driven
  refinement (max 3 iterations), and natural language result reporting.
agent_created: true
---

# NL2DSL GPU Solver

## Overview

This skill translates natural language optimization problem descriptions into executable Python solver scripts using the `cuopt_solver.py` API, runs them on GPU (Docker) or CPU (fallback), evaluates results, autonomously refines on errors, and reports results in natural language. The closed-loop workflow is: Input -> Generate DSL Code -> Compile/Run -> Evaluate -> Refine -> Report.

## Trigger Conditions

Trigger this skill when the user describes an optimization problem in natural language. Common signals:

- "minimize" / "maximize" / "optimize" / "objective"
- "subject to" / "constraints" / "bounded by"
- "linear programming" / "LP" / "MILP" / "integer programming"
- "routing" / "vehicle" / "VRP" / "TSP" / "delivery" / "fleet" / "depot"
- "knapsack" / "backpack" / "assignment" / "scheduling"
- "solver" / "optimal solution" / "feasibility"

Do NOT trigger for: pure math homework, symbolic algebra, non-optimization coding tasks, or when the user explicitly asks for a different approach.

## Critical Rule

Never invent constraints, variables, or coefficients not present in the user's problem description. If information is missing, ask the user before proceeding. All problem elements must be traceable to the user's original description.

---

## Phase 0: Environment Detection

1. Run `scripts/validate_dsl.py --check-env` to detect available execution backends.
2. The script checks (in priority order):
   - Docker availability + `nvidia/cuopt:25.5.0-cuda12.8-py312` image presence
   - Local cuOpt installation (`from cuopt.linear_programming import problem`)
   - Local PyTorch + CUDA (`torch.cuda.is_available()`)
   - Local scipy (`from scipy.optimize import linprog`)
3. Record the detected backend as `EXECUTION_MODE` (one of: `docker-gpu`, `local-gpu`, `local-cpu`).
4. Print a status table to the user:

| Component | Status |
|-----------|--------|
| Docker GPU | OK / Not available |
| cuOpt (local) | OK / Not available |
| PyTorch GPU | OK / Not available |
| scipy CPU | OK / Not available |
| Selected backend | docker-gpu / local-gpu / local-cpu |

---

## Phase 1: Intent Parsing

1. Read the user's natural language problem description.
2. Identify the **problem type** using this decision table:

| Signal in NL | Problem Type | Solver Class |
|-------------|-------------|--------------|
| "minimize/maximize ... subject to", continuous variables, linear constraints | LP | `LPSolver` |
| "binary", "integer", "0/1", "yes/no decision", "select items" | MILP | `MILPSolver` |
| "routing", "vehicle", "delivery", "fleet", "depot", "capacity" | VRP | `VRPSolver` |
| "traveling salesman", "TSP", "tour", "visit all cities" | TSP | `VRPSolver` (n_vehicles=1) |
| "knapsack", "backpack", "items with weight and value" | Knapsack | `MILPSolver` (binary vars) |
| "assignment", "assign N to M", "matching" | Assignment | `MILPSolver` (binary vars) |

3. Extract and structure these components into a JSON specification:
   - `problem_type`: "LP" | "MILP" | "VRP" | "TSP" | "Knapsack" | "Assignment"
   - `sense`: "minimize" | "maximize"
   - `variables`: list of {name, lb, ub, vtype} (for LP/MILP)
   - `objective_coefficients`: list of floats (for LP/MILP)
   - `constraints`: list of {coefficients, rhs, sense} (for LP/MILP)
   - `locations`: int (for VRP/TSP)
   - `vehicles`: int (for VRP)
   - `cost_matrix`: 2D array (for VRP/TSP)
   - `demands`, `capacities`, `time_windows`, `service_times`: optional VRP data

4. If information is missing, ask the user before proceeding.
5. Present the parsed specification to the user for confirmation before code generation.

---

## Phase 2: Code Generation (NL2DSL)

1. Load the appropriate template from `references/problem_templates.md`.
2. Load `references/cuopt_api_reference.md` for exact API signatures.
3. Generate a complete, self-contained Python script that:
   - Imports `numpy` and the correct solver class from `cuopt_solver`
   - Sets up `sys.path` to include the `ormdsl-cuopt/src` directory
   - Defines all variables with correct names, bounds, and vtypes
   - Sets the objective function with correct coefficients and sense
   - Adds all constraints with correct matrices, RHS, and sense operators
   - Calls `solver.solve()` with an appropriate time_limit
   - Converts numpy types to Python native types before JSON output
   - Prints the result as JSON to stdout
   - Includes a `if __name__ == "__main__":` guard

4. The generated script MUST print results in this JSON format (LP/MILP):
   ```json
   {
     "status": "optimal",
     "objective": 8.0,
     "solution": [2.0, 2.0],
     "variables": {"x0": 2.0, "x1": 2.0},
     "iterations": 5,
     "_backend": "cuopt-gpu"
   }
   ```

5. For VRP/TSP, the JSON format is:
   ```json
   {
     "status": "feasible",
     "total_cost": 80.0,
     "num_routes": 1,
     "routes": [[1, 3, 2]],
     "route_costs": [80.0],
     "_backend": "cuopt-gpu"
   }
   ```

6. The generated script must include a numpy JSON encoder:
   ```python
   class NumpyEncoder(json.JSONEncoder):
       def default(self, obj):
           if isinstance(obj, np.ndarray):
               return obj.tolist()
           if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
               return obj.item()
           return super().default(obj)
   ```

7. Before execution, run `scripts/validate_dsl.py <script_path>` to catch common errors.
8. Write the generated script to a file in the working directory (e.g., `generated_solver.py`).

### Key API Patterns

**LP (minimize with >= constraint):**
```python
solver = LPSolver(sense="minimize")
solver.add_variable("x", lb=0)
solver.add_variable("y", lb=0)
solver.set_objective(np.array([1.0, 2.0]))
# x + y >= 4  ->  -(x+y) <= -4
solver.add_constraint(np.array([[-1.0, -1.0], [2.0, 1.0]]), np.array([-4.0, 10.0]))
result = solver.solve(time_limit=30.0)
```

**MILP (0-1 Knapsack):**
```python
solver = MILPSolver()
for i in range(n):
    solver.add_variable(f"x{i}", lb=0, ub=1, vtype="B")
solver.set_objective(-values, sense="minimize")  # max values -> min -values
solver.add_constraint(weights.reshape(1, -1), np.array([capacity]))
result = solver.solve(time_limit=30.0, mip_gap=1e-6)
```

**VRP (CVRP):**
```python
solver = VRPSolver(n_locations=6, n_vehicles=2)
solver.set_cost_matrix(costs)
solver.set_demands(demands)
solver.set_capacities(capacities)
result = solver.solve(max_runtime=30.0)
```

**Important**: cuOpt does NOT support true integer variables. When using `MILPSolver` with cuOpt backend, binary and integer variables are relaxed to continuous. The `_backend` field in the result indicates which backend was used.

---

## Phase 3: Execution

1. Run `scripts/run_solver.py <script_path> --mode <EXECUTION_MODE> --time-limit <seconds>`.
2. The runner handles:
   - **Docker GPU mode**: mounts the workspace at `/workspace`, runs inside `nvidia/cuopt:25.5.0-cuda12.8-py312` with `--gpus all`
   - **Local GPU mode**: runs directly with `python <script>` (cuOpt or PyTorch backend auto-selected by cuopt_solver.py)
   - **Local CPU mode**: runs directly with `python <script>` (scipy HiGHS fallback auto-selected)
3. Capture stdout (JSON result), stderr (error messages), exit code, and execution time.
4. If the process times out (exceeds time_limit + 30s grace), the runner kills it and reports a timeout.

### Docker Execution Details

The workspace mount maps:
```
C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt  ->  /workspace
```

Generated scripts must be placed inside this workspace directory for Docker execution. The Docker command:
```bash
docker run --rm --gpus all \
    -v "<workspace>:/workspace:rw" \
    -w /workspace \
    nvidia/cuopt:25.5.0-cuda12.8-py312 \
    python /workspace/<script_relative_path>
```

### Local Execution Details

Set `PYTHONPATH` to include both:
- `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src`
- `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt`

---

## Phase 4: Evaluation

1. Run `scripts/parse_result.py --stdout <captured_stdout> --stderr <captured_stderr> --exit-code <code>`.
2. The parser classifies the outcome:

| Category | Condition | Action |
|----------|-----------|--------|
| `success` | exit_code=0, valid JSON, status in {optimal, feasible, solved} | Proceed to Phase 6 |
| `success_suboptimal` | exit_code=0, status in {suboptimal, gap_exceeded} | Proceed to Phase 6 with warning |
| `model_infeasible` | exit_code=0, status="infeasible" | Proceed to Phase 6 (report infeasibility) |
| `model_unbounded` | exit_code=0, status="unbounded" | Proceed to Phase 6 (report unboundedness) |
| `syntax_error` | exit_code!=0, stderr contains SyntaxError/IndentationError | Phase 5: fix syntax |
| `import_error` | exit_code!=0, stderr contains ImportError/ModuleNotFoundError | Phase 5: fix imports |
| `api_error` | exit_code!=0, stderr contains AttributeError/TypeError | Phase 5: fix API usage |
| `dimension_mismatch` | exit_code!=0, stderr contains shape/size mismatch | Phase 5: fix dimensions |
| `timeout` | process killed or status="time_limit" | Phase 5: increase time_limit or simplify |
| `unknown_error` | exit_code!=0, unclassified error | Phase 5: analyze and fix |

3. Extract key metrics for reporting:
   - LP/MILP: objective value, solution vector, variable values, iterations/nodes, backend
   - VRP/TSP: total_cost, routes, route_costs, num_routes, backend

**Important**: `model_infeasible` and `model_unbounded` are valid results, NOT errors. Do not enter the refinement loop for these.

---

## Phase 5: Refinement Loop (max 3 iterations)

1. Enter this phase ONLY if Phase 4 classified the outcome as an error category (syntax_error, import_error, api_error, dimension_mismatch, timeout, unknown_error).
2. Set `iteration = 0`.
3. While `iteration < 3` and outcome is an error:
   a. Increment `iteration`.
   b. Load `references/error_catalog.md` and look up the error category.
   c. Apply the corresponding fix strategy.
   d. Regenerate the script with the fix applied.
   e. Run `scripts/validate_dsl.py` on the new script.
   f. If validation fails, fix validation errors and re-validate.
   g. Execute the script (Phase 3).
   h. Evaluate the new result (Phase 4).
   i. If outcome is success/infeasible/unbounded, break the loop.
4. If all 3 iterations fail, report the error history to the user and ask for guidance.
5. Log each iteration in a refinement table:

| Iteration | Error Category | Error Summary | Fix Applied | Outcome |
|-----------|---------------|---------------|-------------|---------|
| 1 | dimension_mismatch | A.shape=(2,3) vs c.shape=(4,) | Fixed c to length 3 | success |

### Context Accumulation

Each refinement iteration carries forward:
1. The original NL problem description
2. The parsed problem specification (JSON)
3. All previous script versions and their errors
4. The fix strategies applied in each iteration

This context is included in the regeneration prompt so the same mistake is not repeated.

### Common Fix Strategies

| Error Category | Fix Strategy |
|---------------|-------------|
| syntax_error | Re-generate with correct Python syntax. Use consistent 4-space indentation. Verify with `ast.parse`. |
| import_error | Fix import path. Use `from cuopt_solver import LPSolver` with `sys.path` including the ormdsl-cuopt src directory. If cuOpt not installed, switch to Docker GPU or ensure scipy is available. |
| api_error | Consult `references/cuopt_api_reference.md`. Common: `add_variable` (not `add_variables`), `lb`/`ub` (not `lower_bound`/`upper_bound`), `vtype` (not `var_type`). |
| dimension_mismatch | Count `add_variable` calls (N). Ensure `set_objective` array has length N. Ensure each `add_constraint` A matrix has N columns. Use `np.atleast_2d(A)` for single-constraint cases. |
| timeout | Increase `time_limit`. For LP, try PDLP (torch backend). For VRP, reduce problem size or increase `max_runtime`. |

---

## Phase 6: Natural Language Report

1. Load `references/nlg_patterns.md` for reporting templates.
2. Load `assets/result_report_template.md` as the output structure.
3. Generate a report in the user's language (English by default; switch to Chinese if the user communicated in Chinese).
4. The report must include:
   - **Problem Summary**: Restate the problem type and objective.
   - **Solution Status**: optimal / infeasible / unbounded / suboptimal / feasible.
   - **Objective Value**: The optimal (or best-found) objective value.
   - **Variable Values**: Table of variable names and their optimal values (for LP/MILP).
   - **Routes**: Visual representation of routes (for VRP/TSP).
   - **Backend Used**: Which backend was used (cuopt-gpu / torch-gpu / scipy-cpu).
   - **Execution Time**: Wall-clock time for solving.
   - **Interpretation**: What the numbers mean in the user's problem context.
   - **Recommendations**: Actionable insights.
5. Write the report to a new markdown file (never overwrite existing files). Use a timestamped filename: `solver_report_YYYYMMDD_HHMMSS.md`.
6. Present a summary to the user in the conversation.

### MILP Integer Relaxation Warning

When the result `_backend` is `cuopt-gpu` and the problem is MILP, add this warning:
"Note: cuOpt GPU backend uses LP relaxation for integer variables. Values may be fractional. For true integer solutions, the scipy CPU backend is used automatically when cuOpt is not available."

---

## Resource References

| Resource | When to Load |
|----------|-------------|
| `references/cuopt_api_reference.md` | Phase 2 (code generation) and Phase 5 (API error fixes) |
| `references/problem_templates.md` | Phase 2 (code generation) |
| `references/error_catalog.md` | Phase 5 (refinement loop) |
| `references/nlg_patterns.md` | Phase 6 (report generation) |
| `assets/example_lp.py` | Phase 2 for LP problems (reference) |
| `assets/example_vrp.py` | Phase 2 for VRP/TSP problems (reference) |
| `assets/result_report_template.md` | Phase 6 (report generation) |
| `scripts/run_solver.py` | Phase 3 (execution) |
| `scripts/parse_result.py` | Phase 4 (evaluation) |
| `scripts/validate_dsl.py` | Phase 0 (env detection), Phase 2 (pre-execution), Phase 5 (post-fix) |

### Key Source Files (DO NOT modify)

| File | Purpose |
|------|---------|
| `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\src\cuopt_solver.py` | Main solver API (LPSolver, MILPSolver, VRPSolver) |
| `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\docker-compose.yml` | Docker GPU test config |
| `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\Dockerfile` | Docker image definition |
| `C:\Users\admin\WorkBuddy\gpusolverdsl\ORMDSL\ormdsl-cuopt\tests\benchmark_test.py` | Test suite with known-solution verification |
