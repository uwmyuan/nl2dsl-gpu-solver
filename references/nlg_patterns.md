# Natural Language Generation Patterns

Templates for translating solver results into natural language explanations.

## Table of Contents

1. [Status Interpretation](#1-status-interpretation)
2. [Variable Value Presentation](#2-variable-value-presentation)
3. [VRP Route Presentation](#3-vrp-route-presentation)
4. [Recommendation Patterns](#4-recommendation-patterns)
5. [Backend Explanation](#5-backend-explanation)
6. [Bilingual Support](#6-bilingual-support)

---

## 1. Status Interpretation

### English

| Status | Pattern |
|--------|---------|
| optimal | "The solver found an optimal solution with objective value {obj}." |
| suboptimal | "The solver found a feasible solution, but it may not be optimal. Objective value: {obj}." |
| infeasible | "The problem is infeasible. The constraints cannot all be satisfied simultaneously." |
| unbounded | "The problem is unbounded. The objective can be improved without limit. Consider adding bounds or constraints." |
| gap_exceeded | "The solver stopped before proving optimality. Best solution found: {obj}. MIP gap: {gap}." |
| feasible | "The solver found a feasible solution with total cost {cost}." |
| time_limit | "The solver reached the time limit. Best solution found: {obj}." |

### Chinese

| Status | Pattern |
|--------|---------|
| optimal | "求解器找到最优解，目标值为 {obj}。" |
| suboptimal | "求解器找到可行解，但可能非最优。目标值：{obj}。" |
| infeasible | "问题不可行。约束条件无法同时满足。" |
| unbounded | "问题无界。目标值可以无限优化。请考虑添加变量边界或约束条件。" |
| gap_exceeded | "求解器未证明最优性即停止。当前最优解：{obj}。MIP间隙：{gap}。" |
| feasible | "求解器找到可行解，总成本为 {cost}。" |
| time_limit | "求解器达到时间限制。当前最优解：{obj}。" |

---

## 2. Variable Value Presentation

### LP Variables

**English:**
```
| Variable | Value |
|----------|-------|
| x        | 2.000 |
| y        | 4.000 |
```

**Chinese:**
```
| 变量 | 值 |
|------|-----|
| x    | 2.000 |
| y    | 4.000 |
```

### MILP Binary Variables

**English:**
"Selected items: {list of variables with value > 0.5}. Not selected: {list of variables with value < 0.5}."

**Chinese:**
"已选项目：{value > 0.5 的变量列表}。未选项目：{value < 0.5 的变量列表}。"

### MILP Integer Variables

Round to nearest integer and present as table:
```
| Variable | Value |
|----------|-------|
| y0       | 3     |
| y1       | 7     |
```

---

## 3. VRP Route Presentation

### Route Format

**English:**
"Vehicle {n}: Depot -> Customer {c1} -> Customer {c2} -> ... -> Depot (cost: {cost})"

**Chinese:**
"车辆 {n}：仓库 -> 客户 {c1} -> 客户 {c2} -> ... -> 仓库（成本：{cost}）"

### Summary

**English:**
"Total cost: {total_cost}. Number of routes: {n}. Backend: {backend}."

**Chinese:**
"总成本：{total_cost}。路径数：{n}。后端：{backend}。"

### Full Route Table

```
| Vehicle | Route | Cost |
|---------|-------|------|
| 1 | Depot -> Customer 3 -> Customer 1 -> Depot | 35.0 |
| 2 | Depot -> Customer 2 -> Customer 4 -> Customer 5 -> Depot | 48.0 |
```

---

## 4. Recommendation Patterns

### Infeasible Model

**English:**
"To make the problem feasible, consider:
1. Relaxing constraint {X} (e.g., increasing the RHS)
2. Removing conflicting constraint {Y}
3. Adding more variables or resources to satisfy all constraints"

**Chinese:**
"为使问题可行，建议：
1. 放松约束 {X}（例如增大右端项）
2. 移除冲突约束 {Y}
3. 增加变量或资源以满足所有约束"

### Unbounded Model

**English:**
"To bound the problem, consider:
1. Adding upper bounds to variables
2. Adding a capacity or resource constraint
3. Checking if the objective direction (minimize/maximize) is correct"

**Chinese:**
"为使问题有界，建议：
1. 为变量添加上界
2. 添加容量或资源约束
3. 检查目标方向（最小化/最大化）是否正确"

### Suboptimal / Gap Exceeded

**English:**
"The solution quality can be improved by:
1. Increasing the time limit
2. Tightening the MIP gap tolerance
3. Using GPU acceleration (Docker mode with cuOpt)"

**Chinese:**
"解的质量可以通过以下方式提升：
1. 增加时间限制
2. 收紧MIP间隙容差
3. 使用GPU加速（Docker模式cuOpt）"

### MILP Integer Relaxation Warning

**English:**
"Note: The cuOpt GPU backend uses LP relaxation for integer variables. Solution values may be fractional. For true integer solutions, the scipy CPU backend is used automatically when cuOpt is not available."

**Chinese:**
"注意：cuOpt GPU后端对整数变量使用LP松弛。解的值可能为小数。当cuOpt不可用时，系统自动使用scipy CPU后端获取真正整数解。"

---

## 5. Backend Explanation

| Backend | English | Chinese |
|---------|---------|---------|
| cuopt-gpu | "Solved on NVIDIA GPU using cuOpt" | "使用cuOpt在NVIDIA GPU上求解" |
| torch-gpu | "Solved on GPU using PyTorch PDLP solver" | "使用PyTorch PDLP在GPU上求解" |
| torch-cpu | "Solved on CPU using PyTorch" | "使用PyTorch在CPU上求解" |
| scipy-cpu | "Solved on CPU using scipy HiGHS" | "使用scipy HiGHS在CPU上求解" |

### Performance Context

For LP problems, mention the performance crossover point:
- n <= 500: CPU (scipy HiGHS) is typically faster due to lower overhead
- n > 1000: GPU (cuOpt) provides significant speedup (3-5x at n=2000, 5x+ at n=5000)
- GPU fixed overhead: ~9-10ms (data transfer + CUDA initialization)

**English:**
"Problem size: {n} variables. {backend_note}. Solve time: {elapsed}s."

**Chinese:**
"问题规模：{n} 个变量。{backend_note}。求解时间：{elapsed}秒。"

---

## 6. Bilingual Support

### Language Selection

- If the user's input is in Chinese: generate all explanations in Chinese
- If the user's input is in English: generate all explanations in English
- If ambiguous: default to English, ask user for preference

### Technical Terms

Keep these terms in English in both languages:
- LP, MILP, VRP, TSP
- cuOpt, scipy, HiGHS, PDLP
- GPU, CPU, CUDA
- CSR, JSON

### Number Formatting

- Use `.` as decimal separator in both languages
- Format objective values with 4-6 significant digits
- Format execution times with 4 decimal places for small values, 2 for large
