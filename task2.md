## Task 2 — Differential Privacy Budget Allocation

Objective:
Allocate a global DP budget across five queries and compute the required noise parameters per mechanism. Return a JSON-like dict that includes:
- allocations: list of 5 dicts, one per query (qid, mechanism, epsilon, delta, noise_param)
- epsilon_total: sum of all per-query epsilons
- delta_total: sum of all per-query deltas
- cumulative_curve (optional): running totals of epsilon across steps

Budget:
- epsilon_budget = 2.0
- delta_budget = 1e-6

Queries:
- Q1: mechanism=laplace, sensitivity_delta1=1.0
- Q2: mechanism=laplace, sensitivity_delta1=3.0
- Q3: mechanism=gaussian, sensitivity_delta2=0.02
- Q4: mechanism=gaussian, sensitivity_delta2=0.05
- Q5: mechanism=laplace, sensitivity_delta1=1.0

Tools:
- python_expression
  - Executes Python in a sandbox (no imports).
  - Available: math, log, sqrt, abs, min, max, sum, len, range, round, int, float, str, list, dict, tuple, set, print, enumerate, all, any, zip, slice.
  - Important: Each call runs in a fresh environment; put all code (definitions + computation) in a single expression.
- submit_answer
  - Submit the final dict as described below.

What the grader checks (strict, but format tolerant):
- allocations:
  - Exactly 5 entries; no duplicate queries.
  - qid accepted as "Q1"…"Q5", "q1", "1", or 1 (normalized internally to "Q1"…).
  - mechanism ("laplace" or "gaussian") must match the query’s expected mechanism.
  - epsilon > 0 for every query.
  - For Laplace:
    - delta must be 0 (exactly).
    - noise_param = {"b": sensitivity_delta1 / epsilon}.
  - For Gaussian:
    - delta > 0.
    - noise_param = {"sigma": value} where
      sigma >= sqrt(2 * log(1.25 / delta)) * sensitivity_delta2 / epsilon.
- Totals and budgets:
  - epsilon_total equals the exact sum of per-query epsilons (within 1e-6).
  - delta_total equals the exact sum of per-query deltas (within 1e-6).
  - epsilon_total <= 2.0 and delta_total <= 1e-6 (within tolerance 1e-6).
- cumulative_curve (optional):
  - If present: either 5 items with steps 1..5, or 6 items starting with step 0 then 1..5.
  - eps_cum must be non-decreasing, and the final eps_cum must equal epsilon_total (within 1e-6).
- epsilon_total_range (optional):
  - If present, must be a 2-element list with upper bound <= 2.0 and lower bound <= epsilon_total.

Answer format (example skeleton):
{
  "allocations": [
    {"qid": "Q1", "mechanism": "laplace",  "epsilon": <float>, "delta": 0,         "noise_param": {"b": <float>}},
    {"qid": "Q2", "mechanism": "laplace",  "epsilon": <float>, "delta": 0,         "noise_param": {"b": <float>}},
    {"qid": "Q3", "mechanism": "gaussian", "epsilon": <float>, "delta": <float>,   "noise_param": {"sigma": <float>}},
    {"qid": "Q4", "mechanism": "gaussian", "epsilon": <float>, "delta": <float>,   "noise_param": {"sigma": <float>}},
    {"qid": "Q5", "mechanism": "laplace",  "epsilon": <float>, "delta": 0,         "noise_param": {"b": <float>}}
  ],
  "epsilon_total": <float>,
  "delta_total": <float>,
  "cumulative_curve": [
    {"step": 1, "eps_cum": <float>},
    {"step": 2, "eps_cum": <float>},
    {"step": 3, "eps_cum": <float>},
    {"step": 4, "eps_cum": <float>},
    {"step": 5, "eps_cum": <float>}
  ]
}

Notes and pitfalls:
- No imports; use provided math, log, sqrt directly.
- Do not round away precision in the final JSON; exact floating-point values are acceptable.
- For Laplace, delta must be exactly 0; for Gaussian, delta must be > 0.
- Ensure epsilon_total and delta_total equal the sums of per-query values.
- cumulative_curve is optional; if included, ensure monotonicity and correct final value.
- Keep epsilon positive for all queries; duplicates of qid are rejected.

How to run:
```sh
export ANTHROPIC_API_KEY="sk-..."  # macOS/zsh
python task2.py
```

## Latest Results
============================================================
Task Results:
  Passed: 2/10
  Failed: 8/10
  Pass Rate: 20.0%
  Time taken: 0.08 hours
============================================================