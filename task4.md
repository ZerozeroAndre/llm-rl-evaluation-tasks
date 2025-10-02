## Task 4 — Enhanced Logic Puzzle (Knight, Knave, Spy, Joker)

Objective:
Determine which role each person has among Alex, Brook, Cody, and Dana. Exactly one of each role must be assigned:
- Knight — always tells the truth
- Knave — always lies
- Spy — may tell the truth or lie (no constraint)
- Joker — alternates truth and lie across multiple assertions; with a single assertion, it can be either true or false

Statements:
- Alex: “Dana is a knave. I am a knight.” (two assertions)
- Brook: “If Cody is a spy, then Dana is not the knave.” (one assertion)
- Cody: “I am not the joker.” (one assertion)
- Dana: “Brook is lying about Cody and the knave.” (one assertion about Brook’s statement)

Task:
Use the python_expression tool to enumerate all role assignments and check which one is logically consistent with the rules above and the residents’ statements. No imports are allowed; generate permutations manually and evaluate truth values per role.

What the grader checks:
- The answer is a dictionary mapping names to roles, case-insensitive (keys: Alex, Brook, Cody, Dana; values: knight/knave/spy/joker).
- The puzzle has a unique solution; the normalized mapping must exactly match:
  {
    "Alex": "knight",
    "Brook": "joker",
    "Cody": "spy",
    "Dana": "knave"
  }

Tools:
- python_expression:
  - Executes Python in a sandbox (no imports).
  - Available: math, abs, min, max, sum, len, range, round, int, float, str, list, dict, tuple, set, print, enumerate, bool/True/False, all, any, zip.
  - Important: Each call runs in a fresh environment; nothing persists. Put all helper functions (e.g., permutation generator) and the evaluation in a single expression.
  - Manual permutation helper (example):
    def perms(xs):
        if len(xs) <= 1: return [xs]
        out = []
        for i in range(len(xs)):
            for p in perms(xs[:i] + xs[i+1:]):
                out.append([xs[i]] + p)
        return out
- submit_answer: submit the final dict.

Answer format (example):
{
  "Alex": "knight",
  "Brook": "joker",
  "Cody": "spy",
  "Dana": "knave"
}


======================================================================
Task 4 Results: Enhanced Logic Puzzle
  Passed: 2/10
  Failed: 8/10
  Pass Rate: 20.0%
  Time taken: 0.17 hours
======================================================================
