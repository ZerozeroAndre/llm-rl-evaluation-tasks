## Task 1 — Scheduling Across Time Zones

Objective:
Schedule 3 meetings on the same day using UTC minutes from 00:00. Each meeting must be exactly 60 minutes, with no overlaps, and start times must fall within the specified windows. Minimize total shift from the start of each flexible window.

Meetings and windows (UTC):
- meeting1: fixed at 540–600 (09:00–10:00 UTC)
- meeting2: start ∈ [600, 840], duration 60
- meeting3: start ∈ [720, 960], duration 60

Optimization constraint:
- total_shift = |start(meeting2) − 600| + |start(meeting3) − 720| ≤ 120

What the grader checks:
- Answer is a dict with exactly three keys: meeting1, meeting2, meeting3
- Each value has integer fields start and end
- end − start == 60 for all meetings
- No overlaps when sorted by start time
- Start windows respected:
  - meeting1 start == 540
  - 600 ≤ meeting2 start ≤ 840
  - 720 ≤ meeting3 start ≤ 960
- Minimal shift: total_shift ≤ 120

Multiple valid answers:
- Minimal-shift example (passes):
  {
    "meeting1": {"start": 540, "end": 600},
    "meeting2": {"start": 600, "end": 660},
    "meeting3": {"start": 720, "end": 780}
  }
- Another valid example (also passes; total_shift = 120):
  {
    "meeting1": {"start": 540, "end": 600},
    "meeting2": {"start": 660, "end": 720},
    "meeting3": {"start": 780, "end": 840}
  }

Tools:
- python_expression:
  - Executes Python code in a sandbox, no imports.
  - Available: math, abs, min, max, sum, len, range, round, int, float, str, list, dict, tuple, set, print, enumerate, all, any, zip, slice, sorted.
  - Important: Each call runs in a fresh environment. Put all definitions and computation in a single expression.
- submit_answer: submit the final schedule dict.

Answer format:
{
  "meeting1": {"start": 540, "end": 600},
  "meeting2": {"start": <int>, "end": <int>},
  "meeting3": {"start": <int>, "end": <int>}
}

## Latest Results
============================================================
Task Results:
  Passed: 3/10
  Failed: 7/10
  Pass Rate: 30.0%
  Time taken: 0.21 hours
======================================================================
