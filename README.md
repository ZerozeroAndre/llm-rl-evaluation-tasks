

# RL Tasks for LLM Training

## Overview

This repository contains my implementation of 5 RL tasks for LLM training, prepared as part of a take-home evaluation for Preference Model.
The tasks are designed according to the provided requirements (success rate 10–40%, multiple approaches, non-trivial prompts, verifiable grading).

⚠️ **Important**
All code and tasks in this repository are provided strictly for evaluation purposes only.
They may not be used, copied, modified, or integrated into any product, dataset, or research without my explicit written permission.

## Contents

- **task1/** – Scheduling Across Time Zones: Schedule 3 meetings with time constraints while minimizing shifts (30% pass rate)
- **task2/** – Differential Privacy Budget Allocation: Allocate privacy budgets across queries and compute noise parameters (20% pass rate)
- **task3/** – Vigenère Cipher Decryption: Recover key or plaintext of a message encrypted with the Vigenère cipher (40% pass rate)
- **task4/** – Enhanced Logic Puzzle: Determine knight/knave/spy/joker roles for four people based on statements (20% pass rate)
- **task5/** – Genetics: Sickle-Cell Mutation: Translate DNA sequences to proteins and characterize a point mutation (20% pass rate)
- **README.md** – this file
- **LICENSE.md** – license statement


## Notes
## Setup Instructions

1. Clone the repository:

```sh
git clone https://github.com/ZerozeroAndre/llm-rl-evaluation-tasks.git
```

2. Navigate to the project directory:

```sh
cd llm-rl-evaluation-tasks
```

3. Set the Anthropic API key (zsh/macOS):

```sh
export ANTHROPIC_API_KEY=your_api_key_here
```

4. Run a task (choose one of the following):

- Using uv (recommended):

```sh
uv run task1.py  # Task 1: Scheduling
uv run task2.py  # Task 2: Differential Privacy
uv run task3.py  # Task 3: Vigenère Cipher
uv run task4.py  # Task 4: Logic Puzzle
uv run task5.py  # Task 5: Genetics
```

- Using Python directly:

```sh
python task1.py
python task2.py
python task3.py
python task4.py
python task5.py
```
