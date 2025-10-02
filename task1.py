import json
import math
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict
import time
import re

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolUnionParam

class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None

class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool

def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Enhanced for scheduling: added support for basic time calculations.
    """
    try:
        safe_globals = {
            "__builtins__": {},
            "math": math,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "round": round,
            "int": int,
            "float": float,
            "str": str,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "print": print,
            "enumerate": enumerate,
            "all": all,
            "any": any,
            "zip": zip,
            "slice": slice,
            "sorted": sorted,
        }
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, safe_globals, {})
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}

def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}

def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 15,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
        )

        has_tool_use = False
        tool_results = []
        submitted_answer = None

        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    if tool_name == "python_expression":
                        if not (isinstance(tool_input, dict) and "expression" in tool_input):
                            result = {"result": None, "error": "Invalid input: 'expression' parameter missing or wrong format"}
                        else:
                            if verbose:
                                print("\nInput:")
                                print("```")
                                for line in tool_input["expression"].split("\n"):
                                    print(f"{line}")
                                print("```")
                            result = handler(tool_input["expression"])
                            if verbose:
                                print("\nOutput:")
                                print("```")
                                print(result["result"] if result["result"] is not None else f"Error: {result.get('error', 'Unknown error')}")
                                print("```")
                    elif tool_name == "submit_answer":
                        if not (isinstance(tool_input, dict) and "answer" in tool_input):
                            result = {"answer": None, "submitted": False, "error": "Invalid input: 'answer' parameter missing"}
                        else:
                            result = handler(tool_input["answer"])
                            submitted_answer = result["answer"]
                    else:
                        result = handler(**tool_input) if isinstance(tool_input, dict) else handler(tool_input)

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None

def grade_scheduling_answer(submitted_answer):
    """
    Grader for scheduling task.
    Checks no overlaps, window constraints, duration preservation, minimal shifts.
    """
    if not isinstance(submitted_answer, dict):
        return False
    
    # Expected schedule (example times in UTC minutes from 00:00)
    expected_schedule = {
        "meeting1": {"start": 540, "end": 600},  
        "meeting2": {"start": 660, "end": 720},  
        "meeting3": {"start": 780, "end": 840},  
    }
    
    # Normalize submitted (convert to int if str)
    normalized = {}
    for k, v in submitted_answer.items():
        if isinstance(v, dict) and "start" in v and "end" in v:
            normalized[k.lower()] = {"start": int(v["start"]), "end": int(v["end"])}
    
    # Check all meetings present
    if set(normalized.keys()) != set(expected_schedule.keys()):
        return False
    
    # Check durations preserved (60 min each)
    for k in normalized:
        if normalized[k]["end"] - normalized[k]["start"] != 60:
            return False
    
    # Check no overlaps (sort by start)
    times = sorted([(v["start"], v["end"], k) for k, v in normalized.items()])
    for i in range(1, len(times)):
        if times[i][0] < times[i-1][1]:
            return False  # Overlap
    
    # Check windows (hard/soft): e.g., meeting2 flexible 600-900, meeting3 720-960 (with TZ offsets applied)
    # Assume UTC, but in real check offsets/DST (simplified here)
    if not (540 <= normalized["meeting1"]["start"] <= 540):  # Fixed
        return False
    if not (600 <= normalized["meeting2"]["start"] <= 840):  # Flexible window
        return False
    if not (720 <= normalized["meeting3"]["start"] <= 960):
        return False
    
    # Minimal shifts/penalties: Check if shifted minimally (e.g., total shift < threshold)
    total_shift = abs(normalized["meeting2"]["start"] - 600) + abs(normalized["meeting3"]["start"] - 720)
    if total_shift > 120: 
        return False
    
    return True

def run_task1(num_runs=10, verbose=False):
    start_time = time.time()
    
    prompt = """
You need to schedule 3 meetings across different time zones without overlaps. All times in UTC minutes from 00:00 on September 30, 2025 (no DST issues this day). Durations: 60 min each.

Requests:
- Meeting1: Fixed at 09:00-10:00 UTC (540-600 min), TZ: UTC+0 (London), priority high.
- Meeting2: Flexible window 10:00-14:00 UTC (600-840 min), TZ: UTC-5 (New York), can shift ±60 min with penalty.
- Meeting3: Flexible window 12:00-16:00 UTC (720-960 min), TZ: UTC+8 (Beijing), can shift ±120 min with penalty.

Task: Assign start times to avoid overlaps (considering TZ offsets for local feasibility, but schedule in UTC). Minimize total shift penalties (shift cost = |shift| * priority, priority=1 for all). Preserve durations. No overlaps in UTC.

Use python_expression to model: Convert to UTC, sort/check overlaps, optimize assignments (greedy, brute-force permutations, or priority-based).

Multiple approaches: Greedy assignment by priority, enumerate possible starts, minimize cost function.

Submit as dict: {'meeting1': {'start': int, 'end': int}, 'meeting2': {'start': int, 'end': int}, 'meeting3': {'start': int, 'end': int}} (minutes from 00:00 UTC).

Do not guess — compute. If error, debug in steps.

Available: math, abs..., enumerate, all, any, zip, slice, sorted. No imports. For time: Use int minutes, manual offsets.

Example call: python_expression with expression='''
meetings = [{'name': 'm1', 'fixed': 540, 'dur': 60}, ...]
# Sort and check
'''
    """

    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates Python code for scheduling and overlap checks. Provide full 'expression'.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Full code to exec. Required.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final schedule dict.",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "Dict with schedules"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    successes = 0
    print(f"Running {num_runs} test iterations for Task: Scheduling Across Time Zones...")
    print("=" * 60)

    for i in range(num_runs):
        print(f"\n{'=' * 20} RUN {i + 1}/{num_runs} {'=' * 20}")
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=15,
            verbose=verbose,
        )
        
        if result is not None and grade_scheduling_answer(result):
            print(f"✓ Run {i + 1}: SUCCESS - Got {result}")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}, expected no overlaps, within windows, min shifts")

    pass_rate = (successes / num_runs) * 100
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 3600

    print(f"\n{'=' * 60}")
    print("Task Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Time taken: {elapsed_time:.2f} hours")
    print(f"{'=' * 60}")

    return pass_rate, elapsed_time

if __name__ == "__main__":
    run_task1(num_runs=10, verbose=True)