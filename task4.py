import json
import math
import re
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict
import time
import itertools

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
    Enhanced with additional functionality for logical reasoning.
    """
    try:
        # Enhanced safe_globals for logical reasoning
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
            "bool": bool,            
            "True": True,
            "False": False,
            "all": all,              
            "any": any,              
            "zip": zip,             
            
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
    max_steps: int = 5,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
        )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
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

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        if not (isinstance(tool_input, dict) and "expression" in tool_input):
                            result = {"result": None, "error": "Invalid input: expression field missing"}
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
                                if isinstance(result, dict) and "result" in result:
                                    print(result["result"] if result["result"] is not None else f"Error: {result.get('error', 'Unknown error')}")
                                else:
                                    print(result)
                                print("```")
                    elif tool_name == "submit_answer":
                        if not (isinstance(tool_input, dict) and "answer" in tool_input):
                            result = {"answer": None, "submitted": False, "error": "Invalid input: answer field missing"}
                        else:
                            result = handler(tool_input["answer"])
                            submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


def grade_logic_puzzle_answer(submitted_answer):
    """
    Enhanced grader for the more complex Knight, Knave, Spy, Joker logic puzzle.
    
    Normalizes the submitted answer to handle formatting variations,
    and checks against the expected solution.
    """
    # Normalization: convert to dict with lowercase keys/values, ignore spaces
    if not isinstance(submitted_answer, dict):
        return False
        
    normalized = {k.strip().lower(): v.strip().lower() for k, v in submitted_answer.items()}
    
    expected = {
        "alex": "knight",
        "brook": "joker",
        "cody": "spy",
        "dana": "knave"
    }
    
    return normalized == expected


def run_task4(num_runs=10, verbose=False):
    """
    Enhanced Knights, Knaves, Spies and Jokers Logic Puzzle
    
    This task requires the model to:
    1. Understand complex logical reasoning with multiple character types
    2. Track consistency of statements with more complex rules
    3. Handle a larger problem space (4 characters with 4 roles = 24 permutations)
    4. Submit a solution that satisfies all constraints under time pressure
    
    Target success rate: ~30%
    """
    start_time = time.time()
    
    prompt = """
In a village of truth-tellers and liars, you encounter four residents: Alex, Brook, Cody, and Dana.
You know that among them there is exactly:
- One Knight (always tells the truth)
- One Knave (always lies)
- One Spy (can either tell the truth or lie)
- One Joker (alternates between truth and lies; if asked two questions, will answer one truthfully and one falsely)

During your conversation, each resident makes statements:

Alex: "Dana is a knave. I am a knight."
Brook: "If Cody is a spy, then Dana is not the knave."
Cody: "I am not the joker."
Dana: "Brook is lying about Cody and the knave."

Your task: Determine the identity of each resident (knight, knave, spy or joker).

Using the python_expression tool, implement a solution that tests possibilities and verifies which assignment of roles is consistent with all statements. Consider that:
- The joker makes statements with alternating truth values (one true, one false)
- The spy could be telling the truth or lying in their statement
- Each role must be assigned to exactly one person

Submit your answer as a dictionary mapping names to roles.

IMPORTANT: Do NOT use import statements in your code as they won't work. 
Instead, use the following approach to generate all permutations of roles:

```python
# Function to generate all permutations manually
def generate_permutations(items):
    if len(items) <= 1:
        return [items]
    
    result = []
    for i in range(len(items)):
        # Take current item
        current = items[i]
        # Get remaining items
        remaining = items[:i] + items[i+1:]
        # Generate permutations of remaining items
        for p in generate_permutations(remaining):
            # Add current item to each permutation of remaining items
            result.append([current] + p)
    
    return result

# Example usage:
roles = ['Knight', 'Knave', 'Spy', 'Joker']
for perm in generate_permutations(roles):
    # Check each permutation
    # ...
```

Available functions in the environment:
- Math: math, abs, min, max, sum, len, range, round, int, float
- Collections: list, dict, tuple, set, zip
- Logic: bool, True, False, all, any
- Other: print, enumerate
"""

    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python code to execute. DO NOT use import statements. Returns stdout.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer as a dictionary.",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "Dictionary mapping names to roles"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    successes = 0
    print(f"Running {num_runs} test iterations for Task 4: Enhanced Logic Puzzle...")
    print("=" * 70)

    for i in range(num_runs):
        print(f"\n{'=' * 20} RUN {i + 1}/{num_runs} {'=' * 20}")
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=8,  
            model="claude-3-5-haiku-latest",
            verbose=verbose,
        )
        
        if result is not None and grade_logic_puzzle_answer(result):
            print(f"✓ Run {i + 1}: SUCCESS - Got {result}")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}, expected {{'Alex': 'knight', 'Brook': 'joker', 'Cody': 'spy', 'Dana': 'knave'}} (normalized)")

    pass_rate = (successes / num_runs) * 100
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 3600  # In hours

    print(f"\n{'=' * 70}")
    print("Task 4 Results: Enhanced Logic Puzzle")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Time taken: {elapsed_time:.2f} hours")
    print(f"{'=' * 70}")



    return pass_rate, elapsed_time


def main():
    """
    Main function to run the Enhanced Logic Puzzle task.
    
    This task tests the model's ability to:
    - Apply complex formal logic with four different character types
    - Handle conditional statements
    - Reason about alternating truth values (joker)
    - Efficiently search a larger solution space (24 permutations)
    - Submit a correct solution under time pressure
    """

    
    run_task4(num_runs=10, verbose=True)


if __name__ == "__main__":
    main()