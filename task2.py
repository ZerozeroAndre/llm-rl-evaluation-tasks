import json
import math
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict
import time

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
    Enhanced for DP calculations: added math.log for Gaussian formula.
    """
    try:
        safe_globals = {
            "__builtins__": {},
            "math": math,
            "log": math.log,      
            "sqrt": math.sqrt,    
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
        }
        stdout = StringIO()
        with redirect_stdout(stdout):
            # Use same dict for globals/locals so defs are visible in the same call
            exec(expression, safe_globals, safe_globals)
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

def grade_dp_answer(submitted_answer):
    """
    Grader for DP budget allocation task.
    Checks validity without exact match: correct mechanisms, noise params match formulas (with tolerance 1e-6),
    totals <= budgets, all queries covered, cumulative curve monotonic if present.
    """
    if not isinstance(submitted_answer, dict) or "allocations" not in submitted_answer or not isinstance(submitted_answer["allocations"], list):
        return False
    
    eps_budget = 2.0
    delta_budget = 1e-6
    tolerance = 1e-6
    
    # Expected queries and params
    expected_queries = {
        "Q1": {"mechanism": "laplace", "delta1": 1.0},
        "Q2": {"mechanism": "laplace", "delta1": 3.0},
        "Q3": {"mechanism": "gaussian", "delta2": 0.02},
        "Q4": {"mechanism": "gaussian", "delta2": 0.05},
        "Q5": {"mechanism": "laplace", "delta1": 1.0},
    }
    
    allocations = submitted_answer["allocations"]
    if len(allocations) != 5:
        return False
    
    eps_total_calc = 0.0
    delta_total_calc = 0.0
    seen_qids = set()
    
    for alloc in allocations:
        if not isinstance(alloc, dict) or "qid" not in alloc:
            return False
        raw_qid = alloc["qid"]
        # Normalize qid: accept 1 -> Q1, "1" -> Q1, "q1" -> Q1, "Q1" -> Q1
        if isinstance(raw_qid, (int, float)):
            qid = f"Q{int(raw_qid)}"
        else:
            qid_str = str(raw_qid).strip().upper()
            qid = qid_str if qid_str.startswith("Q") else f"Q{qid_str}"
        if qid not in expected_queries:
            return False
        if qid in seen_qids:
            return False  
        seen_qids.add(qid)
        
        mech = alloc.get("mechanism", "").lower()
        eps = float(alloc.get("epsilon", 0))
        delta = float(alloc.get("delta", 0))
        noise_param = alloc.get("noise_param", {})
        
        if mech != expected_queries[qid]["mechanism"]:
            return False
        if eps <= 0:
            return False 
        
        if mech == "laplace":
            if delta != 0:
                return False
            if not isinstance(noise_param, dict) or "b" not in noise_param:
                return False
            b = float(noise_param["b"])
            expected_b = expected_queries[qid]["delta1"] / eps
            if abs(b - expected_b) > tolerance:
                return False
        elif mech == "gaussian":
            if delta <= 0:
                return False
            if not isinstance(noise_param, dict) or "sigma" not in noise_param:
                return False
            sigma = float(noise_param["sigma"])
            expected_min_sigma = (math.sqrt(2 * math.log(1.25 / delta)) * expected_queries[qid]["delta2"]) / eps
            if sigma < expected_min_sigma - tolerance:
                return False
        
        eps_total_calc += eps
        delta_total_calc += delta
    
    if len(seen_qids) != 5:
        return False
    
    # Check totals
    if "epsilon_total" not in submitted_answer or abs(float(submitted_answer["epsilon_total"]) - eps_total_calc) > tolerance:
        return False
    if "delta_total" not in submitted_answer or abs(float(submitted_answer["delta_total"]) - delta_total_calc) > tolerance:
        return False
    if eps_total_calc > eps_budget + tolerance or delta_total_calc > delta_budget + tolerance:
        return False
    
    # Check cumulative_curve if present
    if "cumulative_curve" in submitted_answer:
        curve = submitted_answer["cumulative_curve"]
        if not isinstance(curve, list):
            return False
        # Accept either [1..5] (len 5) or [0,1..5] (len 6)
        if not (len(curve) == 5 or (len(curve) == 6 and int(curve[0].get("step", -1)) == 0)):
            return False
        # Determine expected starting index
        start_idx = 0 if len(curve) == 5 else 1
        prev_eps = 0.0 if start_idx == 0 else float(curve[0].get("eps_cum", 0.0))
        # Validate steps and monotonic increase
        for i in range(start_idx, len(curve)):
            item = curve[i]
            if not isinstance(item, dict) or "step" not in item or "eps_cum" not in item:
                return False
            expected_step = i + (1 if start_idx == 0 else 0)  
            if int(item["step"]) != expected_step:
                return False
            if float(item["eps_cum"]) < prev_eps - tolerance:
                return False
            prev_eps = float(item["eps_cum"])
        if abs(prev_eps - eps_total_calc) > tolerance:
            return False
    
    # epsilon_total_range if present (optional, but check if valid)
    if "epsilon_total_range" in submitted_answer:
        rng = submitted_answer["epsilon_total_range"]
        if not isinstance(rng, list) or len(rng) != 2 or float(rng[1]) > eps_budget + tolerance or float(rng[0]) > eps_total_calc + tolerance:
            return False
    
    return True

def run_task_dp(num_runs=10, verbose=False):
    start_time = time.time()
    
    prompt = """
Allocate a DP privacy budget across five queries to a dataset. Budget: epsilon_budget = 2.0, delta_budget = 1e-6.

Queries:
- Q1: mechanism=laplace, sensitivity_delta1=1.0
- Q2: mechanism=laplace, sensitivity_delta1=3.0
- Q3: mechanism=gaussian, sensitivity_delta2=0.02
- Q4: mechanism=gaussian, sensitivity_delta2=0.05
- Q5: mechanism=laplace, sensitivity_delta1=1.0

Task: 
1. Assign epsilon_i > 0 to each query (and delta_i > 0 for gaussian only) such that sum epsilon_i <= 2.0 and sum delta_i <= 1e-6 (basic composition).
2. For laplace: noise_param = {"b": sensitivity_delta1 / epsilon_i}, delta_i=0.
3. For gaussian: noise_param = {"sigma": >= sqrt(2 * log(1.25 / delta_i)) * sensitivity_delta2 / epsilon_i}.
4. Return JSON dict with 'allocations' (list of dicts: qid, mechanism, epsilon, delta, noise_param), 'epsilon_total', 'delta_total', and 'cumulative_curve' (list of {step: int, eps_cum: float}).

Multiple approaches: Uniform allocation, proportional to sensitivity, or optimize for minimal noise.

Use python_expression to compute (full code in 'expression').

Rules and tips:
- Do NOT import; math is available as `math`, and bare `log`/`sqrt` are also available.
- Use exact formulas:
  Laplace: b = sensitivity_delta1 / epsilon_i; delta_i = 0
  Gaussian: sigma >= sqrt(2 * log(1.25 / delta_i)) * sensitivity_delta2 / epsilon_i
- Use qids as strings 'Q1'...'Q5'.
- You may omit cumulative_curve; if you include it, ensure non-decreasing and final equals epsilon_total.
- Do not round values in the returned JSON; precise floats are OK.
    """

    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates Python code for budget allocation and noise calc. Provide full 'expression'.",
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
            "description": "Submit the final JSON dict.",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "Dict with results"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    successes = 0
    print(f"Running {num_runs} test iterations for Task: DP Budget Allocation...")
    print("=" * 60)

    for i in range(num_runs):
        print(f"\n{'=' * 20} RUN {i + 1}/{num_runs} {'=' * 20}")
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=5,
            verbose=verbose,
        )
        
        if result is not None and grade_dp_answer(result):
            print(f"✓ Run {i + 1}: SUCCESS - Got {result}")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}, expected valid allocations within budgets, correct noise params")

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
    run_task_dp(num_runs=10, verbose=True)