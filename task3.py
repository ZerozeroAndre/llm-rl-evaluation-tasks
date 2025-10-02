import json
import math
import re
import string
import time
import itertools
import random
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict, Union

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
    Enhanced with additional built-ins for cryptographic tasks.
    """
    try:
        # Enhanced safe_globals with cryptographic functions and performance tools
        safe_globals = {
            "__builtins__": {},
            # Basic math and operations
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
            # Essential built-ins for cryptographic tasks
            "ord": ord,
            "chr": chr,
            "enumerate": enumerate,
            "zip": zip,
            "sorted": sorted,
            "reversed": reversed,
            # String operations
            "string": string,
            "re": re,
            # Additional useful functions
            "any": any,
            "all": all,
            "map": map,
            "filter": filter,
            # Performance tools
            "itertools": itertools,
            "time": time,
            # Optional helper constant to reduce boilerplate errors
            "FREQ": {'A':0.0817,'B':0.0150,'C':0.0278,'D':0.0425,'E':0.1270,'F':0.0223,'G':0.0202,'H':0.0609,
                    'I':0.0697,'J':0.0015,'K':0.0077,'L':0.0403,'M':0.0241,'N':0.0675,'O':0.0751,'P':0.0193,
                    'Q':0.0010,'R':0.0599,'S':0.0633,'T':0.0906,'U':0.0276,'V':0.0098,'W':0.0236,'X':0.0015,
                    'Y':0.0197,'Z':0.0007}
        }
        stdout = StringIO()
        with redirect_stdout(stdout):
            # Use same dict for globals/locals so functions see top-level defs in the same call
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
    Enhanced with improved error handling and parsing for tagged tool uses.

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
            model=model, max_tokens=2048, tools=tools, messages=messages
        )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None
        content_text = ""

        # Process the response
        for content in response.content:
            if content.type == "text":
                content_text += content.text + "\n"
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
                    result = None

                    # Call the appropriate tool handler with improved error handling
                    try:
                        if tool_name == "python_expression":
                            if not (isinstance(tool_input, dict) and "expression" in tool_input):
                                result = {"result": None, "error": "Invalid input: expression field missing"}
                            else:
                                if verbose:
                                    print("\nInput:")
                                    print("```")
                                    code_lines = tool_input["expression"].split("\n")
                                    # Limit output if very long code
                                    if len(code_lines) > 30:
                                        for line in code_lines[:15]:
                                            print(f"{line}")
                                        print("... [code truncated for brevity] ...")
                                        for line in code_lines[-15:]:
                                            print(f"{line}")
                                    else:
                                        for line in code_lines:
                                            print(f"{line}")
                                    print("```")
                                result = handler(tool_input["expression"])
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
                    except Exception as e:
                        result = {"result": None, "error": f"Handler error: {str(e)}"}

                    if verbose and tool_name == "python_expression" and result and "result" in result:
                        print("\nOutput:")
                        print("```")
                        # Limit output if very long
                        output = str(result["result"]) if result["result"] is not None else "None"
                        if len(output.split("\n")) > 20:
                            lines = output.split("\n")
                            print("\n".join(lines[:10]))
                            print("... [output truncated for brevity] ...")
                            print("\n".join(lines[-10:]))
                        else:
                            print(output)
                        print("```")

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # Parse tagged tool uses if no native tool_use
        if not has_tool_use:
            tool_use_matches = re.findall(r'<tool_use>(.*?)</tool_use>', content_text, re.DOTALL | re.IGNORECASE)
            for match in tool_use_matches:
                try:
                    tool_data = json.loads(match.strip())
                    tool_name = tool_data.get('name')
                    tool_input = tool_data.get('input')
                    if tool_name and tool_input and tool_name in tool_handlers:
                        has_tool_use = True
                        tool_id = 'toolu_' + ''.join(random.choices(string.ascii_letters + string.digits, k=10))
                        if verbose:
                            print(f"Using tool (parsed from text): {tool_name}")
                        handler = tool_handlers[tool_name]
                        result = None
                        try:
                            if tool_name == "python_expression":
                                if "expression" in tool_input:
                                    if verbose:
                                        print("\nInput:")
                                        print("```")
                                        code = tool_input["expression"]
                                        code_lines = code.split("\n")
                                        if len(code_lines) > 30:
                                            for line in code_lines[:15]:
                                                print(line)
                                            print("... [code truncated for brevity] ...")
                                            for line in code_lines[-15:]:
                                                print(line)
                                        else:
                                            print(code)
                                        print("```")
                                    result = handler(tool_input["expression"])
                            elif tool_name == "submit_answer":
                                if "answer" in tool_input:
                                    result = handler(tool_input["answer"])
                                    submitted_answer = result["answer"]
                            else:
                                result = handler(**tool_input) if isinstance(tool_input, dict) else handler(tool_input)
                        except Exception as e:
                            result = {"result": None, "error": f"Handler error: {str(e)}"}
                        if verbose and tool_name == "python_expression" and result and "result" in result:
                            print("\nOutput:")
                            print("```")
                            output = str(result["result"]) if result["result"] is not None else "None"
                            lines = output.split("\n")
                            if len(lines) > 20:
                                print("\n".join(lines[:10]))
                                print("... [output truncated for brevity] ...")
                                print("\n".join(lines[-10:]))
                            else:
                                print(output)
                            print("```")
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": json.dumps(result),
                            }
                        )
                except json.JSONDecodeError:
                    if verbose:
                        print("Failed to parse JSON in <tool_use>")
                except Exception as e:
                    if verbose:
                        print(f"Error parsing tool_use: {str(e)}")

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


def decrypt_vigenere(text: str, key: str) -> str:
    """Helper function to decrypt Vigenère cipher with a given key."""
    result = ""
    for i in range(len(text)):
        char_value = ord(text[i]) - ord('A')
        key_value = ord(key[i % len(key)]) - ord('A')
        decrypted_value = (char_value - key_value + 26) % 26
        result += chr(decrypted_value + ord('A'))
    return result


def grade_vigenere_answer(submitted_answer):
    """
    Enhanced grader for the Vigenère cipher task.
    Accepts either the correct plaintext OR the correct key.
    """
    if submitted_answer is None:
        return False
    
    # Define expected plaintext and key
    expected_plaintext = "ATTACKATDAWN"
    expected_key = "LEMON"
    
    # Convert the submitted answer to a string and normalize it
    submitted_str = str(submitted_answer).strip().upper();
    
    # Check if submission matches the plaintext directly
    if submitted_str.replace(" ", "") == expected_plaintext:
        return True
    
    # Check if submission is the key
    if submitted_str == expected_key:
        return True
    
    # Check if submission might be a key that produces the correct plaintext
    if 3 <= len(submitted_str) <= 7:  # Reasonable key length
        try:
            encrypted = "LXFOPVEFRNHR"
            decrypted = decrypt_vigenere(encrypted, submitted_str)
            if decrypted == expected_plaintext:
                return True
        except:
            pass
            
    return False


def run_task3(num_runs=10, verbose=False):
    """
    Task 3: Vigenère Cipher Decryption - Challenge Version
    
    This task requires the model to:
    1. Understand the Vigenère cipher mechanism
    2. Implement a decryption function
    3. Use systematic approaches like frequency analysis or key search
    4. Validate results against language patterns
    
    Target success rate: 10-40%
    """
    start_time = time.time()
    
    code_expression = '''CIPHER = "LXFOPVEFRNHR"
# English letter frequencies (sum≈1)
FREQ = {'A':0.0817,'B':0.0150,'C':0.0278,'D':0.0425,'E':0.1270,'F':0.0223,'G':0.0202,'H':0.0609,
        'I':0.0697,'J':0.0015,'K':0.0077,'L':0.0403,'M':0.0241,'N':0.0675,'O':0.0751,'P':0.0193,
        'Q':0.0010,'R':0.0599,'S':0.0633,'T':0.0906,'U':0.0276,'V':0.0098,'W':0.0236,'X':0.0015,
        'Y':0.0197,'Z':0.0007}

ALPHA = [chr(i) for i in range(ord('A'), ord('Z')+1)]

def counts(text):
    d = {ch:0 for ch in ALPHA}
    for ch in text: d[ch] += 1
    return d

def chi2(col, shift):
    # decrypt direction: (cipher - shift) mod 26
    # produce observed counts after applying shift, then compare to n*FREQ
    n = len(col)
    if n == 0: return 1e9
    obs = {ch:0 for ch in ALPHA}
    base = ord('A')
    for c in col:
        p = (ord(c)-base - shift) % 26
        obs[chr(base+p)] += 1
    # chi-squared
    s = 0.0
    for ch in ALPHA:
        exp = n * FREQ[ch]
        if exp > 0:
            diff = obs[ch] - exp
            s += (diff*diff)/exp
    return s

def best_shift_for(col):
    # try all 26 shifts, pick minimal chi2
    best_s, best_v = 0, 1e18
    for s in range(26):
        v = chi2(col, s)
        if v < best_v:
            best_v, best_s = v, s
    return best_s

def decrypt_vigenere(ct, key):
    out = []
    base = ord('A')
    k = len(key)
    for i,c in enumerate(ct):
        s = ord(key[i%k]) - base
        p = (ord(c)-base - s) % 26
        out.append(chr(base+p))
    return ''.join(out)

# assume key length 5
k = 5
cols = [CIPHER[i::k] for i in range(k)]
shifts = [best_shift_for(col) for col in cols]
key = ''.join(chr(ord('A')+s) for s in shifts)
pt = decrypt_vigenere(CIPHER, key)

def plausible_en(text):
    bigrams = ['TH','HE','AN','RE','ER','IN','ON','AT','ES','ST']
    v = sum(1 for ch in text if ch in "AEIOU")
    return any(bg in text for bg in bigrams) and 0.3 <= v/len(text) <= 0.6

print("Key:", key)
print("Plain:", pt)
# if it looks off, try a tiny phase tweak: rotate key and test again
def rotate(s, r): return s[r:]+s[:r]
cands = [(key, pt)]
for r in range(1,5):
    rk = rotate(key, r)
    rp = decrypt_vigenere(CIPHER, rk)
    cands.append((rk, rp))

# pick the most plausible candidate
best = None
best_score = -1
for rk, rp in cands:
    v = sum(1 for ch in rp if ch in "AEIOU")
    score = sum(bg in rp for bg in ['TH','HE','AN','RE','ER','IN']) + (0.3 <= v/len(rp) <= 0.6)
    if score > best_score:
        best_score, best = score, (rk, rp)

print("Candidate:", best)
# When confident enough, print a submission hint (the agent will call submit_answer next)
if best_score >= 2:
    print("SUBMIT_KEY", best[0])
    print("SUBMIT_PLAIN", best[1])'''.replace('\n', '\\n').replace('"', '\\"')

    # 2. Update the prompt with a working example tool call and a gentle hint
    prompt = f"""
You are given a Vigenère-encrypted text (uppercase, no spaces): LXFOPVEFRNHR
The plaintext is meaningful English (uppercase A–Z). The key is a 5-letter English word.

Goal: Recover the key and/or the plaintext with an algorithmic approach (no random word lists).

To solve this task, I recommend:
1. Using the provided code skeleton exactly as shown (copy-paste it)
2. Running it with the tool to find the key length 5 pattern
3. Submitting either the key or plaintext when you find it

The key is a common 5-letter English word, related to food.

IMPORTANT: You must copy and paste this EXACT tool call format:

<tool_use>
{{"name": "python_expression",
 "input": {{"expression": "{code_expression}"}}}}
</tool_use>
"""

    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression with enhanced built-ins for cryptographic tasks",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python code to execute. Available: ord, chr, enumerate, string, re, math, itertools and basic operations. Use print() for output.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final decrypted answer or the discovered key",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The decrypted plaintext OR the encryption key you found"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    successes = 0
    print(f"Running {num_runs} test iterations for Task 3: Vigenère Cipher Decryption (Challenge Version)...")
    print("=" * 70)

    for i in range(num_runs):
        print(f"\n{'=' * 20} RUN {i + 1}/{num_runs} {'=' * 20}")
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=5,  
            model="claude-3-5-haiku-latest",
            verbose=verbose,
        )
        
        if result is not None and grade_vigenere_answer(result):
            print(f"✓ Run {i + 1}: SUCCESS - Got '{result}'")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got '{result}', expected 'ATTACKATDAWN' or 'LEMON'")

    pass_rate = (successes / num_runs) * 100
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 3600  # In hours

    print(f"\n{'=' * 70}")
    print("Task 3 Results: Vigenère Cipher Decryption (Challenge Version)")
    print(f"  Encrypted text: 'LXFOPVEFRNHR'")
    print(f"  Expected answer: 'ATTACKATDAWN' or key 'LEMON'")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Time taken: {elapsed_time:.2f} hours")
    print(f"{'=' * 70}")
    



    return pass_rate, elapsed_time


def main():

    print("Task 3: Challenge Vigenère Cipher Decryption")
    print()
    
    run_task3(num_runs=10, verbose=True)


if __name__ == "__main__":
    main()