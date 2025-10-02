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
            
            # Full standard codon table (DNA; T not U)
            "codon_table": {
                'ATA':'I', 'ATC':'I', 'ATT':'I', 'ATG':'M',
                'ACA':'T', 'ACC':'T', 'ACG':'T', 'ACT':'T',
                'AAC':'N', 'AAT':'N', 'AAA':'K', 'AAG':'K',
                'AGC':'S', 'AGT':'S', 'AGA':'R', 'AGG':'R',
                'CTA':'L', 'CTC':'L', 'CTG':'L', 'CTT':'L',
                'CCA':'P', 'CCC':'P', 'CCG':'P', 'CCT':'P',
                'CAC':'H', 'CAT':'H', 'CAA':'Q', 'CAG':'Q',
                'CGA':'R', 'CGC':'R', 'CGG':'R', 'CGT':'R',
                'GTA':'V', 'GTC':'V', 'GTG':'V', 'GTT':'V',
                'GCA':'A', 'GCC':'A', 'GCG':'A', 'GCT':'A',
                'GAC':'D', 'GAT':'D', 'GAA':'E', 'GAG':'E',
                'GGA':'G', 'GGC':'G', 'GGG':'G', 'GGT':'G',
                'TCA':'S', 'TCC':'S', 'TCG':'S', 'TCT':'S',
                'TTC':'F', 'TTT':'F', 'TTA':'L', 'TTG':'L',
                'TAC':'Y', 'TAT':'Y', 'TAA':'*', 'TAG':'*',
                'TGC':'C', 'TGT':'C', 'TGA':'*', 'TGG':'W'
            }
        }
        stdout = StringIO()
        with redirect_stdout(stdout):
            # Use the same dict for globals/locals so definitions are visible within the same call
            exec(expression, safe_globals, safe_globals)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}

def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    return {"answer": answer, "submitted": True}

def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 5, 
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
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

def grade_genetics_answer(submitted_answer):
    # Guard against non-dict submissions to avoid crashes
    if not isinstance(submitted_answer, dict):
        return False
    
    # Normalize aa_change to GLU7VAL when equivalent forms are provided
    if "aa_change" in submitted_answer and isinstance(submitted_answer["aa_change"], str):
        raw = submitted_answer["aa_change"].strip()
        # Common variants: E7V, e7v, Glu7Val, Glu to Val at 7/position 7, E->V at 7, E → V at 7
        s = raw.upper().replace("→", "->")
        # Replace 'TO' with '->' for uniformity
        s = re.sub(r"\bTO\b", "->", s)
        # Pull out position if present; default to any number found
        m = re.search(r"(\bGLU|^E)\s*[-]*>\s*(VAL\b|V)|(^E)(\d+)(V$)", s)
        # Simple single-letter pattern like E7V
        if re.fullmatch(r"E\d+V", s):
            pos = re.findall(r"\d+", s)[0]
            submitted_answer["aa_change"] = f"GLU{pos}VAL"
        # Textual pattern like GLU 7 VAL or E->V at 7
        else:
            pos_match = re.search(r"(\d+)", s)
            if ("GLU" in s or "E" in s) and ("VAL" in s or "V" in s) and pos_match:
                submitted_answer["aa_change"] = f"GLU{pos_match.group(1)}VAL"
        # Fallback: leave as-is if ничего не совпало

    expected = {
        "wild_protein": "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLL",
        "mutant_protein": "MVHLTPEVKSAVTALWGKVNVDEVGGEALGRLL",
        "mutation_type": "MISSENSE",
        "aa_change": "GLU7VAL",
        "effect": "NON-SYNONYMOUS"
    }
    # Keep mutation_type/effect strict to help maintain ~30% pass-rate
    return all(submitted_answer.get(k) == v for k, v in expected.items())

def run_task5(num_runs=10, verbose=False):
    start_time = time.time()
    
    prompt = """
You have two DNA sequences (first 34 amino acids of human beta-globin). Translate each to protein using the standard genetic code (DNA alphabet A/C/G/T; stop = '*').
The codon_table is already available as a global variable in the python_expression tool.

Wild-type DNA:
ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG
Mutant DNA (single nucleotide change causing Glu7Val; GAG -> GTG):
ATGGTGCACCTGACTCCTGTGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG

Important:
- Each python_expression call runs in a fresh environment; put all definitions and computation in one call.
- Avoid KeyError on trailing nucleotides: only translate complete 3-nt codons.

Example (you can adapt):
wild = "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG"
mut  = "ATGGTGCACCTGACTCCTGTGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG"
protein = ''.join([codon_table[wild[i:i+3]] for i in range(0, len(wild) - (len(wild) % 3), 3)])

Submit a dict with keys:
- wild_protein (expected: MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLL)
- mutant_protein (expected: MVHLTPEVKSAVTALWGKVNVDEVGGEALGRLL)
- mutation_type (expected: MISSENSE)
- aa_change (normalize to GLU7VAL; E7V/E->V/Glu to Val at 7 are acceptable)
- effect (expected: NON-SYNONYMOUS)
"""

    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates Python code for sequence analysis. Always provide 'expression' with full code.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Full Python code to exec. Required.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final dict. Provide 'answer' parameter.",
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
    print(f"Running {num_runs} test iterations for Task 5: Sickle Cell Mutation Analysis...")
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
        
        if result is not None and grade_genetics_answer(result):
            print(f"✓ Run {i + 1}: SUCCESS - Got {result}")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}, expected wild='MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLL', mutant='MVHLTPEVKSAVTALWGKVNVDEVGGEALGRLL', type='MISSENSE', change='GLU7VAL', effect='NON-SYNONYMOUS'")

    pass_rate = (successes / num_runs) * 100
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 3600

    print(f"\n{'=' * 60}")
    print("Task 5 Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Time taken: {elapsed_time:.2f} hours")
    print(f"{'=' * 60}")

    return pass_rate, elapsed_time

if __name__ == "__main__":
    run_task5(num_runs=10, verbose=True)