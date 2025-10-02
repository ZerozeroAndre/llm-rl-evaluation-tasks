## Task 5 — Genetics: Sickle-Cell Mutation (HBB, Glu7Val)

Objective:
Translate two DNA sequences (human beta-globin, first 34 amino acids) to proteins using the standard genetic code and characterize the mutation. Return:
- wild_protein
- mutant_protein
- mutation_type
- aa_change
- effect

Data (DNA, 5'→3', alphabet A/C/G/T):
- Wild-type:
  ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG
- Mutant (single-nucleotide change causing Glu7Val; GAG → GTG):
  ATGGTGCACCTGACTCCTGTGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG

Available tools:
- python_expression
  - Executes Python in a sandbox (no imports).
  - Provided globals: codon_table (DNA codons), math, abs, min, max, sum, len, range, round, int, float, str, list, dict, tuple, set, print, enumerate, all, any, zip, slice.
  - Important: Each call runs in a fresh environment; put all definitions and computations in a single expression.
  - Translate only complete codons to avoid KeyError on trailing nucleotides.
- submit_answer
  - Submit the final dict with the required keys.

What the grader checks (strict):
- wild_protein must equal: MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLL
- mutant_protein must equal: MVHLTPEVKSAVTALWGKVNVDEVGGEALGRLL
- mutation_type must be exactly: MISSENSE
- aa_change is normalized to: GLU7VAL
  - Acceptable inputs (examples): E7V, Glu7Val, E->V at 7, Glu to Val at 7
- effect must be exactly: NON-SYNONYMOUS

Answer format (example that passes):
{
  "wild_protein": "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLL",
  "mutant_protein": "MVHLTPEVKSAVTALWGKVNVDEVGGEALGRLL",
  "mutation_type": "MISSENSE",
  "aa_change": "GLU7VAL",
  "effect": "NON-SYNONYMOUS"
}

Example translation snippet (you can adapt):
wild = "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG"
mut  = "ATGGTGCACCTGACTCCTGTGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAG"
translate = lambda dna: ''.join(codon_table[dna[i:i+3]] for i in range(0, len(dna) - (len(dna) % 3), 3))
wild_protein = translate(wild)
mutant_protein = translate(mut)
# Detect AA change around position 7 if needed; submit normalized aa_change like "GLU7VAL"

============================================================
Task 5 Results:
  Passed: 2/10
  Failed: 8/10
  Pass Rate: 20.0%
  Time taken: 0.03 hours
============================================================
