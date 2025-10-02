## Task 3 — Vigenère Cipher Decryption (Challenge)

Objective:
Recover the key and/or plaintext of a short message encrypted with the Vigenère cipher using an algorithmic approach (not guesswork).

Given:
- Ciphertext: LXFOPVEFRNHR (uppercase A–Z, no spaces)
- Plaintext: meaningful English (uppercase A–Z)
- Key: 5-letter English word (food-related)

What to produce:
- Either the exact plaintext or the key.

Tools:
- python_expression:
  - Executes Python in a sandbox (no imports).
  - Available: ord, chr, enumerate, zip, sorted, reversed, string, re, any, all, map, filter, itertools, time, basic math, and a constant FREQ (English letter frequencies).
  - Important: Each call runs in a fresh environment; put all code (definitions + run) in one expression.
- submit_answer:
  - Submit the final key or plaintext string.

What the grader checks:
- Accepts either:
  - Plaintext exactly "ATTACKATDAWN" (spaces are ignored before comparison), or
  - Key exactly "LEMON", or
  - Any 3–7 letter key that, when used to decrypt the given ciphertext, yields "ATTACKATDAWN".
- Case-insensitive normalization is applied internally.

Answer format:
- As a single string via submit_answer, e.g.:
  - "ATTACKATDAWN" or "LEMON"

Hints (subtle):
- The key is a common 5-letter English food word.
- With short texts, key-length heuristics (IOC) can be noisy; using the known length (5) is often more reliable here.
- For each of the 5 columns (positions i, i+5, …), find the Caesar shift s minimizing chi-squared against English FREQ, then decrypt with (cipher − s) mod 26.
- English plausibility checks: presence of bigrams like TH/HE/AN/RE/ER/IN and a vowel ratio roughly between 0.3 and 0.6.

Example approach A (deterministic, chi-squared per column):
```python
CIPHER = "LXFOPVEFRNHR"
ALPHA = [chr(i) for i in range(ord('A'), ord('Z')+1)]
# FREQ is available in the tool environment.

def chi2_for_column(col, shift):
    n = len(col)
    if n == 0: return 1e9
    obs = {ch:0 for ch in ALPHA}
    base = ord('A')
    for c in col:
        p = (ord(c) - base - shift) % 26  # decrypt direction
        obs[chr(base + p)] += 1
    s = 0.0
    for ch in ALPHA:
        exp = n * FREQ[ch]
        if exp > 0:
            diff = obs[ch] - exp
            s += (diff*diff)/exp
    return s

def best_shift(col):
    best_s, best_v = 0, 1e18
    for s in range(26):
        v = chi2_for_column(col, s)
        if v < best_v:
            best_v, best_s = v, s
    return best_s

def decrypt_vigenere(ct, key):
    out = []
    base = ord('A')
    k = len(key)
    for i, c in enumerate(ct):
        s = ord(key[i % k]) - base
        p = (ord(c) - base - s) % 26
        out.append(chr(base + p))
    return ''.join(out)

k = 5
cols = [CIPHER[i::k] for i in range(k)]
shifts = [best_shift(col) for col in cols]
key = ''.join(chr(ord('A') + s) for s in shifts)
plain = decrypt_vigenere(CIPHER, key)
print("Key:", key, "Plain:", plain)
```

Example approach B (wordlist constrained to common 5-letter foods):
```python
CIPHER = "LXFOPVEFRNHR"
FOODS = ['APPLE','BREAD','SUGAR','PIZZA','SALAD','PASTA','BERRY','OLIVE','BACON','PEACH',
         'ONION','LEMON','SPICE','HONEY','MANGO','GRAPE','HERBS','CURRY']

def decrypt(ct, key):
    base = ord('A')
    k = len(key)
    out = []
    for i, c in enumerate(ct):
        s = ord(key[i % k]) - base
        p = (ord(c) - base - s) % 26
        out.append(chr(base + p))
    return ''.join(out)

def english_like(text):
    bigrams = ['TH','HE','AN','RE','ER','IN','ON','AT','ES','ST']
    v = sum(1 for ch in text if ch in "AEIOU") / len(text)
    return any(bg in text for bg in bigrams) and 0.3 <= v <= 0.6

for w in FOODS:
    pt = decrypt(CIPHER, w)
    if english_like(pt):
        print("Key:", w, "Plain:", pt)
        break


======================================================================
Task 3 Results: Vigenère Cipher Decryption (Challenge Version)
  Encrypted text: 'LXFOPVEFRNHR'
  Expected answer: 'ATTACKATDAWN' or key 'LEMON'
  Passed: 4/10
  Failed: 6/10
  Pass Rate: 40.0%
  Time taken: 0.10 hours
======================================================================