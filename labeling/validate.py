#!/usr/bin/env python3
"""Check one worker's output: files present, ids complete and in order, valid JSON, every
name in the vocabulary. Usage: python3 validate.py full WORKER   (e.g. full 37)
This program only checks. It never produces labels."""
import datetime, difflib, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
w = int(sys.argv[-1]); d = f"{(w - 1) // 100:03d}"
files = sorted(glob.glob(f"{HERE}/batches/{d}/w{w:05d}_*.json"))
if not files:
    sys.exit(f"No such worker: {w}")
V = json.load(open(f"{HERE}/key/vocab.json"))
D, C = set(V["disciplines"]), set(V["concepts"])
low = {c.lower(): c for c in C}
bad = 0
for bf in files:
    name = os.path.basename(bf)[:-5]
    want = [p["id"] for p in json.load(open(bf))]
    path = f"{HERE}/out/{d}/{name}.jsonl"
    if not os.path.exists(path):
        print(f"MISSING FILE out/{d}/{name}.jsonl"); bad += 1; continue
    got = []
    for n, line in enumerate(open(path), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception as e:
            print(f"{name} line {n}: not valid JSON ({e})"); bad += 1; continue
        got.append(r.get("id"))
        if not r.get("disciplines") or not r.get("concepts"):
            print(f"{r.get('id')}: empty disciplines or concepts"); bad += 1
        for x in r.get("disciplines", []):
            if x not in D:
                print(f"{r.get('id')}: not a discipline: {x!r}. Closest: {difflib.get_close_matches(x, D, 3, 0.5)}"); bad += 1
        for c in r.get("concepts", []):
            if c not in C:
                hint = [low[c.lower()]] if isinstance(c, str) and c.lower() in low else difflib.get_close_matches(str(c), C, 5, 0.6)
                print(f"{r.get('id')}: not a concept: {c!r}. Closest valid names: {hint}"); bad += 1
    if got != want:
        miss = [i for i in want if i not in got]; extra = [i for i in got if i not in want]
        print(f"{name}: ids differ from the batch file. missing {miss}, unexpected {extra}"); bad += 1
with open(f"{HERE}/log/validate.log", "a") as fh:
    fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\tfull\t{w}\t{bad}\n")
print("OK: all ids present, all names valid." if not bad else f"{bad} problem(s) found.")
