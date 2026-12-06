#!/usr/bin/env python3
"""Compare a Moksha layer trace against a llama.cpp layer trace.

Reports, per tensor: how many elements differ, the L2 ratio, and whether the
difference looks like a PERMUTATION (same multiset of values) or a SCALE (same
shape, same ordering, different magnitude) or genuinely different numbers.

That classification is the point. "max|diff| = 0.47" cannot distinguish a wrong
norm scale from a rotated head layout, and guessing between them is how rounds
get wasted.
"""
import sys
from collections import Counter

PAIRS = [
    ("attn_norm-N",   "attn_norm_out"),
    ("Qcur-N",        "q_pre_rope"),
    ("Kcur-N",        "k_pre_rope"),
    ("Qcur-post-rope-N", "q_post_rope"),
    ("Kcur-post-rope-N", "k_post_rope"),
    ("Vcur-post-rope-N", "v_pre_kv"),
    ("kqv_out-N",     "attn_heads"),
]


def load(path, moksha):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) < 7 or p[0] != "T":
            continue
        if moksha:
            key = (int(p[2]), p[3])
        else:
            key = p[2]
        seg = line.split("s=")[1].split(" op=")[0].strip()
        vals = [float(x) for x in seg.split(",") if x.strip()]
        l2 = float(line.split("l2=")[1].split()[0])
        out[key] = (vals, l2)
    return out


def classify(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    diffs = [abs(x - y) for x, y in zip(a, b)]
    ndiff = sum(1 for d in diffs if d > 2e-3)
    la = sum(x * x for x in a) ** 0.5
    lb = sum(x * x for x in b) ** 0.5
    # permutation test: compare sorted multisets
    ca = Counter(round(x, 3) for x in a)
    cb = Counter(round(x, 3) for x in b)
    perm = sum((ca & cb).values()) / n
    if ndiff == 0:
        cls = "MATCH"
    elif perm > 0.9:
        cls = "PERMUTED (same values, different order)"
    elif abs(la - lb) / max(la, 1e-9) < 0.02:
        cls = "SAME NORM, different values"
    elif abs(diffs[0]) < 2e-3:
        cls = "SHARED PREFIX, diverges later"
    else:
        cls = "DIFFERENT"
    return ndiff, n, la, lb, perm, cls, max(diffs)


def main():
    ref = load(sys.argv[1], moksha=False)
    mok = load(sys.argv[2], moksha=True)
    layers = sorted({k[0] for k in mok})[: int(sys.argv[3]) if len(sys.argv) > 3 else 4]
    for l in layers:
        print(f"\n=== LAYER {l} ===")
        for rpat, mname in PAIRS:
            rkey = rpat.replace("N", str(l))
            if rkey not in ref or (l, mname) not in mok:
                continue
            a, _ = ref[rkey]
            b, _ = mok[(l, mname)]
            nd, n, la, lb, perm, cls, mx = classify(a, b)
            print(f"  {rkey:20s} {nd:4d}/{n:<4d} differ  l2 {la:9.3f} vs {lb:9.3f}  "
                  f"max|d|={mx:8.3f}  {cls}")


if __name__ == "__main__":
    main()
