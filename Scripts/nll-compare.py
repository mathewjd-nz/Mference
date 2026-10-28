#!/usr/bin/env python3
"""Compare two MferenceCLI --score-out JSONL files of the same reference.

usage: nll-compare.py <baseline.jsonl> <candidate.jsonl>

Prints one line: token count, mean per-token NLL change (candidate minus
baseline, nats), argmax agreement between the two runs, mean KL(baseline ||
candidate) over the baseline's top-k ids, and the 95th percentile ΔNLL.

KL is approximated per token on the baseline's top-k ids only: both sides
are renormalised over that set; an id missing from the candidate's top-k takes
the candidate's lowest listed logprob. The percentile is nearest-rank on the
sorted per-token ΔNLL.
"""

import json
import math
import sys
from pathlib import Path


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("summary"):
            continue
        rows[row["index"]] = row
    return rows


def log_normalise(values):
    peak = max(values)
    total = peak + math.log(sum(math.exp(v - peak) for v in values))
    return [v - total for v in values]


def top_kl(base_top, cand_top):
    cand = {int(i): lp for i, lp in cand_top}
    floor = min(cand.values())
    ids = [int(i) for i, _ in base_top]
    p = log_normalise([lp for _, lp in base_top])
    q = log_normalise([cand.get(i, floor) for i in ids])
    return sum(math.exp(a) * (a - b) for a, b in zip(p, q))


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    base, cand = load(argv[1]), load(argv[2])
    if sorted(base) != sorted(cand):
        print("error: the two files cover different token indices", file=sys.stderr)
        return 1
    deltas, agree, kls = [], 0, []
    for index in sorted(base):
        b, c = base[index], cand[index]
        if b["token"] != c["token"]:
            print(f"error: token mismatch at index {index}", file=sys.stderr)
            return 1
        deltas.append(c["nll"] - b["nll"])
        agree += b["argmax"] == c["argmax"]
        kls.append(top_kl(b["top"], c["top"]))
    n = len(deltas)
    if n == 0:
        print("error: no token rows", file=sys.stderr)
        return 1
    ranked = sorted(deltas)
    p95 = ranked[max(0, math.ceil(0.95 * n) - 1)]
    # Normalise -0.0 so identical runs print 0.000000.
    fmt = lambda x: f"{x + 0.0:.6f}"
    print(f"tokens={n} mean_dnll={fmt(sum(deltas) / n)} argmax_agree={agree / n:.3f} "
          f"kl={fmt(sum(kls) / n)} p95_dnll={fmt(p95)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
