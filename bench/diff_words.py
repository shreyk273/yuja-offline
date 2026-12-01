"""Compare two .words.json transcripts: word agreement, WER-style edit counts, timing drift.

    uv run python bench/diff_words.py reference.words.json other.words.json
"""

import difflib
import json
import re
import statistics
import sys


def load(p):
    d = json.load(open(p))
    return d["words"] if isinstance(d, dict) else d


def norm(t):
    return re.sub(r"[^\w']", "", t.lower())


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    na = [norm(w["text"]) for w in a]
    nb = [norm(w["text"]) for w in b]
    sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
    sub = ins = dele = 0
    drift = []
    examples = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            drift += [abs(a[i1 + k]["start"] - b[j1 + k]["start"]) for k in range(i2 - i1)]
            continue
        sub += min(i2 - i1, j2 - j1)
        dele += max(0, (i2 - i1) - (j2 - j1))
        ins += max(0, (j2 - j1) - (i2 - i1))
        if len(examples) < 25:
            examples.append((round(a[i1]["start"] if i1 < len(a) else 0), " ".join(w["text"] for w in a[i1:i2]),
                             " ".join(w["text"] for w in b[j1:j2])))
    n = len(na)
    print(f"reference words: {n}   other words: {len(nb)}")
    print(f"identical (normalised): {sum(len(x) for x in [na[i:i+s] for i, _, s in sm.get_matching_blocks()]) / n:.2%}")
    print(f"edits vs reference: {sub} sub, {dele} del, {ins} ins  ->  WER-style {(sub + dele + ins) / n:.2%}")
    print(f"start-time drift on matching words: median {statistics.median(drift) * 1000:.0f} ms, "
          f"p95 {sorted(drift)[int(len(drift) * .95)] * 1000:.0f} ms")
    print("\nfirst differences (t, reference | other):")
    for t, x, y in examples:
        print(f"  {t // 60:>3}:{t % 60:02d}  {x!r:45} | {y!r}")


if __name__ == "__main__":
    main()
