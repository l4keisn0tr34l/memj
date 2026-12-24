"""Diagnostic (c): A, B, D accuracy and B's closure with real steps encoded by the online encoder (as trained,
result.json) vs by the target encoder (result_diag_target.json). Prints a markdown table."""
import json
import sys

import numpy as np


def acc(path, mode="free_running", cat="memory", b="1-100"):
    return 100 * json.load(open(path))[mode]["bins"][b][cat]


def main(archs=("jepa", "jedi")):
    for arch in archs:
        for mode in ("free_running", "teacher_forced"):
            print(f"\n**{arch}, {mode}, memory cells 1-100**\n")
            print("| encoder for real steps | A (per seed) | B (per seed) | D (per seed) | B closure (B−A)/(D−A) |")
            print("|---|---|---|---|---|")
            for label, fn in (("online (as trained)", "result.json"), ("target (diagnostic)", "result_diag_target.json")):
                v = {x: [acc(f"runs/{arch}_revisit_{x}_s{s}/{fn}", mode) for s in range(3)] for x in "ABD"}
                m = {x: np.mean(v[x]) for x in v}
                cl = (m["B"] - m["A"]) / (m["D"] - m["A"])
                fmt = lambda x: f"{m[x]:.1f} ({' / '.join(f'{y:.1f}' for y in v[x])})"
                print(f"| {label} | {fmt('A')} | {fmt('B')} | {fmt('D')} | {cl:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1:] or ("jepa", "jedi"))
