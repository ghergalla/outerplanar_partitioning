#!/usr/bin/env python3
"""Standalone runner for an extended adversarial campaign against Gonçalves (2005) OPD."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opd.adversarial import run_adversarial_search


def main() -> int:
    rep = run_adversarial_search(
        iterations=500,
        min_nodes=12,
        max_nodes=60,
        seed=202505,
        audit_interval=25,
        subgraph_drop_interval=4,
    )
    summary = rep.to_summary_dict()
    print(json.dumps(summary, indent=2))
    if rep.counterexample is not None:
        print("\n!!! POTENTIAL COUNTEREXAMPLE FOUND !!!", file=sys.stderr)
        print(rep.counterexample.traceback_str, file=sys.stderr)
        return 1
    print(
        f"\nPASSED: {rep.graphs_tested} triangulations + {rep.subgraph_tests} non-triangulated "
        f"planar subgraphs ({rep.mutations_applied} mutations, {rep.audited_runs} fully audited) "
        f"with {rep.branches_hit}/{rep.total_branches} Gonçalves proof branches covered in "
        f"{rep.elapsed_seconds:.2f}s. Zero counterexamples found."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
