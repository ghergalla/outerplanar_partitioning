"""Command-line interface for outerplanar_partitioning (Gonçalves 2005 OPD)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import networkx as nx

from .adversarial import run_adversarial_search
from .demos import export_demos, serialize_opd_demo
from .generators import PlanarGraphSpec
from .goncalves import decompose_planar_graph
from .planar import count_edge_crossings, tutte_layout


def cmd_decompose(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    G = nx.Graph()
    if "nodes" in data:
        for v in data["nodes"]:
            G.add_node(v["id"] if isinstance(v, dict) else v)
    for e in data["edges"]:
        G.add_edge(e[0], e[1])

    pos = None
    if "pos" in data and isinstance(data["pos"], dict):
        pos = {int(k): (float(xy[0]), float(xy[1])) for k, xy in data["pos"].items()}

    res = decompose_planar_graph(G, pos=pos, audit=args.audit, record_events=True)
    if pos is None or count_edge_crossings(list(G.edges()), pos) > 0:
        pos = tutte_layout(res.triangulation) if res.triangulation is not None else {}

    spec = PlanarGraphSpec(
        name=data.get("name", Path(args.input).stem),
        category="CLI Input",
        description=data.get("description", ""),
        graph=G,
        pos=pos,
        triangulation=res.triangulation,
    )
    payload = serialize_opd_demo("cli", spec, res)
    out_str = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(out_str, encoding="utf-8")
        print(f"Wrote OPD result to {args.output}")
    else:
        print(out_str)
    return 0


def cmd_adversarial(args: argparse.Namespace) -> int:
    print(
        f"Running adversarial campaign: iterations={args.iterations}, "
        f"nodes=[{args.min_nodes}..{args.max_nodes}], seed={args.seed}, audit_every={args.audit_interval}"
    )
    rep = run_adversarial_search(
        iterations=args.iterations,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        seed=args.seed,
        audit_interval=args.audit_interval,
        subgraph_drop_interval=args.subgraph_interval,
    )
    summary = rep.to_summary_dict()
    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report to {args.output}")
    return 1 if rep.counterexample is not None else 0


def cmd_export_demos(args: argparse.Namespace) -> int:
    web_dir = Path(args.web_dir)
    payload = export_demos(web_dir, adversarial_iterations=args.adversarial_iterations)
    print(
        f"Exported {len(payload['demos'])} demos to {web_dir / 'demos.json'} and {web_dir / 'demos_data.js'}"
    )
    if payload["adversarial_summary"]:
        s = payload["adversarial_summary"]
        print(
            f"Adversarial summary: {s['graphs_tested']} graphs tested, "
            f"{s['mutations_applied']} mutations, {s['branches_hit']}/{s['total_branches']} proof branches hit, "
            f"counterexample_found={s['counterexample_found']}"
        )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Starting OPD Visualizer server at http://{args.host}:{args.port}")
    uvicorn.run("opd.server:app", host=args.host, port=args.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="opd",
        description="Daniel Gonçalves (2005) Outerplanar Partitioning Decomposition CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decompose", help="Decompose a planar graph JSON file into two outerplanar subgraphs")
    p_dec.add_argument("--input", "-i", required=True, help="Path to input JSON with 'edges' (and optional 'nodes', 'pos')")
    p_dec.add_argument("--output", "-o", help="Optional output JSON file")
    p_dec.add_argument("--audit", action="store_true", help="Enable full intermediate Property 13/14/17 invariant auditing")
    p_dec.set_defaults(func=cmd_decompose)

    p_adv = sub.add_parser("adversarial", help="Run adversarial mutation campaign to hunt for counterexamples")
    p_adv.add_argument("--iterations", "-n", type=int, default=300)
    p_adv.add_argument("--min-nodes", type=int, default=12)
    p_adv.add_argument("--max-nodes", type=int, default=60)
    p_adv.add_argument("--seed", type=int, default=2025)
    p_adv.add_argument("--audit-interval", type=int, default=25)
    p_adv.add_argument("--subgraph-interval", type=int, default=5)
    p_adv.add_argument("--output", "-o", help="Optional JSON report path")
    p_adv.set_defaults(func=cmd_adversarial)

    p_exp = sub.add_parser("export-demos", help="Regenerate web/demos.json and web/demos_data.js")
    p_exp.add_argument("--web-dir", default="web")
    p_exp.add_argument("--adversarial-iterations", type=int, default=180)
    p_exp.set_defaults(func=cmd_export_demos)

    p_srv = sub.add_parser("serve", help="Launch interactive HTML/JS visualizer + live Python API server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
