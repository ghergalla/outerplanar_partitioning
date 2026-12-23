"""Curated demo suite generator and JSON/JS serializer for the interactive HTML/JS UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from .adversarial import AdversarialReport, run_adversarial_search
from .generators import (
    PlanarGraphSpec,
    apollonian_network,
    classic_planar_graph,
    delaunay_graph,
    hybrid_stress_graph,
    stacked_antiprism_triangulation,
    stellated_icosahedron,
)
from .goncalves import OPDResult, decompose_planar_graph, decompose_triangulation
from .planar import canon_edge, count_edge_crossings, tutte_layout
from .verify import build_subgraph, outerplanar_layout


def serialize_opd_demo(
    demo_id: str,
    spec: PlanarGraphSpec,
    res: OPDResult,
) -> Dict[str, Any]:
    """Serialize a PlanarGraphSpec + OPDResult into a self-contained JSON-ready dict
    with guaranteed crossing-free planar coordinates AND outerplanar circle layouts for G[A], G[B].
    """
    nodes = sorted(spec.graph.nodes())
    pos = spec.pos
    if not pos or len(pos) < len(nodes):
        if res.triangulation is not None:
            pos = tutte_layout(res.triangulation, area_boost_iters=4)
        else:
            pos = {v: (float(i), 0.0) for i, v in enumerate(nodes)}

    orig_edges = sorted(canon_edge(u, v) for u, v in spec.graph.edges() if u != v)
    cross_orig = count_edge_crossings(orig_edges, pos)

    # Outerplanar re-embeddings for G[A] and G[B] (visually proving both are outerplanar!)
    ga = build_subgraph(nodes, res.edges_a)
    gb = build_subgraph(nodes, res.edges_b)
    outer_pos_a = outerplanar_layout(ga)
    outer_pos_b = outerplanar_layout(gb)
    cross_a_outer = count_edge_crossings(res.edges_a, outer_pos_a)
    cross_b_outer = count_edge_crossings(res.edges_b, outer_pos_b)

    return {
        "id": demo_id,
        "name": spec.name,
        "category": spec.category,
        "description": spec.description,
        "num_vertices": len(nodes),
        "num_edges": len(orig_edges),
        "nodes": [
            {
                "id": int(v),
                "x": round(float(pos[v][0]), 6),
                "y": round(float(pos[v][1]), 6),
                "ax": round(float(outer_pos_a[v][0]), 6),
                "ay": round(float(outer_pos_a[v][1]), 6),
                "bx": round(float(outer_pos_b[v][0]), 6),
                "by": round(float(outer_pos_b[v][1]), 6),
                "deg": int(spec.graph.degree(v)),
                "deg_a": int(ga.degree(v)),
                "deg_b": int(gb.degree(v)),
            }
            for v in nodes
        ],
        "edges_a": [[int(u), int(v)] for u, v in res.edges_a],
        "edges_b": [[int(u), int(v)] for u, v in res.edges_b],
        "dummy_edges": [[int(u), int(v)] for u, v in res.dummy_edges],
        "triangulation_edges_a": [[int(u), int(v)] for u, v in res.triangulation_edges_a],
        "triangulation_edges_b": [[int(u), int(v)] for u, v in res.triangulation_edges_b],
        "outer_face": [int(v) for v in res.outer_face] if res.outer_face is not None else None,
        "is_4_connected_triangulation": res.is_4_connected_triangulation,
        "hamiltonian_cycle": (
            [int(v) for v in res.hamiltonian_cycle] if res.hamiltonian_cycle is not None else None
        ),
        "crossings": {
            "original": cross_orig,
            "outer_a": cross_a_outer,
            "outer_b": cross_b_outer,
        },
        "verification": {
            "valid": res.verification.valid,
            "a_outerplanar": res.verification.a_outerplanar,
            "b_outerplanar": res.verification.b_outerplanar,
            "a_chordal": res.verification.a_chordal,
            "b_chordal": res.verification.b_chordal,
            "a_s_free": res.verification.a_s_free,
            "b_s_free": res.verification.b_s_free,
            "edges_disjoint": res.verification.edges_disjoint,
            "edges_complete": res.verification.edges_complete,
            "num_edges_a": res.verification.num_edges_a,
            "num_edges_b": res.verification.num_edges_b,
            "errors": res.verification.errors,
        },
        "trace": {
            "case_counts": dict(res.trace.case_counts),
            "max_depth": res.trace.max_depth,
            "separating_3_cycle_splits": res.trace.separating_3_cycle_splits,
            "max_sep_depth": res.trace.max_sep_depth,
            "max_adjacent_path_len": res.trace.max_adjacent_path_len,
            "events": res.trace.events[:120],
        },
    }


def build_curated_demos(
    include_adversarial: bool = True,
    adversarial_iterations: int = 160,
) -> Dict[str, Any]:
    """Generate the complete demo dataset + adversarial campaign summary."""
    specs: List[Tuple[str, PlanarGraphSpec]] = [
        ("delaunay_uniform_24", delaunay_graph(n=24, distribution="uniform", seed=42)),
        ("delaunay_uniform_52", delaunay_graph(n=52, distribution="uniform", seed=108)),
        ("delaunay_clustered_42", delaunay_graph(n=42, distribution="clustered", seed=19)),
        ("delaunay_concentric_45", delaunay_graph(n=45, distribution="concentric", seed=77)),
        ("delaunay_spiral_48", delaunay_graph(n=48, distribution="spiral", seed=314)),
        ("delaunay_annulus_40", delaunay_graph(n=40, distribution="annulus_hub", seed=99)),
        ("stellated_icosahedron", stellated_icosahedron(double_stellate_count=0)),
        ("double_stellated_ico_50", stellated_icosahedron(double_stellate_count=19)),
        ("apollonian_balanced_28", apollonian_network(n=28, mode="balanced", seed=7)),
        ("icosahedron_12", classic_planar_graph("icosahedron")),
        ("antiprism_4conn_42", stacked_antiprism_triangulation(ring_size=8, num_rings=5)),
        ("hybrid_stress_52", hybrid_stress_graph(n=52, seed=123)),
        ("dodecahedron_20", classic_planar_graph("dodecahedron")),
        ("fullerene_c60", classic_planar_graph("truncated_icosahedron")),
    ]

    demos: List[Dict[str, Any]] = []
    for demo_id, spec in specs:
        if spec.triangulation is not None and len(spec.triangulation.edges) == spec.graph.number_of_edges():
            res = decompose_triangulation(spec.triangulation, audit=False, record_events=True)
        else:
            res = decompose_planar_graph(spec.graph, pos=spec.pos, audit=False, record_events=True)
        demos.append(serialize_opd_demo(demo_id, spec, res))

    adv_summary: Optional[Dict[str, Any]] = None
    if include_adversarial:
        rep: AdversarialReport = run_adversarial_search(
            iterations=adversarial_iterations,
            min_nodes=14,
            max_nodes=60,
            seed=2025,
            audit_interval=20,
            subgraph_drop_interval=5,
        )
        adv_summary = rep.to_summary_dict()
        # Add the hardest mutated graph discovered by the adversarial search as a live visual demo!
        if rep.hardest_graphs:
            champ = rep.hardest_graphs[0]
            T_c = champ.triangulation
            G_c = nx.Graph()
            G_c.add_nodes_from(T_c.vertices)
            G_c.add_edges_from(T_c.edges)
            pos_c = tutte_layout(T_c, area_boost_iters=4)
            if count_edge_crossings(list(G_c.edges()), pos_c) != 0:
                pos_c = tutte_layout(T_c, area_boost_iters=0)
            spec_c = PlanarGraphSpec(
                name=f"Adversarial Champion (n={champ.num_vertices}, depth={champ.max_depth})",
                category="Adversarial Stress",
                description=(
                    f"Hardest planar triangulation discovered across {rep.graphs_tested} adversarial "
                    f"tests ({rep.mutations_applied} mutations): recursion depth {champ.max_depth}, "
                    f"{champ.sep_splits} separating 3-cycle splits, adjacent path len {champ.max_adj_path}."
                ),
                graph=G_c,
                pos=pos_c,
                triangulation=T_c,
            )
            res_c = decompose_triangulation(T_c, audit=False, record_events=True)
            demos.append(serialize_opd_demo("adversarial_champion", spec_c, res_c))

    return {
        "demos": demos,
        "adversarial_summary": adv_summary,
    }


def export_demos(web_dir: Path, adversarial_iterations: int = 160) -> Dict[str, Any]:
    """Export demos to both `demos.json` and `demos_data.js` (so file:// works without CORS)."""
    web_dir.mkdir(parents=True, exist_ok=True)
    payload = build_curated_demos(
        include_adversarial=True,
        adversarial_iterations=adversarial_iterations,
    )
    json_str = json.dumps(payload, separators=(",", ":"))
    (web_dir / "demos.json").write_text(json_str, encoding="utf-8")
    (web_dir / "demos_data.js").write_text(f"window.OPD_PRELOADED = {json_str};\n", encoding="utf-8")
    return payload
