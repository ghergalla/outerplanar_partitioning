"""FastAPI backend for live Gonçalves 2005 OPD decomposition, Delaunay generation,
and adversarial counterexample hunting, paired with the interactive HTML/JS visualizer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import networkx as nx
from pydantic import BaseModel, Field

from .adversarial import run_adversarial_search
from .demos import export_demos, serialize_opd_demo
from .generators import (
    PlanarGraphSpec,
    apollonian_network,
    delaunay_graph,
    hybrid_stress_graph,
    stacked_antiprism_triangulation,
    stellated_icosahedron,
)
from .goncalves import decompose_planar_graph, decompose_triangulation
from .planar import count_edge_crossings, tutte_layout

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"

app = FastAPI(
    title="Outerplanar Partitioning (Gonçalves 2005)",
    description="Interactive visualizer, OPD engine, and adversarial fuzzer for Daniel Gonçalves's 2005 proof.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DecomposeRequest(BaseModel):
    name: str = "Custom Planar Graph"
    edges: List[Tuple[int, int]]
    nodes: Optional[List[int]] = None
    pos: Optional[Dict[str, Tuple[float, float]]] = None
    audit: bool = False


class GenerateRequest(BaseModel):
    family: str = "delaunay"
    distribution: str = "uniform"
    n: int = Field(default=36, ge=4, le=120)
    seed: int = 42
    bounding_triangle: bool = False


class AdversarialRequest(BaseModel):
    iterations: int = Field(default=150, ge=5, le=2000)
    min_nodes: int = Field(default=12, ge=4, le=60)
    max_nodes: int = Field(default=60, ge=6, le=80)
    seed: int = 2025
    audit_interval: int = Field(default=25, ge=0, le=200)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "live_backend": True}


@app.get("/api/demos")
def get_demos() -> Dict[str, Any]:
    demos_path = WEB_DIR / "demos.json"
    if not demos_path.exists():
        return export_demos(WEB_DIR, adversarial_iterations=120)
    return json.loads(demos_path.read_text(encoding="utf-8"))


@app.post("/api/decompose")
def api_decompose(req: DecomposeRequest) -> Dict[str, Any]:
    G = nx.Graph()
    if req.nodes is not None:
        G.add_nodes_from(req.nodes)
    for u, v in req.edges:
        if u != v:
            G.add_edge(int(u), int(v))

    # Relabel cleanly if needed (keep original ints)
    pos_map: Optional[Dict[int, Tuple[float, float]]] = None
    if req.pos is not None:
        try:
            pos_map = {int(k): (float(xy[0]), float(xy[1])) for k, xy in req.pos.items()}
        except Exception:
            pos_map = None

    try:
        res = decompose_planar_graph(G, pos=pos_map, audit=req.audit, record_events=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OPD error: {exc}") from exc

    # Ensure crossing-free layout
    if pos_map is None or not all(v in pos_map for v in G.nodes()) or count_edge_crossings(list(G.edges()), pos_map) > 0:
        if res.triangulation is not None:
            pos_map = tutte_layout(res.triangulation, area_boost_iters=4)
            if count_edge_crossings(list(G.edges()), pos_map) > 0:
                pos_map = tutte_layout(res.triangulation, area_boost_iters=0)
        else:
            pos_map = {v: (float(i), 0.0) for i, v in enumerate(sorted(G.nodes()))}

    spec = PlanarGraphSpec(
        name=req.name,
        category="Custom Input",
        description=f"User-supplied planar graph ({G.number_of_nodes()} vertices, {G.number_of_edges()} edges).",
        graph=G,
        pos=pos_map,
        triangulation=res.triangulation,
    )
    return serialize_opd_demo("custom_input", spec, res)


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> Dict[str, Any]:
    try:
        if req.family == "delaunay":
            spec = delaunay_graph(
                n=req.n,
                distribution=req.distribution,
                seed=req.seed,
                bounding_triangle=req.bounding_triangle,
            )
            res = decompose_planar_graph(spec.graph, pos=spec.pos, audit=False, record_events=True)
        elif req.family == "apollonian":
            mode = req.distribution if req.distribution in ("balanced", "deep_nested", "random") else "balanced"
            spec = apollonian_network(n=req.n, mode=mode, seed=req.seed)
            assert spec.triangulation is not None
            res = decompose_triangulation(spec.triangulation, audit=False, record_events=True)
        elif req.family == "antiprism":
            ring_size = 6 if req.n < 36 else 8
            num_rings = max(2, (req.n - 2) // ring_size)
            spec = stacked_antiprism_triangulation(ring_size=ring_size, num_rings=num_rings)
            assert spec.triangulation is not None
            res = decompose_triangulation(spec.triangulation, audit=False, record_events=True)
        elif req.family == "hybrid":
            spec = hybrid_stress_graph(n=max(28, req.n), seed=req.seed)
            assert spec.triangulation is not None
            res = decompose_triangulation(spec.triangulation, audit=False, record_events=True)
        elif req.family == "stellated_ico":
            extra = max(0, req.n - 31)
            spec = stellated_icosahedron(double_stellate_count=extra)
            assert spec.triangulation is not None
            res = decompose_triangulation(spec.triangulation, audit=False, record_events=True)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown family: {req.family}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return serialize_opd_demo(f"gen_{req.family}_{req.distribution}_{req.n}_{req.seed}", spec, res)


@app.post("/api/adversarial/run")
def api_adversarial_run(req: AdversarialRequest) -> Dict[str, Any]:
    if req.min_nodes > req.max_nodes:
        raise HTTPException(status_code=400, detail="min_nodes must be <= max_nodes")

    rep = run_adversarial_search(
        iterations=req.iterations,
        min_nodes=req.min_nodes,
        max_nodes=req.max_nodes,
        seed=req.seed,
        audit_interval=req.audit_interval,
        subgraph_drop_interval=5,
    )
    out: Dict[str, Any] = {"summary": rep.to_summary_dict(), "champion_demo": None}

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
                f"Hardest graph from live adversarial run ({rep.graphs_tested} graphs, "
                f"{rep.mutations_applied} mutations): depth {champ.max_depth}, "
                f"{champ.sep_splits} sep-3 splits, adj-path {champ.max_adj_path}."
            ),
            graph=G_c,
            pos=pos_c,
            triangulation=T_c,
        )
        res_c = decompose_triangulation(T_c, audit=False, record_events=True)
        out["champion_demo"] = serialize_opd_demo("live_adversarial_champion", spec_c, res_c)

    return out


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/{filename:path}")
    def serve_web_asset(filename: str) -> FileResponse:
        target = (WEB_DIR / filename).resolve()
        if target.is_file() and str(target).startswith(str(WEB_DIR.resolve())):
            return FileResponse(target)
        raise HTTPException(status_code=404, detail="Not found")
