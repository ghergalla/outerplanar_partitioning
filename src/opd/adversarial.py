"""Adversarial fuzzing and evolutionary mutation engine for testing Daniel Gonçalves's
(2005/2008) outerplanar edge partition proof and implementation.

Generates planar graphs up to ~50-60+ vertices and applies iterative planar-preserving
mutations (Pachner 2-2 flips, 1-3 stellar subdivisions, 2-4 edge splits, 3-1 degree-3
removals, valid edge contractions, outer-face rerooting, and edge-deletion subgraphs)
guided by structural stress and proof-branch coverage to hunt for counterexamples or
implementation edge cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import networkx as nx

from .generators import (
    apollonian_network,
    delaunay_graph,
    hybrid_stress_graph,
    stacked_antiprism_triangulation,
    stellated_icosahedron,
)
from .goncalves import OPDResult, decompose_planar_graph, decompose_triangulation
from .planar import (
    Edge,
    PlanarTriangulation,
    Vertex,
    canon_edge,
    canon_face,
    count_edge_crossings,
    triangulate_planar_graph,
    tutte_layout,
)


# ---------------------------------------------------------------------------
# Planar-Preserving Triangulation Mutation Operators
# ---------------------------------------------------------------------------

def _oriented_inner_faces(T: PlanarTriangulation) -> List[Tuple[Vertex, Vertex, Vertex]]:
    faces: List[Tuple[Vertex, Vertex, Vertex]] = []
    seen: Set[Tuple[Vertex, Vertex, Vertex]] = set()
    for u, nbrs in T.adj.items():
        for v in nbrs:
            w = T.inner_face_left_of(u, v)
            if w is not None:
                fk = canon_face(u, v, w)
                if fk not in seen:
                    seen.add(fk)
                    faces.append((u, v, w))
    return faces


def mutate_pachner_2_2_flip(T: PlanarTriangulation, rng: random.Random) -> Optional[PlanarTriangulation]:
    """Pachner 2-2 edge flip on an interior edge (u, v) shared by faces (u, v, w) and (v, u, z).
    Valid iff w != z and (w, z) is not already an edge of T.
    """
    oa, ob, oc = T.outer_face
    outer_edges = {canon_edge(oa, ob), canon_edge(ob, oc), canon_edge(oc, oa)}
    candidates = [e for e in T.edges if e not in outer_edges]
    rng.shuffle(candidates)

    for u, v in candidates:
        w = T.inner_face_left_of(u, v)  # CCW face (u, v, w)
        z = T.inner_face_left_of(v, u)  # CCW face (v, u, z)
        if w is None or z is None or w == z:
            continue
        if T.has_edge(w, z):
            continue

        # Update CCW rotation system in place on a copy
        adj = {k: list(vs) for k, vs in T.adj.items()}
        # Around u: CCW order has ..., z, v, w, ... -> remove v
        adj[u].remove(v)
        # Around v: CCW order has ..., w, u, z, ... -> remove u
        adj[v].remove(u)
        # Around w: CCW face (u, v, w) means next_ccw(w, u) == v;
        # after flip, faces are (u, z, w) and (z, v, w), so z goes between u and v in CCW order around w!
        idx_wu = adj[w].index(u)
        adj[w].insert(idx_wu + 1, z)
        # Around z: CCW face (v, u, z) means next_ccw(z, v) == u;
        # after flip, w goes between v and u in CCW order around z!
        idx_zv = adj[z].index(v)
        adj[z].insert(idx_zv + 1, w)
        return PlanarTriangulation(adj, T.outer_face)
    return None


def mutate_stellar_1_3(
    T: PlanarTriangulation, rng: random.Random, next_id: Optional[int] = None
) -> Optional[PlanarTriangulation]:
    """Insert a new vertex inside a random inner triangular face (a, b, c) connected to a, b, c.
    Creates a new separating 3-cycle (a, b, c) whenever |V(T)| >= 4.
    """
    faces = _oriented_inner_faces(T)
    if not faces:
        return None
    a, b, c = rng.choice(faces)
    if next_id is None:
        int_verts = [v for v in T.vertices if isinstance(v, int)]
        x = (max(int_verts) + 1) if int_verts else 0
    else:
        x = next_id

    adj = {k: list(vs) for k, vs in T.adj.items()}
    # In CCW face (a, b, c):
    # Around a: next_ccw(a, b) == c -> insert x right after b
    adj[a].insert(adj[a].index(b) + 1, x)
    # Around b: next_ccw(b, c) == a -> insert x right after c
    adj[b].insert(adj[b].index(c) + 1, x)
    # Around c: next_ccw(c, a) == b -> insert x right after a
    adj[c].insert(adj[c].index(a) + 1, x)
    # Around x: CCW order of neighbors is [a, b, c]
    adj[x] = [a, b, c]
    return PlanarTriangulation(adj, T.outer_face)


def mutate_edge_split_2_4(
    T: PlanarTriangulation, rng: random.Random, next_id: Optional[int] = None
) -> Optional[PlanarTriangulation]:
    """Split an interior edge (u, v) shared by CCW faces (u, v, w) and (v, u, z) by inserting
    a new degree-4 vertex x adjacent to (u, z, v, w). Preserves 4-connectivity!
    """
    oa, ob, oc = T.outer_face
    outer_edges = {canon_edge(oa, ob), canon_edge(ob, oc), canon_edge(oc, oa)}
    candidates = [e for e in T.edges if e not in outer_edges]
    if not candidates:
        return None
    u, v = rng.choice(candidates)
    w = T.inner_face_left_of(u, v)
    z = T.inner_face_left_of(v, u)
    if w is None or z is None or w == z:
        return None

    if next_id is None:
        int_verts = [k for k in T.vertices if isinstance(k, int)]
        x = (max(int_verts) + 1) if int_verts else 0
    else:
        x = next_id

    adj = {k: list(vs) for k, vs in T.adj.items()}
    # Around u: v sits between z and w -> replace v with x
    adj[u][adj[u].index(v)] = x
    # Around v: u sits between w and z -> replace u with x
    adj[v][adj[v].index(u)] = x
    # Around w: next_ccw(w, u) == v -> insert x after u
    adj[w].insert(adj[w].index(u) + 1, x)
    # Around z: next_ccw(z, v) == u -> insert x after v
    adj[z].insert(adj[z].index(v) + 1, x)
    # Around x: CCW order around x is [u, z, v, w]
    adj[x] = [u, z, v, w]
    return PlanarTriangulation(adj, T.outer_face)


def mutate_delete_deg3_3_1(T: PlanarTriangulation, rng: random.Random) -> Optional[PlanarTriangulation]:
    """Delete an interior degree-3 vertex x, merging its 3 surrounding triangles into 1."""
    if len(T.vertices) <= 4:
        return None
    outer_set = set(T.outer_face)
    deg3 = [v for v, nbrs in T.adj.items() if len(nbrs) == 3 and v not in outer_set]
    if not deg3:
        return None
    x = rng.choice(deg3)
    adj = {k: list(vs) for k, vs in T.adj.items() if k != x}
    for nbr in T.adj[x]:
        adj[nbr].remove(x)
    return PlanarTriangulation(adj, T.outer_face)


def mutate_contract_edge(T: PlanarTriangulation, rng: random.Random) -> Optional[PlanarTriangulation]:
    """Contract an interior edge (u, v) that belongs to no separating 3-cycle (i.e. |N(u) & N(v)| == 2)
    and has at least one endpoint not on the outer face.
    """
    if len(T.vertices) <= 4:
        return None
    outer_set = set(T.outer_face)
    candidates = list(T.edges)
    rng.shuffle(candidates)

    for u, v in candidates:
        # Ensure we don't contract an edge with BOTH endpoints on outer_face
        if u in outer_set and v in outer_set:
            continue
        # Keep the outer vertex if one is on the outer face
        if v in outer_set:
            u, v = v, u
        # u is kept, v is deleted
        nu = set(T.adj[u])
        nv = set(T.adj[v])
        if len(nu & nv) != 2:
            # Contraction would create parallel edges (u, v lies in a separating 3-cycle)
            continue
        w = T.inner_face_left_of(u, v)
        z = T.inner_face_left_of(v, u)
        if w is None or z is None:
            continue

        adj = {k: list(vs) for k, vs in T.adj.items()}
        # Around v: CCW neighbors are [..., w, u, z, ...]. Extract the open CCW arc strictly from z to w!
        vnbrs = adj[v]
        dv = len(vnbrs)
        iz = vnbrs.index(z)
        arc: List[Vertex] = []
        idx = (iz + 1) % dv
        while vnbrs[idx] != w:
            if vnbrs[idx] != u:
                arc.append(vnbrs[idx])
            idx = (idx + 1) % dv
        # Around u: replace v (which sits between z and w) with `arc`
        iu = adj[u].index(v)
        adj[u] = adj[u][:iu] + arc + adj[u][iu + 1 :]
        # For every vertex y in arc, replace v with u
        for y in arc:
            adj[y][adj[y].index(v)] = u
        # Remove v from w and z
        adj[w].remove(v)
        adj[z].remove(v)
        del adj[v]
        return PlanarTriangulation(adj, T.outer_face)
    return None


def mutate_reroot_outer_face(T: PlanarTriangulation, rng: random.Random) -> Optional[PlanarTriangulation]:
    """Choose a random inner triangular face as the new outer face."""
    faces = _oriented_inner_faces(T)
    if not faces:
        return None
    f = rng.choice(faces)
    return T.reroot_outer_face(f)


def relabel_contiguous(T: PlanarTriangulation) -> PlanarTriangulation:
    """Relabel vertices of T to 0..n-1 cleanly."""
    verts = sorted(T.vertices, key=lambda x: (0, x) if isinstance(x, int) else (1, str(x)))
    mp = {v: i for i, v in enumerate(verts)}
    adj = {mp[u]: [mp[w] for w in nbrs] for u, nbrs in T.adj.items()}
    oa, ob, oc = T.outer_face
    return PlanarTriangulation(adj, (mp[oa], mp[ob], mp[oc]))


# ---------------------------------------------------------------------------
# Adversarial Counterexample Hunter
# ---------------------------------------------------------------------------

ALL_PROOF_CASES = (
    "Base_K3",
    "Case_1.1",
    "Case_1.2",
    "Case_1.3",
    "Case_1.4.1",
    "Case_1.4.2",
    "Case_2.1",
    "Case_2.2.1",
    "Case_2.2.2",
    "Case_2.2.3",
    "Case_2.2.4",
    "Prop17_Sep3Split",
)


@dataclass
class FailureRecord:
    error_type: str
    message: str
    traceback_str: str
    num_vertices: int
    num_edges: int
    outer_face: Optional[Tuple[int, int, int]]
    edges: List[Tuple[int, int]]
    mutation_history: List[str]
    is_minimized: bool = False


@dataclass
class HardGraphRecord:
    label: str
    score: float
    num_vertices: int
    num_edges: int
    max_depth: int
    sep_splits: int
    max_adj_path: int
    case_counts: Dict[str, int]
    triangulation: PlanarTriangulation


@dataclass
class AdversarialReport:
    iterations: int
    graphs_tested: int
    subgraph_tests: int
    mutations_applied: int
    audited_runs: int
    elapsed_seconds: float
    max_nodes_tested: int
    branch_coverage: Dict[str, int]
    branches_hit: int
    total_branches: int
    counterexample: Optional[FailureRecord] = None
    hardest_graphs: List[HardGraphRecord] = field(default_factory=list)
    mutation_counts: Dict[str, int] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "iterations": self.iterations,
            "graphs_tested": self.graphs_tested,
            "subgraph_tests": self.subgraph_tests,
            "mutations_applied": self.mutations_applied,
            "audited_runs": self.audited_runs,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "max_nodes_tested": self.max_nodes_tested,
            "branch_coverage": dict(self.branch_coverage),
            "branches_hit": self.branches_hit,
            "total_branches": self.total_branches,
            "counterexample_found": self.counterexample is not None,
            "counterexample": (
                {
                    "error_type": self.counterexample.error_type,
                    "message": self.counterexample.message,
                    "num_vertices": self.counterexample.num_vertices,
                    "num_edges": self.counterexample.num_edges,
                    "edges": self.counterexample.edges,
                    "outer_face": self.counterexample.outer_face,
                    "is_minimized": self.counterexample.is_minimized,
                }
                if self.counterexample is not None
                else None
            ),
            "mutation_counts": dict(self.mutation_counts),
            "hardest_graphs": [
                {
                    "label": h.label,
                    "score": round(h.score, 2),
                    "num_vertices": h.num_vertices,
                    "num_edges": h.num_edges,
                    "max_depth": h.max_depth,
                    "sep_splits": h.sep_splits,
                    "max_adj_path": h.max_adj_path,
                    "case_counts": dict(h.case_counts),
                }
                for h in self.hardest_graphs
            ],
        }


def _seed_pool(max_nodes: int, rng: random.Random) -> List[Tuple[str, PlanarTriangulation]]:
    """Build a diverse initial seed pool targeting different planar structures."""
    seeds: List[Tuple[str, PlanarTriangulation]] = []
    n_mid = max(12, min(max_nodes, 42))
    n_hi = max(16, min(max_nodes, 56))

    # 1. Delaunay seeds across distributions
    for dist in ("uniform", "clustered", "concentric", "spiral", "annulus_hub"):
        n = rng.randint(max(12, max_nodes // 2), max_nodes)
        spec = delaunay_graph(n=n, distribution=dist, seed=rng.randint(1, 100000), bounding_triangle=True)
        T, _ = triangulate_planar_graph(spec.graph, pos=spec.pos)
        seeds.append((f"Delaunay-{dist}({n})", T))

    # 2. Apollonian networks (deep nested & balanced)
    for mode in ("deep_nested", "balanced"):
        spec = apollonian_network(n=n_mid, mode=mode, seed=rng.randint(1, 100000), compute_layout=False)
        assert spec.triangulation is not None
        seeds.append((f"Apollonian-{mode}({n_mid})", spec.triangulation))

    # 3. Stellated icosahedron (Kedlaya-style)
    extra = max(0, min(25, max_nodes - 31))
    spec_ico = stellated_icosahedron(double_stellate_count=extra)
    assert spec_ico.triangulation is not None
    seeds.append((f"StellatedIco({spec_ico.graph.number_of_nodes()})", spec_ico.triangulation))

    # 4. 4-connected stacked antiprism
    rings = max(2, min(7, (max_nodes - 2) // 8))
    spec_ap = stacked_antiprism_triangulation(ring_size=8, num_rings=rings)
    assert spec_ap.triangulation is not None
    seeds.append((f"Antiprism4Conn({spec_ap.graph.number_of_nodes()})", spec_ap.triangulation))

    # 5. Hybrid stress graph
    spec_hy = hybrid_stress_graph(n=n_hi, seed=rng.randint(1, 100000))
    assert spec_hy.triangulation is not None
    seeds.append((f"HybridStress({spec_hy.graph.number_of_nodes()})", spec_hy.triangulation))

    return seeds


def _stress_score(res: OPDResult, n: int) -> float:
    """Fitness score rewarding deep recursion, rare cases, long adjacent paths, and nested sep-3-cycles."""
    cc = res.trace.case_counts
    rare_bonus = (
        18.0 * cc.get("Case_2.2.3", 0)
        + 12.0 * cc.get("Case_2.2.4", 0)
        + 10.0 * cc.get("Case_1.4.2", 0)
    )
    return (
        2.5 * res.trace.max_depth
        + 4.0 * res.trace.max_adjacent_path_len
        + 1.8 * res.trace.separating_3_cycle_splits
        + 3.0 * res.trace.max_sep_depth
        + rare_bonus
        + 0.3 * n
    )


def _minimize_failing_triangulation(
    T: PlanarTriangulation, rng: random.Random
) -> PlanarTriangulation:
    """Delta-debugging shrinker: repeatedly tries to reduce a failing triangulation
    (via deg-3 deletions or safe edge contractions) while preserving failure.
    """
    cur = relabel_contiguous(T)
    improved = True
    while improved and len(cur.vertices) > 4:
        improved = False
        # Try deleting each degree-3 vertex
        outer_set = set(cur.outer_face)
        for v in list(cur.vertices):
            if v in outer_set or len(cur.adj[v]) != 3:
                continue
            adj = {k: list(vs) for k, vs in cur.adj.items() if k != v}
            for nbr in cur.adj[v]:
                adj[nbr].remove(v)
            cand = relabel_contiguous(PlanarTriangulation(adj, cur.outer_face))
            try:
                decompose_triangulation(cand, audit=True, record_events=False)
            except Exception:
                cur = cand
                improved = True
                break
        if improved:
            continue
        # Try random edge contractions
        for _ in range(min(30, len(cur.edges))):
            cand = mutate_contract_edge(cur, rng)
            if cand is None:
                continue
            cand = relabel_contiguous(cand)
            try:
                decompose_triangulation(cand, audit=True, record_events=False)
            except Exception:
                cur = cand
                improved = True
                break
    return cur


def run_adversarial_search(
    iterations: int = 250,
    min_nodes: int = 10,
    max_nodes: int = 60,
    seed: int = 2025,
    audit_interval: int = 10,
    subgraph_drop_interval: int = 5,
    max_seconds: Optional[float] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> AdversarialReport:
    """Run an adversarial evolutionary fuzzing campaign searching for a planar graph
    (up to `max_nodes` vertices) that breaks Gonçalves's 2005 OPD proof or implementation.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)

    branch_cov: Dict[str, int] = {k: 0 for k in ALL_PROOF_CASES}
    mut_counts: Dict[str, int] = {
        "pachner_2_2_flip": 0,
        "stellar_1_3": 0,
        "edge_split_2_4": 0,
        "delete_deg3_3_1": 0,
        "contract_edge": 0,
        "reroot_outer_face": 0,
    }

    graphs_tested = 0
    subgraph_tests = 0
    mutations_applied = 0
    audited_runs = 0
    max_n_seen = 0

    elite: List[HardGraphRecord] = []

    def evaluate_triangulation(
        label: str,
        T: PlanarTriangulation,
        history: List[str],
        do_audit: bool,
    ) -> Optional[FailureRecord]:
        nonlocal graphs_tested, audited_runs, max_n_seen
        n = len(T.vertices)
        max_n_seen = max(max_n_seen, n)
        graphs_tested += 1
        if do_audit:
            audited_runs += 1
        try:
            res = decompose_triangulation(T, audit=do_audit, record_events=False)
            # Additional independent sanity check: Hamiltonian cycle if 4-connected
            if res.is_4_connected_triangulation and res.hamiltonian_cycle is not None:
                hc = res.hamiltonian_cycle
                assert len(hc) == n and len(set(hc)) == n, "Invalid Hamiltonian cycle vertex count"
                for k in range(n):
                    assert T.has_edge(hc[k], hc[(k + 1) % n]), "Hamiltonian cycle uses non-edge"
        except Exception as exc:
            # Failure detected! Minimize and report!
            min_T = _minimize_failing_triangulation(T, rng)
            min_edges = sorted((int(u), int(v)) for u, v in min_T.edges)
            oa, ob, oc = min_T.outer_face
            return FailureRecord(
                error_type=type(exc).__name__,
                message=str(exc),
                traceback_str=traceback.format_exc(),
                num_vertices=len(min_T.vertices),
                num_edges=len(min_T.edges),
                outer_face=(int(oa), int(ob), int(oc)),
                edges=min_edges,
                mutation_history=list(history),
                is_minimized=(len(min_T.vertices) < len(T.vertices)),
            )

        # Update proof branch coverage
        for k, v in res.trace.case_counts.items():
            branch_cov[k] = branch_cov.get(k, 0) + v

        # Update elite population
        score = _stress_score(res, n)
        rec = HardGraphRecord(
            label=label,
            score=score,
            num_vertices=n,
            num_edges=len(T.edges),
            max_depth=res.trace.max_depth,
            sep_splits=res.trace.separating_3_cycle_splits,
            max_adj_path=res.trace.max_adjacent_path_len,
            case_counts=dict(res.trace.case_counts),
            triangulation=T,
        )
        elite.append(rec)
        elite.sort(key=lambda r: r.score, reverse=True)
        if len(elite) > 12:
            del elite[12:]
        return None

    # Evaluate initial seed pool (audit first 2 seeds when auditing is enabled)
    seeds = _seed_pool(max_nodes, rng)
    for s_idx, (s_label, s_T) in enumerate(seeds):
        fail = evaluate_triangulation(
            s_label,
            relabel_contiguous(s_T),
            [f"seed:{s_label}"],
            do_audit=(audit_interval > 0 and s_idx < 2),
        )
        if fail is not None:
            return AdversarialReport(
                iterations=0,
                graphs_tested=graphs_tested,
                subgraph_tests=subgraph_tests,
                mutations_applied=mutations_applied,
                audited_runs=audited_runs,
                elapsed_seconds=time.perf_counter() - t0,
                max_nodes_tested=max_n_seen,
                branch_coverage=branch_cov,
                branches_hit=sum(1 for k in ALL_PROOF_CASES if branch_cov.get(k, 0) > 0),
                total_branches=len(ALL_PROOF_CASES),
                counterexample=fail,
                hardest_graphs=elite[:5],
                mutation_counts=mut_counts,
            )

    # Iterative adversarial mutation loop
    completed_iters = 0
    for it in range(1, iterations + 1):
        if max_seconds is not None and (time.perf_counter() - t0) >= max_seconds:
            break

        # Pick parent from elite pool (80%) or fresh random Delaunay (20%)
        if elite and rng.random() < 0.82:
            parent_rec = rng.choice(elite[: min(len(elite), 8)])
            cur_T = parent_rec.triangulation
            history = [f"parent:{parent_rec.label}"]
        else:
            dist = rng.choice(("uniform", "clustered", "concentric", "spiral", "annulus_hub"))
            n_new = rng.randint(min_nodes, max_nodes)
            spec = delaunay_graph(n=n_new, distribution=dist, seed=rng.randint(1, 10**7), bounding_triangle=True)
            cur_T, _ = triangulate_planar_graph(spec.graph, pos=spec.pos)
            history = [f"fresh:Delaunay-{dist}({n_new})"]

        # Apply 1 to 4 chained planar-preserving mutations
        burst = rng.randint(1, 4)
        for _ in range(burst):
            n_cur = len(cur_T.vertices)
            ops: List[str] = ["pachner_2_2_flip", "pachner_2_2_flip", "reroot_outer_face"]
            if n_cur < max_nodes:
                ops.extend(["stellar_1_3", "edge_split_2_4", "edge_split_2_4"])
            if n_cur > min_nodes:
                ops.extend(["delete_deg3_3_1", "contract_edge"])
            op = rng.choice(ops)

            nxt: Optional[PlanarTriangulation] = None
            if op == "pachner_2_2_flip":
                nxt = mutate_pachner_2_2_flip(cur_T, rng)
            elif op == "stellar_1_3":
                nxt = mutate_stellar_1_3(cur_T, rng)
            elif op == "edge_split_2_4":
                nxt = mutate_edge_split_2_4(cur_T, rng)
            elif op == "delete_deg3_3_1":
                nxt = mutate_delete_deg3_3_1(cur_T, rng)
            elif op == "contract_edge":
                nxt = mutate_contract_edge(cur_T, rng)
            elif op == "reroot_outer_face":
                nxt = mutate_reroot_outer_face(cur_T, rng)

            if nxt is not None:
                cur_T = nxt
                mut_counts[op] += 1
                mutations_applied += 1
                history.append(op)

        cur_T = relabel_contiguous(cur_T)
        do_audit = (audit_interval > 0) and (it % audit_interval == 0)
        fail = evaluate_triangulation(f"Mutated-iter{it}(n={len(cur_T.vertices)})", cur_T, history, do_audit)
        if fail is not None:
            return AdversarialReport(
                iterations=it,
                graphs_tested=graphs_tested,
                subgraph_tests=subgraph_tests,
                mutations_applied=mutations_applied,
                audited_runs=audited_runs,
                elapsed_seconds=time.perf_counter() - t0,
                max_nodes_tested=max_n_seen,
                branch_coverage=branch_cov,
                branches_hit=sum(1 for k in ALL_PROOF_CASES if branch_cov.get(k, 0) > 0),
                total_branches=len(ALL_PROOF_CASES),
                counterexample=fail,
                hardest_graphs=elite[:5],
                mutation_counts=mut_counts,
            )

        # Periodically test a non-triangulated planar subgraph (dropping 10-45% of edges)
        if subgraph_drop_interval > 0 and it % subgraph_drop_interval == 0:
            subgraph_tests += 1
            G_sub = nx.Graph()
            G_sub.add_nodes_from(cur_T.vertices)
            drop_rate = rng.uniform(0.10, 0.45)
            kept = [e for e in cur_T.edges if rng.random() >= drop_rate]
            G_sub.add_edges_from(kept)
            try:
                decompose_planar_graph(G_sub, audit=False, record_events=False)
            except Exception as exc:
                return AdversarialReport(
                    iterations=it,
                    graphs_tested=graphs_tested,
                    subgraph_tests=subgraph_tests,
                    mutations_applied=mutations_applied,
                    audited_runs=audited_runs,
                    elapsed_seconds=time.perf_counter() - t0,
                    max_nodes_tested=max_n_seen,
                    branch_coverage=branch_cov,
                    branches_hit=sum(1 for k in ALL_PROOF_CASES if branch_cov.get(k, 0) > 0),
                    total_branches=len(ALL_PROOF_CASES),
                    counterexample=FailureRecord(
                        error_type=type(exc).__name__,
                        message=f"[Non-triangulated subgraph] {exc}",
                        traceback_str=traceback.format_exc(),
                        num_vertices=G_sub.number_of_nodes(),
                        num_edges=G_sub.number_of_edges(),
                        outer_face=None,
                        edges=sorted((int(u), int(v)) for u, v in G_sub.edges()),
                        mutation_history=history + [f"drop_edges({drop_rate:.2f})"],
                        is_minimized=False,
                    ),
                    hardest_graphs=elite[:5],
                    mutation_counts=mut_counts,
                )

        completed_iters = it
        if progress_callback is not None:
            progress_callback(it, iterations)

    return AdversarialReport(
        iterations=completed_iters,
        graphs_tested=graphs_tested,
        subgraph_tests=subgraph_tests,
        mutations_applied=mutations_applied,
        audited_runs=audited_runs,
        elapsed_seconds=time.perf_counter() - t0,
        max_nodes_tested=max_n_seen,
        branch_coverage=branch_cov,
        branches_hit=sum(1 for k in ALL_PROOF_CASES if branch_cov.get(k, 0) > 0),
        total_branches=len(ALL_PROOF_CASES),
        counterexample=None,
        hardest_graphs=elite[:5],
        mutation_counts=mut_counts,
    )
