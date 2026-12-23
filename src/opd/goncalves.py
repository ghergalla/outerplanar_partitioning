"""Exact implementation of Daniel Gonçalves's (2005/2008) proof:
"Edge partition of planar graphs into two outerplanar graphs" (STOC 2005 / JCTB preprint 2008).

Implements:
- Property 4 & Property 5 (Hamiltonian paths / cycles in 3-bounded W-triangulations)
- Property 13 & Property 14 (Crossed induction partitioning stellation T* of W-triangulations
  into two extendable Chordal Outerplanar Graphs A and B)
- Property 17 (Separating 3-cycle decomposition and gluing for arbitrary triangulations)
- Theorem 1 (Augmenting arbitrary planar graphs G to triangulations T, running Property 17,
  and restricting back to G[A] and G[B])
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from .planar import (
    Edge,
    PlanarTriangulation,
    Vertex,
    WTriangulation,
    canon_edge,
    canon_face,
    f_vertex_id,
    triangulate_planar_graph,
)
from .verify import (
    VerificationReport,
    verify_opd,
    verify_property_13_invariants,
    verify_property_14_invariants,
    verify_property_17_invariants,
)


@dataclass
class ProofTrace:
    """Records every inductive rule invoked during Gonçalves's proof."""

    case_counts: Dict[str, int] = field(default_factory=dict)
    max_depth: int = 0
    separating_3_cycle_splits: int = 0
    max_sep_depth: int = 0
    max_adjacent_path_len: int = 0
    events: List[Dict[str, Any]] = field(default_factory=list)
    record_events: bool = True

    def log(self, case: str, depth: int, detail: str = "") -> None:
        self.case_counts[case] = self.case_counts.get(case, 0) + 1
        if depth > self.max_depth:
            self.max_depth = depth
        if self.record_events and len(self.events) < 400:
            self.events.append({"case": case, "depth": depth, "detail": detail})


@dataclass
class OPDResult:
    """Complete result of Gonçalves's Outerplanar Partitioning Decomposition."""

    edges_a: List[Edge]
    edges_b: List[Edge]
    triangulation_edges_a: List[Edge]
    triangulation_edges_b: List[Edge]
    dummy_edges: List[Edge]
    outer_face: Optional[Tuple[Vertex, Vertex, Vertex]]
    is_4_connected_triangulation: bool
    hamiltonian_cycle: Optional[List[Vertex]]
    trace: ProofTrace
    verification: VerificationReport
    triangulation: Optional[PlanarTriangulation] = None


def _is_f_vertex(v: Vertex) -> bool:
    return isinstance(v, tuple) and len(v) == 4 and v[0] == "f"


def _strip_f_vertices(edges: Set[Edge]) -> Set[Edge]:
    return {e for e in edges if not (_is_f_vertex(e[0]) or _is_f_vertex(e[1]))}


def _reorient_triangulation_outer(
    T: PlanarTriangulation, target_outer: Tuple[Vertex, Vertex, Vertex]
) -> PlanarTriangulation:
    """Return a PlanarTriangulation representing the same plane triangulation T,
    oriented so that `target_outer = (a', b', c')` is the CCW outer_face (mirroring T if needed).
    """
    oa, ob, oc = T.outer_face
    a, b, c = target_outer
    ccw_shifts = {(oa, ob, oc), (ob, oc, oa), (oc, oa, ob)}
    cw_shifts = {(oa, oc, ob), (oc, ob, oa), (ob, oa, oc)}
    if (a, b, c) in ccw_shifts:
        return PlanarTriangulation(T.adj, (a, b, c))
    if (a, b, c) in cw_shifts:
        mirrored_adj = {u: list(reversed(nbrs)) for u, nbrs in T.adj.items()}
        return PlanarTriangulation(mirrored_adj, (a, b, c))
    raise ValueError(f"target_outer {target_outer} is not a permutation of {T.outer_face}")


def _compute_adjacent_path(
    W: WTriangulation,
    a_path: Sequence[Vertex],
    b_path: Sequence[Vertex],
    c_path: Sequence[Vertex],
) -> List[Vertex]:
    """Compute the adjacent path (d_1, ..., d_s) (excluding trailing a_1) per Section 2 (pp. 4-5).

    Preconditions:
    - W != K3 is a 3-bounded W-triangulation with 3-boundary a_path - b_path - c_path (CCW).
    - W has no chord a_i b_j or a_i c_j.
    """
    a1 = a_path[0]
    b1 = b_path[0]  # == a_p
    b2 = b_path[1]

    # d_1 is the unique vertex forming the inner triangular face (b_1, b_2, d_1)
    d1 = W.inner_face_left_of(b1, b2)
    if d1 is None or d1 == a1:
        raise AssertionError(f"Invalid d_1={d1} for boundary edge ({b1}, {b2})")

    a_tail = set(a_path[1:])  # {a_2, ..., a_p}
    excluded = a_tail | {b2}

    # V_a = neighbors of {a_2, ..., a_p} excluding {a_2, ..., a_p, b_2}
    va: Set[Vertex] = set()
    for ai in a_path[1:]:
        for nbr in W.adj[ai]:
            if nbr not in excluded:
                va.add(nbr)

    if d1 not in va or a1 not in va:
        raise AssertionError(f"d1={d1} or a1={a1} missing from V_a={va}")

    # Shortest path in W[V_a] from d_1 to a_1 via BFS
    parent: Dict[Vertex, Optional[Vertex]] = {d1: None}
    queue: deque[Vertex] = deque([d1])
    while queue:
        u = queue.popleft()
        if u == a1:
            break
        for v in W.adj[u]:
            if v in va and v not in parent:
                parent[v] = u
                queue.append(v)

    if a1 not in parent:
        raise AssertionError(f"No path from d1={d1} to a1={a1} in W[V_a]")

    # Reconstruct [d_1, ..., d_s, a_1]
    full_path: List[Vertex] = []
    cur: Optional[Vertex] = a1
    while cur is not None:
        full_path.append(cur)
        cur = parent[cur]
    full_path.reverse()

    assert full_path[0] == d1 and full_path[-1] == a1 and len(full_path) >= 2
    # Return [d_1, ..., d_s] (without trailing a_1)
    return full_path[:-1]


def _verify_3_boundary(
    W: WTriangulation,
    a_path: Sequence[Vertex],
    b_path: Sequence[Vertex],
    c_path: Sequence[Vertex],
) -> None:
    """Assert Definition 3: valid 3-boundary with no intra-path chords."""
    assert len(a_path) >= 2 and len(b_path) >= 2 and len(c_path) >= 2
    assert a_path[-1] == b_path[0]
    assert b_path[-1] == c_path[0]
    assert c_path[-1] == a_path[0]
    expected_outer = list(a_path[:-1]) + list(b_path[:-1]) + list(c_path[:-1])
    assert len(expected_outer) == len(W.outer_cycle), (
        f"3-boundary length mismatch: {len(expected_outer)} vs {len(W.outer_cycle)}"
    )
    assert set(expected_outer) == set(W.outer_cycle)
    # Check no intra-path chords
    for label, path in (("a", a_path), ("b", b_path), ("c", c_path)):
        L = len(path)
        for i in range(L):
            for j in range(i + 2, L):
                if W.has_edge(path[i], path[j]):
                    # In K3, the only length-2 paths have j >= i+2 impossible
                    raise AssertionError(
                        f"3-boundary violation: chord ({path[i]}, {path[j]}) on {label}-path {path}"
                    )


def _solve_property_13(
    W: WTriangulation,
    a_path: List[Vertex],
    b_path: List[Vertex],
    c_path: List[Vertex],
    trace: ProofTrace,
    depth: int = 0,
    audit: bool = False,
    compute_ham: bool = False,
) -> Tuple[Set[Edge], Set[Edge], Optional[List[Vertex]]]:
    """Property 13 (and optionally Property 4 Hamiltonian path from c_1 to b_1 through a_1 a_2).

    Returns (edges_A, edges_B, ham_path) on stellation W*.
    """
    if audit:
        _verify_3_boundary(W, a_path, b_path, c_path)

    p = len(a_path)
    q = len(b_path)
    r = len(c_path)

    # Base case: W == K_3 (m = 3 edges)
    if W.num_edges == 3:
        trace.log("Base_K3", depth, f"({a_path[0]}, {b_path[0]}, {c_path[0]})")
        a1, b1, c1 = a_path[0], b_path[0], c_path[0]
        v = f_vertex_id(a1, b1, c1)
        ea = {
            canon_edge(a1, b1),
            canon_edge(b1, c1),
            canon_edge(v, a1),
            canon_edge(v, b1),
        }
        eb = {
            canon_edge(a1, c1),
            canon_edge(v, c1),
        }
        ham = [c1, a1, b1] if compute_ham else None
        if audit:
            verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, ea, eb)
        return ea, eb, ham

    # Case 1.1: Chord a_1 b_i with 1 < i < q (0-indexed: b_idx in 1 .. q-2)
    a1 = a_path[0]
    for b_idx in range(1, q - 1):
        bi = b_path[b_idx]
        if W.has_edge(a1, bi):
            trace.log("Case_1.1", depth, f"chord a1-b{b_idx+1} ({a1},{bi})")
            # T1 inside CCW cycle [a1, bi, b_{i+1}, ..., b_q(=c1), c2, ..., c_{r-1}]
            # Required 3-boundary of T1: (bi, a1) - (c_r, ..., c_1) - (b_q, ..., b_i) -> REVERSE!
            cycle1_ccw = [a1] + b_path[b_idx:] + c_path[1:-1]
            T1 = W.extract_inside_cycle(cycle1_ccw, reverse_orientation=True)
            a1_p = [bi, a1]
            b1_p = list(reversed(c_path))  # [c_r=a1, ..., c_1=b_q]
            c1_p = list(reversed(b_path[b_idx:]))  # [b_q, ..., b_i]

            # T2 inside CCW cycle [a1, ..., a_p(=b1), b2, ..., bi] -> SAME (CCW)
            cycle2_ccw = a_path[:-1] + b_path[: b_idx + 1]
            T2 = W.extract_inside_cycle(cycle2_ccw, reverse_orientation=False)
            a2_p = list(a_path)
            b2_p = list(b_path[: b_idx + 1])
            c2_p = [bi, a1]

            A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)
            A2, B2, P2 = _solve_property_13(T2, a2_p, b2_p, c2_p, trace, depth + 1, audit, compute_ham)

            A = B1 | A2
            B = A1 | B2
            ham: Optional[List[Vertex]] = None
            if compute_ham:
                assert P1 is not None and P2 is not None
                # P1 goes from c_1 (=b_q) to a_1 ending with edge b_i a_1 -> drop trailing a_1
                assert P1[-1] == a1 and P1[-2] == bi and P2[0] == bi
                ham = P1[:-1] + P2[1:]
            if audit:
                verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, A, B)
            return A, B, ham

    # Case 1.2: Chord a_i b_j with 1 < i < p and 1 < j <= q (0-indexed: i in 1..p-2, j in 1..q-1)
    # Maximize j!
    best_12: Optional[Tuple[int, int]] = None
    for j in range(q - 1, 0, -1):
        bj = b_path[j]
        for i in range(1, p - 1):
            ai = a_path[i]
            if W.has_edge(ai, bj):
                best_12 = (i, j)
                break
        if best_12 is not None:
            break

    if best_12 is not None:
        i, j = best_12
        ai, bj = a_path[i], b_path[j]
        trace.log("Case_1.2", depth, f"chord a{i+1}-b{j+1} ({ai},{bj})")
        # T1 inside CCW cycle [a1, ..., ai, bj, ..., bq(=c1), c2, ..., c_{r-1}] -> SAME (CCW)
        cycle1_ccw = a_path[: i + 1] + b_path[j:] + c_path[1:-1]
        T1 = W.extract_inside_cycle(cycle1_ccw, reverse_orientation=False)
        a1_p = list(a_path[: i + 1])
        b1_p = [ai] + list(b_path[j:])
        c1_p = list(c_path)

        # T2 inside CCW cycle [ai, ..., ap(=b1), b2, ..., bj]
        # Required 3-boundary: (ai, bj) - (bj, ..., b1) - (ap, ..., ai) -> REVERSE!
        cycle2_ccw = a_path[i:-1] + b_path[: j + 1]
        T2 = W.extract_inside_cycle(cycle2_ccw, reverse_orientation=True)
        a2_p = [ai, bj]
        b2_p = list(reversed(b_path[: j + 1]))
        c2_p = list(reversed(a_path[i:]))

        A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)
        A2, B2, P2 = _solve_property_13(T2, a2_p, b2_p, c2_p, trace, depth + 1, audit, compute_ham)

        A = A1 | A2
        B = B1 | B2
        ham = None
        if compute_ham:
            assert P1 is not None and P2 is not None
            # P1: c1 -> ai; P2: b1 -> bj ending with (ai, bj) -> drop bj, reverse P2[:-1] to go ai -> b1
            assert P1[-1] == ai and P2[-1] == bj and P2[-2] == ai
            ham = P1 + list(reversed(P2[:-2]))
        if audit:
            verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, A, B)
        return A, B, ham

    # Case 1.3: Chord a_i c_j with 1 < i <= p and 1 < j < r (0-indexed: i in 1..p-1, j in 1..r-2)
    # Maximize i!
    best_13: Optional[Tuple[int, int]] = None
    for i in range(p - 1, 0, -1):
        ai = a_path[i]
        for j in range(1, r - 1):
            cj = c_path[j]
            if W.has_edge(ai, cj):
                best_13 = (i, j)
                break
        if best_13 is not None:
            break

    if best_13 is not None:
        i, j = best_13
        ai, cj = a_path[i], c_path[j]
        trace.log("Case_1.3", depth, f"chord a{i+1}-c{j+1} ({ai},{cj})")
        # T1 inside CCW cycle [a1, ..., ai, cj, ..., c_{r-1}] -> SAME (CCW)
        cycle1_ccw = a_path[: i + 1] + c_path[j:-1]
        T1 = W.extract_inside_cycle(cycle1_ccw, reverse_orientation=False)
        a1_p = list(a_path[: i + 1])
        b1_p = [ai, cj]
        c1_p = list(c_path[j:])

        # T2 inside CCW cycle [cj, ai, ..., ap(=b1), b2, ..., bq(=c1), c2, ..., c_{j-1}] -> SAME (CCW)
        cycle2_ccw = [cj] + a_path[i:-1] + b_path[:-1] + c_path[:j]
        T2 = W.extract_inside_cycle(cycle2_ccw, reverse_orientation=False)
        a2_p = [cj] + list(a_path[i:])
        b2_p = list(b_path)
        c2_p = list(c_path[: j + 1])

        A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)
        A2, B2, P2 = _solve_property_13(T2, a2_p, b2_p, c2_p, trace, depth + 1, audit, compute_ham)

        A = A1 | A2
        B = B1 | B2
        ham = None
        if compute_ham:
            assert P1 is not None and P2 is not None
            # P2 goes c1 -> ... -> cj -> ai -> ... -> b1; replace edge (cj, ai) by P1 (cj -> ai)
            idx_cj = P2.index(cj)
            assert P2[idx_cj + 1] == ai and P1[0] == cj and P1[-1] == ai
            ham = P2[:idx_cj] + P1 + P2[idx_cj + 2 :]
        if audit:
            verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, A, B)
        return A, B, ham

    # Case 1.4: No chord a_i b_j or a_i c_j -> compute adjacent path (d_1, ..., d_s, a_1)
    d_path = _compute_adjacent_path(W, a_path, b_path, c_path)
    s = len(d_path)
    if s > trace.max_adjacent_path_len:
        trace.max_adjacent_path_len = s
    ds = d_path[-1]

    # Pick minimum 1 < y <= p (0-indexed: y0 in 1..p-1) with edge (ds, a_y)
    y0: Optional[int] = None
    for cand in range(1, p):
        if W.has_edge(ds, a_path[cand]):
            y0 = cand
            break
    assert y0 is not None, f"ds={ds} has no neighbor on a_2..a_p"
    ay = a_path[y0]

    # Extract T_{d_s a_y}: CCW cycle [a1, ds, ay, ..., ap(=b1), b2, ..., bq(=c1), c2, ..., c_{r-1}]
    cycle_sub = [a1, ds] + a_path[y0:-1] + b_path[:-1] + c_path[:-1]
    T_sub = W.extract_inside_cycle(cycle_sub, reverse_orientation=False)

    A_prime, B_prime, PQ_prime = _solve_property_14(
        T_sub, a_path, b_path, c_path, d_path, s, y0 + 1, trace, depth + 1, audit, compute_ham
    )

    if y0 == 1:
        # Case 1.4.1: y = 2
        a2 = a_path[1]
        trace.log("Case_1.4.1", depth, f"ds={ds}, a2={a2}")
        v = f_vertex_id(a1, a2, ds)
        GA = {
            canon_edge(v, a1),
            canon_edge(a1, a2),
            canon_edge(a2, ds),
            canon_edge(ds, v),
            canon_edge(a1, ds),
        }
        GB = {canon_edge(a2, v)}
        A = A_prime | GA
        B = B_prime | GB
        ham = None
        if compute_ham:
            assert PQ_prime is not None
            P_p, Q_p = PQ_prime
            assert P_p[-1] == a1 and Q_p[0] == a2
            ham = P_p + Q_p
        if audit:
            verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, A, B)
        return A, B, ham

    # Case 1.4.2: y > 2
    trace.log("Case_1.4.2", depth, f"ds={ds}, y={y0+1}, ay={ay}")
    # e_1, ..., e_t = neighbors of ds inside (ds, a1, ..., ay) going CW from ay to a1
    e_nodes = W.neighbors_sweep_cw(ds, start=ay, end=a1)
    t = len(e_nodes)
    assert t >= 3 and e_nodes[0] == ay and e_nodes[-1] == a1

    # f-vertices ef[k] for triangle (ds, e[k], e[k+1]), k = 0 .. t-2 (paper's e'_{k+2})
    ef = [f_vertex_id(ds, e_nodes[k], e_nodes[k + 1]) for k in range(t - 1)]

    GA = set()
    for k in range(t - 1):
        GA.add(canon_edge(e_nodes[k], e_nodes[k + 1]))
    for k in range(t):
        GA.add(canon_edge(ds, e_nodes[k]))
    for k in range(t - 2):  # paper's e'_2 .. e'_{t-1}
        GA.add(canon_edge(e_nodes[k], ef[k]))
        GA.add(canon_edge(e_nodes[k + 1], ef[k]))
    # paper's e'_t (k = t-2)
    GA.add(canon_edge(ds, ef[t - 2]))
    GA.add(canon_edge(a1, ef[t - 2]))

    GB = set()
    for k in range(t - 2):
        GB.add(canon_edge(ds, ef[k]))
    GB.add(canon_edge(e_nodes[t - 2], ef[t - 2]))

    A_dbl = A_prime | GA
    B_dbl = B_prime | GB

    # T1 inside CCW cycle [a1, a2, ..., ay(=e[0]), e[1], ..., e[t-2]]
    # Required 3-boundary: (a2, a1) - (e_t, ..., e_1) - (a_y, ..., a_2) -> REVERSE!
    cycle1_ccw = a_path[: y0 + 1] + e_nodes[1:-1]
    T1 = W.extract_inside_cycle(cycle1_ccw, reverse_orientation=True)
    a1_p = [a_path[1], a1]
    b1_p = list(reversed(e_nodes))  # [e_t=a1, ..., e_1=ay]
    c1_p = list(reversed(a_path[1 : y0 + 1]))  # [a_y, ..., a_2]

    A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)
    A = A_dbl | A1
    B = B_dbl | B1

    ham = None
    if compute_ham:
        assert PQ_prime is not None and P1 is not None
        P_p, Q_p = PQ_prime
        # P1 goes from c1^(1)=a_y to b1^(1)=a_1 passing through (a2, a1) -> reverse P1 to go a1 -> ay!
        assert P1[0] == ay and P1[-1] == a1 and P_p[-1] == a1 and Q_p[0] == ay
        ham = P_p[:-1] + list(reversed(P1)) + Q_p[1:]

    if audit:
        verify_property_13_invariants(W.vertices, W.inner_faces, a_path, b_path, c_path, A, B)
    return A, B, ham


def _solve_property_14(
    T_cur: WTriangulation,
    a_path: List[Vertex],
    b_path: List[Vertex],
    c_path: List[Vertex],
    d_path: List[Vertex],  # [d_1, ..., d_s]
    x: int,  # 1-based index in 1..s
    y: int,  # 1-based index in 2..p
    trace: ProofTrace,
    depth: int = 0,
    audit: bool = False,
    compute_ham: bool = False,
) -> Tuple[Set[Edge], Set[Edge], Optional[Tuple[List[Vertex], List[Vertex]]]]:
    """Property 14 (and optionally Property 5 disjoint paths P: c1->a1, Q: ay->b1).

    `T_cur` is T_{d_x a_y} with CCW outer boundary
    [a1, d_s, ..., d_x, a_y, ..., a_p(=b1), b_2, ..., b_q(=c1), c_2, ..., c_{r-1}].
    """
    p = len(a_path)
    q = len(b_path)
    a1 = a_path[0]
    b1 = b_path[0]  # == a_p
    b2 = b_path[1]
    d1 = d_path[0]
    dx = d_path[x - 1]
    ay = a_path[y - 1]

    # Case 2.1: d_x a_y == d_1 a_p
    if x == 1 and y == p:
        trace.log("Case_2.1", depth, f"d1={d1}, ap={b1}")
        # T1 inside CCW cycle [a1, d_s, ..., d_1, b_2, ..., b_q(=c1), c_2, ..., c_{r-1}]
        cycle1_ccw = [a1] + list(reversed(d_path)) + b_path[1:-1] + c_path[:-1]
        # Check if T_cur has chord d_1 b_i for 2 < i <= q (0-indexed: b_path[2..q-1])
        has_d1_bi = any(T_cur.has_edge(d1, b_path[k]) for k in range(2, q))
        if not has_d1_bi:
            T1 = T_cur.extract_inside_cycle(cycle1_ccw, reverse_orientation=False)
            a1_p = [d1] + list(b_path[1:])
            b1_p = list(c_path)
            c1_p = [a1] + list(reversed(d_path))
        else:
            T1 = T_cur.extract_inside_cycle(cycle1_ccw, reverse_orientation=True)
            a1_p = [b2] + list(d_path) + [a1]
            b1_p = list(reversed(c_path))
            c1_p = list(reversed(b_path[1:]))

        A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)

        v = f_vertex_id(d1, b1, b2)
        GA = {
            canon_edge(d1, b1),
            canon_edge(b1, v),
            canon_edge(v, d1),
            canon_edge(b1, b2),
        }
        GB = {
            canon_edge(d1, b2),
            canon_edge(b2, v),
        }
        A = B1 | GA
        B = A1 | GB

        pq: Optional[Tuple[List[Vertex], List[Vertex]]] = None
        if compute_ham:
            assert P1 is not None
            # P1 connects c1 and a1 (possibly reversed if has_d1_bi flipped c_path!)
            if P1[0] == c_path[0] and P1[-1] == a1:
                P_res = P1
            else:
                assert P1[0] == a1 and P1[-1] == c_path[0]
                P_res = list(reversed(P1))
            pq = (P_res, [b1])

        if audit:
            verify_property_14_invariants(
                T_cur.vertices, T_cur.inner_faces, a_path, b_path, c_path, d_path, x, y, A, B
            )
        return A, B, pq

    # Case 2.2: d_x a_y != d_1 a_p
    # Find edge d_z a_w in E(T_cur) \ {d_x a_y} maximizing z first, then minimizing w
    best_zw: Optional[Tuple[int, int]] = None
    # By Jordan curve theorem, z is either x or x-1, and w >= y!
    # Check all valid (z, w) with 1 <= z <= x and y <= w <= p, (z, w) != (x, y)
    for z_cand in range(x, 0, -1):
        dz_v = d_path[z_cand - 1]
        for w_cand in range(y, p + 1):
            if z_cand == x and w_cand == y:
                continue
            aw_v = a_path[w_cand - 1]
            if T_cur.has_edge(dz_v, aw_v):
                best_zw = (z_cand, w_cand)
                break
        if best_zw is not None:
            break

    assert best_zw is not None, f"No edge d_z a_w found in T_{{d_{x} a_{y}}}"
    z, w = best_zw
    assert z in (x, x - 1), f"Unexpected z={z} for x={x} (expected x or x-1)"
    dz = d_path[z - 1]
    aw = a_path[w - 1]

    # Extract T_{d_z a_w} inside T_cur (CCW)
    # CCW cycle: [a1, d_s, ..., d_z, a_w, ..., a_p(=b1), b_2, ..., b_q(=c1), c_2, ..., c_{r-1}]
    cycle_sub = [a1] + list(reversed(d_path[z - 1 :])) + a_path[w - 1 : -1] + b_path[:-1] + c_path[:-1]
    T_sub = T_cur.extract_inside_cycle(cycle_sub, reverse_orientation=False)

    A_prime, B_prime, PQ_prime = _solve_property_14(
        T_sub, a_path, b_path, c_path, d_path, z, w, trace, depth + 1, audit, compute_ham
    )

    # Subcase 2.2.1: z == x and w == y + 1
    if z == x and w == y + 1:
        trace.log("Case_2.2.1", depth, f"d{x}={dx}, a{y}={ay}->a{w}={aw}")
        v = f_vertex_id(dx, ay, aw)
        GA = {canon_edge(v, dx), canon_edge(dx, ay), canon_edge(ay, v)}
        GB = {canon_edge(v, aw), canon_edge(aw, ay)}
        A = A_prime | GA
        B = B_prime | GB
        pq = None
        if compute_ham:
            assert PQ_prime is not None
            P_p, Q_p = PQ_prime
            assert Q_p[0] == aw
            pq = (P_p, [ay] + Q_p)
        if audit:
            verify_property_14_invariants(
                T_cur.vertices, T_cur.inner_faces, a_path, b_path, c_path, d_path, x, y, A, B
            )
        return A, B, pq

    # Subcase 2.2.2: z == x - 1 and w == y
    if z == x - 1 and w == y:
        trace.log("Case_2.2.2", depth, f"d{x}={dx}->d{z}={dz}, a{y}={ay}")
        v = f_vertex_id(dx, ay, dz)
        GA = {
            canon_edge(ay, dz),
            canon_edge(dz, v),
            canon_edge(v, dx),
            canon_edge(dx, ay),
            canon_edge(dx, dz),
        }
        GB = {canon_edge(ay, v)}
        A = A_prime | GA
        B = B_prime | GB
        pq = PQ_prime if compute_ham else None
        if audit:
            verify_property_14_invariants(
                T_cur.vertices, T_cur.inner_faces, a_path, b_path, c_path, d_path, x, y, A, B
            )
        return A, B, pq

    # Subcase 2.2.3: z == x and w > y + 1
    if z == x and w > y + 1:
        trace.log("Case_2.2.3", depth, f"d{x}={dx}, a{y}={ay}..a{w}={aw}")
        # e_1, ..., e_{t+1}: neighbors of dx inside (dx, ay, ..., aw) going CW from aw to ay
        e_nodes = T_cur.neighbors_sweep_cw(dx, start=aw, end=ay)
        t = len(e_nodes) - 1
        assert t >= 2 and e_nodes[0] == aw and e_nodes[-1] == ay

        ef = [f_vertex_id(dx, e_nodes[k], e_nodes[k + 1]) for k in range(t)]

        GA = set()
        for k in range(t - 1):  # e_1 e_2 .. e_{t-1} e_t (NOT e_t e_{t+1})
            GA.add(canon_edge(e_nodes[k], e_nodes[k + 1]))
        for k in range(t + 1):  # all spokes d_x e_1 .. d_x e_{t+1}
            GA.add(canon_edge(dx, e_nodes[k]))
        for k in range(t - 1):  # e'_1 .. e'_{t-1}
            GA.add(canon_edge(e_nodes[k], ef[k]))
            GA.add(canon_edge(e_nodes[k + 1], ef[k]))
        # e'_t (k = t-1, face (dx, e_t, e_{t+1}=ay)): support edge is dx ay (Fig. 32!)
        GA.add(canon_edge(dx, ef[t - 1]))
        GA.add(canon_edge(e_nodes[t], ef[t - 1]))

        GB = set()
        for k in range(t - 1):
            GB.add(canon_edge(dx, ef[k]))
        GB.add(canon_edge(e_nodes[t - 1], ef[t - 1]))
        GB.add(canon_edge(e_nodes[t - 1], e_nodes[t]))

        A_dbl = A_prime | GA
        B_dbl = B_prime | GB

        # T1 inside CCW cycle [ay(=e[t]), a_{y+1}, ..., aw(=e[0]), e[1], ..., e[t-1]] -> SAME (CCW)
        cycle1_ccw = a_path[y - 1 : w] + e_nodes[1:t]
        T1 = T_cur.extract_inside_cycle(cycle1_ccw, reverse_orientation=False)
        a1_p = [e_nodes[t - 1], e_nodes[t]]  # (e_t, e_{t+1}=a_y)
        b1_p = list(a_path[y - 1 : w])  # (a_y, ..., a_w)
        c1_p = list(e_nodes[:t])  # (e_1=a_w, ..., e_t)

        A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)

        A = A_dbl | B1
        B = B_dbl | A1

        pq = None
        if compute_ham:
            assert PQ_prime is not None and P1 is not None
            P_p, Q_p = PQ_prime
            # P1 goes from c1^(1)=a_w to b1^(1)=a_y -> reverse P1 to go a_y -> a_w!
            assert P1[0] == aw and P1[-1] == ay and Q_p[0] == aw
            pq = (P_p, list(reversed(P1)) + Q_p[1:])

        if audit:
            verify_property_14_invariants(
                T_cur.vertices, T_cur.inner_faces, a_path, b_path, c_path, d_path, x, y, A, B
            )
        return A, B, pq

    # Subcase 2.2.4: z == x - 1 and w > y
    assert z == x - 1 and w > y
    trace.log("Case_2.2.4", depth, f"d{x}={dx}->d{z}={dz}, a{y}={ay}..a{w}={aw}")
    # e_1..e_{t+1}: CW neighbors of dz from aw to dx
    e_nodes = T_cur.neighbors_sweep_cw(dz, start=aw, end=dx)
    t = len(e_nodes) - 1
    assert t >= 2 and e_nodes[0] == aw and e_nodes[-1] == dx

    # f_1..f_{u+2}: CCW neighbors of dx from ay to dz
    f_nodes = T_cur.neighbors_sweep_ccw(dx, start=ay, end=dz)
    u = len(f_nodes) - 2
    assert u >= 1 and f_nodes[0] == ay and f_nodes[-1] == dz and f_nodes[u] == e_nodes[t - 1]

    ef = [f_vertex_id(dz, e_nodes[k], e_nodes[k + 1]) for k in range(t)]
    ff = [f_vertex_id(dx, f_nodes[k], f_nodes[k + 1]) for k in range(u)]

    GA = set()
    # e_i e_{i+1} for 1 <= i <= t (includes e_t d_x)
    for k in range(t):
        GA.add(canon_edge(e_nodes[k], e_nodes[k + 1]))
    # d_z e_i for 1 <= i <= t+1 (includes d_z d_x)
    for k in range(t + 1):
        GA.add(canon_edge(dz, e_nodes[k]))
    # e'_1 .. e'_{t-1}
    for k in range(t - 1):
        GA.add(canon_edge(e_nodes[k], ef[k]))
        GA.add(canon_edge(e_nodes[k + 1], ef[k]))
    # e'_t (face (dz, e_t, dx)): support edge dz dx
    GA.add(canon_edge(dx, ef[t - 1]))
    GA.add(canon_edge(dz, ef[t - 1]))
    # f_i f_{i+1} for 1 <= i < u (NOT f_u e_t)
    for k in range(u - 1):
        GA.add(canon_edge(f_nodes[k], f_nodes[k + 1]))
    # d_x f_i for 1 <= i <= u
    for k in range(u):
        GA.add(canon_edge(dx, f_nodes[k]))
    # f'_1 .. f'_{u-1}
    for k in range(u - 1):
        GA.add(canon_edge(f_nodes[k], ff[k]))
        GA.add(canon_edge(f_nodes[k + 1], ff[k]))
    # f'_u (k = u-1, face (dx, f_u, e_t)): support edge dx e_t
    GA.add(canon_edge(f_nodes[u], ff[u - 1]))  # e_t - f'_u
    GA.add(canon_edge(dx, ff[u - 1]))

    GB = set()
    for k in range(t - 1):
        GB.add(canon_edge(dz, ef[k]))
    for k in range(u - 1):
        GB.add(canon_edge(dx, ff[k]))
    GB.add(canon_edge(f_nodes[u - 1], e_nodes[t - 1]))  # f_u - e_t
    GB.add(canon_edge(f_nodes[u - 1], ff[u - 1]))  # f_u - f'_u
    GB.add(canon_edge(e_nodes[t - 1], ef[t - 1]))  # e_t - e'_t

    A_dbl = A_prime | GA
    B_dbl = B_prime | GB

    # T1 inside CCW cycle [ay(=f[0]), ..., aw(=e[0]), e[1], ..., e[t-1], f[u-1], ..., f[1]]
    # Required 3-boundary: (e_t, f_u, ..., f_1) - (a_y, ..., a_w) - (e_1, ..., e_t) -> SAME (CCW)
    cycle1_ccw = a_path[y - 1 : w] + e_nodes[1:t] + list(reversed(f_nodes[1:u]))
    T1 = T_cur.extract_inside_cycle(cycle1_ccw, reverse_orientation=False)
    a1_p = [e_nodes[t - 1]] + list(reversed(f_nodes[:u]))  # (e_t, f_u, ..., f_1=a_y)
    b1_p = list(a_path[y - 1 : w])  # (a_y, ..., a_w)
    c1_p = list(e_nodes[:t])  # (e_1=a_w, ..., e_t)

    A1, B1, P1 = _solve_property_13(T1, a1_p, b1_p, c1_p, trace, depth + 1, audit, compute_ham)

    A = A_dbl | B1
    B = B_dbl | A1

    pq = None
    if compute_ham:
        assert PQ_prime is not None and P1 is not None
        P_p, Q_p = PQ_prime
        assert P1[0] == aw and P1[-1] == ay and Q_p[0] == aw
        pq = (P_p, list(reversed(P1)) + Q_p[1:])

    if audit:
        verify_property_14_invariants(
            T_cur.vertices, T_cur.inner_faces, a_path, b_path, c_path, d_path, x, y, A, B
        )
    return A, B, pq


def _solve_property_17(
    T: PlanarTriangulation,
    trace: ProofTrace,
    sep_depth: int = 0,
    audit: bool = False,
    compute_ham_if_4conn: bool = True,
) -> Tuple[Set[Edge], Set[Edge], Optional[List[Vertex]]]:
    """Property 17 (Section 5.2): Partition T* for any planar triangulation T with outer face (a, b, c)."""
    if sep_depth > trace.max_sep_depth:
        trace.max_sep_depth = sep_depth

    sep_cycles = T.find_separating_3_cycles()
    if not sep_cycles:
        # 4-connected triangulation (or K_3) -> apply Property 13 directly!
        a, b, c = T.outer_face
        W = T.to_w_triangulation((a, b, c))
        want_ham = compute_ham_if_4conn and sep_depth == 0
        ea, eb, ham_path = _solve_property_13(
            W, [a, b], [b, c], [c, a], trace, depth=0, audit=audit, compute_ham=want_ham
        )
        ham_cycle: Optional[List[Vertex]] = None
        if want_ham and ham_path is not None:
            # ham_path goes from c to b passing through edge (a, b); adding edge (b, c) closes Hamiltonian cycle!
            ham_cycle = ham_path
        if audit:
            verify_property_17_invariants(T, ea, eb)
        return ea, eb, ham_cycle

    # Pick a separating 3-cycle and split into T_ext and T_int
    C = sep_cycles[0]
    trace.separating_3_cycle_splits += 1
    trace.log("Prop17_Sep3Split", sep_depth, f"cycle={C}")
    T_ext, T_int, ccw_cycle = T.split_along_separating_3_cycle(C)

    A_e, B_e, _ = _solve_property_17(
        T_ext, trace, sep_depth=sep_depth + 1, audit=audit, compute_ham_if_4conn=False
    )

    # Identify the f-vertex v of face C in T_ext* and its support edge (a', b')
    v = f_vertex_id(*ccw_cycle)
    x, y, z = ccw_cycle
    inc_a = [u for u in (x, y, z) if canon_edge(v, u) in A_e]
    inc_b = [u for u in (x, y, z) if canon_edge(v, u) in B_e]

    if len(inc_a) == 2 and len(inc_b) == 1:
        a_p, b_p = inc_a[0], inc_a[1]
        c_p = inc_b[0]
        support_in_A = True
        assert canon_edge(a_p, b_p) in A_e, f"Support edge ({a_p},{b_p}) not in A_e"
    elif len(inc_b) == 2 and len(inc_a) == 1:
        a_p, b_p = inc_b[0], inc_b[1]
        c_p = inc_a[0]
        support_in_A = False
        assert canon_edge(a_p, b_p) in B_e, f"Support edge ({a_p},{b_p}) not in B_e"
    else:
        raise AssertionError(
            f"Non-extendable neighborhood at f-vertex {v}: inc_A={inc_a}, inc_B={inc_b}"
        )

    # Solve Property 17 on T_int with outer face (a', b', c')
    T_int_oriented = _reorient_triangulation_outer(T_int, (a_p, b_p, c_p))
    A_i, B_i, _ = _solve_property_17(
        T_int_oriented, trace, sep_depth=sep_depth + 1, audit=audit, compute_ham_if_4conn=False
    )

    # Delete f-vertex v from A_e and B_e
    v_edges = {canon_edge(v, x), canon_edge(v, y), canon_edge(v, z)}
    Ae_clean = A_e - v_edges
    Be_clean = B_e - v_edges

    # Delete edges a'c' and b'c' from A_i and B_i (covered by T_ext)
    drop_edges = {canon_edge(a_p, c_p), canon_edge(b_p, c_p)}
    Ai_clean = A_i - drop_edges
    Bi_clean = B_i - drop_edges

    if support_in_A:
        A = Ae_clean | Ai_clean
        B = Be_clean | Bi_clean
    else:
        A = Ae_clean | Bi_clean
        B = Be_clean | Ai_clean

    if audit:
        verify_property_17_invariants(T, A, B)
    return A, B, None


def decompose_triangulation(
    T: PlanarTriangulation,
    audit: bool = False,
    record_events: bool = True,
) -> OPDResult:
    """Run Daniel Gonçalves's exact algorithm directly on a PlanarTriangulation T."""
    trace = ProofTrace(record_events=record_events)
    is_4conn = T.is_4_connected()
    A_star, B_star, ham_cycle = _solve_property_17(
        T, trace, sep_depth=0, audit=audit, compute_ham_if_4conn=True
    )
    A_T = _strip_f_vertices(A_star)
    B_T = _strip_f_vertices(B_star)

    G_T = nx.Graph()
    G_T.add_nodes_from(T.vertices)
    G_T.add_edges_from(T.edges)

    report = verify_opd(
        G_T,
        A_T,
        B_T,
        require_cog=True,
        check_s_free=is_4conn,
    )
    if not report.valid:
        raise AssertionError(f"OPD verification failed on triangulation: {report.errors}")

    return OPDResult(
        edges_a=sorted(A_T, key=lambda e: (str(e[0]), str(e[1]))),
        edges_b=sorted(B_T, key=lambda e: (str(e[0]), str(e[1]))),
        triangulation_edges_a=sorted(A_T, key=lambda e: (str(e[0]), str(e[1]))),
        triangulation_edges_b=sorted(B_T, key=lambda e: (str(e[0]), str(e[1]))),
        dummy_edges=[],
        outer_face=T.outer_face,
        is_4_connected_triangulation=is_4conn,
        hamiltonian_cycle=ham_cycle,
        trace=trace,
        verification=report,
        triangulation=T,
    )


def decompose_planar_graph(
    G: nx.Graph,
    pos: Optional[Dict[Vertex, Tuple[float, float]]] = None,
    audit: bool = False,
    record_events: bool = True,
) -> OPDResult:
    """Perform Daniel Gonçalves's 2005 Outerplanar Partitioning Decomposition (OPD)
    on ANY simple planar graph G = (V, E).

    1. Handles trivial graphs (|V| < 3) directly.
    2. Augments G to a maximal planar triangulation T (preserving `pos` embedding if provided).
    3. Runs Property 17 (separating 3-cycle recursion) + Properties 13 & 14 (W-triangulations).
    4. Drops f-vertices to get two COGs partitioning T, then restricts to E(G) to obtain
       two outerplanar subgraphs G[A] and G[B] with A ⊔ B = E(G).
    5. Independently verifies outerplanarity and exact edge partition.
    """
    simple = nx.Graph()
    simple.add_nodes_from(G.nodes())
    for u, v in G.edges():
        if u != v:
            simple.add_edge(u, v)

    trace = ProofTrace(record_events=record_events)
    orig_edges = {canon_edge(u, v) for u, v in simple.edges()}

    if simple.number_of_nodes() < 3:
        trace.log("Trivial_Small", 0, f"n={simple.number_of_nodes()}")
        edges_a = sorted(orig_edges)
        edges_b: List[Edge] = []
        report = verify_opd(simple, edges_a, edges_b, require_cog=True)
        return OPDResult(
            edges_a=edges_a,
            edges_b=edges_b,
            triangulation_edges_a=edges_a,
            triangulation_edges_b=[],
            dummy_edges=[],
            outer_face=None,
            is_4_connected_triangulation=True,
            hamiltonian_cycle=None,
            trace=trace,
            verification=report,
            triangulation=None,
        )

    T, dummy_edges = triangulate_planar_graph(simple, pos=pos)
    is_4conn = T.is_4_connected()
    A_star, B_star, ham_cycle = _solve_property_17(
        T, trace, sep_depth=0, audit=audit, compute_ham_if_4conn=True
    )
    A_T = _strip_f_vertices(A_star)
    B_T = _strip_f_vertices(B_star)

    # First verify the full triangulation partition satisfies Theorem 1 (two COGs, S-free if 4-conn)
    G_T = nx.Graph()
    G_T.add_nodes_from(T.vertices)
    G_T.add_edges_from(T.edges)
    tri_report = verify_opd(G_T, A_T, B_T, require_cog=True, check_s_free=is_4conn)
    if not tri_report.valid:
        raise AssertionError(f"Triangulation Theorem 1 check failed: {tri_report.errors}")

    # Restrict back to original graph G
    A_G = A_T & orig_edges
    B_G = B_T & orig_edges
    report = verify_opd(simple, A_G, B_G, require_cog=False, check_s_free=False)
    if not report.valid:
        raise AssertionError(f"Original graph OPD check failed: {report.errors}")

    return OPDResult(
        edges_a=sorted(A_G, key=lambda e: (str(e[0]), str(e[1]))),
        edges_b=sorted(B_G, key=lambda e: (str(e[0]), str(e[1]))),
        triangulation_edges_a=sorted(A_T, key=lambda e: (str(e[0]), str(e[1]))),
        triangulation_edges_b=sorted(B_T, key=lambda e: (str(e[0]), str(e[1]))),
        dummy_edges=sorted(dummy_edges, key=lambda e: (str(e[0]), str(e[1]))),
        outer_face=T.outer_face,
        is_4_connected_triangulation=is_4conn,
        hamiltonian_cycle=ham_cycle,
        trace=trace,
        verification=report,
        triangulation=T,
    )
