"""Independent verifiers for outerplanarity, chordality, COGs, S-freeness,
Property 13/14/17 invariants, and constructive outerplanar circle layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx

from .planar import (
    Edge,
    PlanarTriangulation,
    Vertex,
    canon_edge,
    count_edge_crossings,
    f_vertex_id,
)


def is_outerplanar(G: nx.Graph) -> bool:
    """Exact outerplanarity test via Chartrand-Harary apex theorem:
    G is outerplanar iff G + universal apex vertex u* is planar.
    """
    if G.number_of_nodes() <= 3:
        return True
    # Quick necessary edge bound for simple outerplanar graphs
    if G.number_of_edges() > 2 * G.number_of_nodes() - 3:
        return False
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    apex = ("__apex__", id(H))
    while apex in H:
        apex = ("__apex__", apex)
    H.add_node(apex)
    for v in G.nodes():
        H.add_edge(apex, v)
    planar, _ = nx.check_planarity(H, counterexample=False)
    return bool(planar)


def is_chordal(G: nx.Graph) -> bool:
    """Exact chordality test (every cycle of length >= 4 has a chord)."""
    if G.number_of_nodes() <= 3:
        return True
    return bool(nx.is_chordal(G))


def is_cog(G: nx.Graph) -> bool:
    """True iff G is a Chordal Outerplanar Graph (COG)."""
    return is_outerplanar(G) and is_chordal(G)


def is_bridge_in_cog(G: nx.Graph, u: Vertex, v: Vertex) -> bool:
    """In a COG, edge uv is a bridge iff u and v share 0 common neighbors."""
    if not G.has_edge(u, v):
        return False
    common = set(G.neighbors(u)) & set(G.neighbors(v))
    return len(common) == 0


def is_side_in_cog(G: nx.Graph, u: Vertex, v: Vertex) -> bool:
    """In a COG, edge uv is a side (incident to outer face) iff u and v share <= 1 common neighbor."""
    if not G.has_edge(u, v):
        return False
    common = set(G.neighbors(u)) & set(G.neighbors(v))
    return len(common) <= 1


def is_s_free(G: nx.Graph) -> bool:
    """Return True iff G contains no subgraph isomorphic to S (the 3-sun / net-triangle:
    a triangle (y1, y2, y3) with three distinct vertices x1, x2, x3 attached to
    (y1,y2), (y2,y3), (y3,y1) respectively).
    """
    adj = {u: set(G.neighbors(u)) for u in G.nodes()}
    nodes = list(G.nodes())
    node_idx = {u: i for i, u in enumerate(nodes)}
    for y1 in nodes:
        n1 = adj[y1]
        for y2 in n1:
            if node_idx[y2] <= node_idx[y1]:
                continue
            common12 = n1 & adj[y2]
            for y3 in common12:
                if node_idx[y3] <= node_idx[y2]:
                    continue
                # Triangle (y1, y2, y3) found; check external common neighbors on each edge
                c12 = (n1 & adj[y2]) - {y3}
                if not c12:
                    continue
                c23 = (adj[y2] & adj[y3]) - {y1}
                if not c23:
                    continue
                c31 = (adj[y3] & n1) - {y2}
                if not c31:
                    continue
                for x1 in c12:
                    for x2 in c23:
                        if x2 == x1:
                            continue
                        for x3 in c31:
                            if x3 != x1 and x3 != x2:
                                return False
    return True


def outerplanar_layout(G: nx.Graph, radius: float = 1.0) -> Dict[Vertex, Tuple[float, float]]:
    """Compute a guaranteed crossing-free outerplanar straight-line drawing of outerplanar graph G
    with ALL vertices placed on the outer circle boundary.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}
    if n == 2:
        return {nodes[0]: (-radius * 0.7, 0.0), nodes[1]: (radius * 0.7, 0.0)}

    H = nx.Graph()
    H.add_nodes_from(nodes)
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    apex = ("__outer_apex__", id(H))
    while apex in H:
        apex = ("__outer_apex__", apex)
    H.add_node(apex)
    for v in nodes:
        H.add_edge(apex, v)

    planar, emb = nx.check_planarity(H, counterexample=False)
    if not planar or emb is None:
        raise ValueError("Graph is not outerplanar; cannot build outerplanar layout")

    # Cyclic order of neighbors of apex gives the exact outer-boundary order of all vertices!
    order = list(emb.neighbors_cw_order(apex))
    pos: Dict[Vertex, Tuple[float, float]] = {}
    for k, v in enumerate(order):
        angle = math.pi / 2 - 2.0 * math.pi * k / n
        pos[v] = (radius * math.cos(angle), radius * math.sin(angle))
    return pos


def build_subgraph(vertices: Iterable[Vertex], edges: Iterable[Edge]) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(vertices)
    for u, v in edges:
        if u != v:
            G.add_edge(u, v)
    return G


@dataclass
class VerificationReport:
    valid: bool
    errors: List[str] = field(default_factory=list)
    a_outerplanar: bool = False
    b_outerplanar: bool = False
    a_chordal: bool = False
    b_chordal: bool = False
    a_s_free: Optional[bool] = None
    b_s_free: Optional[bool] = None
    edges_disjoint: bool = False
    edges_complete: bool = False
    num_edges_a: int = 0
    num_edges_b: int = 0


def verify_opd(
    G: nx.Graph,
    edges_a: Iterable[Edge],
    edges_b: Iterable[Edge],
    require_cog: bool = False,
    check_s_free: bool = False,
) -> VerificationReport:
    """Independently verify that (edges_a, edges_b) is a valid outerplanar bipartition of G."""
    orig_edges = {canon_edge(u, v) for u, v in G.edges() if u != v}
    set_a = {canon_edge(u, v) for u, v in edges_a}
    set_b = {canon_edge(u, v) for u, v in edges_b}

    errors: List[str] = []
    overlap = set_a & set_b
    edges_disjoint = len(overlap) == 0
    if not edges_disjoint:
        errors.append(f"A and B share {len(overlap)} overlapping edges, e.g. {next(iter(overlap))}")

    union = set_a | set_b
    edges_complete = union == orig_edges
    if not edges_complete:
        missing = orig_edges - union
        extra = union - orig_edges
        if missing:
            errors.append(f"Missing {len(missing)} original edges, e.g. {next(iter(missing))}")
        if extra:
            errors.append(f"Found {len(extra)} spurious edges, e.g. {next(iter(extra))}")

    ga = build_subgraph(G.nodes(), set_a)
    gb = build_subgraph(G.nodes(), set_b)

    a_out = is_outerplanar(ga)
    b_out = is_outerplanar(gb)
    if not a_out:
        errors.append("Subgraph G[A] is NOT outerplanar")
    if not b_out:
        errors.append("Subgraph G[B] is NOT outerplanar")

    a_ch = is_chordal(ga)
    b_ch = is_chordal(gb)
    if require_cog:
        if not a_ch:
            errors.append("Subgraph G[A] is NOT chordal (not a COG)")
        if not b_ch:
            errors.append("Subgraph G[B] is NOT chordal (not a COG)")

    a_sf: Optional[bool] = None
    b_sf: Optional[bool] = None
    if check_s_free:
        a_sf = is_s_free(ga)
        b_sf = is_s_free(gb)
        if not a_sf:
            errors.append("Subgraph G[A] is NOT S-free")
        if not b_sf:
            errors.append("Subgraph G[B] is NOT S-free")

    return VerificationReport(
        valid=len(errors) == 0,
        errors=errors,
        a_outerplanar=a_out,
        b_outerplanar=b_out,
        a_chordal=a_ch,
        b_chordal=b_ch,
        a_s_free=a_sf,
        b_s_free=b_sf,
        edges_disjoint=edges_disjoint,
        edges_complete=edges_complete,
        num_edges_a=len(set_a),
        num_edges_b=len(set_b),
    )


def verify_extendable_stellation(
    vertices: Set[Vertex],
    inner_faces: Set[Tuple[Vertex, Vertex, Vertex]],
    edges_a: Set[Edge],
    edges_b: Set[Edge],
) -> Tuple[bool, Optional[str]]:
    """Verify that every f-vertex of T* has an extendable neighborhood partition."""
    for a, b, c in inner_faces:
        fv = f_vertex_id(a, b, c)
        inc_a = [u for u in (a, b, c) if canon_edge(fv, u) in edges_a]
        inc_b = [u for u in (a, b, c) if canon_edge(fv, u) in edges_b]
        if len(inc_a) + len(inc_b) != 3:
            return False, f"f-vertex {fv} has {len(inc_a)}+{len(inc_b)} incident edges (expected 3)"
        if len(inc_a) == 2 and len(inc_b) == 1:
            sup = canon_edge(inc_a[0], inc_a[1])
            if sup not in edges_a:
                return False, f"f-vertex {fv} support edge {sup} not in A"
        elif len(inc_b) == 2 and len(inc_a) == 1:
            sup = canon_edge(inc_b[0], inc_b[1])
            if sup not in edges_b:
                return False, f"f-vertex {fv} support edge {sup} not in B"
        else:
            return False, f"f-vertex {fv} has non-extendable degree split ({len(inc_a)}, {len(inc_b)})"
    return True, None


def verify_property_13_invariants(
    vertices: Set[Vertex],
    inner_faces: Set[Tuple[Vertex, Vertex, Vertex]],
    a_path: Sequence[Vertex],
    b_path: Sequence[Vertex],
    c_path: Sequence[Vertex],
    edges_a: Set[Edge],
    edges_b: Set[Edge],
) -> None:
    """Strictly assert ALL conditions (a)-(g) of Property 13 (raises AssertionError on violation)."""
    f_verts = {f_vertex_id(*f) for f in inner_faces}
    all_v = vertices | f_verts
    assert len(edges_a & edges_b) == 0, "Property 13: A and B share edges"

    ok_ext, msg = verify_extendable_stellation(vertices, inner_faces, edges_a, edges_b)
    assert ok_ext, f"Property 13(a) failed: {msg}"

    ga = build_subgraph(all_v, edges_a)
    gb = build_subgraph(all_v, edges_b)
    assert is_cog(ga), "Property 13: A is not a COG"
    assert is_cog(gb), "Property 13: B is not a COG"

    # (b) A is connected
    assert nx.is_connected(ga), f"Property 13(b): A has {nx.number_connected_components(ga)} components"

    # (c) B has exactly 2 connected components, one containing b1 and one containing bq
    b_comps = list(nx.connected_components(gb))
    assert len(b_comps) == 2, f"Property 13(c): B has {len(b_comps)} components (expected 2)"
    b1, bq = b_path[0], b_path[-1]
    assert not any(b1 in comp and bq in comp for comp in b_comps), (
        "Property 13(c): b1 and bq are in the same component of B"
    )

    # (d) a1a2 is a side of A
    assert is_side_in_cog(ga, a_path[0], a_path[1]), "Property 13(d): a1a2 not a side of A"

    # (e) a_i a_{i+1} for 2 <= i < p are bridges of B (0-indexed: i = 1 .. len(a_path)-2)
    for i in range(1, len(a_path) - 1):
        assert is_bridge_in_cog(gb, a_path[i], a_path[i + 1]), (
            f"Property 13(e): edge ({a_path[i]}, {a_path[i+1]}) not a bridge of B"
        )

    # (f) b_i b_{i+1} for 1 <= i < q are bridges of A
    for i in range(len(b_path) - 1):
        assert is_bridge_in_cog(ga, b_path[i], b_path[i + 1]), (
            f"Property 13(f): edge ({b_path[i]}, {b_path[i+1]}) not a bridge of A"
        )

    # (g) c_i c_{i+1} for 1 <= i < r are bridges of B
    for i in range(len(c_path) - 1):
        assert is_bridge_in_cog(gb, c_path[i], c_path[i + 1]), (
            f"Property 13(g): edge ({c_path[i]}, {c_path[i+1]}) not a bridge of B"
        )


def verify_property_14_invariants(
    vertices: Set[Vertex],
    inner_faces: Set[Tuple[Vertex, Vertex, Vertex]],
    a_path: Sequence[Vertex],
    b_path: Sequence[Vertex],
    c_path: Sequence[Vertex],
    d_path: Sequence[Vertex],  # [d_1, ..., d_s] (0-indexed: d_path[x-1] = d_x)
    x_idx: int,  # 1-based index x in 1..s
    y_idx: int,  # 1-based index y in 2..p
    edges_a: Set[Edge],
    edges_b: Set[Edge],
) -> None:
    """Strictly assert ALL conditions (a)-(h) of Property 14."""
    f_verts = {f_vertex_id(*f) for f in inner_faces}
    all_v = vertices | f_verts
    assert len(edges_a & edges_b) == 0, "Property 14: A and B share edges"

    ok_ext, msg = verify_extendable_stellation(vertices, inner_faces, edges_a, edges_b)
    assert ok_ext, f"Property 14(a) failed: {msg}"

    ga = build_subgraph(all_v, edges_a)
    gb = build_subgraph(all_v, edges_b)
    assert is_cog(ga), "Property 14: A is not a COG"
    assert is_cog(gb), "Property 14: B is not a COG"

    # (b) A is connected
    assert nx.is_connected(ga), f"Property 14(b): A has {nx.number_connected_components(ga)} components"

    # (c) B has 2 connected components separating b1 and bq
    b_comps = list(nx.connected_components(gb))
    assert len(b_comps) == 2, f"Property 14(c): B has {len(b_comps)} components (expected 2)"
    b1, bq = b_path[0], b_path[-1]
    assert not any(b1 in comp and bq in comp for comp in b_comps), (
        "Property 14(c): b1 and bq in same component of B"
    )

    # (d) a1 ds and d_i d_{i+1} for x <= i < s are bridges of A
    a1 = a_path[0]
    ds = d_path[-1]
    assert is_bridge_in_cog(ga, a1, ds), "Property 14(d): a1 ds not a bridge of A"
    for i in range(x_idx - 1, len(d_path) - 1):
        assert is_bridge_in_cog(ga, d_path[i], d_path[i + 1]), (
            f"Property 14(d): d-edge ({d_path[i]}, {d_path[i+1]}) not a bridge of A"
        )

    # (e) d_x a_y is a side of A
    dx = d_path[x_idx - 1]
    ay = a_path[y_idx - 1]
    assert is_side_in_cog(ga, dx, ay), f"Property 14(e): ({dx}, {ay}) not a side of A"

    # (f) a_i a_{i+1} for y <= i < p are bridges of B
    for i in range(y_idx - 1, len(a_path) - 1):
        assert is_bridge_in_cog(gb, a_path[i], a_path[i + 1]), (
            f"Property 14(f): a-edge ({a_path[i]}, {a_path[i+1]}) not a bridge of B"
        )

    # (g) b_i b_{i+1} for 1 <= i < q are bridges of A
    for i in range(len(b_path) - 1):
        assert is_bridge_in_cog(ga, b_path[i], b_path[i + 1]), (
            f"Property 14(g): b-edge ({b_path[i]}, {b_path[i+1]}) not a bridge of A"
        )

    # (h) c_i c_{i+1} for 1 <= i < r are bridges of B
    for i in range(len(c_path) - 1):
        assert is_bridge_in_cog(gb, c_path[i], c_path[i + 1]), (
            f"Property 14(h): c-edge ({c_path[i]}, {c_path[i+1]}) not a bridge of B"
        )


def verify_property_17_invariants(
    T: PlanarTriangulation,
    edges_a: Set[Edge],
    edges_b: Set[Edge],
) -> None:
    """Strictly assert ALL conditions (a)-(f) of Property 17 on stellation T*."""
    a, b, c = T.outer_face
    verify_property_13_invariants(
        T.vertices,
        T.inner_faces,
        [a, b],
        [b, c],
        [c, a],
        edges_a,
        edges_b,
    )
