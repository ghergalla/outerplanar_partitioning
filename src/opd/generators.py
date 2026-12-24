"""Generators for planar graphs and difficult planar triangulation families.

Includes:
- Delaunay triangulations (uniform, clustered, concentric rings, spiral, annulus-hub, jittered lattice)
- Apollonian networks / stacked Kleetopes (deep nested, balanced, random separating 3-cycles)
- Kedlaya-style stellated polyhedra (stellated icosahedron / double-stellated octahedron)
- 4-connected triangulations (stacked antiprisms, random 2-4 edge-split triangulations)
- Hybrid stress graphs (4-connected core + nested separating 3-cycles)
- Classic planar polyhedra & non-triangulated planar graphs
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay

from .planar import (
    PlanarTriangulation,
    Vertex,
    canon_edge,
    count_edge_crossings,
    maximize_min_vertex_distance,
    normalize_positions,
    triangulate_planar_graph,
    tutte_layout,
)


@dataclass
class PlanarGraphSpec:
    name: str
    category: str
    description: str
    graph: nx.Graph
    pos: Dict[int, Tuple[float, float]]
    triangulation: Optional[PlanarTriangulation] = None


def delaunay_graph(
    n: int = 36,
    distribution: str = "uniform",
    seed: int = 42,
    bounding_triangle: bool = False,
) -> PlanarGraphSpec:
    """Generate a planar Delaunay triangulation on n points with guaranteed crossing-free 2D positions."""
    if n < 4:
        raise ValueError("n must be >= 4")
    rng = np.random.default_rng(seed)

    if bounding_triangle:
        inner_n = n - 3
    else:
        inner_n = n

    if distribution == "uniform":
        pts = rng.uniform(-0.85, 0.85, size=(inner_n, 2))
        desc = f"Delaunay triangulation of {n} uniformly random points in the plane."
    elif distribution == "clustered":
        k_clusters = max(3, min(6, inner_n // 7))
        centers = np.array(
            [
                [0.62 * math.cos(2 * math.pi * i / k_clusters), 0.62 * math.sin(2 * math.pi * i / k_clusters)]
                for i in range(k_clusters)
            ]
        )
        pts_list = []
        for i in range(inner_n):
            c = centers[i % k_clusters]
            pts_list.append(c + rng.normal(0.0, 0.13, size=2))
        pts = np.array(pts_list)
        desc = (
            f"Delaunay triangulation of {n} points in {k_clusters} tight clusters "
            "(high-aspect triangles and hub bottlenecks)."
        )
    elif distribution == "concentric":
        # Concentric rings with slight angular jitter
        pts_list = [[0.0, 0.0]]
        rem = inner_n - 1
        ring = 1
        while rem > 0:
            cnt = min(rem, 6 * ring)
            r = 0.85 * (ring / max(1, math.ceil(math.sqrt(inner_n / 3.0))))
            phase = (ring % 2) * (math.pi / max(cnt, 1))
            for j in range(cnt):
                ang = phase + 2 * math.pi * j / cnt + rng.uniform(-0.08, 0.08)
                rad = r * (1.0 + rng.uniform(-0.04, 0.04))
                pts_list.append([rad * math.cos(ang), rad * math.sin(ang)])
            rem -= cnt
            ring += 1
        pts = np.array(pts_list[:inner_n])
        desc = (
            f"Delaunay triangulation of {n} points on concentric perturbed rings "
            "(deep radial layers forcing long adjacent paths)."
        )
    elif distribution == "spiral":
        golden = math.pi * (3.0 - math.sqrt(5.0))
        pts_list = []
        for i in range(inner_n):
            r = 0.85 * math.sqrt((i + 0.5) / max(inner_n, 1))
            ang = i * golden + rng.uniform(-0.02, 0.02)
            pts_list.append([r * math.cos(ang), r * math.sin(ang)])
        pts = np.array(pts_list)
        desc = (
            f"Delaunay triangulation of {n} points on a golden-angle Fermat spiral "
            "(dense 6-regular-like interior with deep induction cascades)."
        )
    elif distribution == "annulus_hub":
        # Dense outer ring + sparse inner vertices -> extreme degree hubs!
        n_outer = max(6, int(inner_n * 0.65))
        n_inner = inner_n - n_outer
        pts_list = []
        for i in range(n_outer):
            ang = 2 * math.pi * i / n_outer + rng.uniform(-0.015, 0.015)
            r = 0.85 + rng.uniform(-0.02, 0.02)
            pts_list.append([r * math.cos(ang), r * math.sin(ang)])
        for i in range(n_inner):
            ang = 2 * math.pi * i / max(n_inner, 1) + 0.3
            r = 0.25 * math.sqrt((i + 0.5) / max(n_inner, 1)) + rng.uniform(-0.03, 0.03)
            pts_list.append([r * math.cos(ang), r * math.sin(ang)])
        pts = np.array(pts_list)
        desc = (
            f"Delaunay triangulation of {n} points (dense perimeter ring + sparse inner hubs), "
            "creating extreme vertex degrees and long chord structures."
        )
    elif distribution == "grid_jittered":
        side = max(2, int(math.ceil(math.sqrt(inner_n))))
        pts_list = []
        for r in range(side):
            for c in range(side):
                if len(pts_list) >= inner_n:
                    break
                x = -0.8 + 1.6 * (c + 0.5 * (r % 2)) / max(side, 1)
                y = -0.8 + 1.6 * r / max(side - 1, 1)
                pts_list.append([x + rng.uniform(-0.04, 0.04), y + rng.uniform(-0.04, 0.04)])
        pts = np.array(pts_list[:inner_n])
        desc = f"Delaunay triangulation of {n} jittered triangular-lattice points."
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    # Normalize inner points nicely into [-0.82, 0.82]
    max_abs = float(np.max(np.abs(pts))) if len(pts) > 0 else 1.0
    if max_abs > 1e-6:
        pts = pts * (0.78 / max_abs)

    if bounding_triangle:
        # Add 3 enclosing outer vertices forming an equilateral triangle
        outer_pts = np.array(
            [
                [0.0, 1.35],
                [-1.25, -0.88],
                [1.25, -0.88],
            ]
        )
        pts = np.vstack([outer_pts, pts])

    # Tiny jitter to guarantee general position (no 4 cocircular points)
    pts = pts + rng.normal(0.0, 1e-5, size=pts.shape)

    tri = Delaunay(pts)
    G = nx.Graph()
    G.add_nodes_from(range(len(pts)))
    tri_list: List[Tuple[int, int, int]] = []
    for simplex in tri.simplices:
        a, b, c = int(simplex[0]), int(simplex[1]), int(simplex[2])
        tri_list.append((a, b, c))
        G.add_edge(a, b)
        G.add_edge(b, c)
        G.add_edge(c, a)

    # Extract ordered convex hull cycle from tri.convex_hull edges
    hull_adj: Dict[int, List[int]] = {}
    for u, v in tri.convex_hull:
        iu, iv = int(u), int(v)
        hull_adj.setdefault(iu, []).append(iv)
        hull_adj.setdefault(iv, []).append(iu)
    hull_cycle: List[int] = []
    if hull_adj:
        start = next(iter(hull_adj))
        hull_cycle = [start]
        prev = None
        cur = start
        while True:
            nxt = next((w for w in hull_adj[cur] if w != prev), None)
            if nxt is None or nxt == start:
                break
            hull_cycle.append(nxt)
            prev, cur = cur, nxt

    pos = normalize_positions({i: (float(pts[i, 0]), float(pts[i, 1])) for i in range(len(pts))})
    # Greedily maximize minimum pairwise vertex distance while keeping all Delaunay triangles
    # strictly CCW and the outer hull strictly convex (0 crossings guaranteed)
    relaxed = maximize_min_vertex_distance(
        pos,
        tri_list,
        locked_vertices=set(hull_cycle) if bounding_triangle else None,
        convex_hull_cycle=None if bounding_triangle else hull_cycle,
        rounds=40,
    )
    if count_edge_crossings(list(G.edges()), relaxed) == 0:
        pos = relaxed

    return PlanarGraphSpec(
        name=f"Delaunay ({distribution}, n={n})",
        category="Delaunay Triangulations",
        description=desc,
        graph=G,
        pos=pos,
    )


def apollonian_network(
    n: int = 30,
    mode: str = "balanced",
    seed: int = 7,
    compute_layout: bool = True,
) -> PlanarGraphSpec:
    """Build an Apollonian network (planar 3-tree / maximal stack of separating 3-cycles).

    Every added vertex inside a triangular face creates a separating 3-cycle!
    Modes:
    - 'balanced': BFS subdivision (wide ternary tree of separating 3-cycles)
    - 'deep_nested': repeatedly subdivide inside one of the newest triangles (max nesting depth)
    - 'random': random face subdivision
    """
    if n < 4:
        raise ValueError("n must be >= 4")
    rng = np.random.default_rng(seed)

    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    # Maintain list of active inner triangular faces (CCW)
    faces: List[Tuple[int, int, int]] = [(0, 1, 2)]

    for new_v in range(3, n):
        if mode == "balanced":
            f_idx = 0
        elif mode == "deep_nested":
            f_idx = len(faces) - 1
        elif mode == "random":
            f_idx = int(rng.integers(0, len(faces)))
        else:
            raise ValueError(f"Unknown Apollonian mode: {mode}")

        a, b, c = faces.pop(f_idx)
        G.add_node(new_v)
        G.add_edge(new_v, a)
        G.add_edge(new_v, b)
        G.add_edge(new_v, c)
        faces.append((a, b, new_v))
        faces.append((b, c, new_v))
        faces.append((c, a, new_v))

    # Build combinatorial triangulation directly so outer face is guaranteed to be (0, 1, 2)
    T = _build_triangulation_from_faces(n, (0, 1, 2), faces)
    pos: Dict[int, Tuple[float, float]] = {}
    if compute_layout:
        # For deep_nested with large n, rerooting a face near the middle avoids float64 collapse
        layout_T = T
        if mode == "deep_nested" and n > 18:
            mid_face = faces[len(faces) // 2]
            layout_T = T.reroot_outer_face(mid_face)
        pos = tutte_layout(layout_T, area_boost_iters=5)
        if count_edge_crossings(list(G.edges()), pos) != 0:
            # Fallback to uniform Tutte without reweighting
            pos = tutte_layout(layout_T, area_boost_iters=0)

    return PlanarGraphSpec(
        name=f"Apollonian Network ({mode}, n={n})",
        category="Separating 3-Cycle Stress",
        description=(
            f"Planar 3-tree ({mode} subdivision, {n} vertices, {n-3} nested separating 3-cycles). "
            "Maximizes Gonçalves Property 17 separating-triangle gluing."
        ),
        graph=G,
        pos=pos,
        triangulation=T,
    )


def _build_triangulation_from_faces(
    n: int,
    outer_ccw: Tuple[int, int, int],
    inner_faces_ccw: List[Tuple[int, int, int]],
) -> PlanarTriangulation:
    """Construct a PlanarTriangulation directly from oriented CCW inner faces and CCW outer face."""
    # For each vertex u, collect oriented face transitions: in CCW inner face (u, v, w),
    # v -> w around u is CCW! (Wait: let's check! In CCW triangle (0, 1, 2) where 0=(0,0),
    # 1=(1,0), 2=(0,1): around 0, 1 is at 0 deg and 2 is at 90 deg -> 1 is followed CCW by 2!
    # So inside CCW face (u, v, w), next_ccw(u, v) = w!)
    ccw_next: Dict[int, Dict[int, int]] = {u: {} for u in range(n)}
    for a, b, c in inner_faces_ccw:
        ccw_next[a][b] = c
        ccw_next[b][c] = a
        ccw_next[c][a] = b
    # Outer face is CW (a, c, b), so around outer face interior, going CCW from c around a gives b!
    oa, ob, oc = outer_ccw
    ccw_next[oa][oc] = ob
    ccw_next[oc][ob] = oa
    ccw_next[ob][oa] = oc

    adj: Dict[int, List[int]] = {}
    for u in range(n):
        nxt_map = ccw_next[u]
        start = next(iter(nxt_map))
        order = [start]
        cur = nxt_map[start]
        while cur != start:
            order.append(cur)
            cur = nxt_map[cur]
        assert len(order) == len(nxt_map), f"Non-cyclic neighborhood around {u}"
        adj[u] = order

    return PlanarTriangulation(adj, outer_ccw)


def stellated_icosahedron(double_stellate_count: int = 0) -> PlanarGraphSpec:
    """Stellated icosahedron (Kleetope of the icosahedron, 32+ vertices).

    Inspired by Kedlaya (1996): stellating a 4-connected triangulation produces a planar graph
    whose outerplanar edge bipartitions cannot keep both subgraphs outerplanarly embedded
    in the original plane drawing — yet Gonçalves's proof still decomposes it into two COGs!
    """
    ico = nx.icosahedral_graph()
    ico = nx.convert_node_labels_to_integers(ico)
    T_ico, dummy = triangulate_planar_graph(ico)
    assert len(dummy) == 0

    # Extract all CCW inner faces of icosahedron
    inner_ccw: List[Tuple[int, int, int]] = []
    seen = set()
    for u, nbrs in T_ico.adj.items():
        for v in nbrs:
            w = T_ico.inner_face_left_of(u, v)
            if w is not None:
                fk = tuple(sorted((u, v, w)))
                if fk not in seen:
                    seen.add(fk)
                    inner_ccw.append((u, v, w))

    # Stellate every inner face (19 inner faces -> 12 + 19 = 31 vertices, or also subdivide)
    next_v = ico.number_of_nodes()
    new_faces: List[Tuple[int, int, int]] = []
    G = ico.copy()
    for a, b, c in inner_ccw:
        fv = next_v
        next_v += 1
        G.add_edge(fv, a)
        G.add_edge(fv, b)
        G.add_edge(fv, c)
        new_faces.extend([(a, b, fv), (b, c, fv), (c, a, fv)])

    # Optional second-level stellation on selected faces for 50+ vertex Kedlaya-style stress
    for k in range(min(double_stellate_count, len(new_faces))):
        a, b, c = new_faces.pop(0)
        fv = next_v
        next_v += 1
        G.add_edge(fv, a)
        G.add_edge(fv, b)
        G.add_edge(fv, c)
        new_faces.extend([(a, b, fv), (b, c, fv), (c, a, fv)])

    T = _build_triangulation_from_faces(next_v, T_ico.outer_face, new_faces)
    pos = tutte_layout(T, area_boost_iters=5)
    assert count_edge_crossings(list(G.edges()), pos) == 0

    label = (
        f"Double-Stellated Icosahedron (n={next_v})"
        if double_stellate_count > 0
        else f"Stellated Icosahedron (n={next_v})"
    )
    return PlanarGraphSpec(
        name=label,
        category="Kedlaya / Kleetope Stress",
        description=(
            f"Kleetope over the 4-connected icosahedron ({next_v} vertices, {G.number_of_edges()} edges). "
            "Combines a 5-regular 4-connected core with dense separating 3-cycles (Kedlaya-style barrier)."
        ),
        graph=G,
        pos=pos,
        triangulation=T,
    )


def stacked_antiprism_triangulation(ring_size: int = 8, num_rings: int = 6) -> PlanarGraphSpec:
    """Build a 4-connected triangulation by stacking `num_rings` antiprism rings of size `ring_size`,
    capped by a south pole (inside) and north pole (on the outer face).

    Total vertices: ring_size * num_rings + 2 (e.g. 8*6+2 = 50 vertices).
    Strictly 4-connected (0 separating 3-cycles) -> exercises deep Case 1.4 / 2.2.3 / 2.2.4
    in Properties 13 & 14 AND produces a certified Hamiltonian cycle!
    """
    if ring_size < 4 or num_rings < 1:
        raise ValueError("ring_size >= 4 and num_rings >= 1 required")

    k = ring_size
    n_ring_verts = k * num_rings
    south = n_ring_verts
    north = n_ring_verts + 1
    n = n_ring_verts + 2

    def vid(r: int, i: int) -> int:
        return r * k + (i % k)

    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Build oriented CCW faces on the sphere (south pole inside, north pole on outer face)
    all_faces_ccw: List[Tuple[int, int, int]] = []
    # Cap ring 0 with south pole
    for i in range(k):
        u, v = vid(0, i), vid(0, i + 1)
        all_faces_ccw.append((south, v, u))
        G.add_edges_from([(south, u), (u, v)])

    # Antiprism bands between ring r and ring r+1
    for r in range(num_rings - 1):
        for i in range(k):
            a = vid(r, i)
            b = vid(r, i + 1)
            c = vid(r + 1, i)
            d = vid(r + 1, i + 1)
            all_faces_ccw.append((a, b, c))
            all_faces_ccw.append((b, d, c))
            G.add_edges_from([(a, b), (c, d), (a, c), (b, c), (b, d)])

    # Cap top ring (num_rings - 1) with north pole
    top = num_rings - 1
    for i in range(k):
        u, v = vid(top, i), vid(top, i + 1)
        all_faces_ccw.append((u, v, north))
        G.add_edges_from([(u, north), (u, v)])

    # Pick one top-cap face as the outer face:
    # In all_faces_ccw, (vid(top,0), vid(top,1), north) is a CCW face on the sphere;
    # removing it makes its REVERSE (vid(top,0), north, vid(top,1)) the CCW outer boundary of the rest!
    outer_removed = all_faces_ccw.pop()  # (u, v, north)
    outer_ccw = (outer_removed[0], outer_removed[2], outer_removed[1])

    T = _build_triangulation_from_faces(n, outer_ccw, all_faces_ccw)
    assert T.is_4_connected(), "Stacked antiprism should be 4-connected"
    pos = tutte_layout(T, area_boost_iters=4)
    assert count_edge_crossings(list(G.edges()), pos) == 0

    return PlanarGraphSpec(
        name=f"4-Connected Stacked Antiprism ({k}x{num_rings}, n={n})",
        category="4-Connected Triangulations",
        description=(
            f"Strictly 4-connected triangulation ({n} vertices, {G.number_of_edges()} edges, "
            "0 separating 3-cycles). Triggers deep Property 13/14 adjacent-path recursion and "
            "yields an S-free Hamiltonian bipartition."
        ),
        graph=G,
        pos=pos,
        triangulation=T,
    )


def hybrid_stress_graph(n: int = 56, seed: int = 123) -> PlanarGraphSpec:
    """Hybrid stress triangulation: 4-connected stacked antiprism core with nested
    Apollonian separating-3-cycle pockets injected into selected faces.
    """
    rng = np.random.default_rng(seed)
    core = stacked_antiprism_triangulation(ring_size=6, num_rings=4)  # 26 vertices
    T_core = core.triangulation
    assert T_core is not None

    # Reconstruct oriented inner faces
    inner_ccw: List[Tuple[int, int, int]] = []
    seen = set()
    for u, nbrs in T_core.adj.items():
        for v in nbrs:
            w = T_core.inner_face_left_of(u, v)
            if w is not None:
                fk = tuple(sorted((u, v, w)))
                if fk not in seen:
                    seen.add(fk)
                    inner_ccw.append((u, v, w))

    G = core.graph.copy()
    cur_v = G.number_of_nodes()
    while cur_v < n:
        # Alternate between subdividing deep newest faces and random core faces
        if cur_v % 3 == 0:
            idx = len(inner_ccw) - 1
        else:
            idx = int(rng.integers(0, len(inner_ccw)))
        a, b, c = inner_ccw.pop(idx)
        G.add_node(cur_v)
        G.add_edges_from([(cur_v, a), (cur_v, b), (cur_v, c)])
        inner_ccw.extend([(a, b, cur_v), (b, c, cur_v), (c, a, cur_v)])
        cur_v += 1

    T = _build_triangulation_from_faces(cur_v, T_core.outer_face, inner_ccw)
    pos = tutte_layout(T, area_boost_iters=5)
    assert count_edge_crossings(list(G.edges()), pos) == 0

    return PlanarGraphSpec(
        name=f"Hybrid 4-Conn + Nested Pockets (n={cur_v})",
        category="Hybrid Stress Graphs",
        description=(
            f"4-connected antiprism core augmented with {cur_v - 26} nested separating-3-cycle "
            "subdivisions. Stresses every branch of Properties 13, 14, and 17 simultaneously."
        ),
        graph=G,
        pos=pos,
        triangulation=T,
    )


def classic_planar_graph(kind: str = "dodecahedron") -> PlanarGraphSpec:
    """Classic non-triangulated or polyhedral planar graphs."""
    if kind == "icosahedron":
        G = nx.convert_node_labels_to_integers(nx.icosahedral_graph())
        name = "Icosahedron (4-connected, n=12)"
        desc = "Regular 5-valent 4-connected triangulation (12 vertices, 30 edges)."
    elif kind == "dodecahedron":
        G = nx.convert_node_labels_to_integers(nx.dodecahedral_graph())
        name = "Dodecahedron (3-regular, n=20)"
        desc = "Non-triangulated 3-regular planar graph (20 vertices, 30 edges); augmented before OPD."
    elif kind == "grid_6x6":
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(6, 6))
        name = "6x6 Planar Grid (bipartite, n=36)"
        desc = "Sparse bipartite planar grid (36 vertices, 60 edges)."
    elif kind == "truncated_icosahedron":
        # Build 60-vertex fullerene (soccer ball) via dual of pentakis dodecahedron / standard construction
        # Actually easier: start from icosahedron (12v, 20f) -> truncate each vertex into a pentagon!
        G = _make_truncated_icosahedron()
        name = "Truncated Icosahedron / Fullerene (n=60)"
        desc = "60-vertex, 90-edge cubic planar graph (C60 buckyball); non-triangulated."
    else:
        raise ValueError(f"Unknown classic kind: {kind}")

    T, _ = triangulate_planar_graph(G)
    pos = tutte_layout(T, area_boost_iters=4)
    assert count_edge_crossings(list(G.edges()), pos) == 0
    return PlanarGraphSpec(
        name=name,
        category="Classic Planar Graphs",
        description=desc,
        graph=G,
        pos=pos,
        triangulation=T,
    )


def _make_truncated_icosahedron() -> nx.Graph:
    """Construct the exact 60-vertex, 90-edge truncated icosahedron (C60 fullerene) graph."""
    ico = nx.convert_node_labels_to_integers(nx.icosahedral_graph())
    T_ico, _ = triangulate_planar_graph(ico)
    # Each directed dart (u, v) of the icosahedron becomes a vertex of the truncated icosahedron!
    dart_id: Dict[Tuple[int, int], int] = {}
    idx = 0
    for u in sorted(T_ico.adj.keys()):
        for v in T_ico.adj[u]:
            dart_id[(u, v)] = idx
            idx += 1
    G = nx.Graph()
    G.add_nodes_from(range(idx))
    for u, nbrs in T_ico.adj.items():
        d = len(nbrs)
        for i, v in enumerate(nbrs):
            # Pentagon edge around vertex u
            w = nbrs[(i + 1) % d]
            G.add_edge(dart_id[(u, v)], dart_id[(u, w)])
            # Edge between opposite darts (u, v) and (v, u)
            G.add_edge(dart_id[(u, v)], dart_id[(v, u)])
    assert G.number_of_nodes() == 60 and G.number_of_edges() == 90
    return G
