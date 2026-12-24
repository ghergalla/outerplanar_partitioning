"""Combinatorial plane graphs, triangulation augmentation, W-triangulations, and crossing-free planar layouts.

All rotation systems follow the counter-clockwise (CCW) convention:
- For each vertex u, `adj[u]` lists neighbors of u in CCW cyclic order.
- Walking a dart (u, v) has an inner face on its LEFT. The next dart around that
  face is (v, w) where w is the clockwise predecessor of u in `adj[v]`.
- The outer boundary cycle of a W-triangulation or PlanarTriangulation is stored
  in CCW order so that walking u -> v along the outer boundary always keeps the
  interior of the graph on the LEFT and the exterior (outer face) on the RIGHT.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np


Vertex = Any
Edge = Tuple[Vertex, Vertex]
Face = Tuple[Vertex, ...]


def _vsort_key(v: Vertex) -> Tuple[int, Any]:
    """Type-safe sort key for vertices (supports int, str, and f-vertex tuples)."""
    if isinstance(v, int):
        return (0, v)
    if isinstance(v, str):
        return (1, v)
    return (2, str(v))


def canon_edge(u: Vertex, v: Vertex) -> Edge:
    """Return canonical undirected edge tuple (min, max) using type-safe ordering."""
    return (u, v) if _vsort_key(u) <= _vsort_key(v) else (v, u)


def canon_face(u: Vertex, v: Vertex, w: Vertex) -> Tuple[Vertex, Vertex, Vertex]:
    """Return canonical sorted 3-tuple for a triangular face."""
    pts = sorted((u, v, w), key=_vsort_key)
    return (pts[0], pts[1], pts[2])


def f_vertex_id(u: Vertex, v: Vertex, w: Vertex) -> Tuple[str, Vertex, Vertex, Vertex]:
    """Canonical identifier for the stellation f-vertex inside triangular face (u, v, w)."""
    a, b, c = canon_face(u, v, w)
    return ("f", a, b, c)


class PlaneGraph:
    """Combinatorial plane graph represented by a CCW rotation system."""

    def __init__(self, adj: Dict[Vertex, List[Vertex]]):
        self.adj: Dict[Vertex, List[Vertex]] = {u: list(nbrs) for u, nbrs in adj.items()}

    def copy(self) -> "PlaneGraph":
        return PlaneGraph(self.adj)

    @property
    def vertices(self) -> List[Vertex]:
        return list(self.adj.keys())

    @property
    def num_vertices(self) -> int:
        return len(self.adj)

    def edges(self) -> Set[Edge]:
        res: Set[Edge] = set()
        for u, nbrs in self.adj.items():
            for v in nbrs:
                res.add(canon_edge(u, v))
        return res

    @property
    def num_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self.adj.values()) // 2

    def has_edge(self, u: Vertex, v: Vertex) -> bool:
        return u in self.adj and v in self.adj[u]

    def prev_ccw(self, u: Vertex, v: Vertex) -> Vertex:
        """Clockwise predecessor of v in CCW list adj[u]."""
        nbrs = self.adj[u]
        idx = nbrs.index(v)
        return nbrs[(idx - 1) % len(nbrs)]

    def next_ccw(self, u: Vertex, v: Vertex) -> Vertex:
        """Counter-clockwise successor of v in CCW list adj[u]."""
        nbrs = self.adj[u]
        idx = nbrs.index(v)
        return nbrs[(idx + 1) % len(nbrs)]

    def next_dart_left(self, u: Vertex, v: Vertex) -> Tuple[Vertex, Vertex]:
        """Next dart around the face to the LEFT of dart (u, v)."""
        return (v, self.prev_ccw(v, u))

    def trace_face_left(self, u: Vertex, v: Vertex) -> List[Vertex]:
        """Trace the facial walk to the LEFT of dart (u, v)."""
        walk: List[Vertex] = []
        cu, cv = u, v
        while True:
            walk.append(cu)
            cu, cv = self.next_dart_left(cu, cv)
            if cu == u and cv == v:
                break
        return walk

    def faces(self) -> List[List[Vertex]]:
        """Return all facial walks (each walk has its face interior on the LEFT)."""
        visited: Set[Tuple[Vertex, Vertex]] = set()
        result: List[List[Vertex]] = []
        for u, nbrs in self.adj.items():
            for v in nbrs:
                if (u, v) in visited:
                    continue
                walk: List[Vertex] = []
                cu, cv = u, v
                while (cu, cv) not in visited:
                    visited.add((cu, cv))
                    walk.append(cu)
                    cu, cv = self.next_dart_left(cu, cv)
                result.append(walk)
        return result

    def insert_edge_in_corner(
        self,
        u: Vertex,
        u_next_on_face: Vertex,
        v: Vertex,
        v_next_on_face: Vertex,
    ) -> None:
        """Insert edge (u, v) inside the face corner where (u -> u_next_on_face)
        and (v -> v_next_on_face) are darts of the same face walk (face on LEFT).

        At vertex u, the face lies strictly CW from the incoming dart (u_prev, u)
        and strictly CCW from the outgoing dart (u, u_next_on_face). Wait: let's
        check! Walking (u_prev -> u -> u_next_on_face) has the face on the LEFT.
        In CCW order around u, moving from u_next_on_face CCW sweeps across the
        interior of the face until reaching u_prev.
        Therefore, inserting v IMMEDIATELY AFTER u_next_on_face in CCW order
        adj[u] places the new dart (u, v) inside that exact face corner!
        """
        if v in self.adj[u]:
            raise ValueError(f"Edge ({u}, {v}) already exists")
        idx_u = self.adj[u].index(u_next_on_face)
        self.adj[u].insert(idx_u + 1, v)
        idx_v = self.adj[v].index(v_next_on_face)
        self.adj[v].insert(idx_v + 1, u)

    def insert_edge_between_isolated_or_outer(self, u: Vertex, v: Vertex) -> None:
        """Insert bridge edge (u, v) between two distinct connected components."""
        if v in self.adj[u]:
            raise ValueError(f"Edge ({u}, {v}) already exists")
        self.adj[u].append(v)
        self.adj[v].append(u)

    def mirror(self) -> "PlaneGraph":
        """Return mirror-image plane graph (reverses all CCW neighbor orders)."""
        return PlaneGraph({u: list(reversed(nbrs)) for u, nbrs in self.adj.items()})

    def to_networkx(self) -> nx.Graph:
        G = nx.Graph()
        G.add_nodes_from(self.adj.keys())
        for u, nbrs in self.adj.items():
            for v in nbrs:
                G.add_edge(u, v)
        return G

    @classmethod
    def from_networkx_embedding(cls, G: nx.Graph, emb: nx.PlanarEmbedding) -> "PlaneGraph":
        adj: Dict[Vertex, List[Vertex]] = {}
        for u in G.nodes():
            if u in emb:
                # NetworkX PlanarEmbedding stores CW half-edge order -> reverse for CCW
                cw = list(emb.neighbors_cw_order(u))
                adj[u] = list(reversed(cw))
            else:
                adj[u] = []
        return cls(adj)

    @classmethod
    def from_positions(
        cls,
        nodes: Iterable[Vertex],
        edges: Iterable[Edge],
        pos: Dict[Vertex, Tuple[float, float]],
    ) -> "PlaneGraph":
        """Build CCW rotation system directly from a crossing-free 2D straight-line drawing."""
        nbr_map: Dict[Vertex, Set[Vertex]] = {u: set() for u in nodes}
        for u, v in edges:
            if u == v:
                continue
            nbr_map.setdefault(u, set()).add(v)
            nbr_map.setdefault(v, set()).add(u)
        adj: Dict[Vertex, List[Vertex]] = {}
        for u, nbrs in nbr_map.items():
            ux, uy = pos[u]
            ordered = sorted(
                nbrs,
                key=lambda w: math.atan2(pos[w][1] - uy, pos[w][0] - ux),
            )
            adj[u] = ordered
        return cls(adj)


def embed_planar_graph(
    G: nx.Graph,
    pos: Optional[Dict[Vertex, Tuple[float, float]]] = None,
) -> Tuple[PlaneGraph, Optional[List[Vertex]]]:
    """Compute a valid CCW combinatorial planar embedding for simple planar graph G.

    If `pos` is given for all vertices and has zero edge crossings, builds the
    combinatorial embedding matching `pos` and identifies the geometric outer face.
    Otherwise uses NetworkX's Boyer-Myrvold planarity test.
    """
    simple = nx.Graph()
    simple.add_nodes_from(G.nodes())
    for u, v in G.edges():
        if u != v:
            simple.add_edge(u, v)

    if pos is not None and all(u in pos for u in simple.nodes()):
        if count_edge_crossings(list(simple.edges()), pos) == 0:
            pg = PlaneGraph.from_positions(simple.nodes(), simple.edges(), pos)
            outer_face = _find_geometric_outer_face(pg, pos) if simple.number_of_edges() > 0 else None
            return pg, outer_face

    is_planar, emb = nx.check_planarity(simple, counterexample=False)
    if not is_planar or emb is None:
        raise ValueError("Input graph is not planar")
    pg = PlaneGraph.from_networkx_embedding(simple, emb)
    return pg, None


def _signed_polygon_area(walk: Sequence[Vertex], pos: Dict[Vertex, Tuple[float, float]]) -> float:
    """Signed area of polygon (positive for CCW, negative for CW)."""
    area = 0.0
    n = len(walk)
    for i in range(n):
        x1, y1 = pos[walk[i]]
        x2, y2 = pos[walk[(i + 1) % n]]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _find_geometric_outer_face(
    pg: PlaneGraph, pos: Dict[Vertex, Tuple[float, float]]
) -> Optional[List[Vertex]]:
    """Identify the outer facial walk (negative signed area in CCW rotation system)."""
    faces = pg.faces()
    if not faces:
        return None
    # The outer face is traced CW (negative signed area, largest magnitude).
    return min(faces, key=lambda f: _signed_polygon_area(f, pos))


def _is_valid_plane_embedding(pg: PlaneGraph) -> bool:
    """Verify Euler's formula V - E + F = 1 + C for combinatorial plane graph."""
    G = pg.to_networkx()
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if m == 0:
        return True
    c = nx.number_connected_components(G)
    # Isolated vertices have no darts in faces(), count non-isolated components
    non_iso = [comp for comp in nx.connected_components(G) if len(comp) > 1]
    n_non_iso = sum(len(comp) for comp in non_iso)
    c_non_iso = len(non_iso)
    f = len(pg.faces())
    return n_non_iso - m + f == 1 + c_non_iso


class WTriangulation:
    """A 2-connected near-triangulation with no separating 3-cycles (Whitney triangulation).

    Invariant:
    - `outer_cycle` is a simple cycle in CCW order (interior of W on the LEFT).
    - Every inner face is a triangle.
    - No separating 3-cycles.
    """

    def __init__(
        self,
        adj: Dict[Vertex, List[Vertex]],
        outer_cycle: List[Vertex],
        inner_faces: Optional[Set[Tuple[Vertex, Vertex, Vertex]]] = None,
    ):
        self.adj: Dict[Vertex, List[Vertex]] = {u: list(nbrs) for u, nbrs in adj.items()}
        self.outer_cycle: List[Vertex] = list(outer_cycle)
        self.outer_set: Set[Vertex] = set(self.outer_cycle)
        self._pos: Dict[Vertex, Dict[Vertex, int]] = {
            u: {v: i for i, v in enumerate(nbrs)} for u, nbrs in self.adj.items()
        }
        self._edge_set: Set[Edge] = set()
        for u, nbrs in self.adj.items():
            for v in nbrs:
                self._edge_set.add(canon_edge(u, v))

        if inner_faces is None:
            self.inner_faces: Set[Tuple[Vertex, Vertex, Vertex]] = self._compute_inner_faces()
        else:
            self.inner_faces = set(inner_faces)

    def _compute_inner_faces(self) -> Set[Tuple[Vertex, Vertex, Vertex]]:
        """Collect all inner triangular faces (all faces except the CW outer face)."""
        outer_darts_cw: Set[Tuple[Vertex, Vertex]] = set()
        L = len(self.outer_cycle)
        for i in range(L):
            u = self.outer_cycle[i]
            v = self.outer_cycle[(i + 1) % L]
            # Walking v -> u has the exterior (outer face) on its LEFT
            outer_darts_cw.add((v, u))

        faces: Set[Tuple[Vertex, Vertex, Vertex]] = set()
        visited: Set[Tuple[Vertex, Vertex]] = set(outer_darts_cw)
        for u, nbrs in self.adj.items():
            for v in nbrs:
                if (u, v) in visited:
                    continue
                walk: List[Vertex] = []
                cu, cv = u, v
                while (cu, cv) not in visited:
                    visited.add((cu, cv))
                    walk.append(cu)
                    idx = self._pos[cv][cu]
                    nw = self.adj[cv][(idx - 1) % len(self.adj[cv])]
                    cu, cv = cv, nw
                if len(walk) != 3:
                    raise ValueError(
                        f"Non-triangular inner face of length {len(walk)} in WTriangulation: {walk}"
                    )
                faces.add(canon_face(walk[0], walk[1], walk[2]))
        return faces

    @property
    def vertices(self) -> Set[Vertex]:
        return set(self.adj.keys())

    @property
    def edges(self) -> Set[Edge]:
        return self._edge_set

    @property
    def num_edges(self) -> int:
        return len(self._edge_set)

    @property
    def num_vertices(self) -> int:
        return len(self.adj)

    def has_edge(self, u: Vertex, v: Vertex) -> bool:
        return canon_edge(u, v) in self._edge_set

    def has_chord(self, u: Vertex, v: Vertex) -> bool:
        """True if (u, v) is an inner edge (not an edge of outer_cycle) connecting two outer vertices."""
        if not self.has_edge(u, v):
            return False
        if u not in self.outer_set or v not in self.outer_set:
            return False
        # Check if (u, v) is consecutive on outer_cycle
        L = len(self.outer_cycle)
        iu = self.outer_cycle.index(u)
        if self.outer_cycle[(iu + 1) % L] == v or self.outer_cycle[(iu - 1) % L] == v:
            return False
        return True

    def prev_ccw(self, u: Vertex, v: Vertex) -> Vertex:
        nbrs = self.adj[u]
        return nbrs[(self._pos[u][v] - 1) % len(nbrs)]

    def next_ccw(self, u: Vertex, v: Vertex) -> Vertex:
        nbrs = self.adj[u]
        return nbrs[(self._pos[u][v] + 1) % len(nbrs)]

    def inner_face_left_of(self, u: Vertex, v: Vertex) -> Optional[Vertex]:
        """Return vertex w such that (u, v, w) is the CCW inner face to the LEFT of dart (u, v).
        Returns None if the face to the left of (u, v) is the outer face.
        """
        w = self.prev_ccw(v, u)
        if self.prev_ccw(w, v) != u:
            return None
        if canon_face(u, v, w) not in self.inner_faces:
            return None
        return w

    def neighbors_sweep_cw(self, center: Vertex, start: Vertex, end: Vertex) -> List[Vertex]:
        """List neighbors of `center` going CLOCKWISE from `start` to `end` inclusive."""
        nbrs = self.adj[center]
        d = len(nbrs)
        idx = self._pos[center][start]
        res = [start]
        while res[-1] != end:
            idx = (idx - 1) % d
            res.append(nbrs[idx])
            if len(res) > d + 1:
                raise RuntimeError(f"CW sweep failed around {center} from {start} to {end}")
        return res

    def neighbors_sweep_ccw(self, center: Vertex, start: Vertex, end: Vertex) -> List[Vertex]:
        """List neighbors of `center` going COUNTER-CLOCKWISE from `start` to `end` inclusive."""
        nbrs = self.adj[center]
        d = len(nbrs)
        idx = self._pos[center][start]
        res = [start]
        while res[-1] != end:
            idx = (idx + 1) % d
            res.append(nbrs[idx])
            if len(res) > d + 1:
                raise RuntimeError(f"CCW sweep failed around {center} from {start} to {end}")
        return res

    def mirror(self) -> "WTriangulation":
        """Return mirror-image WTriangulation with reversed cyclic orders and reversed outer cycle."""
        new_adj = {u: list(reversed(nbrs)) for u, nbrs in self.adj.items()}
        new_outer = list(reversed(self.outer_cycle))
        return WTriangulation(new_adj, new_outer, inner_faces=self.inner_faces)

    def extract_inside_cycle(
        self, cycle: List[Vertex], reverse_orientation: bool = False
    ) -> "WTriangulation":
        """Extract the sub-WTriangulation contained on and inside simple cycle `cycle`.

        `cycle` MUST be given in CCW order with respect to `self` (so that the interior
        of `cycle` is to the LEFT of every dart cycle[i] -> cycle[i+1]).
        If `reverse_orientation` is True, the returned WTriangulation is mirrored so that
        `list(reversed(cycle))` becomes its CCW outer boundary.
        """
        L = len(cycle)
        if L < 3:
            raise ValueError(f"Cycle must have length >= 3, got {cycle}")

        cycle_edges: Set[Edge] = set()
        seed_faces: List[Tuple[Vertex, Vertex, Vertex]] = []
        for i in range(L):
            u = cycle[i]
            v = cycle[(i + 1) % L]
            cycle_edges.add(canon_edge(u, v))
            w = self.inner_face_left_of(u, v)
            if w is None:
                raise ValueError(
                    f"Dart ({u}, {v}) of cycle {cycle} has no inner face on its left "
                    "(cycle may be wrongly oriented)"
                )
            seed_faces.append(canon_face(u, v, w))

        # Dual BFS inside `cycle`: cross edges not in `cycle_edges`
        # Build local face adjacency on demand using prev_ccw / inner_face_left_of
        sub_faces: Set[Tuple[Vertex, Vertex, Vertex]] = set(seed_faces)
        # Keep oriented CCW darts for faces to cross opposite darts
        queue: deque[Tuple[Vertex, Vertex, Vertex]] = deque()
        seen_face_keys: Set[Tuple[Vertex, Vertex, Vertex]] = set()
        for i in range(L):
            u = cycle[i]
            v = cycle[(i + 1) % L]
            w = self.inner_face_left_of(u, v)
            assert w is not None
            fk = canon_face(u, v, w)
            if fk not in seen_face_keys:
                seen_face_keys.add(fk)
                queue.append((u, v, w))

        while queue:
            a, b, c = queue.popleft()
            for x, y in ((a, b), (b, c), (c, a)):
                if canon_edge(x, y) in cycle_edges:
                    continue
                # Adjacent face lies to the LEFT of reverse dart (y, x)
                z = self.inner_face_left_of(y, x)
                if z is not None:
                    fk = canon_face(y, x, z)
                    if fk not in seen_face_keys:
                        seen_face_keys.add(fk)
                        sub_faces.add(fk)
                        queue.append((y, x, z))

        sub_edges: Set[Edge] = set()
        sub_verts: Set[Vertex] = set()
        for a, b, c in sub_faces:
            sub_verts.update((a, b, c))
            sub_edges.add(canon_edge(a, b))
            sub_edges.add(canon_edge(b, c))
            sub_edges.add(canon_edge(c, a))

        sub_adj: Dict[Vertex, List[Vertex]] = {
            u: [v for v in self.adj[u] if canon_edge(u, v) in sub_edges]
            for u in sub_verts
        }

        if reverse_orientation:
            sub_adj = {u: list(reversed(nbrs)) for u, nbrs in sub_adj.items()}
            out_cycle = list(reversed(cycle))
        else:
            out_cycle = list(cycle)

        return WTriangulation(sub_adj, out_cycle, inner_faces=sub_faces)


class PlanarTriangulation:
    """A maximal plane graph (all faces including outer face are triangles).

    `outer_face = (a, b, c)` is stored in CCW order so walking a -> b -> c -> a
    keeps the interior of the triangulation on the LEFT.
    """

    def __init__(
        self,
        adj: Dict[Vertex, List[Vertex]],
        outer_face: Tuple[Vertex, Vertex, Vertex],
    ):
        self.adj: Dict[Vertex, List[Vertex]] = {u: list(nbrs) for u, nbrs in adj.items()}
        self.outer_face: Tuple[Vertex, Vertex, Vertex] = outer_face
        self._pos: Dict[Vertex, Dict[Vertex, int]] = {
            u: {v: i for i, v in enumerate(nbrs)} for u, nbrs in self.adj.items()
        }
        self._edge_set: Set[Edge] = set()
        for u, nbrs in self.adj.items():
            for v in nbrs:
                self._edge_set.add(canon_edge(u, v))
        self._inner_faces: Set[Tuple[Vertex, Vertex, Vertex]] = self._compute_inner_faces()

    def _compute_inner_faces(self) -> Set[Tuple[Vertex, Vertex, Vertex]]:
        a, b, c = self.outer_face
        # Outer face (exterior on LEFT) is traversed CW: (b, a), (a, c), (c, b)
        outer_darts = {(b, a), (a, c), (c, b)}
        visited: Set[Tuple[Vertex, Vertex]] = set(outer_darts)
        faces: Set[Tuple[Vertex, Vertex, Vertex]] = set()
        for u, nbrs in self.adj.items():
            for v in nbrs:
                if (u, v) in visited:
                    continue
                walk: List[Vertex] = []
                cu, cv = u, v
                while (cu, cv) not in visited:
                    visited.add((cu, cv))
                    walk.append(cu)
                    idx = self._pos[cv][cu]
                    nw = self.adj[cv][(idx - 1) % len(self.adj[cv])]
                    cu, cv = cv, nw
                if len(walk) != 3:
                    raise ValueError(f"Expected triangular face, got {walk}")
                faces.add(canon_face(walk[0], walk[1], walk[2]))
        return faces

    @property
    def vertices(self) -> Set[Vertex]:
        return set(self.adj.keys())

    @property
    def edges(self) -> Set[Edge]:
        return self._edge_set

    @property
    def inner_faces(self) -> Set[Tuple[Vertex, Vertex, Vertex]]:
        return self._inner_faces

    @property
    def all_faces(self) -> Set[Tuple[Vertex, Vertex, Vertex]]:
        return self._inner_faces | {canon_face(*self.outer_face)}

    def has_edge(self, u: Vertex, v: Vertex) -> bool:
        return canon_edge(u, v) in self._edge_set

    def prev_ccw(self, u: Vertex, v: Vertex) -> Vertex:
        nbrs = self.adj[u]
        return nbrs[(self._pos[u][v] - 1) % len(nbrs)]

    def inner_face_left_of(self, u: Vertex, v: Vertex) -> Optional[Vertex]:
        w = self.prev_ccw(v, u)
        if self.prev_ccw(w, v) != u:
            return None
        if canon_face(u, v, w) not in self._inner_faces:
            return None
        return w

    def to_w_triangulation(self, outer_triple: Optional[Tuple[Vertex, Vertex, Vertex]] = None) -> WTriangulation:
        """Convert a 4-connected triangulation to a WTriangulation.

        If `outer_triple` is provided (a permutation of `self.outer_face`), it can
        either match the CCW orientation or be reversed (mirroring the embedding).
        """
        a, b, c = self.outer_face if outer_triple is None else outer_triple
        # Check whether (a, b, c) is a cyclic shift of self.outer_face (CCW) or reversed (CW)
        oa, ob, oc = self.outer_face
        ccw_shifts = {(oa, ob, oc), (ob, oc, oa), (oc, oa, ob)}
        cw_shifts = {(oa, oc, ob), (oc, ob, oa), (ob, oa, oc)}
        if (a, b, c) in ccw_shifts:
            return WTriangulation(self.adj, [a, b, c], inner_faces=self._inner_faces)
        if (a, b, c) in cw_shifts:
            mirrored_adj = {u: list(reversed(nbrs)) for u, nbrs in self.adj.items()}
            return WTriangulation(mirrored_adj, [a, b, c], inner_faces=self._inner_faces)
        raise ValueError(f"outer_triple {outer_triple} does not match outer_face {self.outer_face}")

    def find_separating_3_cycles(self) -> List[Tuple[Vertex, Vertex, Vertex]]:
        """Find all separating 3-cycles (triangles that are not faces of T)."""
        face_set = self.all_faces
        nbr_sets: Dict[Vertex, Set[Vertex]] = {u: set(nbrs) for u, nbrs in self.adj.items()}
        verts = sorted(self.adj.keys(), key=_vsort_key)
        # Orientation from lower-degree to higher-degree (Chiba-Nishizeki O(n) triangle listing)
        deg = {u: len(self.adj[u]) for u in verts}
        rank = {u: i for i, u in enumerate(sorted(verts, key=lambda x: (deg[x], _vsort_key(x))))}
        out_nbrs: Dict[Vertex, List[Vertex]] = {
            u: [v for v in self.adj[u] if rank[v] > rank[u]] for u in verts
        }
        sep_cycles: List[Tuple[Vertex, Vertex, Vertex]] = []
        for u in verts:
            on = out_nbrs[u]
            for i in range(len(on)):
                v = on[i]
                nv = nbr_sets[v]
                for j in range(i + 1, len(on)):
                    w = on[j]
                    if w in nv:
                        tri = canon_face(u, v, w)
                        if tri not in face_set:
                            sep_cycles.append(tri)
        return sep_cycles

    def is_4_connected(self) -> bool:
        """A triangulation on n >= 4 vertices is 4-connected iff it has no separating 3-cycle.
        (K3 on n = 3 also has no separating 3-cycle and is a W-triangulation.)
        """
        return len(self.find_separating_3_cycles()) == 0

    def split_along_separating_3_cycle(
        self, cycle_triple: Tuple[Vertex, Vertex, Vertex]
    ) -> Tuple["PlanarTriangulation", "PlanarTriangulation", Tuple[Vertex, Vertex, Vertex]]:
        """Split T along a separating 3-cycle C = (x, y, z) into (T_ext, T_int, ccw_cycle).

        - `ccw_cycle` is (x, y, z) oriented CCW (so the interior of C is to the LEFT of x->y->z->x).
        - `T_int` is the triangulation induced by vertices on and inside C, with outer_face = ccw_cycle.
        - `T_ext` is the triangulation induced by vertices on and outside C (interior of C removed),
          with outer_face = self.outer_face, and `ccw_cycle` now bounding an inner face of T_ext.
        """
        x, y, z = cycle_triple
        c_edges = {canon_edge(x, y), canon_edge(y, z), canon_edge(z, x)}

        # Dual BFS starting from the outer face boundary darts (exterior side) to find all
        # inner faces OUTSIDE C!
        oa, ob, oc = self.outer_face
        outer_tri = canon_face(oa, ob, oc)
        # Seed with faces incident to the outer face edges (unless an outer edge is in C,
        # wait: the outer face itself is ALWAYS outside C! Even if some outer edge is on C,
        # at least one outer edge is NOT on C unless C == outer_face, which isn't separating!)
        ext_faces: Set[Tuple[Vertex, Vertex, Vertex]] = set()
        queue: deque[Tuple[Vertex, Vertex, Vertex]] = deque()

        for u, v in ((oa, ob), (ob, oc), (oc, oa)):
            if canon_edge(u, v) in c_edges:
                continue
            w = self.inner_face_left_of(u, v)
            if w is not None:
                fk = canon_face(u, v, w)
                if fk not in ext_faces:
                    ext_faces.add(fk)
                    queue.append((u, v, w))

        # Special case: what if ALL 3 edges of outer_face are in c_edges? Impossible since C != outer_face!
        assert len(queue) > 0, f"Separating cycle {cycle_triple} coincides with outer face {self.outer_face}"

        while queue:
            a, b, c = queue.popleft()
            for u, v in ((a, b), (b, c), (c, a)):
                if canon_edge(u, v) in c_edges:
                    continue
                w = self.inner_face_left_of(v, u)
                if w is not None:
                    fk = canon_face(v, u, w)
                    if fk not in ext_faces:
                        ext_faces.add(fk)
                        queue.append((v, u, w))

        int_faces = self._inner_faces - ext_faces
        assert len(int_faces) >= 3, f"Cycle {cycle_triple} does not enclose interior vertices"

        # Determine CCW orientation of C: dart (x, y) is CCW around interior of C iff
        # the face to the LEFT of (x, y) is in int_faces.
        w_left = self.inner_face_left_of(x, y)
        if w_left is not None and canon_face(x, y, w_left) in int_faces:
            ccw_cycle = (x, y, z)
        else:
            ccw_cycle = (x, z, y)

        # Verify ccw_cycle darts all have int_faces on the LEFT
        cx, cy, cz = ccw_cycle
        for u, v in ((cx, cy), (cy, cz), (cz, cx)):
            wl = self.inner_face_left_of(u, v)
            assert wl is not None and canon_face(u, v, wl) in int_faces, (
                f"Orientation mismatch for separating cycle {ccw_cycle}"
            )

        # Build T_int
        int_edges: Set[Edge] = set()
        int_verts: Set[Vertex] = set()
        for a, b, c in int_faces:
            int_verts.update((a, b, c))
            int_edges.add(canon_edge(a, b))
            int_edges.add(canon_edge(b, c))
            int_edges.add(canon_edge(c, a))
        int_adj = {
            u: [v for v in self.adj[u] if canon_edge(u, v) in int_edges]
            for u in int_verts
        }
        T_int = PlanarTriangulation(int_adj, ccw_cycle)

        # Build T_ext: faces are ext_faces PLUS the new inner face ccw_cycle
        ext_edges: Set[Edge] = set(c_edges)
        ext_verts: Set[Vertex] = set(ccw_cycle)
        for a, b, c in ext_faces:
            ext_verts.update((a, b, c))
            ext_edges.add(canon_edge(a, b))
            ext_edges.add(canon_edge(b, c))
            ext_edges.add(canon_edge(c, a))
        ext_adj = {
            u: [v for v in self.adj[u] if canon_edge(u, v) in ext_edges]
            for u in ext_verts
        }
        T_ext = PlanarTriangulation(ext_adj, self.outer_face)

        return T_ext, T_int, ccw_cycle

    def reroot_outer_face(self, new_outer: Tuple[Vertex, Vertex, Vertex]) -> "PlanarTriangulation":
        """Return the same spherical triangulation with a different triangular face chosen as outer face."""
        a, b, c = new_outer
        # Make sure (a, b, c) is oriented so that walking a->b->c->a has the REST of the graph on the LEFT,
        # which means the old inner face (a, b, c) was on the RIGHT of a->b->c->a (i.e. CW of old inner face).
        fk = canon_face(a, b, c)
        if fk == canon_face(*self.outer_face):
            return PlanarTriangulation(self.adj, self.outer_face)
        if fk not in self._inner_faces:
            raise ValueError(f"{new_outer} is not a face of the triangulation")
        # If inner_face_left_of(a, b) == c, then (a, b, c) was CCW as an inner face,
        # so as the NEW outer face, the rest of the graph lies to the LEFT of (a, c, b)!
        if self.inner_face_left_of(a, b) == c:
            return PlanarTriangulation(self.adj, (a, c, b))
        return PlanarTriangulation(self.adj, (a, b, c))


def triangulate_planar_graph(
    G: nx.Graph,
    pos: Optional[Dict[Vertex, Tuple[float, float]]] = None,
) -> Tuple[PlanarTriangulation, Set[Edge]]:
    """Augment any simple planar graph G (with |V| >= 3) to a PlanarTriangulation T.

    Returns `(T, dummy_edges)` where `T` contains all edges of `G` and
    `dummy_edges = T.edges - E(G)` are the added triangulation edges.
    """
    if G.number_of_nodes() < 3:
        raise ValueError("triangulate_planar_graph requires at least 3 vertices")

    orig_edges: Set[Edge] = {canon_edge(u, v) for u, v in G.edges() if u != v}
    pg, geom_outer = embed_planar_graph(G, pos=pos)

    # Step 1: Connect all connected components cleanly in the outer face
    # Track a representative vertex on the outer boundary of each component
    cur_G = pg.to_networkx()
    comps = list(nx.connected_components(cur_G))
    if len(comps) > 1:
        # Pick one vertex per component (for components with edges, pick one on a face;
        # for isolated vertices, just that vertex)
        reps = [next(iter(comp)) for comp in comps]
        # Connect reps[0] to reps[1], reps[1] to reps[2], ...
        # Note: if we insert into the outer face of each component, for non-trivial components
        # we insert into its first available corner (any face of a separate component can be
        # chosen as its outer face without changing its planar embedding).
        for i in range(len(reps) - 1):
            u, v = reps[i], reps[i + 1]
            pg.insert_edge_between_isolated_or_outer(u, v)

    # Step 2: Make biconnected (eliminate all cut-vertices and bridges)
    # While G is not biconnected, find a face walk containing a corner (u, v, w)
    # where u and w are distinct and NOT already adjacent (guaranteed to exist at every
    # cut-vertex separating two distinct blocks along a shared face!).
    while True:
        cur_G = pg.to_networkx()
        if nx.is_biconnected(cur_G):
            break
        added = False
        # Find biconnected components (blocks)
        blocks = list(nx.biconnected_components(cur_G))
        # Map each edge to its block index
        edge_to_block: Dict[Edge, int] = {}
        for bi, blk in enumerate(blocks):
            for x in blk:
                for y in cur_G.neighbors(x):
                    if y in blk:
                        edge_to_block[canon_edge(x, y)] = bi

        for walk in pg.faces():
            L = len(walk)
            if L < 3:
                continue
            for idx in range(L):
                u = walk[(idx - 1) % L]
                v = walk[idx]
                w = walk[(idx + 1) % L]
                if u == w:
                    continue
                if edge_to_block[canon_edge(u, v)] != edge_to_block[canon_edge(v, w)]:
                    # u and w are in different blocks sharing cut-vertex v -> (u, w) cannot exist!
                    assert not pg.has_edge(u, w), "Different blocks cannot share cross-edge"
                    # Corner at u: outgoing dart on walk is (u, v)
                    # Corner at w: outgoing dart on walk is (w, walk[(idx+2)%L])
                    w_next = walk[(idx + 2) % L]
                    # Check: walking (u -> v -> w -> w_next) has face on LEFT.
                    # Wait: we need exact insertion at u and w!
                    # Let's verify: at u, the incoming dart is (walk[idx-2], u) and outgoing is (u, v).
                    # Inserting w immediately AFTER v in adj[u] places dart (u, w) in the face interior
                    # between outgoing (u, v) and incoming (walk[idx-2], u)!
                    # At w, incoming dart is (v, w) and outgoing dart is (w, w_next).
                    # Inserting u immediately AFTER w_next in adj[w] places dart (w, u) in the face interior
                    # between outgoing (w, w_next) and incoming (v, w)!
                    # Wait: what if u or w appears multiple times on this face walk?!
                    # Let's insert relative to the EXACT corner darts!
                    _insert_chord_at_walk_positions(pg, walk, (idx - 1) % L, (idx + 1) % L)
                    added = True
                    break
            if added:
                break
        if not added:
            raise RuntimeError("Failed to find biconnecting corner in non-biconnected plane graph")

    assert _is_valid_plane_embedding(pg), "Embedding corrupted during biconnection"

    # Step 3: Triangulate every face of length >= 4 without creating parallel edges
    # Since pg is 2-connected, every face is a simple cycle!
    # Pick which face will be the outer face (if geom_outer was identified and is still a face,
    # or pick a face containing an edge of geom_outer, or the first triangle).
    geom_outer_set = set(geom_outer) if geom_outer is not None else None

    while True:
        faces = pg.faces()
        big_face = next((f for f in faces if len(f) >= 4), None)
        if big_face is None:
            break
        k = len(big_face)
        # Check v0 = big_face[0], v1 = big_face[1], v_{k-1} = big_face[k-1]
        v0, v1, vk = big_face[0], big_face[1], big_face[k - 1]
        if not pg.has_edge(v1, vk):
            # Insert chord (v1, vk) inside big_face
            _insert_chord_at_walk_positions(pg, big_face, 1, k - 1)
        else:
            # Since (v1, vk) is an external chord, by planarity v0 has NO edge to v2..v_{k-2}!
            # Insert fan edges (v0, v2), (v0, v3), ..., (v0, v_{k-2}) inside big_face.
            # Notice inserting them in order j = 2 .. k-2: each splits the remaining face cleanly.
            # Let's insert ONE edge (v0, v2) and let the loop continue (even simpler & 100% bug-free!).
            assert not pg.has_edge(v0, big_face[2]), (
                f"Unexpected external chord ({v0}, {big_face[2]}) while ({v1}, {vk}) exists"
            )
            _insert_chord_at_walk_positions(pg, big_face, 0, 2)

    assert _is_valid_plane_embedding(pg), "Embedding corrupted during triangulation"

    # Choose outer face:
    # All faces are triangles (walk has face interior on LEFT).
    # For PlanarTriangulation, outer_face = (a, b, c) is oriented so walking a->b->c->a
    # has the graph interior on the LEFT, which means the outer face walk itself is (a, c, b) (CW)!
    all_walks = pg.faces()
    assert len(all_walks) == 2 * pg.num_vertices - 4
    chosen_walk = all_walks[0]
    if geom_outer_set is not None:
        # Prefer a triangular face whose vertices all lie on the original geometric outer face
        candidates = [w for w in all_walks if set(w).issubset(geom_outer_set)]
        if candidates:
            chosen_walk = candidates[0]
    # chosen_walk = [x, y, z] has the outer face on its LEFT, so the interior of T is on the LEFT
    # of its reverse [x, z, y]!
    outer_ccw = (chosen_walk[0], chosen_walk[2], chosen_walk[1])
    T = PlanarTriangulation(pg.adj, outer_ccw)
    dummy_edges = T.edges - orig_edges
    return T, dummy_edges


def _insert_chord_at_walk_positions(
    pg: PlaneGraph, walk: List[Vertex], i: int, j: int
) -> None:
    """Insert chord between walk[i] and walk[j] inside the face bounded by `walk`.

    `walk` has the face interior on the LEFT of every dart walk[t] -> walk[(t+1)%L].
    At walk[i]: outgoing dart is (u, u_out), incoming dart is (u_in, u).
    In CCW order around u, sweeping CCW from u_out to u_in covers the face corner.
    Wait: let's double-check that!
    Suppose a square (0, 1, 2, 3) is drawn CCW:
      0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1).
      adj[0] = [1, 3] (CCW: 1 at 0 deg, 3 at 90 deg).
      Inner face walk (interior on LEFT): [0, 1, 2, 3].
      At i=0 (u=0): u_in = 3, u_out = 1.
      Where does diagonal (0, 2) (at 45 deg) go in adj[0]?
      BETWEEN 1 (0 deg) and 3 (90 deg) -> i.e. IMMEDIATELY AFTER u_out=1 (or BEFORE u_in=3)!
    Now check a CW walk (the OUTER face of the same square: [0, 3, 2, 1], exterior on LEFT):
      At i=0 (u=0): u_in = 1, u_out = 3.
      Where does an external chord go in adj[0] (at say 225 deg)?
      Moving CCW from u_out=3 (90 deg) to u_in=1 (360 deg) passes 225 deg ->
      AGAIN IMMEDIATELY AFTER u_out=3 in cyclic CCW order adj[0]!
    Therefore, in BOTH inner and outer faces, inserting `v` IMMEDIATELY AFTER `u_out`
    in `adj[u]` (and `u` IMMEDIATELY AFTER `v_out` in `adj[v]`) ALWAYS places the chord
    inside the exact corner of `walk`!
    """
    L = len(walk)
    u = walk[i]
    v = walk[j]
    u_out = walk[(i + 1) % L]
    v_out = walk[(j + 1) % L]
    pg.insert_edge_in_corner(u, u_out, v, v_out)


# ---------------------------------------------------------------------------
# Crossing-Free Planar Layouts (Tutte barycentric + crossing verification)
# ---------------------------------------------------------------------------

def _orient2d(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_properly_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
    eps: float = 1e-11,
) -> bool:
    """Return True if open/closed segments (p1,p2) and (p3,p4) intersect improperly/properly
    (assuming they do NOT share a graph endpoint).
    """
    # Bounding box fast reject
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - eps
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - eps
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - eps
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - eps
    ):
        return False
    o1 = _orient2d(p1, p2, p3)
    o2 = _orient2d(p1, p2, p4)
    o3 = _orient2d(p3, p4, p1)
    o4 = _orient2d(p3, p4, p2)
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True
    # Collinear overlap check
    def on_seg(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
        )

    if abs(o1) <= eps and on_seg(p1, p2, p3):
        return True
    if abs(o2) <= eps and on_seg(p1, p2, p4):
        return True
    if abs(o3) <= eps and on_seg(p3, p4, p1):
        return True
    if abs(o4) <= eps and on_seg(p3, p4, p2):
        return True
    return False


def count_edge_crossings(
    edges: Sequence[Edge],
    pos: Dict[Vertex, Tuple[float, float]],
) -> int:
    """Count pairs of non-adjacent edges whose straight-line segments cross or overlap."""
    edge_list = [canon_edge(u, v) for u, v in edges if u != v]
    m = len(edge_list)
    crossings = 0
    for i in range(m):
        u1, v1 = edge_list[i]
        p1, p2 = pos[u1], pos[v1]
        for j in range(i + 1, m):
            u2, v2 = edge_list[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if _segments_properly_intersect(p1, p2, pos[u2], pos[v2]):
                crossings += 1
    return crossings


def normalize_positions(
    pos: Dict[Vertex, Tuple[float, float]],
    half_span: float = 0.93,
) -> Dict[Vertex, Tuple[float, float]]:
    """Center bounding box at origin and scale uniformly into [-half_span, half_span]."""
    if not pos:
        return {}
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1e-9)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    scale = (2.0 * half_span) / span
    return {v: ((p[0] - cx) * scale, (p[1] - cy) * scale) for v, p in pos.items()}


def min_vertex_distance(pos: Dict[Vertex, Tuple[float, float]]) -> float:
    """Return the minimum Euclidean distance between any two distinct vertices."""
    pts = list(pos.values())
    n = len(pts)
    if n < 2:
        return 0.0
    best = float("inf")
    for i in range(n):
        x1, y1 = pts[i]
        for j in range(i + 1, n):
            d = math.hypot(x1 - pts[j][0], y1 - pts[j][1])
            if d < best:
                best = d
    return best


def min_triangle_angle_deg(
    pos: Dict[Vertex, Tuple[float, float]],
    triangles: Sequence[Tuple[Vertex, Vertex, Vertex]],
) -> float:
    """Return the minimum interior angle (in degrees) across all triangles."""
    min_sin = 1.0
    for a, b, c in triangles:
        pa, pb, pc = pos[a], pos[b], pos[c]
        area2 = abs((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]))
        la = math.hypot(pb[0] - pc[0], pb[1] - pc[1])
        lb = math.hypot(pa[0] - pc[0], pa[1] - pc[1])
        lc = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        denom = max(la * lb, lb * lc, lc * la, 1e-18)
        s = min(1.0, area2 / denom)
        if s < min_sin:
            min_sin = s
    return math.degrees(math.asin(max(0.0, min(1.0, min_sin))))


def min_vertex_edge_clearance(
    pos: Dict[Vertex, Tuple[float, float]],
    edges: Sequence[Edge],
) -> float:
    """Return the minimum distance from any vertex to any non-incident edge."""
    best = float("inf")
    for u, v in edges:
        ax, ay = pos[u]
        bx, by = pos[v]
        for w, (px, py) in pos.items():
            if w == u or w == v:
                continue
            d = _point_to_segment_dist(px, py, ax, ay, bx, by)
            if d < best:
                best = d
    return 0.0 if best == float("inf") else best


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def maximize_min_vertex_distance(
    pos: Dict[Vertex, Tuple[float, float]],
    triangles: Sequence[Tuple[Vertex, Vertex, Vertex]],
    locked_vertices: Optional[Set[Vertex]] = None,
    convex_hull_cycle: Optional[Sequence[Vertex]] = None,
    rounds: int = 50,
) -> Dict[Vertex, Tuple[float, float]]:
    """Crossing-free greedy optimizer that jointly maximizes:
    1. Minimum pairwise vertex distance (so vertex disks never overlap),
    2. Minimum triangle interior angle (so incident edges never run nearly parallel), and
    3. Minimum triangle altitude / vertex-to-opposite-edge clearance (so edges never nearly
       overlap or graze vertices),
    while strictly preserving positive CCW orientation on every triangle (0 crossings).
    """
    if len(pos) <= 3 or not triangles:
        return normalize_positions(pos)

    verts = list(pos.keys())
    v_to_idx = {v: i for i, v in enumerate(verts)}
    n = len(verts)
    coords = np.array([[pos[v][0], pos[v][1]] for v in verts], dtype=np.float64)

    # Orient all triangles CCW according to initial crossing-free positions
    inc_tris: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    nbr_sets: List[Set[int]] = [set() for _ in range(n)]
    for a, b, c in triangles:
        ia, ib, ic = v_to_idx[a], v_to_idx[b], v_to_idx[c]
        area2 = (coords[ib, 0] - coords[ia, 0]) * (coords[ic, 1] - coords[ia, 1]) - (
            coords[ib, 1] - coords[ia, 1]
        ) * (coords[ic, 0] - coords[ia, 0])
        if area2 < 0:
            ib, ic = ic, ib
        inc_tris[ia].append((ib, ic))
        inc_tris[ib].append((ic, ia))
        inc_tris[ic].append((ia, ib))
        nbr_sets[ia].update((ib, ic))
        nbr_sets[ib].update((ia, ic))
        nbr_sets[ic].update((ia, ib))
    nbrs = [list(s) for s in nbr_sets]

    locked_idx: Set[int] = set()
    if locked_vertices:
        for v in locked_vertices:
            if v in v_to_idx:
                locked_idx.add(v_to_idx[v])

    # Optional convex hull constraint so hull vertices can also slide outward to eliminate perimeter slivers
    hull_info: Dict[int, Tuple[int, int, int, int]] = {}
    if convex_hull_cycle and len(convex_hull_cycle) >= 3:
        h_idx = [v_to_idx[v] for v in convex_hull_cycle if v in v_to_idx]
        H = len(h_idx)
        signed = 0.0
        for k in range(H):
            p1, p2 = coords[h_idx[k]], coords[h_idx[(k + 1) % H]]
            signed += p1[0] * p2[1] - p2[0] * p1[1]
        if signed < 0:
            h_idx.reverse()
        for k in range(H):
            hull_info[h_idx[k]] = (
                h_idx[(k - 2) % H],
                h_idx[(k - 1) % H],
                h_idx[(k + 1) % H],
                h_idx[(k + 2) % H],
            )

    movable = [i for i in range(n) if i not in locked_idx and len(inc_tris[i]) > 0]
    if not movable:
        return normalize_positions(pos)

    max_r = float(np.max(np.hypot(coords[:, 0], coords[:, 1]))) * 1.32
    area_eps = 1e-7

    def is_valid(i: int, px: float, py: float) -> bool:
        for u, w in inc_tris[i]:
            ux, uy = coords[u, 0], coords[u, 1]
            wx, wy = coords[w, 0], coords[w, 1]
            if (ux - px) * (wy - py) - (uy - py) * (wx - px) <= area_eps:
                return False
        if i in hull_info:
            if px * px + py * py > max_r * max_r:
                return False
            p2, p1, n1, n2 = hull_info[i]
            # Keep hull strictly convex around i
            if (px - coords[p1, 0]) * (coords[n1, 1] - coords[p1, 1]) - (
                py - coords[p1, 1]
            ) * (coords[n1, 0] - coords[p1, 0]) <= area_eps:
                return False
            if (coords[p1, 0] - coords[p2, 0]) * (py - coords[p2, 1]) - (
                coords[p1, 1] - coords[p2, 1]
            ) * (px - coords[p2, 0]) <= area_eps:
                return False
            if (coords[n1, 0] - px) * (coords[n2, 1] - py) - (
                coords[n1, 1] - py
            ) * (coords[n2, 0] - px) <= area_eps:
                return False
        return True

    def vertex_metrics(i: int, px: float, py: float) -> Tuple[float, float, float, float]:
        """Return (bottleneck, d1, min_sin, composite_score) for vertex i at (px, py)."""
        dx = coords[:, 0] - px
        dy = coords[:, 1] - py
        d2 = dx * dx + dy * dy
        d2[i] = 1e9
        k1 = int(np.argmin(d2))
        d1 = math.sqrt(float(d2[k1]))
        d2[k1] = 1e9
        d_second = math.sqrt(float(np.min(d2)))

        min_sin = 1.0
        min_alt = 1e9
        for u, w in inc_tris[i]:
            ux, uy = float(coords[u, 0]), float(coords[u, 1])
            wx, wy = float(coords[w, 0]), float(coords[w, 1])
            area2 = (ux - px) * (wy - py) - (uy - py) * (wx - px)
            if area2 <= 0.0:
                return 0.0, 0.0, 0.0, -1e9
            lu = math.hypot(ux - px, uy - py)
            lw = math.hypot(wx - px, wy - py)
            lc = math.hypot(wx - ux, wy - uy)
            # Exact sin(min interior angle of triangle (p, u, w))
            denom = max(lu * lw, lw * lc, lc * lu, 1e-18)
            s = area2 / denom
            if s < min_sin:
                min_sin = s
            # Exact minimum altitude of triangle (p, u, w) — separates edges from vertices & opposite edges
            alt = area2 / max(lu, lw, lc, 1e-18)
            if alt < min_alt:
                min_alt = alt

        # Joint bottleneck: vertex separation + triangle thickness + angular separation
        bottleneck = min(d1, 1.35 * min_alt, 0.45 * min_sin)
        comp = bottleneck + 0.22 * d1 + 0.28 * min_alt + 0.18 * min_sin + 0.03 * d_second
        return bottleneck, d1, min_sin, comp

    compass = [(math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)]

    def max_feasible_step(i: int, ox: float, oy: float, dx: float, dy: float, cap: float) -> float:
        """Exact maximum step t <= cap along (dx, dy) keeping all incident triangles strictly CCW."""
        t_lim = cap
        for u, w in inc_tris[i]:
            ux, uy = float(coords[u, 0]), float(coords[u, 1])
            wx, wy = float(coords[w, 0]), float(coords[w, 1])
            area2 = (ux - ox) * (wy - oy) - (uy - oy) * (wx - ox)
            slope = (uy - wy) * dx + (wx - ux) * dy
            if slope < -1e-15:
                t_hit = (area2 - area_eps) / (-slope)
                if t_hit < t_lim:
                    t_lim = t_hit
                    if t_lim <= 0.0:
                        return 0.0
        if i in hull_info:
            p2, p1, n1, n2 = hull_info[i]
            # Exact linear bounds for the 3 hull convexity turns
            p1x, p1y = float(coords[p1, 0]), float(coords[p1, 1])
            p2x, p2y = float(coords[p2, 0]), float(coords[p2, 1])
            n1x, n1y = float(coords[n1, 0]), float(coords[n1, 1])
            n2x, n2y = float(coords[n2, 0]), float(coords[n2, 1])
            checks = (
                ((ox - p1x) * (n1y - p1y) - (oy - p1y) * (n1x - p1x), dx * (n1y - p1y) - dy * (n1x - p1x)),
                ((p1x - p2x) * (oy - p2y) - (p1y - p2y) * (ox - p2x), (p1x - p2x) * dy - (p1y - p2y) * dx),
                ((n1x - ox) * (n2y - oy) - (n1y - oy) * (n2x - ox), (n1y - n2y) * dx + (n2x - n1x) * dy),
            )
            for val, sl in checks:
                if sl < -1e-15:
                    t_hit = (val - area_eps) / (-sl)
                    if t_hit < t_lim:
                        t_lim = t_hit
                        if t_lim <= 0.0:
                            return 0.0
        return max(0.0, t_lim)

    def optimize_vertex(i: int, global_min_b: float) -> None:
        ox, oy = float(coords[i, 0]), float(coords[i, 1])
        orig_b, _, _, best_s = vertex_metrics(i, ox, oy)
        best_x, best_y = ox, oy

        nb = nbrs[i]
        cx = float(np.mean(coords[nb, 0]))
        cy = float(np.mean(coords[nb, 1]))
        local_r = float(np.max(np.hypot(coords[nb, 0] - ox, coords[nb, 1] - oy)))
        if local_r < 1e-6:
            local_r = 0.05

        # Repulsion from nearest vertex & inverse-4th field
        dx = ox - coords[:, 0]
        dy = oy - coords[:, 1]
        d2 = dx * dx + dy * dy
        d2[i] = 1e9
        nearest = int(np.argmin(d2))
        nd = math.sqrt(float(d2[nearest])) + 1e-9
        away_x = (ox - float(coords[nearest, 0])) / nd
        away_y = (oy - float(coords[nearest, 1])) / nd

        inv4 = 1.0 / (d2 * d2 + 1e-9)
        inv4[i] = 0.0
        rx = float(np.dot(dx, inv4))
        ry = float(np.dot(dy, inv4))
        rn = math.hypot(rx, ry)
        if rn > 1e-12:
            rx /= rn
            ry /= rn

        # Exact sliver-escape normals & smooth weighted escape gradient across all incident triangles.
        # In CCW triangle (p, u, w), area2(p) = (ux-px)(wy-py) - (uy-py)(wx-px) > 0,
        # so grad_p area2 = (uy - wy, wx - ux), pointing perpendicularly AWAY from opposite edge uw.
        worst_s = 2.0
        worst_alt = 1e9
        esc_sin_x, esc_sin_y = 0.0, 0.0
        esc_alt_x, esc_alt_y = 0.0, 0.0
        grad_x, grad_y = 0.0, 0.0
        for u, w in inc_tris[i]:
            ux, uy = float(coords[u, 0]), float(coords[u, 1])
            wx, wy = float(coords[w, 0]), float(coords[w, 1])
            area2 = (ux - ox) * (wy - oy) - (uy - oy) * (wx - ox)
            lu = math.hypot(ux - ox, uy - oy)
            lw = math.hypot(wx - ox, wy - oy)
            lc = math.hypot(wx - ux, wy - uy)
            s = area2 / max(lu * lw, lw * lc, lc * lu, 1e-18)
            alt = area2 / max(lu, lw, lc, 1e-18)
            nx_v, ny_v = (uy - wy), (wx - ux)
            nl = math.hypot(nx_v, ny_v)
            if nl > 1e-12:
                nx_u, ny_u = nx_v / nl, ny_v / nl
                # Weight tightest triangles most heavily
                wt = 1.0 / (s * s + 1e-4) + 0.5 / (alt * alt + 1e-4)
                grad_x += wt * nx_u
                grad_y += wt * ny_u
                if s < worst_s:
                    worst_s = s
                    esc_sin_x, esc_sin_y = nx_u, ny_u
                if alt < worst_alt:
                    worst_alt = alt
                    esc_alt_x, esc_alt_y = nx_u, ny_u

        gn = math.hypot(grad_x, grad_y)
        if gn > 1e-12:
            grad_x /= gn
            grad_y /= gn

        candidates: List[Tuple[float, float]] = [
            (cx, cy),
            (0.5 * (ox + cx), 0.5 * (oy + cy)),
            (0.25 * ox + 0.75 * cx, 0.25 * oy + 0.75 * cy),
        ]

        # Build prioritized search directions and probe exact feasible rays inside star polygon
        dirs: List[Tuple[float, float]] = [(away_x, away_y)]
        if rn > 1e-12:
            dirs.append((rx, ry))
        if gn > 1e-12:
            dirs.append((grad_x, grad_y))
        if esc_sin_x != 0.0 or esc_sin_y != 0.0:
            dirs.append((esc_sin_x, esc_sin_y))
        if (esc_alt_x != 0.0 or esc_alt_y != 0.0) and (
            abs(esc_alt_x - esc_sin_x) > 1e-3 or abs(esc_alt_y - esc_sin_y) > 1e-3
        ):
            dirs.append((esc_alt_x, esc_alt_y))

        cap = local_r * 1.25
        for dx_u, dy_u in dirs:
            tmax = max_feasible_step(i, ox, oy, dx_u, dy_u, cap)
            if tmax > 1e-7:
                for frac in (0.20, 0.48, 0.78):
                    step = tmax * frac
                    candidates.append((ox + dx_u * step, oy + dy_u * step))

        for dx_u, dy_u in compass:
            tmax = max_feasible_step(i, ox, oy, dx_u, dy_u, cap)
            if tmax > 1e-7:
                step = tmax * 0.45
                candidates.append((ox + dx_u * step, oy + dy_u * step))

        floor_b = min(orig_b, global_min_b)
        for px, py in candidates:
            if not is_valid(i, px, py):
                continue
            cand_b, _, _, sc = vertex_metrics(i, px, py)
            if cand_b < floor_b - 1e-9:
                continue
            if sc > best_s + 1e-7:
                best_s = sc
                best_x, best_y = px, py

        coords[i, 0] = best_x
        coords[i, 1] = best_y

    # Iterative greedy relaxation: prioritize worst bottleneck vertices, then full sweep
    for _ in range(rounds):
        scored = []
        gmin = 1e9
        for i in movable:
            b, _, _, sc = vertex_metrics(i, float(coords[i, 0]), float(coords[i, 1]))
            if b < gmin:
                gmin = b
            scored.append((b, sc, i))
        scored.sort(key=lambda t: t[0])
        for _, _, idx in scored[: min(10, len(scored))]:
            optimize_vertex(idx, gmin)
        for _, _, idx in scored:
            optimize_vertex(idx, gmin)

    result = normalize_positions({verts[i]: (float(coords[i, 0]), float(coords[i, 1])) for i in range(n)})
    base_norm = normalize_positions(pos)
    # Accept relaxed layout whenever it strictly improves bottleneck quality without crashing min_dist
    return result if min_vertex_distance(result) >= 0.85 * min_vertex_distance(base_norm) else base_norm


def tutte_layout(
    T: PlanarTriangulation,
    radius: float = 1.0,
    area_boost_iters: int = 3,
    optimize_spacing: bool = True,
) -> Dict[Vertex, Tuple[float, float]]:
    """Compute a guaranteed crossing-free straight-line planar embedding of triangulation T.

    By Tutte's Spring Embedding Theorem (1963), fixing the outer triangle on a convex
    triangle and placing every interior vertex at any strictly-positive-weight convex
    combination of its neighbors produces a strictly convex, zero-crossing straight-line
    planar drawing.

    When `optimize_spacing=True`, applies crossing-free greedy max-min vertex spacing
    relaxation so disks do not overlap and edge colors remain clearly visible.
    """
    oa, ob, oc = T.outer_face
    outer = [oa, ob, oc]
    outer_set = set(outer)
    # Place outer triangle nicely upright (equilateral, CCW)
    angles = [math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3]
    fixed_pos: Dict[Vertex, Tuple[float, float]] = {
        outer[k]: (radius * math.cos(angles[k]), radius * math.sin(angles[k]))
        for k in range(3)
    }

    interior = sorted([v for v in T.vertices if v not in outer_set], key=_vsort_key)
    if not interior:
        return normalize_positions(fixed_pos)

    idx_map = {v: i for i, v in enumerate(interior)}
    k = len(interior)

    # Start with uniform Tutte weights (w_uv = 1.0)
    weights: Dict[Edge, float] = {e: 1.0 for e in T.edges}

    def solve_with_weights() -> Dict[Vertex, Tuple[float, float]]:
        A = np.zeros((k, k), dtype=np.float64)
        bx = np.zeros(k, dtype=np.float64)
        by = np.zeros(k, dtype=np.float64)
        for u in interior:
            i = idx_map[u]
            total_w = 0.0
            for v in T.adj[u]:
                w = weights[canon_edge(u, v)]
                total_w += w
                if v in idx_map:
                    A[i, idx_map[v]] -= w
                else:
                    bx[i] += w * fixed_pos[v][0]
                    by[i] += w * fixed_pos[v][1]
            A[i, i] = total_w
        xs = np.linalg.solve(A, bx)
        ys = np.linalg.solve(A, by)
        res = dict(fixed_pos)
        for u in interior:
            i = idx_map[u]
            res[u] = (float(xs[i]), float(ys[i]))
        return res

    pos = solve_with_weights()

    # Optional positive-weight refinement to give cramped inner regions breathing room
    for _ in range(area_boost_iters):
        new_weights: Dict[Edge, float] = {}
        lengths = []
        for u, v in T.edges:
            dx = pos[u][0] - pos[v][0]
            dy = pos[u][1] - pos[v][1]
            lengths.append(math.hypot(dx, dy))
        med = float(np.median(lengths)) if lengths else 1.0
        for u, v in T.edges:
            d = math.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1])
            ratio = max(0.2, min(4.0, (d / max(med, 1e-6)) ** 0.35))
            new_weights[canon_edge(u, v)] = ratio
        weights = new_weights
        candidate = solve_with_weights()
        if count_edge_crossings(list(T.edges), candidate) == 0:
            pos = candidate
        else:
            break

    if optimize_spacing:
        # Collect oriented CCW inner triangles of T
        ccw_tris: List[Tuple[Vertex, Vertex, Vertex]] = []
        seen_f: Set[Tuple[Vertex, Vertex, Vertex]] = set()
        for u, nbrs in T.adj.items():
            for v in nbrs:
                w = T.inner_face_left_of(u, v)
                if w is not None:
                    fk = canon_face(u, v, w)
                    if fk not in seen_f:
                        seen_f.add(fk)
                        ccw_tris.append((u, v, w))
        relaxed = maximize_min_vertex_distance(
            pos,
            ccw_tris,
            locked_vertices=outer_set,
            rounds=35,
        )
        if count_edge_crossings(list(T.edges), relaxed) == 0:
            pos = relaxed
        else:
            pos = normalize_positions(pos)
    else:
        pos = normalize_positions(pos)

    return pos
