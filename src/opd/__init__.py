"""Outerplanar Partitioning (OPD): Daniel Gonçalves (2005/2008) implementation.

Partitions the edge set of any planar graph G = (V, E) into E = A ∪ B
such that G[A] and G[B] are both outerplanar (and chordal outerplanar
graphs for triangulations).
"""

from .planar import (
    PlaneGraph,
    PlanarTriangulation,
    WTriangulation,
    embed_planar_graph,
    triangulate_planar_graph,
    tutte_layout,
    count_edge_crossings,
)
from .verify import (
    is_outerplanar,
    is_chordal,
    is_cog,
    is_s_free,
    verify_opd,
    outerplanar_layout,
)
from .goncalves import (
    OPDResult,
    decompose_planar_graph,
    decompose_triangulation,
)

__all__ = [
    "PlaneGraph",
    "PlanarTriangulation",
    "WTriangulation",
    "embed_planar_graph",
    "triangulate_planar_graph",
    "tutte_layout",
    "count_edge_crossings",
    "is_outerplanar",
    "is_chordal",
    "is_cog",
    "is_s_free",
    "verify_opd",
    "outerplanar_layout",
    "OPDResult",
    "decompose_planar_graph",
    "decompose_triangulation",
]
