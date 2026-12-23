"""Comprehensive pytest test suite for planar embeddings, verifiers, Gonçalves 2005 OPD,
generators, and adversarial fuzzing.
"""

from __future__ import annotations

import networkx as nx
import pytest

from opd.adversarial import ALL_PROOF_CASES, run_adversarial_search
from opd.generators import (
    apollonian_network,
    classic_planar_graph,
    delaunay_graph,
    hybrid_stress_graph,
    stacked_antiprism_triangulation,
    stellated_icosahedron,
)
from opd.goncalves import decompose_planar_graph, decompose_triangulation
from opd.planar import count_edge_crossings, triangulate_planar_graph, tutte_layout
from opd.verify import build_subgraph, is_chordal, is_cog, is_outerplanar, is_s_free, outerplanar_layout


def test_outerplanarity_verifier_known_graphs():
    # Outerplanar graphs
    assert is_outerplanar(nx.cycle_graph(7))
    assert is_outerplanar(nx.path_graph(10))
    assert is_outerplanar(nx.complete_graph(3))
    # Maximal outerplanar fan
    fan = nx.Graph([(0, i) for i in range(1, 7)] + [(i, i + 1) for i in range(1, 6)])
    assert is_outerplanar(fan)
    assert is_cog(fan)
    assert is_s_free(fan)

    # Non-outerplanar forbidden minors: K4 and K2,3
    assert not is_outerplanar(nx.complete_graph(4))
    assert not is_outerplanar(nx.complete_bipartite_graph(2, 3))
    assert not is_outerplanar(nx.wheel_graph(5))

    # Graph S (triforce / 3-sun): outerplanar & COG, but NOT S-free!
    S = nx.Graph([(0, 1), (1, 2), (2, 0), (3, 0), (3, 1), (4, 1), (4, 2), (5, 2), (5, 0)])
    assert is_cog(S)
    assert not is_s_free(S)


def test_outerplanar_layout_crossing_free():
    # Build a complex disconnected COG and verify circle layout has 0 crossings
    G = nx.Graph(
        [
            (0, 1), (1, 2), (2, 0), (1, 3), (2, 3), (2, 4), (3, 4),
            (4, 5), (5, 6), (6, 7), (7, 5),
        ]
    )
    G.add_node(8)
    assert is_outerplanar(G)
    pos = outerplanar_layout(G)
    assert len(pos) == G.number_of_nodes()
    assert count_edge_crossings(list(G.edges()), pos) == 0


def test_small_and_disconnected_planar_graphs():
    for G in [
        nx.Graph(),
        nx.empty_graph(1),
        nx.path_graph(2),
        nx.empty_graph(5),
        nx.complete_graph(3),
        nx.complete_graph(4),
        nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4)),
        nx.star_graph(10),
        nx.grid_2d_graph(4, 5),
    ]:
        G_int = nx.convert_node_labels_to_integers(G)
        res = decompose_planar_graph(G_int, audit=True)
        assert res.verification.valid
        assert res.verification.a_outerplanar
        assert res.verification.b_outerplanar
        assert res.verification.edges_disjoint
        assert res.verification.edges_complete


def test_4_connected_triangulations_hamiltonian_and_s_free():
    for spec in [
        classic_planar_graph("icosahedron"),
        stacked_antiprism_triangulation(ring_size=6, num_rings=4),
    ]:
        assert spec.triangulation is not None
        res = decompose_triangulation(spec.triangulation, audit=True)
        assert res.is_4_connected_triangulation
        assert res.verification.valid
        assert res.verification.a_chordal and res.verification.b_chordal
        assert res.verification.a_s_free and res.verification.b_s_free
        assert res.hamiltonian_cycle is not None
        hc = res.hamiltonian_cycle
        n = spec.graph.number_of_nodes()
        assert len(hc) == n and len(set(hc)) == n
        for k in range(n):
            assert spec.triangulation.has_edge(hc[k], hc[(k + 1) % n])


def test_separating_3_cycle_stress_families():
    for spec in [
        apollonian_network(n=24, mode="balanced", seed=1),
        apollonian_network(n=18, mode="deep_nested", seed=2),
        stellated_icosahedron(double_stellate_count=0),
        hybrid_stress_graph(n=45, seed=77),
    ]:
        assert spec.triangulation is not None
        res = decompose_triangulation(spec.triangulation, audit=True)
        assert res.verification.valid
        assert res.verification.a_chordal and res.verification.b_chordal
        assert res.trace.separating_3_cycle_splits > 0
        # Verify crossing-free layouts for G, G[A], G[B]
        assert count_edge_crossings(list(spec.graph.edges()), spec.pos) == 0
        ga = build_subgraph(spec.graph.nodes(), res.edges_a)
        gb = build_subgraph(spec.graph.nodes(), res.edges_b)
        assert count_edge_crossings(res.edges_a, outerplanar_layout(ga)) == 0
        assert count_edge_crossings(res.edges_b, outerplanar_layout(gb)) == 0


@pytest.mark.parametrize(
    "dist",
    ["uniform", "clustered", "concentric", "spiral", "annulus_hub", "grid_jittered"],
)
def test_delaunay_distributions_audited(dist: str):
    spec = delaunay_graph(n=32, distribution=dist, seed=101)
    assert count_edge_crossings(list(spec.graph.edges()), spec.pos) == 0
    res = decompose_planar_graph(spec.graph, pos=spec.pos, audit=True)
    assert res.verification.valid
    assert res.verification.a_outerplanar
    assert res.verification.b_outerplanar


def test_non_planar_rejected():
    with pytest.raises(ValueError, match="not planar"):
        decompose_planar_graph(nx.complete_graph(5))
    with pytest.raises(ValueError, match="not planar"):
        decompose_planar_graph(nx.complete_bipartite_graph(3, 3))


def test_adversarial_campaign_up_to_60_nodes():
    rep = run_adversarial_search(
        iterations=80,
        min_nodes=12,
        max_nodes=60,
        seed=42,
        audit_interval=20,
        subgraph_drop_interval=5,
    )
    assert rep.counterexample is None, f"Unexpected failure: {rep.counterexample}"
    assert rep.graphs_tested >= 80
    assert rep.mutations_applied >= 80
    assert rep.max_nodes_tested >= 50
    # Verify wide proof branch coverage
    assert rep.branches_hit >= 10, f"Low branch coverage: {rep.branch_coverage}"
