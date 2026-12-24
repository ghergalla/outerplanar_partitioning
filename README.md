# Outerplanar Partitioning (`outerplanar_partitioning`)

**Live Interactive Visualizer:** https://ghergalla.github.io/outerplanar_partitioning/

A faithful Python implementation of **Daniel Gonçalves's 2005 proof** (*"Edge Partition of Planar Graphs into Two Outerplanar Graphs"*, STOC 2005; extended JCTB preprint 2008) proving the Chartrand–Geller–Hedetniemi conjecture (1971):

> **Theorem (Gonçalves, 2005).** Every planar graph $G = (V, E)$ admits a bipartition of its edge set $E = A \sqcup B$ such that both induced subgraphs $G[A]$ and $G[B]$ are **outerplanar**. Moreover, every planar triangulation $T$ decomposes into two **Chordal Outerplanar Graphs (COGs)**, and every 4-connected triangulation admits an **S-free Hamiltonian** bipartition into two COGs.

This repository provides:
1. **Exact Proof Implementation (`src/opd/goncalves.py`)** — Performs every inductive step of Gonçalves's proof (triangulation augmentation, separating 3-cycle decomposition via Property 17, and crossed induction over 3-bounded W-triangulations via Properties 13 & 14, plus Hamiltonian cycles via Properties 4 & 5), with optional step-by-step invariant auditing.
2. **Independent Verifiers (`src/opd/verify.py`)** — Exact outerplanarity testing via the Chartrand–Harary apex theorem ($H$ is outerplanar $\iff H + u^*$ is planar), chordality / COG verification, S-freeness verification, extendable stellation checking, straight-line edge-crossing detection, and constructive crossing-free outerplanar circle layouts.
3. **Interactive HTML + JS Planar Visualizer (`web/`)** — Renders the original planar graph $G$, combined OPD overlay $G[A] \cup G[B]$, and individual outerplanar subgraphs $G[A]$ and $G[B]$ with **zero overlapping edges** (Delaunay coordinates or Tutte barycentric layouts, plus an **Outerplanar Circle** toggle that places every vertex of $G[A]$ or $G[B]$ on the outer face boundary). Includes:
   - **Pop-Out exploration workspace** (`⤢ Pop Out`) with pan, zoom, vertex hover inspector, and drag-and-drop.
   - **Precision arrow cursor** (`cursor: default`) kept across all graph canvases and active drags.
   - **Smart Reset button** (`↺ Reset`) that activates whenever nodes or views are modified and restores the default crossing-free drawing in one click.
   - **15 curated visual demos** (6 Delaunay triangulation families, Kedlaya-style stellated icosahedra, Apollonian networks, 4-connected stacked antiprisms, hybrid stress graphs, C60 fullerene, and the hardest adversarial champion).
4. **Adversarial Counterexample Hunter (`src/opd/adversarial.py`)** — Evolutionary mutator generating planar graphs up to 50–60+ vertices using planar-preserving Pachner 2-2 flips, 1-3 stellar subdivisions, 2-4 edge splits, 3-1 degree-3 deletions, valid edge contractions, outer-face reroots, and non-triangulated edge-drop subgraphs. Tracks 12/12 proof branch coverage and includes a delta-debugging shrinker if a failing graph were ever discovered.

---

## Proof-to-Code Mapping

| Gonçalves (2005 / 2008) | Module & Function |
|---|---|
| Triangulation augmentation ($G \subseteq T$) | [`triangulate_planar_graph`](src/opd/planar.py) |
| W-triangulation, 3-boundary, adjacent path $(d_1,\dots,d_s,a_1)$ | [`WTriangulation`](src/opd/planar.py), [`_compute_adjacent_path`](src/opd/goncalves.py) |
| Property 4 & 5 (Hamiltonian paths in W-triangulations) | [`_solve_property_13`](src/opd/goncalves.py), [`_solve_property_14`](src/opd/goncalves.py) |
| Property 13 (Base $K_3^*$, Cases 1.1, 1.2, 1.3, 1.4.1, 1.4.2) | [`_solve_property_13`](src/opd/goncalves.py) |
| Property 14 (Cases 2.1, 2.2.1, 2.2.2, 2.2.3, 2.2.4) | [`_solve_property_14`](src/opd/goncalves.py) |
| Property 17 (Separating 3-cycle split & COG gluing) | [`_solve_property_17`](src/opd/goncalves.py) |
| Independent outerplanarity, COG, S-free & step auditing | [`verify_opd`](src/opd/verify.py), [`verify_property_13_invariants`](src/opd/verify.py) |

*Implementation note on Gonçalves (2008) prose typos verified against the paper's figures:*
- In Case 2.2 (pp. 11 & 30), the prose writes `$d_z = d_x$ or $d_z = d_{x+1}$` where the immediately following proof and Cases 2.2.2 / 2.2.4 use $d_z = d_{x-1}$.
- In Case 2.2.3 (p. 33), the prose lists `$e_i e'_i$ for $1 \le i \le t$` in $G_A$, which collides with `$e'_t e_t$` in $G_B$; Figure 32 unambiguously shows $e_i e'_i$ for $1 \le i < t$ and $e_{t+1} e'_t$ ($a_y e'_t$) in $G_A$ (support edge $d_x a_y$).
- In Property 17 (p. 40), the prose writes `$A'_i = A_i \setminus \{a'b', b'c'\}$` for `$A_i \setminus \{a'c', b'c'\} = A_i \setminus \{b'c'\}$` (preserving support edge $a'b' \in A'_i$, matching Figure 35).

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Visualizer (Live Python Backend + HTML/JS UI)
```bash
PYTHONPATH=src python3 -m opd.cli serve --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

*(You can also open `web/index.html` directly in any browser without running Python to explore all 15 precomputed demos, interactive drag-and-drop, pop-out workspace, outerplanar circle layouts, and precomputed adversarial campaign metrics.)*

### 3. Decompose a Planar Graph from the CLI
```bash
PYTHONPATH=src python3 -m opd.cli decompose --input graph.json --output opd_out.json --audit
```

### 4. Run the Adversarial Counterexample Hunter
```bash
PYTHONPATH=src python3 -m opd.cli adversarial --iterations 500 --max-nodes 60 --seed 2025
# Or run the standalone campaign script:
python3 scripts/run_adversarial_campaign.py
```

### 5. Run the Test Suite
```bash
PYTHONPATH=src pytest -v
```

---

## Adversarial Campaign Summary

Across a 200-iteration evolutionary campaign testing **210 planar triangulations + 40 non-triangulated planar subgraphs** up to **60 vertices (174 edges)** with **480+ planar-preserving mutations** and periodic full step-by-step Property 13/14/17 auditing:
- **12 / 12** Gonçalves inductive proof branches exercised (`Base_K3`, `Case_1.1`, `Case_1.2`, `Case_1.3`, `Case_1.4.1`, `Case_1.4.2`, `Case_2.1`, `Case_2.2.1`, `Case_2.2.2`, `Case_2.2.3`, `Case_2.2.4`, `Prop17_Sep3Split`)
- Maximum recursion depth reached: **96**, maximum adjacent path length: **15**
- **0 counterexamples found** — every graph decomposed into independently verified outerplanar subgraphs ($G[A]$ and $G[B]$, COGs on triangulations, and S-free Hamiltonian COGs on 4-connected triangulations).
