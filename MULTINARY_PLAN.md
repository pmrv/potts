# Multinary SGC-MC Extension Plan

## Physics background

For a K-component system the semi-grand canonical ensemble fixes N, T, and
K-1 independent chemical-potential differences relative to a reference species:

    (T, dmu_1, dmu_2, ..., dmu_{K-1})

A transmutation move flips atom i from species a to b.  The acceptance
criterion generalises from the current binary form:

    log alpha = -beta * (dE - dmu * dn_B)            # binary

to:

    log alpha = -beta * (dE - dmu_vec @ dn_vec)      # multinary

where dn_vec is the change in counts of species 1..K-1 (species 0 is the
reference, determined by N - sum(others)).

The binary case falls out when K=2, dmu_vec has length 1, and dn_vec has
length 1.


## Audit of binary assumptions

### Hard (structural)

| Location | Current | Multinary |
|---|---|---|
| `Conditions.delta_mus` | shape `(nD,)` — one scalar per grid point | shape `(nD, K-1)` — one vector per grid point |
| `Conditions.compositions` | shape `(nT, nD)` — B-fraction | shape `(nT, nD, K)` — full simplex |
| Grid shape / chains | `(nT, nD, nW, nS)` where D is a 1-D dmu ladder | D becomes an index into a table of dmu vectors |
| `snoop` | 2 terminals, 2 dilute limits, sigmoid fit, 1-D grid | K terminals, K(K-1) dilute pairs, softmax fit, simplex grid |
| `_replica_exchange` dmu swaps | adjacent `d, d+1` along 1-D ladder | needs neighbour topology (Delaunay or per-axis for Cartesian) |

### Medium (localised changes)

| Location | Current | Multinary |
|---|---|---|
| `_compute_log_accept` | `dmu * delta_n_B` (scalar) | `dmu_vec @ delta_n_vec` (dot product) |
| `_try_replica_swap` | `(n_B1-n_B2)(beta2*dmu2 - beta1*dmu1)` | `dn_vec @ (beta2*dmu_vec2 - beta1*dmu_vec1)` |
| `_set_composition` | `[A]*(N-n_B) + [B]*n_B` | multinomial allocation across K species |
| `_guess_composition` / `dg` | sigmoid `1/(1+exp[beta(dg-dmu)])` | softmax over K species |
| `Canonical.composition` | single float (B-fraction) | length K-1 vector or length K simplex |
| `Semigrand.dg` | scalar | shape `(K-1,)` vector |
| CLI `--dmu`, `--elements` | `--elements Au,Pt`, `--dmu` one float | `--elements Au,Cu,Pt`, `--dmu` takes K-1 values per grid point |

### Low / already general

| Location | Notes |
|---|---|
| `elements` field | Already a `Sequence`, stored as ndarray.  Works for any K. |
| `_propose_transmutation` | Change one line: pick from K-1 alternatives instead of "the other". |
| `_propose_pair_swap` | Already species-agnostic (swaps any two unlike atoms). |
| `_randomise_composition` | `rng.choice(elements)` per atom — already works for any K. |
| `_default_observables` / counts | `Counter(symbols)` — already K-agnostic. |
| chains `{name: ndarray(nT,nD,nW,nS)}` | D is already an opaque index.  No change needed. |
| diagnostics (Gelman-Rubin, tau, N_eff) | Pure statistics, element-agnostic. |
| histogram binning / `HistogramResult` | Agnostic to what conditions represent. |
| fleche caching | Works on any hashable arguments. |
| `_minimize_structure` | Purely structural relaxation. |


## Design decision: grid representation

### Option A: Flat condition index (recommended)

Keep a single "condition index" dimension D that enumerates all dmu
combinations.  `Conditions` stores:

    delta_mus: np.ndarray  # shape (nD, K-1)

Each grid point is a full dmu vector.  For binary, this is `(nD, 1)` and
`delta_mus[:, 0]` recovers the old scalar ladder.

Chains shape stays `(nT, nD, nW, nS, ...)`.  Most code already works with
abstract `(t, d)` integer indices thanks to the flat-chains refactor.

Replica exchange along the dmu axis needs a neighbour list.  For Cartesian
product grids, neighbours are adjacent along each axis.  For arbitrary grids,
Delaunay triangulation provides one.  Default: temperature-only swaps (always
valid, dominant exchange mode in practice).

### Option B: Per-component axes (not recommended)

    chains[name].shape = (nT, nD1, nD2, ..., nD_{K-1}, nW, nS)

Variable ndarray rank depending on K.  Breaks all indexing code.  No benefit
over Option A.


## Implementation phases

### Phase 1 — Generalise the inner loop

Goal: dmu is a vector internally; binary callers still pass scalars.  All
existing tests pass unchanged.

Files: `src/sgc/__init__.py`

Changes:

1. `_compute_log_accept`: accept dmu as ndarray, compute `dmu @ delta_n_vec`
   where delta_n_vec is `[counts_after[e] - counts_before[e] for e in elements[1:]]`.
   For K=2 this is identical to the current code (length-1 dot product = scalar multiply).

2. `_try_replica_swap`: same generalisation.
   `dn @ (beta2*dmu_vec2 - beta1*dmu_vec1)`.

3. `_propose_transmutation`: replace
   `elements[1] if old_sym == elements[0] else elements[0]`
   with `rng.choice([e for e in elements if e != old_sym])`.

4. `_run_walker`: no signature change needed — dmu is already an opaque
   argument passed through to log_accept_fn.

5. Internal normalisation: in `_execute` and `Semigrand.run`, wrap
   `delta_mus = np.atleast_2d(delta_mus)` so that a 1-D array `[0.3, 0.5, 0.7]`
   becomes shape `(3, 1)` for binary, while `[[0.3, 0.1], [0.5, 0.2]]`
   stays `(2, 2)` for ternary.

Tests: all existing tests pass (binary path unchanged).  Add new tests with
K=3 elements on a tiny EMT cell (Au, Cu, Ag all supported by EMT).

### Phase 2 — Generalise Conditions and the grid

Goal: Conditions stores vector dmu.  MCResult and HistogramResult work with
the new layout.  Backward-compatible pickle loading.

Changes:

1. `Conditions.delta_mus`: shape `(nD, K-1)`.  Add `n_components` property.
   `n_dmus` still returns `len(delta_mus)`.

2. `Conditions.compositions`: shape `(nT, nD, K)` — full simplex fractions.
   For K=2, `compositions[..., 1]` is the old B-fraction.

3. `Conditions.__setstate__`: migrate old `(nD,)` delta_mus to `(nD, 1)`.

4. `_replica_exchange`: add optional `dmu_neighbours` argument.
   - Default for 1-D (K=2): adjacent indices `(d, d+1)` as now.
   - Default for K>2: temperature-only swaps (no dmu exchange).
   - Optional: user-supplied adjacency list, or auto-Delaunay.

5. `HistogramResult` condition keys: migrate from `(T, dmu)` float tuples to
   `(T, d_index)` integer pairs internally.  This is a simplification that
   eliminates float-key tolerance issues.  Provide a helper to look up
   conditions by value.

6. `MCResult.table()`: replace `delta_mu` column with `dmu_0`, `dmu_1`, ...
   columns (one per component).  For K=2, a single `delta_mu` column for
   backward compatibility.

Tests: pickle round-trip with old binary format.  New ternary integration test.

### Phase 3 — Multinary snoop and seeding

Goal: snoop works for K >= 2 components.

Changes:

1. Terminal phases: evaluate K pure-element structures.

2. Dilute limits: for each pair (i, j), evaluate one atom of j in pure i.
   This gives K*(K-1) dilute substitution energies, from which K-1
   independent dg values can be fitted.

3. Composition prediction: replace sigmoid with softmax.
   `c_j = exp(-beta*g_j + beta*mu_j) / sum_k exp(-beta*g_k + beta*mu_k)`

4. Grid generation: instead of `np.linspace(c_lo, c_hi, n)` in 1-D,
   generate a simplex grid in (K-1)-dimensional composition space.
   Options (in order of complexity):
   - Regular simplex lattice (Schlaefli / barycentric grid)
   - Cartesian product intersected with simplex
   - Low-discrepancy sequence (Sobol on simplex)

5. Invert softmax to get dmu vectors at each grid point.

6. `Semigrand.dg`: becomes `Optional[np.ndarray]` shape `(K-1,)`.

Tests: snoop with K=3 on EMT.  Verify grid covers the simplex.

### Phase 4 — CLI and convenience

1. `--elements Au,Cu,Pt` — comma-separated, any K >= 2.

2. `--dmu` — for K=2, same as now (repeat for ladder).  For K>2,
   accept a file path or inline JSON specifying the grid as a 2-D array.

3. `_set_composition`: multinomial allocation.
   Given a composition vector `[c_0, c_1, ..., c_{K-1}]`, allocate
   `round(c_j * N)` atoms of species j, adjusting the reference species
   to keep the total at N.

4. `Canonical.composition`: accept a float (K=2) or a sequence of K-1
   fractions (K>2).  Internally always store as ndarray.

5. Plotting helpers: ternary diagrams (via python-ternary or matplotlib
   triangular axes) for K=3 composition distributions.


## What does NOT change

- chains data structure `{name: ndarray(nT, nD, nW, nS, ...)}` — D is
  already an opaque grid-point index
- observable system (expansion, probing, accumulation)
- all diagnostics (Gelman-Rubin, autocorrelation, effective sample size)
- histogram binning mechanics
- fleche caching layer
- structure relaxation (`_minimize_structure`)
- the flat-chains refactor makes this easier: integer `(t, d)` indices are
  naturally agnostic to what the conditions represent


## Risk assessment

Phase 1 is low-risk: internal-only change, binary API unchanged, all tests
still pass.

Phase 2 is moderate: Conditions layout change touches many files, but
__setstate__ migration + integer indexing (already mostly done) limits
breakage.

Phase 3 is the research-heavy phase: simplex grid generation and softmax
fitting need validation against known ternary phase diagrams.

Phase 4 is straightforward CLI/UX work.

The main risk throughout is that the test matrix grows combinatorially:
K=2 binary, K=3 ternary, K=4+ quaternary, each with single-T / multi-T,
single-dmu / multi-dmu, with/without pair-swap, etc.  A parametrised test
fixture that sweeps K would help.
