# potts

Ensemble (semi-)grand canonical Monte Carlo for binary alloys, built on
[ASE](https://wiki.fysik.dtu.dk/ase/).

`sgc` runs Metropolis MC with multiple independent walkers and optional
parallel tempering across temperature and chemical-potential ladders.
Results are returned as immutable, analysis-ready objects with built-in
diagnostics (autocorrelation time, Gelman-Rubin R-hat, effective sample
size).

## Installation

```bash
pip install -e .
```

Dependencies: numpy, scipy, pandas, tqdm, ase, fleche, click.

## Quick start

```python
from ase.build import bulk
from ase.calculators.emt import EMT
from potts import Semigrand, Canonical, snoop

atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 2)
atoms.calc = EMT()

# 1. Scout the chemical-potential landscape
sp = snoop(atoms, elements=("Au", "Cu"), temperature=800, n=7)

# 2. Run semi-grand canonical MC
sampler = Semigrand(
    base=atoms,
    elements=("Au", "Cu"),
    walkers=4,
    burn_in=200,
    thin=5,
    seed=42,
    snoop_result=sp,
)
result = sampler.run(
    temperatures=[600, 1200],
    delta_mu=sp.delta_mus,
    n_steps=5000,
)

# 3. Analyse
E = result.get("energy")                     # flat array, all walkers
E = result.get("energy", auto_thin=True)     # thinned by autocorrelation time
df = result.table(["energy", "n_Au", "n_Cu"])  # long-form DataFrame

print(result.summary())
print(f"R-hat: {result.gelman_rubin():.4f}")
print(f"N_eff: {result.effective_sample_size().sum():.0f}")
```

## Ensembles

### Semi-grand canonical (`Semigrand`)

Fixed total atom count N. Each MC step randomly picks between a
**transmutation** (flip one atom's identity, changes composition) and a
**Kawasaki pair swap** (exchange two unlike atoms, preserves
composition). The Metropolis acceptance criterion includes the
chemical-potential difference term:

```
log alpha = -beta * (dE - dmu * dn_B)
```

where `dn_B` is the change in the count of element B.

```python
sampler = Semigrand(
    base=atoms,
    elements=("Au", "Cu"),
    walkers=4,
    burn_in=500,
    thin=5,
    pair_swap=True,        # Kawasaki swaps alongside transmutations
    snoop_result=sp,       # seed walkers at predicted equilibrium composition
)
result = sampler.run(
    temperatures=[300, 600, 1200],   # K; multiple = replica exchange
    delta_mu=[-0.5, 0.0, 0.5],      # eV; multiple = replica exchange
    n_steps=5000,
)
```

### Canonical (`Canonical`)

Fixed composition. Only Kawasaki pair-swap moves are used so the
B-fraction is exactly conserved throughout.

```python
sampler = Canonical(
    base=atoms,
    elements=("Au", "Cu"),
    walkers=4,
    burn_in=500,
    thin=5,
    composition=0.25,   # B-fraction, required
)
result = sampler.run(temperatures=[300, 600], n_steps=5000)
```

## Parallel tempering

Passing multiple temperatures (or multiple `delta_mu` values for Semigrand)
activates replica exchange. After every sweep, adjacent rungs attempt a
swap:

```
log alpha = (beta_i - beta_j) * (E_i - E_j)
            + (n_Bi - n_Bj) * (beta_j * dmu_j - beta_i * dmu_i)
```

A run with `temperatures=[300, 600, 1200]` and `walkers=4` maintains
3 x 4 = 12 live structures simultaneously. High-temperature rungs lower
barriers and feed decorrelated configurations to the target rung via
accepted swaps.

Swap acceptance rates are reported in `result.replica_swap_rates`.

## Snoop

`snoop()` scouts the chemical-potential landscape before a production
run. It evaluates both terminal phases and the dilute substitutional
limits, then fits the ideal-solution sigmoid to estimate where each
composition lives:

```python
sp = snoop(atoms, elements=("Au", "Cu"), temperature=800, n=7)
sp.delta_mus   # shape-(7,) array of equi-spaced-in-c grid points
sp.dg          # fitted sigmoid midpoint (eV)
sp.c_grid      # predicted B-fractions at each grid point
```

Pass the result to `Semigrand(..., snoop_result=sp)` to seed walkers at
their predicted equilibrium compositions, significantly reducing
burn-in.

## Results

### `MCResult`

Returned by `run()`. Holds every recorded sample.

```python
result.get("energy")                          # flat 1-D array
result.get("energy", T=600)                   # specific temperature
result.get("energy", walker=0)                # specific walker
result.get("energy", flat=False)              # shape (walkers, n_steps)
result.get("energy", auto_thin=True)          # thinned by tau

result.autocorrelation_time()                 # per-walker tau
result.gelman_rubin()                         # R-hat across walkers
result.effective_sample_size()                 # N_eff per walker

result.table(["energy", "n_Au"])              # long-form DataFrame
result.summary()                              # formatted text summary
```

Chain data is stored as `result.chains[name]` with shape
`(n_temps, n_dmus, walkers, n_steps, ...)`.

**Combining runs:**

```python
continuation = sampler.resume(result, n_steps=5000)
combined = result.combine(continuation)
```

### `HistogramResult`

Memory-efficient alternative that bins samples on-the-fly. Useful for
long runs where storing every sample is impractical.

```python
# From an MCResult:
hist = result.bin(100)

# Or run directly into histograms:
hist = sampler.run_histogram(
    temperatures=[300], delta_mu=[0.0],
    bin_spec={"energy": {"n_bins": 100, "range": (-5, 0)}},
    n_steps=50000,
)

centers, counts = hist.get("energy")
print(hist.mean("energy"), hist.std("energy"))
```

## Observables

By default, four observables are recorded:

| Name | Value |
|------|-------|
| `energy` | Potential energy (eV), cached from the MC step |
| `counts` | Expands to `n_A`, `n_B`, ... (one per element) |
| `volume` | Cell volume |
| `descriptors` | `calc.get_descriptors(atoms).sum(axis=0)` (only if calculator supports it) |

Custom observables can be passed as a dict:

```python
sampler = Semigrand(
    base=atoms,
    elements=("Au", "Cu"),
    observables={
        "energy": lambda a: a.get_potential_energy(),
        "max_force": lambda a: np.linalg.norm(a.get_forces(), axis=1).max(),
    },
)
```

If an observable returns a **dict**, each key-value pair becomes a
separate chain (e.g. `counts` returns `{"n_Au": 28, "n_Cu": 4}` and
produces chains `n_Au` and `n_Cu`).

Pass a **list of names** to select a subset of the defaults:

```python
sampler = Semigrand(base=atoms, elements=("Au", "Cu"), observables=["energy", "counts"])
```

## Relaxation

Optional cell-aware relaxation after each accepted move:

```python
sampler = Semigrand(
    base=atoms,
    elements=("Au", "Cu"),
    minimize="full",     # or "volume" (atoms fixed, cell relaxed)
    min_fmax=0.01,       # eV/A convergence
    min_steps=100,       # max optimizer steps
)
```

## Caching

MC results are memoised via [fleche](https://fleche.readthedocs.io).
Identical `(sampler, conditions, n_steps)` combinations are loaded from
a local disk cache instead of being re-run. The cache lives in
`.sgc/cache/` by default (set via `SGC_CACHE_DIR` or `--cache-dir`).

## CLI

The `sgc` command provides three subcommands:

```bash
# Semi-grand canonical
sgc run structure.xyz --elements Au,Cu -T 600 -T 1200 \
    --calc calculator.pkl --n-steps 5000 --walkers 4

# Canonical (fixed composition)
sgc run-cmc structure.xyz --elements Au,Cu -T 600 \
    --composition 0.25 --calc calculator.pkl --n-steps 5000

# Resume from checkpoint
sgc resume result.pkl structure.xyz --calc calculator.pkl --n-steps 5000
```

When `--dmu` is omitted from `sgc run`, snoop runs automatically to
determine the grid. Use `--epochs N` to accumulate multiple sequential
runs into a single `HistogramResult`.

Run `sgc run --help` for all options.

## Sampler parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base` | *required* | ASE Atoms with calculator attached |
| `elements` | *required* | `(A, B)` element pair |
| `walkers` | 4 | Independent chains per grid point |
| `burn_in` | 0 | Sweeps discarded before recording |
| `thin` | 1 | MC moves per sweep |
| `minimize` | None | `"full"`, `"volume"`, or None |
| `min_fmax` | 0.01 | Relaxation force convergence (eV/A) |
| `min_steps` | 100 | Max relaxation steps |
| `seed` | None | RNG seed for reproducibility |
| `workers` | 1 | Worker processes (>1 uses joblib loky) |
| `pair_swap` | True | Kawasaki swaps (Semigrand only) |
| `snoop_result` | None | `SnoopResult` for composition seeding (Semigrand only) |
| `composition` | *required* | B-fraction (Canonical only) |

## Package structure

```
src/potts/
    __init__.py        # public API re-exports
    __main__.py        # CLI (click)
    _util.py           # constants, helpers, diagnostics
    _results.py        # Conditions, Checkpoint, SnoopResult, MCResult, HistogramResult
    _accumulators.py   # _MCAccumulator, _HistogramAccumulator
    _samplers.py       # Ensemble, Semigrand, Canonical
    _snoop.py          # snoop()
```
