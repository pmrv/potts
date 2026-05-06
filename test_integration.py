"""Quick integration test for the sgc package.

Uses ASE's EMT calculator on a tiny Au FCC cell so everything
runs in seconds with no external model files.
"""
import sys
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from sgc import SGCMC, CanonicalMC, snoop

# ── tiny structure ────────────────────────────────────────
atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 2)  # 32 atoms
atoms.calc = EMT()

# ── 1. snoop ──────────────────────────────────────────────
print("=== snoop ===")
sp = snoop(atoms, elements=("Au", "Cu"), temperature=800, n=5, min_solutes=1)
print(f"  dg       = {sp.dg:.4f} eV")
print(f"  delta_mus= {sp.delta_mus}")
print(f"  c_grid   = {sp.c_grid}")
assert len(sp.delta_mus) == 5

# ── 2. SGCMC run ─────────────────────────────────────────
print("\n=== SGCMC.run ===")
sgc = SGCMC(
    base=atoms,
    elements=("Au", "Cu"),
    n_walkers=2,
    burn_in=5,
    thin=1,
    seed=42,
    pair_swap=True,
    snoop_result=sp,
)
result = sgc.run(
    temperatures=[600, 1200],
    delta_mu=sp.delta_mus[:2],
    n_steps=20,
    progress=False,
)
print(result)
print(result.summary())

E = result.get("energy")
assert E.shape[0] > 0, "No energy samples"
print(f"  energy samples: {E.shape[0]}")

rhat = result.gelman_rubin()
print(f"  Gelman-Rubin R-hat: {rhat:.4f}")

tau = result.autocorrelation_time()
print(f"  autocorr tau: {tau}")

neff = result.effective_sample_size()
print(f"  N_eff: {neff}")

df = result.table(["energy", "n_Au"])
print(f"  table shape: {df.shape}")
assert len(df) > 0

# ── 3. resume ─────────────────────────────────────────────
print("\n=== resume ===")
r2 = sgc.resume(result, n_steps=10, progress=False)
combined = result.combine(r2)
print(f"  combined n_steps: {combined.n_steps}")
assert combined.n_steps == result.n_steps + r2.n_steps

# ── 4. bin → HistogramResult ──────────────────────────────
print("\n=== bin (MCResult → HistogramResult) ===")
hist = result.bin(20)
first_cond = next(iter(hist.edges))
print(f"  conditions: {list(hist.edges.keys())}")
print(f"  observables: {list(hist.edges[first_cond].keys())}")
assert len(hist.edges) > 0
assert len(hist.edges[first_cond]) > 0

# ── 5. CanonicalMC run ───────────────────────────────────
print("\n=== CanonicalMC.run ===")
cmc = CanonicalMC(
    base=atoms,
    elements=("Au", "Cu"),
    n_walkers=2,
    burn_in=5,
    thin=1,
    seed=7,
)
cmc_result = cmc.run(temperatures=[600], composition=0.25, n_steps=20,
                     progress=False)
print(cmc_result)
E_cmc = cmc_result.get("energy")
assert E_cmc.shape[0] > 0
print(f"  energy samples: {E_cmc.shape[0]}")

# ── done ──────────────────────────────────────────────────
print("\n✓ All integration checks passed.")
