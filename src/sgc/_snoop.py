"""Snoop: Δμ landscape reconnaissance for binary alloys."""
from __future__ import annotations

import numpy as np
import fleche as fl

from sgc._util import kB, _minimize_structure
from sgc._results import SnoopResult


@fl.fleche(hash_code=True)
def snoop(base, elements, temperature=1000.0, n=7,
          min_solutes=2,
          minimize=None, min_fmax=0.01, min_steps=100):
    """
    Scout the Δμ landscape for a binary SGC-MC simulation.

    Evaluates per-atom energies of both terminal phases and the dilute
    substitutional limits, then fits the ideal-solution sigmoid

        c(Δμ) = 1 / (1 + exp[β(Δg − Δμ)])

    to estimate where each composition lives.  Returns *n* Δμ values
    equi-spaced in predicted composition *c*, suitable for passing
    directly to :meth:`EnsembleSGCMC.run` as the ``delta_mu`` grid.

    The three estimates of the sigmoid midpoint Δg are:

    - From the A-rich dilute limit (c = 1/N):
      Δg₁ = (E[A_{N-1}B₁] − E[A_N]) + kT·ln(N−1)
    - From the B-rich dilute limit (c = (N−1)/N):
      Δg₂ = (E[B_N] − E[B_{N-1}A₁]) − kT·ln(N−1)
    - From the terminal-phase energies (c = 1/2):
      Δg₃ = E_B/atom − E_A/atom

    Their average is used as the fitted Δg.

    Parameters
    ----------
    base : ase.Atoms
        Template structure with calculator attached.
    elements : tuple of str
        (A, B) pair.  Δμ = μ_B − μ_A.
    temperature : float
        Temperature in K (sets the sigmoid width).
    n : int
        Number of equi-spaced-in-c grid points to return.
    min_solutes : int
        Number of solutes expected at the outer most delta_mu values returned
    minimize : str or None
        Relaxation mode: ``'full'``, ``'volume'``, or ``None``.
    min_fmax, min_steps : float, int
        Relaxation convergence controls.

    Returns
    -------
    SnoopResult
        Frozen attrs class with attributes ``delta_mus``, ``c_grid``,
        ``dg``, ``e_A``, ``e_B``, ``dg_terminal``, ``dmu_dilute_A``,
        ``dmu_dilute_B``, ``temperature``, ``elements``.
        Supports ``result['key']`` dict-style access for convenience.
    """
    elems = [str(e) for e in elements]
    N = len(base)
    kT = kB * temperature

    def prep(atoms):
        s = atoms.copy()
        s.calc = base.calc
        if minimize is not None:
            s = _minimize_structure(s, minimize, min_fmax, min_steps)
        return s

    # ── Terminal phases ──────────────────────────────────
    pure_A = base.copy()
    pure_A.set_chemical_symbols([elems[0]] * N)
    pure_A = prep(pure_A)
    E_A = pure_A.get_potential_energy()

    pure_B = base.copy()
    pure_B.set_chemical_symbols([elems[1]] * N)
    pure_B = prep(pure_B)
    E_B = pure_B.get_potential_energy()

    e_A = E_A / N
    e_B = E_B / N
    dg_terminal = e_B - e_A

    # ── Dilute substitutional limits ─────────────────────
    # One B solute in pure A  →  swap energy for A→B at c ≈ 0
    dil_A = base.copy()
    dil_A.set_chemical_symbols([elems[0]] * N)
    dil_A.symbols[0] = elems[1]
    dil_A = prep(dil_A)
    dmu_dilute_A = dil_A.get_potential_energy() - E_A

    # One A solute in pure B  →  Δμ at c ≈ 1
    # (equilibrium of B→A swap: criterion = dE + Δμ = 0 → Δμ = −dE)
    dil_B = base.copy()
    dil_B.set_chemical_symbols([elems[1]] * N)
    dil_B.symbols[0] = elems[0]
    dil_B = prep(dil_B)
    dmu_dilute_B = E_B - dil_B.get_potential_energy()

    # ── Fit Δg ───────────────────────────────────────────
    #
    # Dilute limit:  Δμ = Δg + kT·ln(c)       for c << 1
    #                Δμ = Δg − kT·ln(1 − c)   for 1 − c << 1
    #
    c_dilute_A = 1.0 / N          # one B in pure A
    c_dilute_B = (N - 1.0) / N    # one A in pure B

    if temperature > 0:
        dg_from_A = dmu_dilute_A - kT * np.log(c_dilute_A)
        dg_from_B = dmu_dilute_B + kT * np.log(1.0 - c_dilute_B)
        dg = float(np.mean([dg_from_A, dg_from_B, dg_terminal]))
    else:
        dg = float(dg_terminal)

    # ── Equi-spaced grid in predicted c ──────────────────
    # Bounds: we pick c to expect ~1 solute in the lowest and highest dmu
    # simulations
    c_lo = min_solutes / N
    c_hi = 1 - c_lo
    c_grid = np.linspace(c_lo, c_hi, n)

    if temperature > 0:
        delta_mus = dg + kT * np.log(c_grid / (1.0 - c_grid))
    else:
        margin = max(abs(dmu_dilute_A - dg), abs(dmu_dilute_B - dg), 0.1)
        delta_mus = np.linspace(dg - margin, dg + margin, n)

    print(
        f"\n{'=' * 42}\n"
        f"  snoop -- delta-mu landscape reconnaissance\n"
        f"{'=' * 42}\n"
        f"  Elements        : {elems[0]} (A), {elems[1]} (B)\n"
        f"  Temperature     : {temperature} K\n"
        f"  Lattice sites   : {N}\n"
        f"  E_A / atom      : {e_A:.4f} eV\n"
        f"  E_B / atom      : {e_B:.4f} eV\n"
        f"  dg (terminal)   : {dg_terminal:.4f} eV\n"
        f"  dmu (dilute A)  : {dmu_dilute_A:.4f} eV\n"
        f"  dmu (dilute B)  : {dmu_dilute_B:.4f} eV\n"
        f"  dg (fitted)     : {dg:.4f} eV\n"
        f"  dmu range       : [{delta_mus[0]:.4f}, {delta_mus[-1]:.4f}] eV\n"
        f"  Grid points     : {n}\n"
        f"{'=' * 42}\n"
    )

    return SnoopResult(
        delta_mus=delta_mus,
        c_grid=c_grid,
        dg=dg,
        e_A=float(e_A),
        e_B=float(e_B),
        dg_terminal=float(dg_terminal),
        dmu_dilute_A=float(dmu_dilute_A),
        dmu_dilute_B=float(dmu_dilute_B),
        temperature=temperature,
        elements=tuple(elems),
    )
