"""Shared constants and utility functions."""
from __future__ import annotations

import numpy as np
import attrs
from collections import Counter
from typing import Any, Callable, Dict, Tuple

from scipy.constants import Boltzmann, eV

kB = Boltzmann / eV


# ── attrs helpers ──────────────────────────────────────────────

def _attrs_digest(self):
    """Generic __digest__ for attrs classes used by fleche caching.

    Must match fleche's DigestedFields.__digest__ (SHA256(cls_name + digest(fields)))
    so that the lookup key and destructured storage key agree.
    """
    import hashlib
    from fleche.digest import digest, Digest
    fields = {a.name: getattr(self, a.name) for a in attrs.fields(type(self))}
    m = hashlib.sha256()
    m.update(type(self).__name__.encode())
    m.update(digest(fields).encode())
    return Digest(m.hexdigest())


def _as_float_array(val):
    return np.asarray(val, dtype=float)


# ── diagnostics helpers ────────────────────────────────────────

def _tau_stride(tau: float) -> int:
    """Convert autocorrelation time to an integer stride (>=1).

    Non-finite τ (NaN, ±inf) collapse to stride 1, i.e. "no information,
    don't thin."
    """
    return max(1, round(float(tau))) if np.isfinite(tau) else 1


def _thin_stride(taus) -> int:
    """Pick a single stride from a collection of per-observable τ values.

    Ignores non-finite entries (constant chains, undefined estimates),
    so a single pathological observable cannot collapse the table.
    Returns 1 when nothing finite is available.
    """
    finite = [float(t) for t in taus if np.isfinite(t)]
    if not finite:
        return 1
    return _tau_stride(max(finite))


def _integrated_autocorr(x: np.ndarray, c: float = 5.0) -> float:
    """Windowed integrated autocorrelation time (Sokal 1997).

    Returns ``+inf`` for a constant chain (zero effective samples).
    Without this guard, FP-summation drift in ``np.mean`` (~1e-13 over
    a large array) leaks through the FFT as a perfectly-correlated
    signal and the estimator returns τ ≈ n. Downstream filtering on
    ``np.isfinite`` then catches both ``inf`` and ``nan`` uniformly.
    """
    n = len(x)
    original_scale = float(np.abs(x).max())
    x = x - x.mean()
    centered_scale = float(np.abs(x).max())
    # Residual after centering more than 12 orders smaller than the
    # original magnitude (plus a 1.0 absolute floor so x ≡ 0 also
    # matches) → chain is effectively constant.
    if centered_scale < 1e-12 * (original_scale + 1.0):
        return float('inf')
    f = np.fft.fft(x, n=2 * n)
    acf = np.fft.ifft(f * np.conj(f))[:n].real
    acf /= acf[0]
    taus = 2.0 * np.cumsum(acf) - 1.0
    for M in range(1, n):
        if M >= c * taus[M]:
            return float(taus[M])
    return float(taus[-1])


# ── condition / result helpers ─────────────────────────────────

def _condition_key(keys, T, dmu) -> Tuple[float, float]:
    """Resolve (T, dmu) with None-defaulting to the first condition key."""
    if T is None or dmu is None:
        first = next(iter(keys))
        T   = T   if T   is not None else first[0]
        dmu = dmu if dmu is not None else first[1]
    return (float(T), float(dmu))


def _combine_stats(self_result, other_result) -> dict:
    """Weighted-average acceptance rates and swap rates for combine()."""
    from sgc._results import Checkpoint
    ow, nw = self_result.n_steps, other_result.n_steps
    total = ow + nw
    return dict(
        acceptance_rates=(
            self_result.acceptance_rates * ow
            + other_result.acceptance_rates * nw
        ) / total,
        replica_swap_rates={
            k: (self_result.replica_swap_rates[k] * ow
                + other_result.replica_swap_rates[k] * nw) / total
            for k in self_result.replica_swap_rates
        },
        checkpoint=Checkpoint(
            self_result.conditions,
            other_result.checkpoint.structures,
        ),
        n_steps=total,
    )


def _normalise_edges(spec) -> np.ndarray:
    """Turn a bin specification into a monotone edge array."""
    if isinstance(spec, np.ndarray):
        return spec
    if isinstance(spec, dict):
        if 'edges' in spec:
            return np.asarray(spec['edges'], dtype=float)
        lo, hi = spec['range']
        return np.linspace(lo, hi, int(spec['n_bins']) + 1)
    return np.asarray(spec, dtype=float)


# ── MC utilities ───────────────────────────────────────────────

def _default_observables(
    elements: np.ndarray, calc=None, *, include_volume: bool = True,
) -> Dict[str, Callable]:
    """Factory for the default observable set."""

    def counts(atoms):
        counter = Counter(atoms.symbols)
        return {f'n_{e}': counter.get(e, 0) for e in elements}

    obs = {
        'energy': lambda atoms: atoms.get_potential_energy(),
        'counts': counts,
    }

    if include_volume:
        obs['volume'] = lambda atoms: atoms.get_volume()

    if calc is not None and hasattr(calc, 'get_descriptors'):
        def descriptors(atoms):
            return atoms.calc.get_descriptors(atoms).mean(axis=0)
        obs['descriptors'] = descriptors

    return obs


def _randomise_composition(atoms, elements, rng):
    for i in range(len(atoms)):
        atoms.symbols[i] = rng.choice(elements)


def _minimize_structure(atoms, mode, fmax=0.01, steps=100):
    """Cell-aware relaxation (full or volume-only)."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import CellAwareBFGS
    from ase.constraints import FixAtoms

    work = atoms.copy()
    work.calc = atoms.calc

    if mode == 'full':
        work.set_constraint()
    elif mode == 'volume':
        work.set_constraint(FixAtoms(indices=range(len(work))))
    else:
        raise ValueError(f"Unknown minimize mode: {mode!r}")
    ecf = FrechetCellFilter(work, exp_cell_factor=1)
    CellAwareBFGS(ecf, logfile=None).run(fmax=fmax, steps=steps)
    return work
