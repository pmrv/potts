"""
Ensemble Semi-Grand Canonical Monte Carlo
==========================================

Overview
--------
Samples a binary alloy in the semi-grand canonical ensemble (fixed N, T, Δμ)
using Metropolis MC with optional parallel tempering (replica exchange) across
a ladder of temperatures.

Design
------
- **EnsembleMC** — frozen base dataclass holding algorithmic parameters
  (walkers, steps, thinning, relaxation, RNG seed, …).  Physical conditions
  are passed to ``run()``; the same sampler instance can be reused.
  **SGCMC** (semi-grand canonical) and **CanonicalMC** are concrete subclasses.
  ``EnsembleSGCMC`` is a backward-compatibility alias for ``SGCMC``.

- **MCResult** — frozen dataclass returned by ``run()``.  Holds every
  recorded observable chain indexed as ``chains[(T, dmu)][name][walker]``,
  plus diagnostic methods (autocorrelation time, Gelman–Rubin R̂, effective
  sample size).

- **Observables** — a ``dict[str, Callable[[Atoms], Any]]`` mapping names
  to functions evaluated on the current structure after each MC step
  (accept *or* reject).

  - ``'energy'`` is special-cased to reuse the cached MC energy.
  - If a callable returns a **dict**, each key–value pair is stored as
    a separate named chain.  The original observable name is consumed
    and does not appear in the result; only the dict keys do.  This is
    discovered once via a probe call before the main loop.

  Defaults::

      {
          'energy':      <cached MC energy>,
          'counts':      Counter(symbols) → n_Au, n_Pt, …
          'volume':      cell volume (ų),
          'descriptors': calc.get_descriptors (when supported by calc),
      }

Parallel tempering (replica exchange)
--------------------------------------
Passing more than one temperature activates replica exchange.  After every
sweep (``thin`` MC moves per walker), adjacent rungs attempt a swap using
the Metropolis criterion for the combined system::

    log α = (β_t − β_{t+1}) · (E_t − E_{t+1})

A swap is accepted whenever log α > 0 (always) or with probability
exp(log α) otherwise.

All temperature rungs — and all walkers within each rung — evolve during
**every** iteration of the main loop, so a run with

    temperatures = [300, 600, 1200]   # K
    n_walkers    = 4

maintains 3 × 4 = 12 live structures simultaneously.  High-temperature rungs
lower barriers and feed decorrelated configurations down to the target rung
(index 0) via accepted swaps.

``result.get('energy')``            → 300 K production chain (all walkers)
``result.get('energy', T=600)``     → 600 K chain
``result.replica_swap_rates``       → {'T': …, 'dmu': …} swap acceptance fractions

Note: the loop is serial Python; the "ensemble" aspect is statistical
(multiple independent walkers), not parallel execution.

Usage
-----
    sampler = SGCMC(base, elements=('Au', 'Pt'), burn_in=500, thin=5)
    result  = sampler.run(temperatures=[300, 600, 1200], delta_mu=-0.1, n_steps=5000)

    # Canonical MC (fixed composition):
    cmc    = CanonicalMC(base, elements=('Au', 'Pt'), burn_in=500, thin=5,
                         composition=0.25)
    result = cmc.run(temperatures=[300, 600], n_steps=5000)

    E     = result.get('energy')                    # 300 K, all walkers, flat
    n_Au  = result.get('n_Au')
    rhat  = result.gelman_rubin()
    E_ind = result.get('energy', auto_thin=True)    # thinned by τ
    df    = result.table(['energy', 'n_Au', 'n_Pt']) # long-form DataFrame
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import as_completed
import attrs
from attrs import define, frozen, field, Factory
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import fleche as fl

from tqdm.auto import tqdm

# ═══════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════
from scipy.constants import Boltzmann, eV
kB = Boltzmann / eV


# ═══════════════════════════════════════════════════════════════
# Conditions — thermodynamic grid
# ═══════════════════════════════════════════════════════════════
def _attrs_digest(self):
    """Generic __digest__ for attrs classes used by fleche caching."""
    from fleche.digest import digest
    return digest({a.name: getattr(self, a.name)
                   for a in attrs.fields(type(self))})

def _as_float_array(val):
    return np.asarray(val, dtype=float)

@frozen(eq=False)
class Conditions:
    """Thermodynamic grid recorded alongside an MC result.

    Attributes
    ----------
    temperatures  : 1-D array, shape ``(n_temps,)``, in K.
    delta_mus     : 1-D array, shape ``(n_dmus,)``, in eV.
    compositions  : 2-D array, shape ``(n_temps, n_dmus)``.
                    Fraction of element B used to seed walkers at each
                    grid point.  ``nan`` where no hint was available
                    (e.g. SGCMC without a ``dg`` estimate).
    elements      : 1-D array of two element symbols, e.g. ``['Au', 'Pt']``.
    """

    temperatures:  np.ndarray = field(converter=_as_float_array)
    delta_mus:     np.ndarray = field(converter=_as_float_array)
    compositions:  np.ndarray = field(converter=_as_float_array)
    elements:      np.ndarray = field(converter=np.asarray)

    __digest__ = _attrs_digest

    @property
    def n_temps(self) -> int:
        return len(self.temperatures)

    @property
    def n_dmus(self) -> int:
        return len(self.delta_mus)


# ═══════════════════════════════════════════════════════════════
# Checkpoint — resumable walker state
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False, repr=False)
class Checkpoint:
    """Everything needed to warm-start a run.

    Attributes
    ----------
    conditions  : Thermodynamic grid (T, Δμ, composition hints, elements).
    structures  : Final walker configurations, shape ``[n_temps][n_dmus][n_walkers]``.
    """

    conditions: Conditions
    structures: List[List[List[Any]]]

    __digest__ = _attrs_digest

    @property
    def n_walkers(self) -> int:
        return len(self.structures[0][0])

    def __repr__(self) -> str:
        c = self.conditions
        return (
            f"Checkpoint("
            f"grid={c.n_temps}T×{c.n_dmus}Δμ×{self.n_walkers}w, "
            f"elements={c.elements.tolist()})"
        )


# ═══════════════════════════════════════════════════════════════
# SnoopResult — Δμ landscape reconnaissance
# ═══════════════════════════════════════════════════════════════
@frozen
class SnoopResult:
    """Structured output of :func:`snoop`.

    Attributes
    ----------
    delta_mus    : shape-(n,) Δμ grid (eV).
    c_grid       : corresponding predicted B-fractions.
    dg           : fitted sigmoid midpoint Δg (eV).
    e_A, e_B     : per-atom terminal-phase energies (eV).
    dg_terminal  : E_B/atom − E_A/atom (eV).
    dmu_dilute_A : dilute B-in-A swap energy (eV).
    dmu_dilute_B : dilute A-in-B chemical potential (eV).
    temperature  : temperature used for the fit (K).
    elements     : (A, B) element pair.
    """

    delta_mus:    np.ndarray
    c_grid:       np.ndarray
    dg:           float
    e_A:          float
    e_B:          float
    dg_terminal:  float
    dmu_dilute_A: float
    dmu_dilute_B: float
    temperature:  float
    elements:     tuple

    __digest__ = _attrs_digest

    def __getitem__(self, key):
        """Dict-like access for backward compatibility."""
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)


# ═══════════════════════════════════════════════════════════════
# MCResult
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False, repr=False)
class MCResult:
    """
    Immutable container returned by :meth:`EnsembleSGCMC.run`.

    Chain keys are the *expanded* names: if an observable returned a
    dict during the probe step, each dict key becomes its own chain.
    Access via ``result.get('n_Au')`` etc.
    """

    chains: Dict[str, np.ndarray]          # {obs: ndarray(n_temps, n_dmus, n_walkers, n_steps, ...)}
    acceptance_rates: np.ndarray            # (n_temps, n_dmus, n_walkers)
    replica_swap_rates: Dict[str, float]    # {'T': rate, 'dmu': rate}
    checkpoint: Checkpoint
    n_steps: int

    __digest__ = _attrs_digest

    # ── derived properties ────────────────────────────────────
    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(self.chains.keys())

    @property
    def conditions(self) -> Conditions:
        return self.checkpoint.conditions

    @property
    def n_walkers(self) -> int:
        return self.checkpoint.n_walkers

    # ── data access ───────────────────────────────────────────
    def _condition_indices(self, T=None, dmu=None):
        """Map (T, dmu) floats to integer grid indices. None → 0."""
        temps = self.conditions.temperatures
        dmus  = self.conditions.delta_mus
        t = 0 if T is None else int(np.flatnonzero(temps == float(T))[0])
        d = 0 if dmu is None else int(np.flatnonzero(dmus == float(dmu))[0])
        return t, d

    def get(
        self,
        name: str,
        *,
        T: Optional[float] = None,
        dmu: Optional[float] = None,
        walker: Optional[int] = None,
        flat: bool = True,
        auto_thin: bool = False,
    ) -> np.ndarray:
        """
        Retrieve production samples for a chain.

        Parameters
        ----------
        name      : Chain key (must be in ``observable_names``).
        T         : Temperature in K (default: first grid point).
        dmu       : Δμ in eV (default: first grid point).
        walker    : Specific walker, or ``None`` for all.
        flat      : Concatenate walkers (default) or keep
                    shape ``(n_walkers, n_production, ...)``.
        auto_thin : If ``True``, thin by the integrated autocorrelation
                    time τ before returning (stride = max(1, round(τ))).
        """
        if name not in self.observable_names:
            raise KeyError(
                f"Unknown chain '{name}'. "
                f"Available: {self.observable_names}"
            )

        t, d = self._condition_indices(T, dmu)
        arr = self.chains[name][t, d]           # (nW, nS, ...)

        if auto_thin:
            T_val  = float(self.conditions.temperatures[t])
            dmu_val = float(self.conditions.delta_mus[d])
            taus = self.autocorrelation_time(name, T=T_val, dmu=dmu_val)

        if walker is not None:
            result = arr[walker]
            if auto_thin:
                result = result[:: _tau_stride(taus[walker])]
            return result

        if auto_thin:
            if flat:
                thinned = [arr[w, :: _tau_stride(taus[w])]
                           for w in range(self.n_walkers)]
                return np.concatenate(thinned, axis=0)
            else:
                stride = _tau_stride(np.nanmax(taus))
                return arr[:, ::stride]

        if flat:
            return arr.reshape(-1, *arr.shape[2:])

        return arr

    # ── tabular export ────────────────────────────────────────
    def _filter_condition_indices(self, T=None, dmu=None):
        """Return lists of (t, d) index pairs matching the T/dmu filter."""
        temps = self.conditions.temperatures
        dmus  = self.conditions.delta_mus
        if T is not None:
            ts = {float(T)} if isinstance(T, (int, float, np.floating)) else {float(x) for x in T}
            t_idx = [i for i, v in enumerate(temps) if float(v) in ts]
        else:
            t_idx = list(range(len(temps)))
        if dmu is not None:
            ds = {float(dmu)} if isinstance(dmu, (int, float, np.floating)) else {float(x) for x in dmu}
            d_idx = [i for i, v in enumerate(dmus) if float(v) in ds]
        else:
            d_idx = list(range(len(dmus)))
        return [(t, d) for t in t_idx for d in d_idx]

    def table(
        self,
        names: Optional[Sequence[str]] = None,
        *,
        T: Optional[float | Sequence[float]] = None,
        dmu: Optional[float | Sequence[float]] = None,
        auto_thin: bool = True,
    ) -> "pd.DataFrame":
        """
        Return a long-form :class:`pandas.DataFrame` with one row per
        (thinned) production sample.

        Columns
        -------
        ``temperature``  Actual temperature (K).
        ``delta_mu``     Chemical-potential difference (eV).
        ``walker``       Walker index.
        ``step``         Original production-step index before thinning.
        One column per selected observable chain.

        Parameters
        ----------
        names     : Observable chain names to include.  ``None`` → all chains.
        T         : Temperature(s) in K.  ``None`` → all grid points.
        dmu       : Δμ value(s) in eV.  ``None`` → all grid points.
        auto_thin : Thin each walker by max autocorrelation time across
                    selected chains (default ``True``).
        """

        if names is None:
            names = list(self.observable_names)
        else:
            names = [n for n in names if n in self.observable_names]

        pairs = self._filter_condition_indices(T, dmu)

        if not pairs:
            return pd.DataFrame(columns=['temperature', 'delta_mu', 'walker', 'step'] + names)

        temps = self.conditions.temperatures
        dmus  = self.conditions.delta_mus

        col_temperature: List[np.ndarray] = []
        col_delta_mu:    List[np.ndarray] = []
        col_walker:      List[np.ndarray] = []
        col_step:        List[np.ndarray] = []
        obs_segs:        Dict[str, List[np.ndarray]] = {n: [] for n in names}

        for t, d in pairs:
            T_val, dmu_val = float(temps[t]), float(dmus[d])
            for w in range(self.n_walkers):
                if auto_thin:
                    stride = _tau_stride(max(
                        float(self.autocorrelation_time(name, T=T_val, dmu=dmu_val)[w])
                        for name in names
                    ))
                else:
                    stride = 1

                n_raw = self.chains[names[0]].shape[3]
                steps = np.arange(0, n_raw, stride)
                n_out = len(steps)

                col_temperature.append(np.full(n_out, T_val))
                col_delta_mu.append(np.full(n_out, dmu_val))
                col_walker.append(np.full(n_out, w, dtype=np.intp))
                col_step.append(steps)

                for name in names:
                    obs_segs[name].append(self.chains[name][t, d, w, ::stride])

        data: Dict[str, Any] = {
            'temperature': np.concatenate(col_temperature),
            'delta_mu':    np.concatenate(col_delta_mu),
            'walker':      np.concatenate(col_walker),
            'step':        np.concatenate(col_step),
        }
        for name in names:
            arr = np.concatenate(obs_segs[name])
            if arr.ndim > 1:
                obj = np.empty(len(arr), dtype=object)
                obj[:] = list(arr)
                data[name] = obj
            else:
                data[name] = arr

        return pd.DataFrame(data)

    # ── diagnostics ───────────────────────────────────────────
    def autocorrelation_time(
        self, name: str = 'energy', *, T: Optional[float] = None, dmu: Optional[float] = None,
        c: float = 5.0,
    ) -> np.ndarray:
        """
        Integrated autocorrelation time τ per walker (Sokal 1997).
        Returns shape ``(n_walkers,)``.
        """
        t, d = self._condition_indices(T, dmu)
        arr = self.chains[name][t, d]           # (nW, nS, ...)
        taus = []
        for w in range(self.n_walkers):
            chain = arr[w].astype(float).ravel()
            taus.append(
                _integrated_autocorr(chain, c) if len(chain) >= 10
                else np.nan
            )
        return np.array(taus)

    def gelman_rubin(
        self, name: str = 'energy', *, T: Optional[float] = None, dmu: Optional[float] = None,
    ) -> float:
        """
        Gelman–Rubin R̂ across walkers.  Near 1.0 → converged;
        > 1.05 → chains have not mixed.  Requires ≥ 2 walkers.
        """
        if self.n_walkers < 2:
            raise ValueError("Need ≥ 2 walkers for Gelman–Rubin.")

        t, d = self._condition_indices(T, dmu)
        mat = self.chains[name][t, d].astype(float)  # (nW, nS)
        if mat.ndim > 2:
            mat = mat.reshape(mat.shape[0], -1)
        M, N = mat.shape
        if N == 0:
            raise ValueError("No production samples.")

        chain_means = mat.mean(axis=1)
        grand_mean = chain_means.mean()

        B = N / (M - 1) * np.sum((chain_means - grand_mean) ** 2)
        W = np.mean(mat.var(axis=1, ddof=1))
        if W == 0:
            return np.inf

        var_hat = (1 - 1 / N) * W + (1 / N) * B
        return float(np.sqrt(var_hat / W))

    def effective_sample_size(
        self, name: str = 'energy', *, T: Optional[float] = None, dmu: Optional[float] = None,
    ) -> np.ndarray:
        """``N_eff = N_production / τ`` per walker."""
        t, d = self._condition_indices(T, dmu)
        T_val  = float(self.conditions.temperatures[t])
        dmu_val = float(self.conditions.delta_mus[d])
        taus  = self.autocorrelation_time(name, T=T_val, dmu=dmu_val)
        n_prod = self.chains[name].shape[3]
        return n_prod / taus

    # ── display ───────────────────────────────────────────────
    def summary(self) -> str:
        lines = [
            "",
            "══════════════════════════════════════════",
            "  Ensemble SGCMC — Run Summary",
            "══════════════════════════════════════════",
            f"  Steps / walker     : {self.n_steps}",
            f"  Grid               : {self.conditions.n_temps} T × {self.conditions.n_dmus} Δμ × {self.n_walkers} walkers",
            f"  Temperatures       : {self.conditions.temperatures.tolist()} K",
            f"  Δμ values          : {self.conditions.delta_mus.tolist()} eV",
            f"  Chains             : {', '.join(self.observable_names)}",
        ]
        rates = self.acceptance_rates
        lines.append(
            f"  Acceptance (T₀,μ₀) : {rates[0, 0].mean():.2%} "
            f"(range {rates[0, 0].min():.2%}–{rates[0, 0].max():.2%})"
        )
        if self.conditions.n_temps > 1:
            lines.append(
                f"  Replica swap (T)   : {self.replica_swap_rates['T']:.2%}"
            )
        if self.conditions.n_dmus > 1:
            lines.append(
                f"  Replica swap (Δμ)  : {self.replica_swap_rates['dmu']:.2%}"
            )
        try:
            rhat = self.gelman_rubin()
            lines.append(f"  Gelman–Rubin R̂    : {rhat:.4f}")
        except Exception:
            pass
        try:
            taus = self.autocorrelation_time()
            neff = self.effective_sample_size()
            lines.append(
                f"  Autocorr time τ    : {np.nanmean(taus):.1f} "
                f"(per-walker: {np.array2string(taus, precision=1)})"
            )
            lines.append(
                f"  Effective N_eff    : {np.nansum(neff):.0f} (total)"
            )
        except Exception:
            pass
        lines.append("══════════════════════════════════════════")
        lines.append("")
        return "\n".join(lines)

    def combine(self, other: 'MCResult') -> 'MCResult':
        """Concatenate two sequential runs into one MCResult."""
        combined_chains = {
            name: np.concatenate([self.chains[name], other.chains[name]], axis=3)
            for name in self.observable_names
        }
        return MCResult(chains=combined_chains, **_combine_stats(self, other))

    def drop(self, name: str) -> 'MCResult':
        """Return a new MCResult without observable *name*."""
        return MCResult(
            chains={k: v for k, v in self.chains.items() if k != name},
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            n_steps=self.n_steps,
        )

    def bin(self, bins, transformers=None) -> 'HistogramResult':
        """
        Convert this result to a :class:`HistogramResult` by binning
        existing chain samples.  Does **not** re-run the simulation.

        Multi-dimensional chain values (e.g. descriptor vectors) are
        expanded component-wise: a chain ``'k'`` with values of shape
        ``(d,)`` produces histogram keys ``'k_0'``, ``'k_1'``, …,
        ``'k_{d-1}'`` (ravelled order for higher-rank arrays).  The
        transformer, if given, still receives the full value and must
        return a value with the same shape.

        Parameters
        ----------
        bins : int or dict

            * ``int`` — number of bins applied to every numeric chain.
              Each component gets its own range computed as
              ``[min − 0.05·ptp, max + 0.05·ptp]`` across all samples,
              walkers, temperatures, and Δμ values.  Zero-variation
              components use ``[val − 0.5, val + 0.5]``.

            * ``dict`` keyed by chain name or expanded component name.
              For a multi-D chain ``'k'``, providing key ``'k'`` applies
              the same edges to every component; providing ``'k_0'``,
              ``'k_1'``, … overrides per component.  Each value is one
              of: ``np.ndarray`` (explicit edges),
              ``{'edges': array}``, or
              ``{'n_bins': int, 'range': (lo, hi)}``.

        transformers : dict, optional
            ``{chain_key: callable}`` with signature
            ``(value, state) → (transformed_value, new_state)``.
            Receives the full value (possibly multi-D) before
            per-component binning.
        """
        tr = transformers or {}
        chain_shapes, comp_map = self._bin_probe_shapes()
        edges = self._bin_build_edges(bins, chain_shapes, comp_map)
        counts, transformer_states = self._bin_fill(
            edges, comp_map, chain_shapes, tr)
        return HistogramResult(
            counts=counts,
            edges=edges,
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            n_steps=self.n_steps,
            transformers=tr,
            transformer_states=transformer_states,
        )

    def _bin_probe_shapes(self):
        """Discover the value shape of each observable chain."""
        chain_shapes: Dict[str, tuple] = {}
        for k in self.observable_names:
            chain_shapes[k] = self.chains[k].shape[4:]  # trailing after (T,D,W,S)

        def _component_keys(k, shape):
            if shape == ():
                return [(k, None)]
            return [(f'{k}_{i}', i) for i in range(int(np.prod(shape)))]

        comp_map = {k: _component_keys(k, chain_shapes[k])
                    for k in self.observable_names}
        return chain_shapes, comp_map

    @staticmethod
    def _auto_edges(vals: np.ndarray, n_bins: int) -> np.ndarray:
        """Compute bin edges with 5% padding (or ±0.5 for constant data)."""
        lo, hi = float(vals.min()), float(vals.max())
        ptp = hi - lo
        if ptp == 0:
            lo, hi = lo - 0.5, hi + 0.5
        else:
            lo -= 0.05 * ptp
            hi += 0.05 * ptp
        return np.linspace(lo, hi, n_bins + 1)

    def _bin_build_edges(self, bins, chain_shapes, comp_map):
        """Resolve bin edges for every (condition, observable) pair."""
        temps = self.conditions.temperatures
        dmus  = self.conditions.delta_mus
        edges: Dict[Tuple[float, float], Dict[str, np.ndarray]] = {}
        _per_condition = (isinstance(bins, dict)
                          and bins
                          and isinstance(next(iter(bins)), tuple))

        for t, T in enumerate(temps):
            for d, dmu in enumerate(dmus):
                cond_key = (float(T), float(dmu))
                cond_edges: Dict[str, np.ndarray] = {}

                if isinstance(bins, int):
                    n_bins = bins
                    for k, comps in comp_map.items():
                        arr = self.chains[k][t, d]   # (nW, nS, ...)
                        stacked = arr.reshape(-1, *arr.shape[2:]).astype(float)
                        if stacked.size == 0:
                            continue
                        if chain_shapes[k] == ():
                            cond_edges[k] = self._auto_edges(stacked, n_bins)
                        else:
                            flat = stacked.reshape(len(stacked), -1)
                            for exp_k, i in comps:
                                cond_edges[exp_k] = self._auto_edges(
                                    flat[:, i], n_bins)
                elif _per_condition:
                    cond_edges = {k: np.asarray(v)
                                  for k, v in bins[cond_key].items()}
                else:
                    for k, comps in comp_map.items():
                        if k in bins:
                            e = _normalise_edges(bins[k])
                            for exp_k, _ in comps:
                                cond_edges[exp_k] = e
                        else:
                            for exp_k, _ in comps:
                                if exp_k in bins:
                                    cond_edges[exp_k] = _normalise_edges(
                                        bins[exp_k])

                edges[cond_key] = cond_edges
        return edges

    def _bin_fill(self, edges, comp_map, chain_shapes, tr):
        """Populate histogram counts from chain samples."""
        temps = self.conditions.temperatures
        dmus  = self.conditions.delta_mus

        counts: Dict[Tuple[float, float], Dict[str, List[np.ndarray]]] = {
            key: {exp_k: [np.zeros(len(edges[key][exp_k]) - 1, dtype=np.int64)
                          for _ in range(self.n_walkers)]
                  for exp_k in edges[key]}
            for key in edges
        }

        transformer_states: Dict[Tuple[float, float], Dict[str, Any]] = {}
        for t, T in enumerate(temps):
            for d, dmu in enumerate(dmus):
                cond_key = (float(T), float(dmu))
                cond_edges = edges[cond_key]
                cond_tr_states: Dict[str, Any] = {}

                for k, comps in comp_map.items():
                    active = [(exp_k, i) for exp_k, i in comps
                              if exp_k in cond_edges]
                    if not active:
                        continue

                    fn = tr.get(k)
                    is_scalar = (chain_shapes[k] == ())
                    state = None
                    arr = self.chains[k][t, d]    # (nW, nS, ...)

                    for w in range(self.n_walkers):
                        for s in range(arr.shape[1]):
                            raw = arr[w, s] if is_scalar else arr[w, s]
                            if fn is not None:
                                v, state = fn(raw, state)
                            else:
                                v = raw
                            if is_scalar:
                                exp_k, _ = active[0]
                                e = cond_edges[exp_k]
                                idx = int(np.clip(
                                    np.searchsorted(e, v, 'right') - 1,
                                    0, len(e) - 2,
                                ))
                                counts[cond_key][exp_k][w][idx] += 1
                            else:
                                v_flat = np.asarray(v).ravel()
                                for exp_k, i in active:
                                    e = cond_edges[exp_k]
                                    idx = int(np.clip(
                                        np.searchsorted(e, float(v_flat[i]),
                                                        'right') - 1,
                                        0, len(e) - 2,
                                    ))
                                    counts[cond_key][exp_k][w][idx] += 1

                    for exp_k, _ in active:
                        cond_tr_states[exp_k] = state

                transformer_states[cond_key] = cond_tr_states
        return counts, transformer_states

    def __getstate__(self):
        return {a.name: getattr(self, a.name)
                for a in attrs.fields(type(self))}

    def __setstate__(self, state) -> None:
        # attrs may pass a tuple or dict depending on protocol
        if isinstance(state, tuple):
            names = [a.name for a in attrs.fields(type(self))]
            state = dict(zip(names, state))
        # Migrate old nested-dict format to flat {name: ndarray} format.
        chains = state.get('chains', {})
        if chains and isinstance(next(iter(chains)), tuple):
            # Old format: {(T,dmu): {name: [[samples], ...]}}
            cond = state['checkpoint'].conditions
            first_obs = next(iter(next(iter(chains.values()))))
            obs_names = list(next(iter(chains.values())).keys())
            nW = len(next(iter(chains.values()))[first_obs])
            nS = max(len(next(iter(chains.values()))[first_obs][0]), 0)
            nT, nD = len(cond.temperatures), len(cond.delta_mus)
            new_chains = {}
            for name in obs_names:
                arr = np.empty((nT, nD, nW, nS), dtype=float)
                for t, T in enumerate(cond.temperatures):
                    for d, dmu in enumerate(cond.delta_mus):
                        key = (float(T), float(dmu))
                        for w in range(nW):
                            arr[t, d, w] = chains[key][name][w]
                new_chains[name] = arr
            state['chains'] = new_chains
        for k, v in state.items():
            object.__setattr__(self, k, v)

    def __repr__(self) -> str:
        first_obs = self.observable_names[0]
        n_prod = self.chains[first_obs].shape[3]
        return (
            f"MCResult(n_steps={self.n_steps}, "
            f"n_production={n_prod}, "
            f"grid={self.conditions.n_temps}T×{self.conditions.n_dmus}Δμ, "
            f"chains={self.observable_names})"
        )


# ═══════════════════════════════════════════════════════════════
# HistogramResult
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False, repr=False)
class HistogramResult:
    """
    Memory-efficient MC result that accumulates samples into fixed bins.

    Unlike :class:`MCResult`, which keeps every thinned sample,
    ``HistogramResult`` bins each recorded value on-the-fly so memory
    usage is *O(n_bins × n_keys × grid)* regardless of run length.

    Produced by :meth:`EnsembleSGCMC.run_histogram`; resumed by
    :meth:`EnsembleSGCMC.resume_histogram`, which continues from the
    preserved final walker structures and sums the new counts into the
    existing histograms.

    Out-of-range values are clipped into the outermost bins.

    Attributes
    ----------
    counts : dict
        ``counts[(T, dmu)][name][walker]`` → ``np.ndarray`` shape ``(n_bins,)``
        of ``int64`` bin counts.
    edges : dict
        ``edges[(T, dmu)][name]`` → ``np.ndarray`` shape ``(n_bins + 1,)``
        of bin edges for that condition.  Bin *i* covers ``[edges[i], edges[i+1])``.
    """

    counts: Dict[Tuple[float, float], Dict[str, List[np.ndarray]]]  # {(T,dmu): {obs: [walker]}}
    edges:  Dict[Tuple[float, float], Dict[str, np.ndarray]]        # {(T,dmu): {obs: edges}}

    acceptance_rates:   np.ndarray
    replica_swap_rates: Dict[str, float]
    checkpoint:         Checkpoint
    n_steps:            int

    __digest__ = _attrs_digest

    # Stateful transformers applied before binning.
    # Signature: (value, state) -> (transformed_value, new_state)
    transformers:       Dict[str, Callable]                          = Factory(dict)
    transformer_states: Dict[Tuple[float, float], Dict[str, Any]]   = Factory(dict)

    # ── derived ───────────────────────────────────────────
    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(next(iter(self.counts.values())).keys())

    @property
    def conditions(self) -> Conditions:
        return self.checkpoint.conditions

    @property
    def n_walkers(self) -> int:
        return self.checkpoint.n_walkers

    def _condition_key(self, T, dmu) -> Tuple[float, float]:
        return _condition_key(self.counts, T, dmu)

    # ── data access ───────────────────────────────────────
    def get(
        self,
        name: str,
        *,
        T:      Optional[float] = None,
        dmu:    Optional[float] = None,
        walker: Optional[int]   = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return ``(bin_centers, counts)`` for a histogrammed observable.

        Parameters
        ----------
        name   : Observable key (post-expansion, e.g. ``'n_Pt'``).
        T      : Temperature in K (default: first grid point).
        dmu    : Δμ in eV (default: first grid point).
        walker : Specific walker, or ``None`` to sum over all walkers.
        """
        if name not in self.observable_names:
            raise KeyError(
                f"Unknown observable '{name}'. "
                f"Available: {self.observable_names}"
            )
        key     = self._condition_key(T, dmu)
        e       = self.edges[key][name]
        centers = 0.5 * (e[:-1] + e[1:])
        walker_counts = self.counts[key][name]
        if walker is not None:
            return centers, np.asarray(walker_counts[walker])
        return centers, np.asarray(sum(walker_counts))

    def mean(
        self, name: str, *,
        T: Optional[float] = None, dmu: Optional[float] = None,
        walker: Optional[int] = None,
    ) -> float:
        """Estimate mean from histogram (bin-centre approximation)."""
        centers, cnt = self.get(name, T=T, dmu=dmu, walker=walker)
        total = cnt.sum()
        return float((centers * cnt).sum() / total) if total > 0 else np.nan

    def std(
        self, name: str, *,
        T: Optional[float] = None, dmu: Optional[float] = None,
        walker: Optional[int] = None,
    ) -> float:
        """Estimate standard deviation from histogram."""
        centers, cnt = self.get(name, T=T, dmu=dmu, walker=walker)
        total = cnt.sum()
        if total == 0:
            return np.nan
        mu  = (centers * cnt).sum() / total
        var = (centers ** 2 * cnt).sum() / total - mu ** 2
        return float(np.sqrt(max(var, 0.0)))

    # ── display ───────────────────────────────────────────
    def summary(self) -> str:
        first = self.observable_names[0] if self.observable_names else '?'
        lines = [
            "",
            "══════════════════════════════════════════",
            "  Histogram SGCMC — Run Summary",
            "══════════════════════════════════════════",
            f"  Steps / walker : {self.n_steps}",
            f"  Grid           : {self.conditions.n_temps} T × {self.conditions.n_dmus} Δμ × {self.n_walkers} walkers",
            f"  Temperatures   : {self.conditions.temperatures.tolist()} K",
            f"  Δμ values      : {self.conditions.delta_mus.tolist()} eV",
        ]
        first_key = next(iter(self.edges))
        for name in self.observable_names:
            n_bins = len(self.edges[first_key][name]) - 1
            mu = self.mean(name)
            sd = self.std(name)
            lines.append(
                f"  {name:16s} : {n_bins} bins, "
                f"mean={mu:.4g}, std={sd:.4g}"
            )
        rates = self.acceptance_rates
        lines.append(
            f"  Acceptance (T₀,μ₀) : {rates[0, 0].mean():.2%} "
            f"(range {rates[0, 0].min():.2%}–{rates[0, 0].max():.2%})"
        )
        lines.append("══════════════════════════════════════════")
        lines.append("")
        return "\n".join(lines)

    def combine(self, other: 'HistogramResult') -> 'HistogramResult':
        """Merge two sequential runs by summing bin counts.

        Both results must have the same per-condition edges (i.e. from the
        same ``bin()`` call or from ``resume_histogram``).
        """
        combined = {
            key: {
                obs: [np.asarray(self.counts[key][obs][w])
                      + np.asarray(other.counts[key][obs][w])
                      for w in range(self.n_walkers)]
                for obs in obs_dict
            }
            for key, obs_dict in self.counts.items()
        }
        return HistogramResult(
            counts=combined,
            edges=self.edges,
            transformers=other.transformers,
            transformer_states=other.transformer_states,
            **_combine_stats(self, other),
        )

    def drop(self, name: str) -> 'HistogramResult':
        """Return a new HistogramResult without observable *name*."""
        return HistogramResult(
            counts={key: {k: v for k, v in obs.items() if k != name}
                    for key, obs in self.counts.items()},
            edges={key: {k: v for k, v in obs.items() if k != name}
                   for key, obs in self.edges.items()},
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            n_steps=self.n_steps,
            transformers={k: v for k, v in self.transformers.items()
                          if k != name},
            transformer_states={
                key: {k: v for k, v in obs.items() if k != name}
                for key, obs in self.transformer_states.items()},
        )

    def __repr__(self) -> str:
        first_key = next(iter(self.edges))
        first_obs = self.observable_names[0] if self.observable_names else '?'
        n_bins = len(self.edges[first_key].get(first_obs, [None, None])) - 1
        return (
            f"HistogramResult(n_steps={self.n_steps}, "
            f"n_bins≈{n_bins}, "
            f"grid={self.conditions.n_temps}T×{self.conditions.n_dmus}Δμ, "
            f"observables={self.observable_names})"
        )


# ═══════════════════════════════════════════════════════════════
# Accumulators
# ═══════════════════════════════════════════════════════════════
@define
class _MCAccumulator:
    observables: dict
    expansion:   dict
    chain_keys:  list
    temps:       np.ndarray
    delta_mus:   np.ndarray
    n_w:         int
    _data:       dict = field(init=False)

    def __attrs_post_init__(self):
        nT, nD, nW = len(self.temps), len(self.delta_mus), self.n_w
        self._data = {
            k: [[[[] for _ in range(nW)] for _ in range(nD)]
                 for _ in range(nT)]
            for k in self.chain_keys
        }

    def record(self, t, d, w, E, struct):
        for obs_name, fn in self.observables.items():
            val = E if obs_name == 'energy' else fn(struct)
            exp = self.expansion[obs_name]
            if exp is None:
                self._data[obs_name][t][d][w].append(val)
            else:
                for k in exp:
                    self._data[k][t][d][w].append(val[k])

    def build(self, **kwargs) -> 'MCResult':
        chains = {k: np.array(v) for k, v in self._data.items()}
        return MCResult(chains=chains, **kwargs)


@define
class _HistogramAccumulator:
    observables:    dict
    expansion:      dict
    chain_keys:     list
    temps:          np.ndarray
    delta_mus:      np.ndarray
    n_w:            int
    edges:          dict
    transformers:   dict
    initial_states: dict            = Factory(dict)
    counts:         dict            = field(init=False)
    transformer_states: dict        = field(init=False)

    def __attrs_post_init__(self):
        self.counts = {}
        self.transformer_states = {}
        for T in self.temps:
            for dmu in self.delta_mus:
                key = (float(T), float(dmu))
                cond_edges = self.edges[key]
                self.counts[key] = {
                    k: [np.zeros(len(cond_edges[k]) - 1, dtype=np.int64)
                        for _ in range(self.n_w)]
                    for k in cond_edges
                }
                self.transformer_states[key] = {
                    k: self.initial_states.get(key, {}).get(k)
                    for k in cond_edges
                }

    def _bin_one(self, key, chain_key, raw_val, w, cond_states):
        """Transform (if needed) and bin a single scalar value."""
        tr = self.transformers.get(chain_key)
        if tr is not None:
            v, cond_states[chain_key] = tr(raw_val, cond_states[chain_key])
        else:
            v = raw_val
        e = self.edges[key][chain_key]
        idx = int(np.clip(
            np.searchsorted(e, v, side='right') - 1,
            0, len(e) - 2,
        ))
        self.counts[key][chain_key][w][idx] += 1

    def record(self, t, d, w, E, struct):
        key = (float(self.temps[t]), float(self.delta_mus[d]))
        cond_edges = self.edges[key]
        cond_states = self.transformer_states[key]
        for obs_name, fn in self.observables.items():
            val = E if obs_name == 'energy' else fn(struct)
            exp = self.expansion[obs_name]
            if exp is None:
                if obs_name in cond_edges:
                    self._bin_one(key, obs_name, val, w, cond_states)
            else:
                for k in exp:
                    if k in cond_edges:
                        self._bin_one(key, k, val[k], w, cond_states)

    def build(self, **kwargs) -> 'HistogramResult':
        return HistogramResult(
            counts=self.counts, edges=self.edges,
            transformers=self.transformers,
            transformer_states=self.transformer_states,
            **kwargs,
        )


# ═══════════════════════════════════════════════════════════════
# Worker process initialiser
# ═══════════════════════════════════════════════════════════════
def _worker_init(threads_per_worker):
    """Called once per loky worker process to cap BLAS/OpenMP threads."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads_per_worker)


# ═══════════════════════════════════════════════════════════════
# Walker inner loop — free function, no access to sampler state
# ═══════════════════════════════════════════════════════════════
def _run_walker(struct, energy, beta, dmu, rng, n_steps,
                proposal_methods, log_accept_fn):
    """Run *n_steps* MC moves for one walker at fixed (β, Δμ).

    Self-contained: all state is passed in and returned.  No access to
    the sampler instance or any shared mutable state is needed, so this
    function can be dispatched to a worker process as-is.

    Parameters
    ----------
    struct : ase.Atoms
        Current structure with calculator attached.
    energy : float
        Current potential energy (eV).
    beta : float
        Inverse temperature 1/(kB·T) in eV⁻¹.
    dmu : float
        Chemical-potential difference μ_B − μ_A in eV.
    rng : numpy.random.Generator
    n_steps : int
        Number of MC moves to perform.
    proposal_methods : list[callable]
        Each callable has signature ``(struct, rng) →
        (new_struct, energy_after, counts_after) | None``.
    log_accept_fn : callable
        ``(E_before, E_after, counts_before, counts_after, beta, dmu)
        → float``.

    Returns
    -------
    struct : ase.Atoms
        Structure after the last step (accepted or rejected).
    energy : float
        Energy of *struct*.
    rng : Generator
        Advanced random state.
    n_proposed : int
        Number of valid proposals (excludes invalid moves like
        single-species pair-swaps).
    n_accepted : int
        Number of accepted moves.
    """
    n_proposed = n_accepted = 0
    n_methods  = len(proposal_methods)
    for _ in range(n_steps):
        counts_before = Counter(struct.symbols)
        proposal_fn   = proposal_methods[rng.integers(n_methods)]
        result        = proposal_fn(struct, rng)
        if result is None:                       # invalid move
            continue
        new_struct, energy_after, counts_after = result
        n_proposed += 1
        log_a = log_accept_fn(
            energy, energy_after, counts_before, counts_after, beta, dmu)
        if log_a >= 0 or (beta < np.inf and rng.random() < np.exp(log_a)):
            struct, energy = new_struct, energy_after
            n_accepted += 1
    return struct, energy, rng, n_proposed, n_accepted


# ═══════════════════════════════════════════════════════════════
# EnsembleMC — base sampler (plumbing only)
# ═══════════════════════════════════════════════════════════════
def _copy_atoms(base):
    """Defensive copy of an ASE Atoms, preserving the calculator."""
    s = base.copy()
    s.calc = base.calc
    return s

def _normalise_observables(obs):
    """Coerce str/list/dict/None into the stored form."""
    if isinstance(obs, str):
        return [obs]
    if isinstance(obs, list):
        return list(obs)
    if obs is not None:
        return dict(obs)
    return obs

@frozen(eq=False, repr=False)
class EnsembleMC(ABC):
    """
    Immutable base sampler: algorithmic parameters and execution plumbing.

    Physical conditions (temperatures, composition / Δμ) are passed to
    ``run()``; the same instance can be reused across a parameter sweep.
    The calculator is assumed to be already attached to *base*; it is
    copied along with the structure at the start of each run.

    Subclasses must provide :attr:`_proposal_methods` and :meth:`run`.

    Parameters
    ----------
    base : ase.Atoms
        Template structure with calculator attached (defensively copied).
    elements : tuple[str, str]
        Element symbols ordered (A, B).
    n_walkers : int
        Independent chains per temperature rung.
    observables : dict[str, (Atoms) → Any] | list[str] | str | None
        Quantities to record.  ``'energy'`` is special-cased.
        ``None`` → all defaults.
    burn_in : int
        Steps to discard from the start.
    thin : int
        MC moves per sweep.  One sample is recorded per production
        sweep; replica exchange is attempted after each sweep.
    minimize : 'full' | 'volume' | None
    min_fmax, min_steps : relaxation convergence.
    seed : int | None
        Fixed seed for reproducibility.
    """

    base: Any = field(converter=_copy_atoms)
    elements: Sequence = field(default=('Au', 'Pt'), converter=np.asarray)
    burn_in: int = 0
    thin: int = 1
    n_walkers: int = 4
    observables: Optional[Dict[str, Callable] | List[str] | str] = field(
        default=None, converter=_normalise_observables)
    minimize: Optional[str] = None
    min_fmax: float = 0.01
    min_steps: int = 100
    seed: Optional[int] = None
    n_workers: int = 1

    def __digest__(self):
        from fleche.digest import digest
        return digest({f.name: getattr(self, f.name)
                       for f in attrs.fields(type(self))
                       if f.name != 'n_workers'})

    # ── abstract interface ─────────────────────────────────────
    @abstractmethod
    def _guess_composition(self, T: float, dmu: float) -> Optional[float]:
        """Return an estimated B-fraction for a fresh walker at (T, Δμ).

        Called once per grid point in :meth:`_execute` before any walker is
        initialised.  Return ``None`` to draw a fully random composition
        instead of a targeted starting point.
        """

    @property
    @abstractmethod
    def _proposal_methods(self) -> list:
        """Return list of proposal callables for this ensemble."""

    @abstractmethod
    def run(self, *args, **kwargs):
        """Execute an MC simulation.  Subclasses define the public signature."""

    # ── walker initialisation ─────────────────────────────────
    def _set_composition(self, struct, n_atoms_B, elements, rng):
        """Assign exactly *n_atoms_B* atoms of element B in random positions."""
        symbols = np.array(
            [str(elements[0])] * (len(struct) - n_atoms_B)
            + [str(elements[1])] * n_atoms_B
        )
        rng.shuffle(symbols)
        struct.set_chemical_symbols(symbols.tolist())

    def _init_fresh_walker(self, rng, elements, composition: Optional[float]):
        """Return a freshly initialised :class:`ase.Atoms` (no calc attached).

        *composition* is the value returned by :meth:`_guess_composition` for
        this grid point.  ``None`` means draw each atom's species independently
        at random; a float sets exactly that B-fraction.
        """
        struct = self.base.copy()
        if composition is not None:
            self._set_composition(struct, round(composition * len(struct)),
                                  elements, rng)
        else:
            _randomise_composition(struct, elements, rng)
        return struct

    def _init_walker(self, rng, initial_struct, elements,
                     composition: Optional[float]):
        """Prepare one walker: resume from *initial_struct* or call
        :meth:`_init_fresh_walker`.  Attaches the calculator and returns
        ``(struct, energy)``."""
        if initial_struct is not None:
            struct = initial_struct.copy()
        else:
            struct = self._init_fresh_walker(rng, elements, composition)
        struct.calc = self.base.calc
        return struct, struct.get_potential_energy()

    def _init_structures(self, n_temps, n_dmus, n_walkers, elements, rngs,
                         initial_structures, comp_grid):
        """Populate the walker grid.

        *comp_grid[t][d]* is the composition hint for that (T, Δμ) slot,
        pre-computed once by :meth:`_execute` via :meth:`_guess_composition`.
        All walkers at the same grid point share the same hint; each gets its
        own RNG for shuffling.
        """
        structures = []
        energies   = np.empty((n_temps, n_dmus, n_walkers))
        for t in range(n_temps):
            temp_structs = []
            for d in range(n_dmus):
                dmu_structs = []
                for w in range(n_walkers):
                    init = (initial_structures[t][d][w]
                            if initial_structures is not None else None)
                    struct, energy = self._init_walker(
                        rngs[t][d][w], init, elements, comp_grid[t][d])
                    dmu_structs.append(struct)
                    energies[t, d, w] = energy
                temp_structs.append(dmu_structs)
            structures.append(temp_structs)
        return structures, energies

    # ── shared continuations ───────────────────────────────────
    def resume(
        self,
        result: 'MCResult | HistogramResult',
        n_steps: int = 5000,
        progress: bool = True,
    ) -> 'MCResult':
        """
        Continue from final structures; return a fresh :class:`MCResult`.

        Physical conditions (temperatures, Δμ) are taken from *result*.
        No burn-in is applied.  Call ``result.combine(continuation)``
        explicitly to merge.
        """
        cp = result.checkpoint
        return self._execute(
            temps=cp.conditions.temperatures,
            delta_mus=cp.conditions.delta_mus,
            n_steps=n_steps,
            burn_in=0,
            progress=progress,
            initial_structures=cp.structures,
        )

    def resume_histogram(
        self,
        result: 'HistogramResult',
        n_steps: int = 5000,
        transformers: Optional[dict] = None,
        progress: bool = True,
    ) -> 'HistogramResult':
        """
        Continue a histogram run from *result*'s final structures.

        Uses *result*'s edges and transformer states.  Returns a fresh
        :class:`HistogramResult`; call ``result.combine(continuation)``
        to merge counts.
        """
        transformer_map = transformers or {}
        initial_states  = result.transformer_states if isinstance(
            result, HistogramResult) else {}
        hist_factory = lambda obs, exp, keys, temps, dmus, nw: \
            _HistogramAccumulator(obs, exp, keys, temps, dmus, nw,
                                  result.edges, transformer_map,
                                  initial_states=initial_states)
        cp = result.checkpoint
        return self._execute(
            temps=cp.conditions.temperatures,
            delta_mus=cp.conditions.delta_mus,
            n_steps=n_steps,
            burn_in=0,
            progress=progress,
            initial_structures=cp.structures,
            accumulator_factory=hist_factory,
        )

    # ── histogram helper ────────────────────────────────────────
    @staticmethod
    def _histogram_factory(bin_spec, transformers=None):
        """Build a ``_HistogramAccumulator`` factory from a bin specification.

        *bin_spec* can be:
        - ``{(T, dmu): {name: edges}}`` — per-condition edges (passed through).
        - ``{name: edges_or_spec}`` — flat spec, replicated for all conditions.
        """
        _per_condition = (bin_spec
                          and isinstance(next(iter(bin_spec)), tuple))
        if _per_condition:
            edges = {k: {n: _normalise_edges(e) for n, e in v.items()}
                     for k, v in bin_spec.items()}
        else:
            flat = {k: _normalise_edges(v) for k, v in bin_spec.items()}
            edges = flat  # will be expanded below
        transformer_map = transformers or {}

        def factory(obs, exp, keys, temps, dmus, nw):
            if _per_condition:
                full_edges = edges
            else:
                full_edges = {
                    (float(T), float(d)): dict(flat)
                    for T in temps for d in dmus
                }
            return _HistogramAccumulator(obs, exp, keys, temps, dmus, nw,
                                         full_edges, transformer_map)
        return factory

    # ── MC primitives ─────────────────────────────────────────
    def _evaluate_proposal(self, new):
        """Energy (+ optional relaxation) and counts for a mutated structure."""
        energy = new.get_potential_energy()
        if self.minimize is not None:
            new    = _minimize_structure(
                new, self.minimize, self.min_fmax, self.min_steps)
            energy = new.get_potential_energy()
        return new, energy, Counter(new.symbols)

    @staticmethod
    def _copy_with_calc(struct):
        """Deep-copy a structure, keeping the calculator reference."""
        new = struct.copy()
        new.calc = struct.calc
        return new

    def _propose_pair_swap(self, struct, rng):
        """Kawasaki pair-swap: exchange two unlike atoms.

        Returns ``(new_struct, energy_after, counts_after)`` or ``None``
        when all atoms are the same species.
        """
        new = self._copy_with_calc(struct)
        atom_i = rng.integers(len(new))
        opposite_species_indices = np.flatnonzero(
            new.numbers != new.numbers[atom_i])
        if len(opposite_species_indices) == 0:
            return None
        atom_j = int(rng.choice(opposite_species_indices))
        sym_i, sym_j = str(new.symbols[atom_i]), str(new.symbols[atom_j])
        new.symbols[atom_i] = sym_j
        new.symbols[atom_j] = sym_i
        return self._evaluate_proposal(new)

    def _propose_transmutation(self, struct, rng):
        """SGC transmutation: flip one atom's identity."""
        elements = self.elements
        new = self._copy_with_calc(struct)
        atom_i   = rng.integers(len(new))
        old_sym  = str(new.symbols[atom_i])
        new_sym  = elements[1] if old_sym == elements[0] else elements[0]
        new.symbols[atom_i] = new_sym
        return self._evaluate_proposal(new)

    def _compute_log_accept(self, energy_before, energy_after,
                            counts_before, counts_after, beta, dmu):
        """Log Metropolis acceptance ratio including the Δμ term.

        For canonical MC (pair swaps only) delta_n_B is always 0, so the
        Δμ term vanishes and this reduces to ``-β ΔE``.
        """
        elem_B    = str(self.elements[1])
        delta_n_B = counts_after[elem_B] - counts_before[elem_B]
        return -beta * (energy_after - energy_before - dmu * delta_n_B)

    def _try_replica_swap(self, t1, d1, t2, d2, w,
                          betas, delta_mus, structures, energies, rng_swap):
        """Attempt replica exchange between (t1,d1,w) and (t2,d2,w).

        Criterion:
            log α = (β1−β2)(E1−E2) + (N_B1−N_B2)(β2·Δμ2 − β1·Δμ1)

        Returns ``True`` if the swap was accepted.
        Mutates *structures* and *energies* in place.
        """
        elem_B   = str(self.elements[1])
        beta_1, beta_2 = betas[t1], betas[t2]
        dmu_1,  dmu_2  = delta_mus[d1], delta_mus[d2]
        energy_1 = energies[t1, d1, w]
        energy_2 = energies[t2, d2, w]
        n_B_1    = Counter(structures[t1][d1][w].symbols)[elem_B]
        n_B_2    = Counter(structures[t2][d2][w].symbols)[elem_B]
        log_accept = (
            (beta_1 - beta_2) * (energy_1 - energy_2)
            + (n_B_1 - n_B_2) * (beta_2 * dmu_2 - beta_1 * dmu_1)
        )
        if log_accept > 0 or rng_swap.random() < np.exp(log_accept):
            (structures[t1][d1][w],
             structures[t2][d2][w]) = (structures[t2][d2][w],
                                       structures[t1][d1][w])
            energies[t1, d1, w], energies[t2, d2, w] = energy_2, energy_1
            return True
        return False

    def _mc_sweep(self, thin,
                  betas, delta_mus, structures, energies,
                  rngs, rng_swap, n_accepted, n_proposed,
                  accumulator, n_temps, n_dmus, n_walkers,
                  executor, record):
        """One full sweep: *thin* MC moves per walker, then replica exchange.

        When *record* is True the final state of each walker is passed to the
        accumulator.  Returns ``(t_acc, t_att, dmu_acc, dmu_att)`` replica-
        exchange counts for this sweep.
        """
        proposal_methods = self._proposal_methods
        log_accept_fn    = self._compute_log_accept

        def _apply(t, d, w, struct, energy, rng, n_proposed_, n_accepted_):
            rngs[t][d][w] = rng
            structures[t][d][w] = struct
            energies[t, d, w]   = energy
            n_proposed[t, d, w] += n_proposed_
            n_accepted[t, d, w] += n_accepted_
            if record:
                accumulator.record(t, d, w, energy, struct)

        if executor is None:
            for t in range(n_temps):
                for d in range(n_dmus):
                    for w in range(n_walkers):
                        _apply(t, d, w, *_run_walker(
                            structures[t][d][w], energies[t, d, w],
                            betas[t], delta_mus[d], rngs[t][d][w],
                            thin, proposal_methods, log_accept_fn))
        else:
            futures = {
                executor.submit(_run_walker,
                                structures[t][d][w], energies[t, d, w],
                                betas[t], delta_mus[d], rngs[t][d][w],
                                thin, proposal_methods, log_accept_fn): (t, d, w)
                for t in range(n_temps)
                for d in range(n_dmus)
                for w in range(n_walkers)
            }
            for fut in as_completed(futures):
                t, d, w = futures[fut]
                _apply(t, d, w, *fut.result())

        return self._replica_exchange(
            n_temps, n_dmus, n_walkers,
            betas, delta_mus, structures, energies, rng_swap,
        )

    def _replica_exchange(self, n_temps, n_dmus, n_walkers,
                          betas, delta_mus, structures, energies, rng_swap):
        """Attempt replica swaps along T and Δμ ladders.

        Returns ``(t_acc, t_att, dmu_acc, dmu_att)``.
        """
        t_accepts = t_attempts = 0
        if n_temps > 1:
            for d in range(n_dmus):
                for t in range(n_temps - 1):
                    for w in range(n_walkers):
                        t_attempts += 1
                        if self._try_replica_swap(
                            t, d, t+1, d, w,
                            betas, delta_mus, structures, energies,
                            rng_swap,
                        ):
                            t_accepts += 1
        dmu_accepts = dmu_attempts = 0
        if n_dmus > 1:
            for t in range(n_temps):
                for d in range(n_dmus - 1):
                    for w in range(n_walkers):
                        dmu_attempts += 1
                        if self._try_replica_swap(
                            t, d, t, d+1, w,
                            betas, delta_mus, structures, energies,
                            rng_swap,
                        ):
                            dmu_accepts += 1
        return t_accepts, t_attempts, dmu_accepts, dmu_attempts

    # ── internal engine ───────────────────────────────────────
    def _resolve_observables(self):
        """Turn self.observables (None, list, or dict) into a callable dict."""
        obs_spec = self.observables
        calc = self.base.calc
        if obs_spec is None:
            return _default_observables(self.elements, calc)
        if isinstance(obs_spec, list):
            all_defaults = _default_observables(self.elements, calc)
            return {k: all_defaults[k] for k in obs_spec}
        return obs_spec

    @staticmethod
    def _create_rngs(seed, n_temps, n_dmus, n_walkers):
        """Build a deterministic 3-D RNG grid plus a swap RNG."""
        raw_seed = seed if seed is not None else np.random.SeedSequence().entropy
        child_seeds = np.random.SeedSequence(raw_seed).spawn(
            n_temps * n_dmus * n_walkers + 1)
        rngs = [
            [
                [np.random.Generator(np.random.MT19937(
                    child_seeds[(t * n_dmus + d) * n_walkers + w]))
                 for w in range(n_walkers)]
                for d in range(n_dmus)
            ]
            for t in range(n_temps)
        ]
        rng_swap = np.random.Generator(np.random.MT19937(child_seeds[-1]))
        return rngs, rng_swap

    @staticmethod
    def _probe_observables(observables, probe_struct, probe_energy):
        """Discover which observables return dicts (expansion map)."""
        expansion: Dict[str, Optional[List[str]]] = {}
        chain_keys: List[str] = []
        for obs_name, fn in observables.items():
            val = probe_energy if obs_name == 'energy' else fn(probe_struct)
            if isinstance(val, dict):
                keys = list(val.keys())
                expansion[obs_name] = keys
                chain_keys.extend(keys)
            else:
                expansion[obs_name] = None
                chain_keys.append(obs_name)
        return expansion, chain_keys

    @staticmethod
    def _make_executor(n_workers):
        """Return a loky executor or None for serial execution."""
        if n_workers > 1:
            import os
            from joblib.externals.loky import get_reusable_executor
            threads_per_worker = max(1, (os.cpu_count() or 1) // n_workers)
            return get_reusable_executor(
                max_workers=n_workers,
                initializer=_worker_init,
                initargs=(threads_per_worker,),
            )
        return None

    @staticmethod
    def _package_result(accumulator, n_accepted, n_proposed, structures,
                        temps, delta_mus, elements, comp_grid,
                        n_temps, n_dmus, n_walkers, n_steps,
                        t_accepts, t_attempts, dmu_accepts, dmu_attempts):
        """Bundle mutable state into a frozen result object."""
        acceptance_rates = n_accepted / np.maximum(n_proposed, 1)
        final_structures = [
            [[structures[t][d][w].copy() for w in range(n_walkers)]
             for d in range(n_dmus)]
            for t in range(n_temps)
        ]
        comp_array = np.array(
            [[float(comp_grid[t][d]) if comp_grid[t][d] is not None else np.nan
              for d in range(n_dmus)]
             for t in range(n_temps)],
            dtype=float,
        )
        checkpoint = Checkpoint(
            conditions=Conditions(
                temperatures=temps, delta_mus=delta_mus,
                compositions=comp_array, elements=elements,
            ),
            structures=final_structures,
        )
        return accumulator.build(
            acceptance_rates=acceptance_rates,
            replica_swap_rates={
                'T':   t_accepts / t_attempts if t_attempts > 0 else 0.0,
                'dmu': dmu_accepts / dmu_attempts if dmu_attempts > 0 else 0.0,
            },
            checkpoint=checkpoint,
            n_steps=n_steps,
        )

    @fl.fleche(hash_code=True, ignore='progress')
    def _execute(
        self,
        temps: np.ndarray,
        delta_mus: np.ndarray,
        n_steps: int,
        burn_in: int,
        progress: bool,
        initial_structures: Optional[List[List[List[Any]]]],
        accumulator_factory=None,
    ) -> 'MCResult | HistogramResult':
        elements  = self.elements
        thin      = self.thin
        betas     = np.where(temps > 0, 1.0 / (kB * temps), np.inf)
        n_temps   = len(temps)
        n_dmus    = len(delta_mus)
        n_walkers = self.n_walkers

        executor    = self._make_executor(self.n_workers)
        observables = self._resolve_observables()

        rngs, rng_swap = self._create_rngs(
            self.seed, n_temps, n_dmus, n_walkers)

        comp_grid = [
            [self._guess_composition(float(temps[t]), float(delta_mus[d]))
             for d in range(n_dmus)]
            for t in range(n_temps)
        ]
        structures, energies = self._init_structures(
            n_temps, n_dmus, n_walkers, elements, rngs,
            initial_structures, comp_grid=comp_grid,
        )
        n_accepted = np.zeros((n_temps, n_dmus, n_walkers), dtype=np.intp)
        n_proposed = np.zeros((n_temps, n_dmus, n_walkers), dtype=np.intp)

        expansion, chain_keys = self._probe_observables(
            observables, structures[0][0][0], energies[0, 0, 0])

        if accumulator_factory is None:
            accumulator_factory = _MCAccumulator
        accumulator = accumulator_factory(
            observables, expansion, chain_keys, temps, delta_mus, n_walkers)

        t_accepts = t_attempts = dmu_accepts = dmu_attempts = 0
        total_sweeps = burn_in + n_steps

        # ── main loop ─────────────────────────────────────────
        iterator = (tqdm(range(total_sweeps), desc="MC ensemble")
                    if progress else range(total_sweeps))

        for sweep in iterator:
            ta, tat, da, dat = self._mc_sweep(
                thin,
                betas, delta_mus, structures, energies,
                rngs, rng_swap, n_accepted, n_proposed,
                accumulator, n_temps, n_dmus, n_walkers,
                executor,
                record=(sweep >= burn_in),
            )
            t_accepts    += ta
            t_attempts   += tat
            dmu_accepts  += da
            dmu_attempts += dat

        return self._package_result(
            accumulator, n_accepted, n_proposed, structures,
            temps, delta_mus, elements, comp_grid,
            n_temps, n_dmus, n_walkers, n_steps,
            t_accepts, t_attempts, dmu_accepts, dmu_attempts,
        )


# ═══════════════════════════════════════════════════════════════
# SGCMC — semi-grand canonical sampler
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False)
class SGCMC(EnsembleMC):
    """
    Semi-grand canonical MC (fixed N, T, Δμ).

    Transmutation moves change one atom's identity; optional Kawasaki
    pair-swap moves preserve composition.  Parallel tempering across
    both T and Δμ ladders is supported.

    Parameters
    ----------
    pair_swap : bool
        Enable Kawasaki pair-swap moves.  When ``True``, each MC step
        randomly picks (50/50) between a transmutation (identity flip,
        changes composition) and a pair swap (exchange two unlike atoms,
        preserves composition).  The pair-swap acceptance uses only the
        energy change (Δμ drops out because dn = 0).
    snoop_result : SnoopResult or None
        Output of :func:`snoop`.  When set, ``snoop_result.dg`` is used
        to seed fresh walkers at the predicted equilibrium B-fraction
        ``c = 1 / (1 + exp[β(Δg − Δμ)])``, which can significantly
        reduce effective burn-in time.
        ``None`` (default) draws each atom's species uniformly at random.
    """

    pair_swap: bool = True
    snoop_result: Optional['SnoopResult'] = None

    def _guess_composition(self, T: float, dmu: float) -> Optional[float]:
        if self.snoop_result is None:
            return None
        dg = self.snoop_result.dg
        beta = 1.0 / (kB * T) if T > 0 else np.inf
        return 1.0 / (1.0 + np.exp(beta * (dg - dmu)))

    @property
    def _proposal_methods(self):
        if self.pair_swap:
            return [self._propose_pair_swap, self._propose_transmutation]
        return [self._propose_transmutation]

    def run(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        delta_mu: float | list[float] | npt.NDArray[float],
        n_steps: int = 5000,
        progress: bool = True,
    ) -> 'MCResult':
        """
        Execute a SGC-MC simulation.  Returns a frozen :class:`MCResult`.

        Passing multiple temperatures or ``delta_mu`` values activates
        replica exchange across those ladders.

        Parameters
        ----------
        temperatures : float or sequence (K).
        delta_mu     : Δμ = μ_B − μ_A (eV), scalar or sequence.
        n_steps      : Production steps per walker (excluding burn-in).
        progress     : Show tqdm bar.
        """
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        dmus  = np.atleast_1d(np.asarray(delta_mu,     dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=dmus,
            n_steps=n_steps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
        )

    def run_histogram(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        delta_mu: float | list[float] | npt.NDArray[float],
        bin_spec: dict,
        n_steps: int = 5000,
        transformers: Optional[dict] = None,
        progress: bool = True,
    ) -> 'HistogramResult':
        """Run SGC-MC and accumulate samples into histograms in-flight."""
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        dmus  = np.atleast_1d(np.asarray(delta_mu,     dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=dmus,
            n_steps=n_steps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            accumulator_factory=self._histogram_factory(bin_spec, transformers),
        )


# ═══════════════════════════════════════════════════════════════
# CanonicalMC — canonical sampler
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False)
class CanonicalMC(EnsembleMC):
    """
    Canonical MC (fixed N, V, T, composition).

    Only Kawasaki pair-swap moves are used; composition is exactly
    conserved throughout the run.

    Parameters
    ----------
    composition : float
        Fraction of element B atoms (0–1).  Fixed for the lifetime of
        the sampler instance; all walkers start at this composition and
        it is conserved by construction (only pair-swap moves).
    """

    composition: float = field(kw_only=True)

    def _guess_composition(self, T: float, dmu: float) -> float:
        return self.composition

    @property
    def _proposal_methods(self):
        return [self._propose_pair_swap]

    def run(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        n_steps: int = 5000,
        progress: bool = True,
    ) -> 'MCResult':
        """
        Execute a canonical MC simulation.  Returns a frozen :class:`MCResult`.

        Parameters
        ----------
        temperatures : float or sequence (K).
        n_steps      : Production steps per walker (excluding burn-in).
        progress     : Show tqdm bar.
        """
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=np.zeros(1),
            n_steps=n_steps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
        )

    def run_histogram(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        bin_spec: dict,
        n_steps: int = 5000,
        transformers: Optional[dict] = None,
        progress: bool = True,
    ) -> 'HistogramResult':
        """Run canonical MC and accumulate samples into histograms in-flight."""
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=np.zeros(1),
            n_steps=n_steps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            accumulator_factory=self._histogram_factory(bin_spec, transformers),
        )


# ═══════════════════════════════════════════════════════════════
# Snooper — Δμ landscape reconnaissance
# ═══════════════════════════════════════════════════════════════
def snoop(base, elements=('Au', 'Pt'), temperature=1000.0, n=7,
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
    - From the terminal-phase energies (c = ½):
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
        Frozen dataclass with attributes ``delta_mus``, ``c_grid``,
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
    # Dilute limit:  Δμ = Δg + kT·ln(c)       for c ≪ 1
    #                Δμ = Δg − kT·ln(1 − c)   for 1 − c ≪ 1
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
        f"\n{'═' * 42}\n"
        f"  snoop — Δμ landscape reconnaissance\n"
        f"{'═' * 42}\n"
        f"  Elements        : {elems[0]} (A), {elems[1]} (B)\n"
        f"  Temperature     : {temperature} K\n"
        f"  Lattice sites   : {N}\n"
        f"  E_A / atom      : {e_A:.4f} eV\n"
        f"  E_B / atom      : {e_B:.4f} eV\n"
        f"  Δg (terminal)   : {dg_terminal:.4f} eV\n"
        f"  Δμ (dilute A)   : {dmu_dilute_A:.4f} eV\n"
        f"  Δμ (dilute B)   : {dmu_dilute_B:.4f} eV\n"
        f"  Δg (fitted)     : {dg:.4f} eV\n"
        f"  Δμ range        : [{delta_mus[0]:.4f}, {delta_mus[-1]:.4f}] eV\n"
        f"  Grid points     : {n}\n"
        f"{'═' * 42}\n"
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


# ═══════════════════════════════════════════════════════════════
# Module-level helpers
# ═══════════════════════════════════════════════════════════════
def _default_observables(elements: np.ndarray, calc=None) -> Dict[str, Callable]:
    """
    Factory for the default observable set.

    ``counts`` returns a dict, so it fans out into one chain per
    element (``n_Au``, ``n_Pt``, …).  ``descriptors`` is included only
    when *calc* has a ``get_descriptors`` method.
    """

    def counts(atoms):
        counter = Counter(atoms.symbols)
        return {f'n_{e}': counter.get(e, 0) for e in elements}

    def volume(atoms):
        return atoms.get_volume()

    obs = {
        'energy': lambda atoms: atoms.get_potential_energy(),
        'counts': counts,
        'volume': volume,
    }

    if calc is not None and hasattr(calc, 'get_descriptors'):
        def descriptors(atoms):
            return atoms.calc.get_descriptors(atoms).sum(axis=0)
        obs['descriptors'] = descriptors

    return obs



def _tau_stride(tau: float) -> int:
    """Convert autocorrelation time to an integer stride (≥1)."""
    return max(1, round(float(tau))) if np.isfinite(tau) else 1


def _condition_key(keys, T, dmu) -> Tuple[float, float]:
    """Resolve (T, dmu) with None-defaulting to the first condition key."""
    if T is None or dmu is None:
        first = next(iter(keys))
        T   = T   if T   is not None else first[0]
        dmu = dmu if dmu is not None else first[1]
    return (float(T), float(dmu))


def _combine_stats(self_result, other_result) -> dict:
    """Weighted-average acceptance rates and swap rates for combine()."""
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



def _randomise_composition(atoms, elements, rng):
    for i in range(len(atoms)):
        atoms.symbols[i] = rng.choice(elements)


def _integrated_autocorr(x: np.ndarray, c: float = 5.0) -> float:
    """Windowed integrated autocorrelation time (Sokal 1997)."""
    n = len(x)
    x = x - x.mean()
    f = np.fft.fft(x, n=2 * n)
    acf = np.fft.ifft(f * np.conj(f))[:n].real
    acf /= acf[0]
    taus = 2.0 * np.cumsum(acf) - 1.0
    for M in range(1, n):
        if M >= c * taus[M]:
            return float(taus[M])
    return float(taus[-1])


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
