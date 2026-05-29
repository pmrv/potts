"""Frozen data containers: Conditions, Checkpoint, SnoopResult, MCResult, HistogramResult."""
from __future__ import annotations

import numpy as np
import pandas as pd
import attrs
import fleche as fl
from attrs import frozen, field, Factory
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sgc._util import (
    _attrs_digest, _as_float_array, _tau_stride, _thin_stride,
    _integrated_autocorr, _combine_stats, _normalise_edges,
)


def _vectorised_bincount(values: np.ndarray, e: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin a 1-D array of values into *n_bins* using pre-computed edges.

    Returns int64 counts of length *n_bins*.  Out-of-range values are
    clipped into the first / last bin.
    """
    idx = np.searchsorted(e, values, side='right') - 1
    np.clip(idx, 0, n_bins - 1, out=idx)
    return np.bincount(idx, minlength=n_bins).astype(np.int64)


def _fill_histogram_counts(chains, edges, comp_map, chain_shapes,
                           transformers, walkers, keys):
    """Bin per-walker chain samples into histogram counts.

    *chains* is a grid-major ``{GridKey: {name: ndarray(nW, nS, *shape)}}``
    dict and *keys* is the iterable of :class:`GridKey`\\ s to process.
    Returns ``counts[GridKey][exp_k][w] -> ndarray(n_bins,)``.

    If a parent observable has a transformer, ``fn(value)`` is applied
    sample-by-sample (Python loop).  Otherwise the per-walker sample
    array is binned in one vectorised call.
    """
    counts: Dict['GridKey', Dict[str, List[np.ndarray]]] = {
        key: {exp_k: [np.zeros(len(edges[key][exp_k]) - 1, dtype=np.int64)
                      for _ in range(walkers)]
              for exp_k in edges[key]}
        for key in edges
    }

    for key in keys:
        cond_edges = edges[key]
        bucket = chains[key]
        for k, comps in comp_map.items():
            active = [(exp_k, i) for exp_k, i in comps
                      if exp_k in cond_edges]
            if not active:
                continue

            fn = transformers.get(k)
            is_scalar = (chain_shapes[k] == ())
            arr = bucket[k]    # (nW, nS, ...)

            if fn is None:
                for w in range(walkers):
                    if is_scalar:
                        exp_k, _ = active[0]
                        e = cond_edges[exp_k]
                        n_bins = len(e) - 1
                        vals = arr[w].astype(float).ravel()
                        counts[key][exp_k][w] += \
                            _vectorised_bincount(vals, e, n_bins)
                    else:
                        flat = arr[w].reshape(arr.shape[1], -1).astype(float)
                        for exp_k, i in active:
                            e = cond_edges[exp_k]
                            n_bins = len(e) - 1
                            counts[key][exp_k][w] += \
                                _vectorised_bincount(flat[:, i], e, n_bins)
            else:
                for w in range(walkers):
                    for s in range(arr.shape[1]):
                        v = fn(arr[w, s])
                        if is_scalar:
                            exp_k, _ = active[0]
                            e = cond_edges[exp_k]
                            idx = int(np.clip(
                                np.searchsorted(e, v, 'right') - 1,
                                0, len(e) - 2,
                            ))
                            counts[key][exp_k][w][idx] += 1
                        else:
                            v_flat = np.asarray(v).ravel()
                            for exp_k, i in active:
                                e = cond_edges[exp_k]
                                idx = int(np.clip(
                                    np.searchsorted(e, float(v_flat[i]),
                                                    'right') - 1,
                                    0, len(e) - 2,
                                ))
                                counts[key][exp_k][w][idx] += 1

    return counts


# ═══════════════════════════════════════════════════════════════
# GridKey — one point on the sampling grid, keyed by physical value
# ═══════════════════════════════════════════════════════════════
def _coord_converter(coords) -> Tuple[Tuple[str, float], ...]:
    return tuple(sorted((str(k), float(v)) for k, v in coords))


@frozen
class GridKey:
    """An order-independent set of named thermodynamic coordinates.

    Identifies one point on the sampling grid by its *physical* values,
    not by a grid index, so the same physical point hashes to the same
    key across independent runs.  Axes are open-ended: a semi-grand run
    carries ``temperature`` and ``delta_mu``; a canonical run carries
    only ``temperature`` (the μ axis is structurally absent, not null).

    Examples
    --------
    >>> GridKey.of(temperature=300.0, delta_mu=0.5)   # semi-grand
    >>> GridKey.of(temperature=300.0)                 # canonical
    """

    coords: Tuple[Tuple[str, float], ...] = field(converter=_coord_converter)

    __digest__ = _attrs_digest

    @classmethod
    def of(cls, **kw) -> 'GridKey':
        return cls(tuple(kw.items()))

    def __getitem__(self, name: str) -> float:
        for k, v in self.coords:
            if k == name:
                return v
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return any(k == name for k, _ in self.coords)

    def get(self, name: str, default=None):
        for k, v in self.coords:
            if k == name:
                return v
        return default

    @property
    def temperature(self) -> float:
        return self['temperature']

    @property
    def delta_mu(self) -> Optional[float]:
        """Δμ in eV, or ``None`` for canonical (no μ axis)."""
        return self.get('delta_mu')

    def __repr__(self) -> str:
        inner = ', '.join(f'{k}={v:g}' for k, v in self.coords)
        return f'GridKey({inner})'


def _normalise_percondition_bins(bins) -> Dict['GridKey', Dict[str, np.ndarray]]:
    """Map a per-condition bin spec to :class:`GridKey`\\ s.

    Accepts keys that are already :class:`GridKey`\\ s, or ``(T,)`` /
    ``(T, Δμ)`` tuples (the legacy public form).
    """
    out: Dict['GridKey', Dict[str, np.ndarray]] = {}
    for k, v in bins.items():
        if isinstance(k, GridKey):
            gk = k
        else:
            coords = {'temperature': float(k[0])}
            if len(k) > 1:
                coords['delta_mu'] = float(k[1])
            gk = GridKey.of(**coords)
        out[gk] = {n: _normalise_edges(e) for n, e in v.items()}
    return out


# ═══════════════════════════════════════════════════════════════
# Conditions — thermodynamic grid
# ═══════════════════════════════════════════════════════════════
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
    elements      : 1-D array of two element symbols, e.g. ``['A', 'B']``.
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

    @property
    def is_canonical(self) -> bool:
        """True when there is no μ axis (canonical ensemble)."""
        return self.n_dmus == 0

    def key(self, T=None, dmu=None) -> 'GridKey':
        """Resolve a physical (T, Δμ) to its :class:`GridKey`.

        ``None`` defaults to the first value along that axis.  For
        canonical conditions the μ axis is absent and *dmu* is ignored.
        """
        T = float(self.temperatures[0]) if T is None else float(T)
        if self.is_canonical:
            return GridKey.of(temperature=T)
        dmu = float(self.delta_mus[0]) if dmu is None else float(dmu)
        return GridKey.of(temperature=T, delta_mu=dmu)

    def grid_keys(self) -> List['GridKey']:
        """All :class:`GridKey`\\ s in row-major (T, then Δμ) order."""
        if self.is_canonical:
            return [GridKey.of(temperature=float(T)) for T in self.temperatures]
        return [GridKey.of(temperature=float(T), delta_mu=float(d))
                for T in self.temperatures for d in self.delta_mus]


# ═══════════════════════════════════════════════════════════════
# Checkpoint — resumable walker state
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False, repr=False)
class Checkpoint:
    """Everything needed to warm-start a run.

    Attributes
    ----------
    conditions  : Thermodynamic grid (T, Δμ, composition hints, elements).
    structures  : Final walker configurations, shape ``[n_temps][n_dmus][walkers]``.
    """

    conditions: Conditions
    structures: List[List[List[Any]]]

    __digest__ = _attrs_digest

    @property
    def walkers(self) -> int:
        return len(self.structures[0][0])

    def __repr__(self) -> str:
        c = self.conditions
        return (
            f"Checkpoint("
            f"grid={c.n_temps}T×{c.n_dmus}Δμ×{self.walkers}w, "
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

    chains: Dict['GridKey', Dict[str, np.ndarray]]
        # {GridKey: {obs: ndarray(walkers, sweeps, ...)}}
    acceptance_rates: Dict['GridKey', np.ndarray]   # {GridKey: ndarray(walkers,)}
    replica_swap_rates: Dict[str, float]    # {'T': rate, 'dmu': rate}
    checkpoint: Checkpoint
    sweeps: int
    expansion: Dict[str, Optional[List[str]]] = Factory(dict)
        # {parent_name: [expanded_keys] or None for scalars}

    __digest__ = _attrs_digest

    # ── derived properties ────────────────────────────────────
    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(next(iter(self.chains.values())).keys())

    @property
    def group_names(self) -> Tuple[str, ...]:
        """Parent observable names (before expansion)."""
        if self.expansion:
            return tuple(self.expansion.keys())
        return self.observable_names

    @property
    def conditions(self) -> Conditions:
        return self.checkpoint.conditions

    @property
    def walkers(self) -> int:
        return self.checkpoint.walkers

    # ── data access ───────────────────────────────────────────
    def _key(self, T=None, dmu=None) -> 'GridKey':
        """Resolve a physical (T, Δμ) to the matching :class:`GridKey`."""
        return self.conditions.key(T, dmu)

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
                    shape ``(walkers, n_production, ...)``.
        auto_thin : If ``True``, thin by the integrated autocorrelation
                    time τ before returning (stride = max(1, round(τ))).

        Notes
        -----
        With ``flat=True`` (the default) all walkers are concatenated into
        one sample set — the standard way to build a point estimate (cf.
        emcee's ``get_chain(flat=True)``). This is only valid once the
        walkers have converged to the same distribution; a stuck or poorly
        mixed walker is silently absorbed into the pooled result. Check
        :meth:`gelman_rubin` (R̂ ≈ 1) before trusting a pooled mean, and
        note the samples remain autocorrelated — use ``auto_thin=True`` (or
        a block bootstrap) for error bars rather than assuming independence.
        """
        if name not in self.observable_names:
            raise KeyError(
                f"Unknown chain '{name}'. "
                f"Available: {self.observable_names}"
            )

        key = self._key(T, dmu)
        arr = self.chains[key][name]            # (nW, nS, ...)

        if auto_thin:
            taus = self.autocorrelation_time(
                name, T=key.temperature, dmu=key.delta_mu)

        if walker is not None:
            result = arr[walker]
            if auto_thin:
                result = result[:: _tau_stride(taus[walker])]
            return result

        if auto_thin:
            if flat:
                thinned = [arr[w, :: _tau_stride(taus[w])]
                           for w in range(self.walkers)]
                return np.concatenate(thinned, axis=0)
            else:
                stride = _tau_stride(np.nanmax(taus))
                return arr[:, ::stride]

        if flat:
            return arr.reshape(-1, *arr.shape[2:])

        return arr

    def _expand_keys(self, name: str) -> List[str]:
        """Return the expanded chain keys for a parent observable name."""
        if self.expansion:
            if name in self.expansion:
                keys = self.expansion[name]
                return [name] if keys is None else keys
        if name in self.observable_names:
            return [name]
        raise KeyError(
            f"Unknown observable '{name}'. "
            f"Available groups: {self.group_names}"
        )

    def get_group(
        self,
        name: str,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """Retrieve all expanded chains for a parent observable as a dict.

        Parameters
        ----------
        name   : Parent observable name (before expansion).
        **kwargs : Forwarded to :meth:`get` (T, dmu, walker, flat, auto_thin).

        Returns
        -------
        dict mapping expanded key -> array.  For scalar observables this
        is ``{name: array}``.
        """
        return {k: self.get(k, **kwargs) for k in self._expand_keys(name)}

    def samples(
        self,
        name: str,
        **kwargs,
    ) -> np.ndarray:
        """Like :meth:`get_group` but stacks into a single (S, N) array.

        Parameters
        ----------
        name   : Parent observable name (before expansion).
        **kwargs : Forwarded to :meth:`get`.

        Returns
        -------
        ndarray, shape ``(n_samples, n_components)`` for expanded
        observables, or ``(n_samples,)`` for scalars.
        """
        keys = self._expand_keys(name)
        arrays = [self.get(k, **kwargs) for k in keys]
        if len(arrays) == 1:
            return arrays[0]
        return np.column_stack(arrays)

    # ── tabular export ────────────────────────────────────────
    def _filter_keys(self, T=None, dmu=None) -> List['GridKey']:
        """Return the :class:`GridKey`\\ s matching the T/Δμ filter."""
        def _as_set(x):
            if isinstance(x, (int, float, np.floating)):
                return {float(x)}
            return {float(v) for v in x}

        t_set = None if T is None else _as_set(T)
        d_set = None if dmu is None else _as_set(dmu)
        out = []
        for key in self.conditions.grid_keys():
            if t_set is not None and key.temperature not in t_set:
                continue
            if d_set is not None and key.delta_mu not in d_set:
                continue
            out.append(key)
        return out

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
        names     : Observable chain names to include.  ``None`` -> all chains.
        T         : Temperature(s) in K.  ``None`` -> all grid points.
        dmu       : Δμ value(s) in eV.  ``None`` -> all grid points.
        auto_thin : Thin each walker by max autocorrelation time across
                    selected chains (default ``True``).
        """

        if names is None:
            names = list(self.observable_names)
        else:
            names = [n for n in names if n in self.observable_names]

        keys = self._filter_keys(T, dmu)
        canonical = self.conditions.is_canonical
        base_cols = (['temperature', 'walker', 'step'] if canonical
                     else ['temperature', 'delta_mu', 'walker', 'step'])

        if not keys:
            return pd.DataFrame(columns=base_cols + names)

        col_temperature: List[np.ndarray] = []
        col_delta_mu:    List[np.ndarray] = []
        col_walker:      List[np.ndarray] = []
        col_step:        List[np.ndarray] = []
        obs_segs:        Dict[str, List[np.ndarray]] = {n: [] for n in names}

        for key in keys:
            T_val, dmu_val = key.temperature, key.delta_mu
            bucket = self.chains[key]
            for w in range(self.walkers):
                if auto_thin:
                    stride = _thin_stride(
                        float(self.autocorrelation_time(name, T=T_val, dmu=dmu_val)[w])
                        for name in names
                    )
                else:
                    stride = 1

                n_raw = bucket[names[0]].shape[1]
                steps = np.arange(0, n_raw, stride)
                n_out = len(steps)

                col_temperature.append(np.full(n_out, T_val))
                if not canonical:
                    col_delta_mu.append(np.full(n_out, dmu_val))
                col_walker.append(np.full(n_out, w, dtype=np.intp))
                col_step.append(steps)

                for name in names:
                    obs_segs[name].append(bucket[name][w, ::stride])

        data: Dict[str, Any] = {'temperature': np.concatenate(col_temperature)}
        if not canonical:
            data['delta_mu'] = np.concatenate(col_delta_mu)
        data['walker'] = np.concatenate(col_walker)
        data['step']   = np.concatenate(col_step)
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
        Returns shape ``(walkers,)``.
        """
        key = self._key(T, dmu)
        arr = self.chains[key][name]            # (nW, nS, ...)
        taus = []
        for w in range(self.walkers):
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
        Gelman-Rubin R-hat across walkers.  Near 1.0 -> converged;
        > 1.05 -> chains have not mixed.  Requires >= 2 walkers.
        """
        if self.walkers < 2:
            raise ValueError("Need >= 2 walkers for Gelman-Rubin.")

        key = self._key(T, dmu)
        mat = self.chains[key][name].astype(float)  # (nW, nS)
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
        """``N_eff = N_production / tau`` per walker."""
        key = self._key(T, dmu)
        taus  = self.autocorrelation_time(
            name, T=key.temperature, dmu=key.delta_mu)
        n_prod = self.chains[key][name].shape[1]
        return n_prod / taus

    # ── display ───────────────────────────────────────────────
    def summary(self) -> str:
        canonical = self.conditions.is_canonical
        grid = (f"{self.conditions.n_temps} T × {self.walkers} walkers"
                if canonical else
                f"{self.conditions.n_temps} T × {self.conditions.n_dmus} Δμ "
                f"× {self.walkers} walkers")
        lines = [
            "",
            "══════════════════════════════════════════",
            "  Ensemble SGCMC — Run Summary",
            "══════════════════════════════════════════",
            f"  Steps / walker     : {self.sweeps}",
            f"  Grid               : {grid}",
            f"  Temperatures       : {self.conditions.temperatures.tolist()} K",
        ]
        if not canonical:
            lines.append(
                f"  Δμ values          : {self.conditions.delta_mus.tolist()} eV")
        lines.append(f"  Chains             : {', '.join(self.observable_names)}")
        rates = self.acceptance_rates[self.conditions.key()]
        lines.append(
            f"  Acceptance (T₀,μ₀) : {rates.mean():.2%} "
            f"(range {rates.min():.2%}–{rates.max():.2%})"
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
        """Concatenate two sequential runs into one MCResult.

        The two results must cover an identical set of grid points (same
        :class:`GridKey`\\ s) carrying the same observables; any mismatch
        is a hard error.  Per key, the chains are concatenated along the
        sweeps axis.
        """
        if set(self.chains) != set(other.chains):
            raise ValueError(
                "combine requires identical grid keys; "
                f"self has {sorted(map(repr, self.chains))}, "
                f"other has {sorted(map(repr, other.chains))}"
            )
        combined_chains = {}
        for key in self.chains:
            mine, theirs = self.chains[key], other.chains[key]
            if set(mine) != set(theirs):
                raise ValueError(
                    f"observable mismatch at {key!r}: "
                    f"{sorted(mine)} vs {sorted(theirs)}")
            combined_chains[key] = {
                name: np.concatenate([mine[name], theirs[name]], axis=1)
                for name in mine
            }
        return MCResult(chains=combined_chains, expansion=self.expansion,
                        **_combine_stats(self, other))

    def drop(self, name: str) -> 'MCResult':
        """Return a new MCResult without observable *name*."""
        # drop from expansion: remove parent if name is a parent, or
        # remove expanded key from its parent's list
        expansion = {}
        for parent, keys in self.expansion.items():
            if parent == name:
                continue
            if keys is not None and name in keys:
                remaining = [k for k in keys if k != name]
                expansion[parent] = remaining if remaining else None
            else:
                expansion[parent] = keys
        return MCResult(
            chains={key: {k: v for k, v in bucket.items() if k != name}
                    for key, bucket in self.chains.items()},
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            sweeps=self.sweeps,
            expansion=expansion,
        )

    @fl.fleche(hash_code=True)
    def bin(self, bins, transformers=None) -> 'HistogramResult':
        """
        Convert this result to a :class:`HistogramResult` by binning
        existing chain samples.  Does **not** re-run the simulation.

        Multi-dimensional chain values (e.g. descriptor vectors) are
        expanded component-wise: a chain ``'k'`` with values of shape
        ``(d,)`` produces histogram keys ``'k_0'``, ``'k_1'``, ...,
        ``'k_{d-1}'`` (ravelled order for higher-rank arrays).  The
        transformer, if given, still receives the full value and must
        return a value with the same shape.

        Parameters
        ----------
        bins : int or dict

            * ``int`` -- number of bins applied to every numeric chain.
              Each component gets its own range computed as
              ``[min - 0.05*ptp, max + 0.05*ptp]`` across all samples,
              walkers, temperatures, and Δμ values.  Zero-variation
              components use ``[val - 0.5, val + 0.5]``.

            * ``dict`` keyed by chain name or expanded component name.
              For a multi-D chain ``'k'``, providing key ``'k'`` applies
              the same edges to every component; providing ``'k_0'``,
              ``'k_1'``, ... overrides per component.  Each value is one
              of: ``np.ndarray`` (explicit edges),
              ``{'edges': array}``, or
              ``{'n_bins': int, 'range': (lo, hi)}``.

        transformers : dict, optional
            ``{parent_observable_name: callable}`` with signature
            ``(value) -> transformed_value``.  Pure function: receives
            the full per-sample value (scalar, dict, or array with the
            chain's trailing shape) and must return a value of the same
            kind/shape.  Unknown keys raise ``ValueError``.
        """
        tr = transformers or {}
        unknown = set(tr) - set(self.observable_names)
        if unknown:
            raise ValueError(
                f"transformers reference unknown observables: {sorted(unknown)}. "
                f"Known: {sorted(self.observable_names)}"
            )
        chain_shapes, comp_map = self._bin_probe_shapes()
        edges = self._bin_build_edges(bins, chain_shapes, comp_map)
        counts = _fill_histogram_counts(
            chains=self.chains,
            edges=edges,
            comp_map=comp_map,
            chain_shapes=chain_shapes,
            transformers=tr,
            walkers=self.walkers,
            keys=self.conditions.grid_keys(),
        )
        return HistogramResult(
            counts=counts,
            edges=edges,
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            sweeps=self.sweeps,
            transformers=tr,
            expansion=self.expansion,
        )

    def _bin_probe_shapes(self):
        """Discover the value shape of each observable chain."""
        bucket = next(iter(self.chains.values()))
        chain_shapes: Dict[str, tuple] = {}
        for k in self.observable_names:
            chain_shapes[k] = bucket[k].shape[2:]  # trailing after (W, S)

        def _component_keys(k, shape):
            if shape == ():
                return [(k, None)]
            return [(f'{k}_{i}', i) for i in range(int(np.prod(shape)))]

        comp_map = {k: _component_keys(k, chain_shapes[k])
                    for k in self.observable_names}
        return chain_shapes, comp_map

    @staticmethod
    def _auto_edges(vals: np.ndarray, n_bins: int) -> np.ndarray:
        """Compute bin edges with 5% padding (or +/-0.5 for constant data)."""
        lo, hi = float(vals.min()), float(vals.max())
        ptp = hi - lo
        if ptp == 0:
            lo, hi = lo - 0.5, hi + 0.5
        else:
            lo -= 0.05 * ptp
            hi += 0.05 * ptp
        return np.linspace(lo, hi, n_bins + 1)

    def _bin_build_edges(self, bins, chain_shapes, comp_map):
        """Resolve bin edges for every (GridKey, observable) pair."""
        edges: Dict['GridKey', Dict[str, np.ndarray]] = {}
        per_condition = (isinstance(bins, dict)
                         and bins
                         and isinstance(next(iter(bins)), (tuple, GridKey)))
        if per_condition:
            bins = _normalise_percondition_bins(bins)

        for key in self.conditions.grid_keys():
            cond_edges: Dict[str, np.ndarray] = {}

            if isinstance(bins, int):
                n_bins = bins
                bucket = self.chains[key]
                for k, comps in comp_map.items():
                    arr = bucket[k]   # (nW, nS, ...)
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
            elif per_condition:
                cond_edges = {k: np.asarray(v)
                              for k, v in bins[key].items()}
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

            edges[key] = cond_edges
        return edges


    def _format_chains(self) -> str:
        """Compact chain summary: group names with counts for expanded ones."""
        if not self.expansion:
            return str(self.observable_names)
        parts = []
        for name, keys in self.expansion.items():
            if keys is None:
                parts.append(name)
            else:
                parts.append(f"{name}[{len(keys)}]")
        return '(' + ', '.join(parts) + ')'

    def __repr__(self) -> str:
        first_obs = self.observable_names[0]
        bucket = next(iter(self.chains.values()))
        n_prod = bucket[first_obs].shape[1]
        grid = (f"{self.conditions.n_temps}T"
                if self.conditions.is_canonical
                else f"{self.conditions.n_temps}T×{self.conditions.n_dmus}Δμ")
        return (
            f"MCResult(sweeps={self.sweeps}, "
            f"n_production={n_prod}, "
            f"grid={grid}, "
            f"chains={self._format_chains()})"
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
    usage is *O(n_bins * n_keys * grid)* regardless of run length.

    Produced by :meth:`EnsembleSGCMC.run_histogram`; resumed by
    :meth:`EnsembleSGCMC.resume_histogram`, which continues from the
    preserved final walker structures and sums the new counts into the
    existing histograms.

    Out-of-range values are clipped into the outermost bins.

    Attributes
    ----------
    counts : dict
        ``counts[(T, dmu)][name][walker]`` -> ``np.ndarray`` shape ``(n_bins,)``
        of ``int64`` bin counts.
    edges : dict
        ``edges[(T, dmu)][name]`` -> ``np.ndarray`` shape ``(n_bins + 1,)``
        of bin edges for that condition.  Bin *i* covers ``[edges[i], edges[i+1])``.
    """

    counts: Dict['GridKey', Dict[str, List[np.ndarray]]]  # {GridKey: {obs: [walker]}}
    edges:  Dict['GridKey', Dict[str, np.ndarray]]        # {GridKey: {obs: edges}}

    acceptance_rates:   Dict['GridKey', np.ndarray]       # {GridKey: ndarray(walkers,)}
    replica_swap_rates: Dict[str, float]
    checkpoint:         Checkpoint
    sweeps:            int

    __digest__ = _attrs_digest

    # Pure transformers applied before binning.  Signature: value -> value.
    transformers:       Dict[str, Callable]                          = Factory(dict)
    expansion:          Dict[str, Optional[List[str]]]              = Factory(dict)

    # ── derived ───────────────────────────────────────────
    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(next(iter(self.counts.values())).keys())

    @property
    def group_names(self) -> Tuple[str, ...]:
        """Parent observable names (before expansion)."""
        if self.expansion:
            return tuple(self.expansion.keys())
        return self.observable_names

    @property
    def conditions(self) -> Conditions:
        return self.checkpoint.conditions

    @property
    def walkers(self) -> int:
        return self.checkpoint.walkers

    def _condition_key(self, T, dmu) -> 'GridKey':
        return self.conditions.key(T, dmu)

    def _expand_keys(self, name: str) -> List[str]:
        """Return the expanded chain keys for a parent observable name."""
        if self.expansion:
            if name in self.expansion:
                keys = self.expansion[name]
                return [name] if keys is None else keys
        first_cond = next(iter(self.counts.values()))
        if name in first_cond:
            return [name]
        raise KeyError(
            f"Unknown observable '{name}'. "
            f"Available groups: {self.group_names}"
        )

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

    def get_group(
        self,
        name: str,
        **kwargs,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Retrieve all expanded histograms for a parent observable.

        Parameters
        ----------
        name   : Parent observable name (before expansion).
        **kwargs : Forwarded to :meth:`get` (T, dmu, walker).

        Returns
        -------
        dict mapping expanded key -> (bin_centers, counts).
        """
        return {k: self.get(k, **kwargs) for k in self._expand_keys(name)}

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
        canonical = self.conditions.is_canonical
        grid = (f"{self.conditions.n_temps} T × {self.walkers} walkers"
                if canonical else
                f"{self.conditions.n_temps} T × {self.conditions.n_dmus} Δμ "
                f"× {self.walkers} walkers")
        lines = [
            "",
            "══════════════════════════════════════════",
            "  Histogram SGCMC — Run Summary",
            "══════════════════════════════════════════",
            f"  Steps / walker : {self.sweeps}",
            f"  Grid           : {grid}",
            f"  Temperatures   : {self.conditions.temperatures.tolist()} K",
        ]
        if not canonical:
            lines.append(
                f"  Δμ values      : {self.conditions.delta_mus.tolist()} eV")
        first_key = next(iter(self.edges))
        for name in self.observable_names:
            n_bins = len(self.edges[first_key][name]) - 1
            mu = self.mean(name)
            sd = self.std(name)
            lines.append(
                f"  {name:16s} : {n_bins} bins, "
                f"mean={mu:.4g}, std={sd:.4g}"
            )
        rates = self.acceptance_rates[self.conditions.key()]
        lines.append(
            f"  Acceptance (T₀,μ₀) : {rates.mean():.2%} "
            f"(range {rates.min():.2%}–{rates.max():.2%})"
        )
        lines.append("══════════════════════════════════════════")
        lines.append("")
        return "\n".join(lines)

    def combine(self, other) -> 'HistogramResult':
        """Merge another result into this histogram.

        Accepts either:

        - ``HistogramResult`` with matching per-condition edges: sums
          the bin counts.
        - ``MCResult``: bins ``other.chains`` through ``self.transformers``
          and ``self.edges``, then sums into ``self.counts``.

        In both cases ``self``'s edges, transformers, and expansion are
        preserved on the returned object.  The two results must cover an
        identical set of grid points; any mismatch is a hard error.
        """
        if isinstance(other, MCResult):
            other_keys = set(other.chains)
        else:
            other_keys = set(other.counts)
        if set(self.counts) != other_keys:
            raise ValueError(
                "combine requires identical grid keys; "
                f"self has {sorted(map(repr, self.counts))}, "
                f"other has {sorted(map(repr, other_keys))}"
            )
        if isinstance(other, MCResult):
            new_counts = self._bin_mcresult(other)
        else:
            new_counts = {
                key: {obs: [np.asarray(other.counts[key][obs][w])
                            for w in range(self.walkers)]
                      for obs in obs_dict}
                for key, obs_dict in self.counts.items()
            }
        combined = {
            key: {obs: [np.asarray(self.counts[key][obs][w])
                        + new_counts[key][obs][w]
                        for w in range(self.walkers)]
                  for obs in obs_dict}
            for key, obs_dict in self.counts.items()
        }
        return HistogramResult(
            counts=combined,
            edges=self.edges,
            transformers=self.transformers,
            expansion=self.expansion,
            **_combine_stats(self, other),
        )

    def _bin_mcresult(self, mc: 'MCResult'):
        """Bin *mc*'s chains through self.transformers into self.edges.

        Validates that *mc*'s observables, conditions, and walker count
        are compatible with self.  Returns a fresh
        ``{GridKey: {exp_k: [ndarray, ...]}}`` counts dict.
        """
        missing = set(self.observable_names) - set(mc.observable_names)
        if missing:
            raise ValueError(
                f"MCResult missing observable chains required by histogram: "
                f"{sorted(missing)}"
            )
        if mc.walkers != self.walkers:
            raise ValueError(
                f"walkers mismatch: histogram has {self.walkers}, "
                f"MCResult has {mc.walkers}"
            )
        if set(self.edges) != set(mc.chains):
            raise ValueError(
                f"condition grid mismatch: histogram has "
                f"{sorted(map(repr, self.edges))}; MCResult has "
                f"{sorted(map(repr, mc.chains))}"
            )
        chain_shapes, comp_map = mc._bin_probe_shapes()
        return _fill_histogram_counts(
            chains=mc.chains,
            edges=self.edges,
            comp_map=comp_map,
            chain_shapes=chain_shapes,
            transformers=self.transformers,
            walkers=mc.walkers,
            keys=mc.conditions.grid_keys(),
        )

    def drop(self, name: str) -> 'HistogramResult':
        """Return a new HistogramResult without observable *name*."""
        expansion = {}
        for parent, keys in self.expansion.items():
            if parent == name:
                continue
            if keys is not None and name in keys:
                remaining = [k for k in keys if k != name]
                expansion[parent] = remaining if remaining else None
            else:
                expansion[parent] = keys
        return HistogramResult(
            counts={key: {k: v for k, v in obs.items() if k != name}
                    for key, obs in self.counts.items()},
            edges={key: {k: v for k, v in obs.items() if k != name}
                   for key, obs in self.edges.items()},
            acceptance_rates=self.acceptance_rates,
            replica_swap_rates=self.replica_swap_rates,
            checkpoint=self.checkpoint,
            sweeps=self.sweeps,
            transformers={k: v for k, v in self.transformers.items()
                          if k != name},
            expansion=expansion,
        )

    def _format_chains(self) -> str:
        """Compact observable summary: group names with counts for expanded ones."""
        if not self.expansion:
            return str(self.observable_names)
        parts = []
        for name, keys in self.expansion.items():
            if keys is None:
                parts.append(name)
            else:
                parts.append(f"{name}[{len(keys)}]")
        return '(' + ', '.join(parts) + ')'

    def __repr__(self) -> str:
        first_key = next(iter(self.edges))
        first_obs = self.observable_names[0] if self.observable_names else '?'
        n_bins = len(self.edges[first_key].get(first_obs, [None, None])) - 1
        grid = (f"{self.conditions.n_temps}T"
                if self.conditions.is_canonical
                else f"{self.conditions.n_temps}T×{self.conditions.n_dmus}Δμ")
        return (
            f"HistogramResult(sweeps={self.sweeps}, "
            f"n_bins≈{n_bins}, "
            f"grid={grid}, "
            f"observables={self._format_chains()})"
        )
