"""Mutable accumulator classes for MC sampling loops."""
from __future__ import annotations

import numpy as np
from attrs import define, field
from typing import Any, Dict

from potts._results import MCResult, HistogramResult, GridKey


def _grid_key(temps, delta_mus, t, d, canonical) -> GridKey:
    """Build the :class:`GridKey` for grid slot ``(t, d)``.

    Canonical runs carry only ``temperature``; the μ axis is absent.
    """
    if canonical:
        return GridKey.of(temperature=float(temps[t]))
    return GridKey.of(temperature=float(temps[t]),
                      delta_mu=float(delta_mus[d]))


@define
class _MCAccumulator:
    """Collects production samples into ``{GridKey: {obs: ndarray}}``.

    Each per-(key, obs) array is preallocated to its final shape
    ``(walkers, sweeps, *value_shape)`` and written in place by sample
    index — no per-sample Python-list growth.
    """
    observables: dict
    expansion:   dict
    chain_keys:  list
    temps:       np.ndarray
    delta_mus:   np.ndarray
    n_w:         int
    sweeps:      int
    canonical:   bool = False
    _data:       dict = field(init=False)

    def __attrs_post_init__(self):
        self._data = {
            _grid_key(self.temps, self.delta_mus, t, d, self.canonical): {}
            for t in range(len(self.temps))
            for d in range(len(self.delta_mus))
        }

    def _key(self, t, d) -> GridKey:
        return _grid_key(self.temps, self.delta_mus, t, d, self.canonical)

    def record(self, t, d, w, E, struct, sample_idx):
        """Compute observables on *struct* and store them."""
        values = {
            obs_name: (E if obs_name == 'energy' else fn(struct))
            for obs_name, fn in self.observables.items()
        }
        self.record_values(t, d, w, values, sample_idx)

    def record_values(self, t, d, w, values, sample_idx):
        """Store a pre-computed mapping ``{observable: value}``.

        Used by the parallel run loop, where observables are evaluated
        in the worker process while the live calculator is still
        attached.
        """
        bucket = self._data[self._key(t, d)]
        for obs_name, val in values.items():
            exp = self.expansion[obs_name]
            if exp is None:
                self._store(bucket, obs_name, w, sample_idx, val)
            else:
                for k in exp:
                    self._store(bucket, k, w, sample_idx, val[k])

    def _store(self, bucket, key, w, sample_idx, val):
        arr = bucket.get(key)
        if arr is None:
            sample = np.asarray(val)
            arr = np.empty((self.n_w, self.sweeps) + sample.shape,
                           dtype=sample.dtype)
            bucket[key] = arr
        arr[w, sample_idx] = val

    def build(self, **kwargs) -> 'MCResult':
        return MCResult(chains=self._data, **kwargs)


@define
class _HistogramAccumulator:
    observables:    dict
    expansion:      dict
    chain_keys:     list
    temps:          np.ndarray
    delta_mus:      np.ndarray
    n_w:            int
    sweeps:         int
    edges:          dict
    transformers:   dict
    canonical:      bool          = False
    counts:         dict          = field(init=False)

    def __attrs_post_init__(self):
        unknown = set(self.transformers) - set(self.observables)
        if unknown:
            raise ValueError(
                f"transformers reference unknown observables: {sorted(unknown)}. "
                f"Keys must be parent observable names; "
                f"known: {sorted(self.observables)}"
            )
        self.counts = {}
        for t in range(len(self.temps)):
            for d in range(len(self.delta_mus)):
                key = self._key(t, d)
                cond_edges = self.edges[key]
                self.counts[key] = {
                    k: [np.zeros(len(cond_edges[k]) - 1, dtype=np.int64)
                        for _ in range(self.n_w)]
                    for k in cond_edges
                }

    def _key(self, t, d) -> GridKey:
        return _grid_key(self.temps, self.delta_mus, t, d, self.canonical)

    def _bin_scalar(self, key, chain_key, v, w):
        e = self.edges[key][chain_key]
        idx = int(np.clip(
            np.searchsorted(e, v, side='right') - 1,
            0, len(e) - 2,
        ))
        self.counts[key][chain_key][w][idx] += 1

    def record(self, t, d, w, E, struct, sample_idx=None):
        """Compute observables on *struct* and bin them."""
        values = {
            obs_name: (E if obs_name == 'energy' else fn(struct))
            for obs_name, fn in self.observables.items()
        }
        self.record_values(t, d, w, values, sample_idx)

    def record_values(self, t, d, w, values, sample_idx=None):
        """Bin a pre-computed mapping ``{observable: value}``.

        *sample_idx* is accepted for signature parity with
        :class:`_MCAccumulator` but unused: histograms bin on the fly.
        """
        key = self._key(t, d)
        cond_edges = self.edges[key]
        for obs_name, val in values.items():
            tr = self.transformers.get(obs_name)
            if tr is not None:
                val = tr(val)
            exp = self.expansion[obs_name]
            if exp is None:
                if obs_name in cond_edges:
                    self._bin_scalar(key, obs_name, val, w)
            else:
                for k in exp:
                    if k in cond_edges:
                        self._bin_scalar(key, k, val[k], w)

    def build(self, **kwargs) -> 'HistogramResult':
        return HistogramResult(
            counts=self.counts, edges=self.edges,
            transformers=self.transformers,
            **kwargs,
        )
