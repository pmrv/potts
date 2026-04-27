"""Mutable accumulator classes for MC sampling loops."""
from __future__ import annotations

import numpy as np
from attrs import define, field, Factory
from typing import Any, Dict

from sgc._results import MCResult, HistogramResult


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
