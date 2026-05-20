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
        unknown = set(self.transformers) - set(self.observables)
        if unknown:
            raise ValueError(
                f"transformers reference unknown observables: {sorted(unknown)}. "
                f"Keys must be parent observable names; "
                f"known: {sorted(self.observables)}"
            )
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
                cond_init = self.initial_states.get(key, {})
                self.transformer_states[key] = {
                    obs_name: cond_init.get(obs_name)
                    for obs_name in self.observables
                }

    def _bin_scalar(self, key, chain_key, v, w):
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
            tr = self.transformers.get(obs_name)
            if tr is not None:
                val, cond_states[obs_name] = tr(val, cond_states[obs_name])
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
            transformer_states=self.transformer_states,
            **kwargs,
        )
