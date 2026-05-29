"""Targeted tests to fill coverage gaps in src/potts.

These tests intentionally exercise narrow code paths missed by the
broader unit/integration suites.
"""
from __future__ import annotations

import numpy as np
import pytest

from potts import (
    MCResult, HistogramResult, Conditions, Checkpoint, SnoopResult,
    _HistogramAccumulator,
)
from potts._results import MCResult as _MC, HistogramResult as _HR


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

def _cond(n_temps=1, n_dmus=1):
    temps = np.linspace(300.0, 300.0 * n_temps, n_temps)
    dmus = np.linspace(-0.1, 0.1, n_dmus) if n_dmus > 1 else np.zeros(1)
    comps = np.full((n_temps, n_dmus), 0.5)
    return Conditions(temps, dmus, comps, np.array(['Au', 'Pt']))


def _ckpt(n_temps=1, n_dmus=1, walkers=2):
    cond = _cond(n_temps, n_dmus)
    structs = [[[None] * walkers for _ in range(n_dmus)]
               for _ in range(n_temps)]
    return Checkpoint(cond, structs)


def _grid_chains(cond, obs_specs, walkers, n_samples, rng):
    """Build grid-major chains {GridKey: {name: ndarray(nW, nS, *shape)}}.

    *obs_specs* maps name -> callable(rng, size) producing one grid point's
    array of shape (walkers, n_samples, *trailing).
    """
    chains = {}
    for key in cond.grid_keys():
        chains[key] = {name: fn(rng, (walkers, n_samples))
                       for name, fn in obs_specs.items()}
    return chains


def _grid_rates(cond, walkers, value=0.5):
    return {key: np.full(walkers, value) for key in cond.grid_keys()}


def _make_mc(n_temps=1, n_dmus=1, walkers=2, n_samples=20, seed=0,
             expansion=None):
    rng = np.random.default_rng(seed)
    cond = _cond(n_temps, n_dmus)
    chains = {}
    for key in cond.grid_keys():
        chains[key] = {
            'energy': rng.normal(size=(walkers, n_samples)),
            'n_Au': rng.integers(0, 10, size=(walkers, n_samples)).astype(float),
        }
    kwargs = dict(
        chains=chains,
        acceptance_rates=_grid_rates(cond, walkers),
        replica_swap_rates={'T': 0.6, 'dmu': 0.4},
        checkpoint=_ckpt(n_temps, n_dmus, walkers),
        sweeps=n_samples,
    )
    if expansion is not None:
        kwargs['expansion'] = expansion
    return MCResult(**kwargs)


def _single_chains(obs_dict, cond=None):
    """Wrap {name: ndarray(nW, nS, ...)} into grid-major form for the
    single grid point of *cond* (default 1x1)."""
    cond = cond or _cond()
    key = cond.grid_keys()[0]
    return {key: {name: np.asarray(v) for name, v in obs_dict.items()}}


# ═══════════════════════════════════════════════════════════════
# MCResult: expansion-aware paths
# ═══════════════════════════════════════════════════════════════

class TestMCResultExpansion:
    def test_group_names_with_expansion(self):
        r = _make_mc(expansion={'energy': None, 'n_Au': None})
        assert set(r.group_names) == {'energy', 'n_Au'}

    def test_expand_keys_parent_with_children(self):
        # Synthesize an expanded observable: parent 'comp' -> ['n_Au']
        rng = np.random.default_rng(0)
        chains = _single_chains({
            'energy': rng.normal(size=(2, 10)),
            'n_Au':   rng.normal(size=(2, 10)),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None, 'comp': ['n_Au']},
        )
        # _expand_keys via samples()
        out = r.samples('comp')
        assert out.shape == (2 * 10,)

    def test_expand_keys_unknown_raises(self):
        r = _make_mc(expansion={'energy': None})
        with pytest.raises(KeyError, match='bogus'):
            r.get_group('bogus')

    def test_get_group_returns_dict(self):
        r = _make_mc(expansion={'energy': None, 'n_Au': None})
        out = r.get_group('energy')
        assert set(out.keys()) == {'energy'}

    def test_samples_multi_component(self):
        rng = np.random.default_rng(0)
        obs = {f'd_{i}': rng.normal(size=(2, 10)) for i in range(3)}
        obs['energy'] = rng.normal(size=(2, 10))
        chains = _single_chains(obs)
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None,
                       'descriptors': ['d_0', 'd_1', 'd_2']},
        )
        s = r.samples('descriptors')
        assert s.shape == (2 * 10, 3)

    def test_format_chains_with_expansion(self):
        r = _make_mc(expansion={'energy': None, 'comp': ['n_Au']})
        rep = repr(r)
        assert 'comp[1]' in rep and 'energy' in rep

    def test_group_names_without_expansion(self):
        r = _make_mc()  # expansion = {} → falls through to observable_names
        names = r.group_names
        assert set(names) == {'energy', 'n_Au'}

    def test_samples_without_expansion(self):
        # _expand_keys with self.expansion={} falls through to chains.
        r = _make_mc(walkers=2, n_samples=10)
        s = r.samples('energy')
        assert s.shape == (20,)


# ═══════════════════════════════════════════════════════════════
# MCResult.drop with expansion
# ═══════════════════════════════════════════════════════════════

class TestMCResultDropExpansion:
    def test_drop_parent_removes_entry(self):
        rng = np.random.default_rng(0)
        chains = _single_chains({
            'energy': rng.normal(size=(2, 10)),
            'd_0':    rng.normal(size=(2, 10)),
            'd_1':    rng.normal(size=(2, 10)),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None, 'descriptors': ['d_0', 'd_1']},
        )
        r2 = r.drop('descriptors')
        assert 'descriptors' not in r2.expansion

    def test_drop_expanded_child_shrinks_list(self):
        rng = np.random.default_rng(0)
        chains = _single_chains({
            'energy': rng.normal(size=(2, 10)),
            'd_0':    rng.normal(size=(2, 10)),
            'd_1':    rng.normal(size=(2, 10)),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None, 'descriptors': ['d_0', 'd_1']},
        )
        r2 = r.drop('d_0')
        assert r2.expansion['descriptors'] == ['d_1']

    def test_drop_last_expanded_child_replaces_with_none(self):
        rng = np.random.default_rng(0)
        chains = _single_chains({
            'energy': rng.normal(size=(2, 10)),
            'd_0':    rng.normal(size=(2, 10)),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None, 'descriptors': ['d_0']},
        )
        r2 = r.drop('d_0')
        assert r2.expansion['descriptors'] is None


# ═══════════════════════════════════════════════════════════════
# MCResult.summary autocorr exception path
# ═══════════════════════════════════════════════════════════════

class TestSummaryAutocorrException:
    def test_summary_swallows_autocorr_error_no_energy(self):
        # autocorrelation_time defaults to name='energy'; if absent,
        # KeyError propagates inside summary() and is caught.
        rng = np.random.default_rng(0)
        chains = _single_chains({'temperature_obs': rng.normal(size=(2, 20))})
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=20,
        )
        s = r.summary()
        assert isinstance(s, str)

    def test_summary_swallows_autocorr_error(self):
        # n_samples=1 makes autocorrelation_time return nan and
        # nansum/nanmean still produce values, but with very short
        # chains the integrated_autocorr path may degenerate. Provide
        # n_samples large enough not to error but with constant chain
        # so std=0 → effective_sample_size returns NaN safely.
        # Force exception: provide chain with NaN values that crash.
        rng = np.random.default_rng(0)
        chains = _single_chains({
            'energy': np.full((2, 5), np.nan),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=5,
        )
        s = r.summary()
        # Must not raise.
        assert isinstance(s, str)


# ═══════════════════════════════════════════════════════════════
# MCResult.bin with non-scalar (vector) transformer
# ═══════════════════════════════════════════════════════════════

class TestBinVectorTransformer:
    def test_bin_vector_with_transformer(self):
        rng = np.random.default_rng(0)
        # vector chain shape per walker (2, 10, 3)
        chains = _single_chains({
            'descriptors': rng.normal(size=(2, 10, 3)),
            'energy':      rng.normal(size=(2, 10)),
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=_grid_rates(_cond(), 2),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=10,
            expansion={'energy': None,
                       'descriptors': ['descriptors_0',
                                       'descriptors_1',
                                       'descriptors_2']},
        )
        # stateless transformer: negates every component
        h = r.bin(8, transformers={'descriptors': lambda v: -v})
        # total counts per walker per component == 10 samples
        for key, obs in h.counts.items():
            for k in ('descriptors_0', 'descriptors_1', 'descriptors_2'):
                for w in range(2):
                    assert obs[k][w].sum() == 10


# ═══════════════════════════════════════════════════════════════
# MCResult.__setstate__ tuple format (attrs slotted pickling)
# ═══════════════════════════════════════════════════════════════

class TestSetStateTuple:
    def test_setstate_with_tuple_input(self):
        r = _make_mc()
        import attrs
        names = [a.name for a in attrs.fields(MCResult)]
        state = tuple(getattr(r, n) for n in names)

        # Create a blank instance bypassing __init__, then call __setstate__.
        new = MCResult.__new__(MCResult)
        new.__setstate__(state)
        assert new.sweeps == r.sweeps
        assert 'energy' in new.observable_names


# ═══════════════════════════════════════════════════════════════
# HistogramResult expansion paths
# ═══════════════════════════════════════════════════════════════

def _make_hist(n_temps=1, n_dmus=1, walkers=2, n_bins=8, expansion=None):
    cond = _cond(n_temps, n_dmus)
    keys = cond.grid_keys()
    edges = {k: {'energy': np.linspace(-1, 1, n_bins + 1),
                 'n_Au':   np.linspace(0, 10, n_bins + 1)} for k in keys}
    counts = {k: {'energy': [np.ones(n_bins, dtype=np.int64) for _ in range(walkers)],
                  'n_Au':   [np.ones(n_bins, dtype=np.int64) for _ in range(walkers)]}
              for k in keys}
    kwargs = dict(
        counts=counts, edges=edges,
        acceptance_rates={k: np.full(walkers, 0.5) for k in keys},
        replica_swap_rates={'T': 0.0, 'dmu': 0.0},
        checkpoint=_ckpt(n_temps, n_dmus, walkers),
        sweeps=n_bins,
        transformers={},
    )
    if expansion is not None:
        kwargs['expansion'] = expansion
    return HistogramResult(**kwargs)


class TestHistogramExpansion:
    def test_group_names_uses_expansion(self):
        h = _make_hist(expansion={'energy': None,
                                  'comp': ['n_Au']})
        assert set(h.group_names) == {'energy', 'comp'}

    def test_get_group_returns_dict(self):
        h = _make_hist(expansion={'energy': None,
                                  'comp': ['n_Au']})
        out = h.get_group('comp')
        assert set(out.keys()) == {'n_Au'}

    def test_expand_keys_unknown_raises(self):
        h = _make_hist(expansion={'energy': None})
        with pytest.raises(KeyError, match='bogus'):
            h.get_group('bogus')

    def test_expand_keys_scalar_without_expansion(self):
        h = _make_hist()  # no expansion
        out = h.get_group('energy')
        assert 'energy' in out

    def test_format_chains_with_expansion_repr(self):
        h = _make_hist(expansion={'energy': None,
                                  'comp': ['n_Au']})
        r = repr(h)
        assert 'comp[1]' in r and 'energy' in r

    def test_group_names_without_expansion(self):
        # No expansion → falls through to observable_names (covers :865).
        h = _make_hist()
        names = h.group_names
        assert set(names) == {'energy', 'n_Au'}


class TestHistogramDropExpansion:
    def test_drop_parent_entry(self):
        h = _make_hist(expansion={'energy': None,
                                  'comp': ['n_Au']})
        h2 = h.drop('comp')
        assert 'comp' not in h2.expansion

    def test_drop_expanded_child_shrinks(self):
        # build a histogram with 2 expanded children to shrink
        n_bins = 4
        keys = [(300.0, 0.0)]
        edges = {k: {f'd_{i}': np.linspace(-1, 1, n_bins + 1) for i in range(2)}
                 | {'energy': np.linspace(-1, 1, n_bins + 1)} for k in keys}
        counts = {k: {f'd_{i}': [np.ones(n_bins, dtype=np.int64) for _ in range(2)]
                      for i in range(2)}
                  | {'energy': [np.ones(n_bins, dtype=np.int64) for _ in range(2)]}
                  for k in keys}
        h = HistogramResult(
            counts=counts, edges=edges,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=4,
            transformers={},
            expansion={'energy': None,
                       'desc': ['d_0', 'd_1']},
        )
        h2 = h.drop('d_0')
        assert h2.expansion['desc'] == ['d_1']

    def test_drop_last_expanded_child_replaces_with_none(self):
        n_bins = 4
        keys = [(300.0, 0.0)]
        edges = {k: {'d_0': np.linspace(-1, 1, n_bins + 1),
                     'energy': np.linspace(-1, 1, n_bins + 1)} for k in keys}
        counts = {k: {'d_0': [np.ones(n_bins, dtype=np.int64) for _ in range(2)],
                      'energy': [np.ones(n_bins, dtype=np.int64) for _ in range(2)]}
                  for k in keys}
        h = HistogramResult(
            counts=counts, edges=edges,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_ckpt(),
            sweeps=4,
            transformers={},
            expansion={'energy': None, 'desc': ['d_0']},
        )
        h2 = h.drop('d_0')
        assert h2.expansion['desc'] is None


# ═══════════════════════════════════════════════════════════════
# _integrated_autocorr fallback branch (taus never satisfies window)
# ═══════════════════════════════════════════════════════════════

class TestAutocorrFallback:
    def test_returns_last_tau_when_no_window(self):
        from potts._util import _integrated_autocorr
        # Highly autocorrelated short sequence (linear trend): the
        # windowed condition `M >= c * taus[M]` never triggers within
        # the loop, exercising the fallback `return taus[-1]`.
        # A short, strictly-positive monotone sequence whose τs stay
        # ≥ 0; with c=inf the window condition `M >= inf*τ[M]` is
        # never satisfied, so the function returns the fallback
        # `τ[-1]`.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tau = _integrated_autocorr(
                np.array([1.0, 1.0001, 1.0002, 1.0003]),
                c=float('inf'),
            )
        assert np.isfinite(tau)


# ═══════════════════════════════════════════════════════════════
# _HistogramAccumulator branch coverage:
#   - scalar obs not in cond_edges
#   - expanded obs key not in cond_edges
# ═══════════════════════════════════════════════════════════════

class TestSamplerInternals:
    """Targeted tests for sampler branches not exercised by integration tests."""

    def test_compute_log_accept_zero_delta_returns_zero(self):
        """delta == 0 → early return 0.0 (covers _samplers.py:397)."""
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from potts import Semigrand
        from collections import Counter

        atoms = bulk('Au', cubic=True).repeat((2, 2, 2))
        atoms.calc = EMT()
        sgc = Semigrand(base=atoms, elements=['Au', 'Cu'], walkers=1)
        counts_before = Counter({'Au': 30, 'Cu': 2})
        # identical counts, identical energy → delta = 0
        out = sgc._compute_log_accept(
            energy_before=1.0, energy_after=1.0,
            counts_before=counts_before, counts_after=counts_before,
            beta=1.0, dmu=0.5,
        )
        assert out == 0.0

    def test_canonical_guess_composition_returns_none(self):
        """Canonical._guess_composition always returns None (covers :819)."""
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from potts import Canonical
        atoms = bulk('Au', cubic=True).repeat((1, 1, 1))
        atoms.calc = EMT()
        cmc = Canonical(base=atoms, elements=['Au', 'Cu'], walkers=1,
                          composition=0.5)
        assert cmc._guess_composition(300.0, 0.0) is None

    def test_worker_init_caps_threads(self):
        """Directly invoke the loky worker init hook."""
        from potts._samplers import _worker_init
        _worker_init(1, None)  # should not raise

    def test_make_executor_returns_none_when_serial(self):
        from potts._samplers import Ensemble
        assert Ensemble._make_executor(1, None) is None

    def test_make_executor_builds_pool_when_parallel(self):
        from potts._samplers import Ensemble
        ex = Ensemble._make_executor(2, None)
        assert ex is not None
        # don't actually submit work here — just builds the executor
        # to cover _make_executor body (lines 572-575).

    def test_parallel_executor_path(self):
        """Run a minimal Semigrand with workers=2 to hit executor.submit
        + as_completed in _mc_sweep (covers :472-483).
        """
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from potts import Semigrand

        atoms = bulk('Au', cubic=True).repeat((1, 1, 1))
        atoms.calc = EMT()
        sgc = Semigrand(base=atoms, elements=['Au', 'Cu'], walkers=2,
                    burn_in=0, sweep_size=1, seed=0)
        # 1 step is enough to enter the parallel branch
        r = sgc.run(temperatures=300, delta_mu=0.5,
                    sweeps=1, progress=False, workers=2)
        assert r.sweeps == 1

    def test_histogram_factory_per_condition(self):
        """Pass a per-condition bin spec (keyed by (T, dmu)) to cover
        the _per_condition branch in _histogram_factory (samplers:331)."""
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from potts import Semigrand

        atoms = bulk('Au', cubic=True).repeat((1, 1, 1))
        atoms.calc = EMT()
        sgc = Semigrand(base=atoms, elements=['Au', 'Cu'], walkers=1,
                    burn_in=0, sweep_size=1, seed=0)
        # per-condition bin spec
        bin_spec = {
            (300.0, 0.5): {'energy': np.linspace(-100, 100, 8)},
        }
        h = sgc.run_histogram(temperatures=300, delta_mu=0.5,
                              bin_spec=bin_spec, sweeps=2, progress=False)
        from potts import GridKey
        assert GridKey.of(temperature=300.0, delta_mu=0.5) in h.counts


class TestSnoopMinimize:
    def test_snoop_with_minimize(self):
        """snoop(minimize='full') hits the relaxation branch (snoop.py:71)."""
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from potts import snoop

        atoms = bulk('Au', cubic=True).repeat((1, 1, 1))
        atoms.calc = EMT()
        result = snoop(base=atoms, elements=['Au', 'Cu'],
                       temperature=300.0, n=3,
                       minimize='volume', min_fmax=0.1, min_steps=5)
        assert result.delta_mus.shape == (3,)


class TestHistogramAccumulatorBranches:
    def test_record_skips_obs_not_in_edges_scalar(self):
        from potts import GridKey
        temps = np.array([300.0])
        dmus = np.zeros(1)
        key = GridKey.of(temperature=300.0, delta_mu=0.0)
        # Only edges for 'energy'; 'extra' should be skipped silently.
        edges = {key: {
            'energy': np.linspace(-1, 1, 5),
        }}
        observables = {'energy': None, 'extra': lambda atoms: 1.0}
        expansion = {'energy': None, 'extra': None}
        chain_keys = ['energy', 'extra']
        acc = _HistogramAccumulator(
            observables=observables, expansion=expansion, chain_keys=chain_keys,
            temps=temps, delta_mus=dmus, n_w=1, sweeps=1, edges=edges,
            transformers={},
        )
        # Call record with a dummy struct; obs 'extra' returns 1.0,
        # is scalar with expansion=None, and not in cond_edges → skip
        # (covers branch 97->93).
        acc.record(0, 0, 0, 0.0, struct=None)
        assert 'extra' not in acc.counts[key]

    def test_record_skips_expanded_key_not_in_edges(self):
        from potts import GridKey
        temps = np.array([300.0])
        dmus = np.zeros(1)
        key = GridKey.of(temperature=300.0, delta_mu=0.0)
        # Edges only for 'd_0'; 'd_1' missing.
        edges = {key: {
            'd_0': np.linspace(-1, 1, 5),
        }}
        # Expanded observable returns dict with both keys.
        observables = {'desc': lambda atoms: {'d_0': 0.0, 'd_1': 1.0}}
        expansion = {'desc': ['d_0', 'd_1']}
        chain_keys = ['d_0', 'd_1']
        acc = _HistogramAccumulator(
            observables=observables, expansion=expansion, chain_keys=chain_keys,
            temps=temps, delta_mus=dmus, n_w=1, sweeps=1, edges=edges,
            transformers={},
        )
        acc.record(0, 0, 0, 0.0, struct=None)
        # branch 101->100 hit: 'd_1' skipped because not in edges.
        assert 'd_1' not in acc.counts[key]
        assert 'd_0' in acc.counts[key]
