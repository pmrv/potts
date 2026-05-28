"""Unit tests for sgc internals — no simulations, no external calculators."""
import pickle
import numpy as np
import pytest
from collections import Counter

from sgc import (
    GridKey, MCResult, HistogramResult, Conditions, Checkpoint,
    _run_walker, _integrated_autocorr, _tau_stride,
    _normalise_edges, _condition_key, _combine_stats,
    _MCAccumulator, _HistogramAccumulator,
)


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

def _conditions(n_temps=1, n_dmus=1):
    temps = np.linspace(300, 300 * n_temps, n_temps)
    dmus = np.linspace(-0.1, 0.1, n_dmus) if n_dmus > 1 else np.zeros(1)
    comps = np.full((n_temps, n_dmus), 0.5)
    return Conditions(temps, dmus, comps, np.array(['Au', 'Pt']))


def _checkpoint(n_temps=1, n_dmus=1, walkers=2):
    cond = _conditions(n_temps, n_dmus)
    structs = [[[None for _ in range(walkers)]
                for _ in range(n_dmus)]
               for _ in range(n_temps)]
    return Checkpoint(cond, structs)


def _flat_chains(obs_dict, walkers=2):
    """Build flat chains {name: ndarray(1,1,nW,nS)} from {name: [[w0], [w1]]}."""
    result = {}
    for name, walker_lists in obs_dict.items():
        arr = np.array(walker_lists)  # (nW, nS)
        result[name] = arr[np.newaxis, np.newaxis]  # (1, 1, nW, nS)
    return result


def _mcresult(n_temps=1, n_dmus=1, walkers=2, n_samples=20, seed=0):
    """Synthetic MCResult with random energy chains."""
    rng = np.random.default_rng(seed)
    chains = {
        'energy': rng.normal(size=(n_temps, n_dmus, walkers, n_samples)),
        'n_Au':   rng.integers(0, 10, size=(n_temps, n_dmus, walkers, n_samples)).astype(float),
    }
    return MCResult(
        chains=chains,
        acceptance_rates=np.full((n_temps, n_dmus, walkers), 0.5),
        replica_swap_rates={'T': 0.6, 'dmu': 0.4},
        checkpoint=_checkpoint(n_temps, n_dmus, walkers),
        sweeps=n_samples,
    )


# ═══════════════════════════════════════════════════════════════
# GridKey
# ═══════════════════════════════════════════════════════════════

class TestGridKey:
    def test_order_independent_eq_and_hash(self):
        a = GridKey.of(temperature=300.0, delta_mu=0.5)
        b = GridKey.of(delta_mu=0.5, temperature=300.0)
        assert a == b
        assert hash(a) == hash(b)
        assert {a: 1}[b] == 1

    def test_accessors(self):
        k = GridKey.of(temperature=300.0, delta_mu=0.5)
        assert k.temperature == 300.0
        assert k.delta_mu == 0.5
        assert k['delta_mu'] == 0.5
        assert 'delta_mu' in k

    def test_canonical_has_no_mu(self):
        k = GridKey.of(temperature=300.0)
        assert k.delta_mu is None
        assert 'delta_mu' not in k
        assert k != GridKey.of(temperature=300.0, delta_mu=0.0)

    def test_int_float_coercion(self):
        assert GridKey.of(temperature=300) == GridKey.of(temperature=300.0)

    def test_conditions_grid_keys(self):
        c = _conditions(2, 2)
        keys = c.grid_keys()
        assert len(keys) == 4
        assert keys[0] == c.key(T=c.temperatures[0], dmu=c.delta_mus[0])

    def test_conditions_canonical_keys(self):
        c = Conditions([300.0, 500.0], [], np.full((2, 0), np.nan), ['Au', 'Pt'])
        assert c.is_canonical
        keys = c.grid_keys()
        assert keys == [GridKey.of(temperature=300.0),
                        GridKey.of(temperature=500.0)]
        assert c.key(T=300.0).delta_mu is None


# ═══════════════════════════════════════════════════════════════
# Conditions / Checkpoint
# ═══════════════════════════════════════════════════════════════

class TestConditions:
    def test_shapes(self):
        c = _conditions(3, 2)
        assert c.n_temps == 3
        assert c.n_dmus == 2
        assert c.temperatures.shape == (3,)
        assert c.delta_mus.shape == (2,)

    def test_coerces_to_float(self):
        c = Conditions([300, 600], [0], [[0.5], [0.5]], ['Au', 'Pt'])
        assert c.temperatures.dtype == float


class TestCheckpoint:
    def test_walkers(self):
        cp = _checkpoint(2, 3, 4)
        assert cp.walkers == 4

    def test_repr(self):
        r = repr(_checkpoint(2, 3, 4))
        assert '2T' in r and '3Δμ' in r and '4w' in r


# ═══════════════════════════════════════════════════════════════
# MCResult
# ═══════════════════════════════════════════════════════════════

class TestMCResult:
    def test_observable_names(self):
        r = _mcresult()
        assert 'energy' in r.observable_names
        assert 'n_Au' in r.observable_names

    def test_get_shape(self):
        r = _mcresult(walkers=3, n_samples=15)
        E = r.get('energy')
        assert E.shape == (3 * 15,)  # flat

    def test_get_per_walker(self):
        r = _mcresult(walkers=3, n_samples=15)
        E = r.get('energy', flat=False)
        assert E.shape == (3, 15)

    def test_get_specific_walker(self):
        r = _mcresult(walkers=3, n_samples=15)
        E = r.get('energy', walker=1)
        assert E.shape == (15,)

    def test_get_unknown_raises(self):
        r = _mcresult()
        with pytest.raises(KeyError, match='bogus'):
            r.get('bogus')

    def test_get_specific_condition(self):
        r = _mcresult(n_temps=2, n_dmus=2)
        T = r.conditions.temperatures[1]
        dmu = r.conditions.delta_mus[1]
        E = r.get('energy', T=T, dmu=dmu)
        # verify we got the right condition's data
        expect = r.chains['energy'][1, 1].reshape(-1)
        np.testing.assert_array_equal(E, expect)

    def test_combine(self):
        a = _mcresult(n_samples=10, seed=0)
        b = _mcresult(n_samples=5, seed=1)
        c = a.combine(b)
        assert c.sweeps == 15
        E = c.get('energy')
        assert len(E) == 2 * 15  # 2 walkers × 15 samples

    def test_combine_data_integrity(self):
        a = _mcresult(n_samples=10, seed=0)
        b = _mcresult(n_samples=10, seed=1)
        c = a.combine(b)
        # per-walker chains are concatenated along step axis
        for w in range(2):
            expect = np.concatenate([a.chains['energy'][0, 0, w],
                                     b.chains['energy'][0, 0, w]])
            np.testing.assert_array_equal(c.chains['energy'][0, 0, w], expect)

    def test_combine_averages_acceptance(self):
        a = _mcresult(n_samples=10)
        b = _mcresult(n_samples=10)
        c = a.combine(b)
        np.testing.assert_allclose(
            c.acceptance_rates, 0.5 * a.acceptance_rates + 0.5 * b.acceptance_rates)

    def test_drop(self):
        r = _mcresult()
        r2 = r.drop('n_Au')
        assert 'n_Au' not in r2.observable_names
        assert 'energy' in r2.observable_names

    def test_repr(self):
        r = _mcresult()
        assert 'MCResult' in repr(r)

    def test_pickle_round_trip(self):
        r = _mcresult(n_temps=2, n_dmus=2, walkers=3, n_samples=15)
        r2 = pickle.loads(pickle.dumps(r))
        assert r2.sweeps == r.sweeps
        assert r2.observable_names == r.observable_names
        np.testing.assert_array_equal(r2.acceptance_rates, r.acceptance_rates)
        np.testing.assert_array_equal(r2.chains['energy'], r.chains['energy'])

    def test_auto_thin(self):
        r = _mcresult(walkers=2, n_samples=100)
        E_raw = r.get('energy')
        E_thin = r.get('energy', auto_thin=True)
        assert len(E_thin) <= len(E_raw)

    def test_summary(self):
        r = _mcresult()
        s = r.summary()
        assert 'Steps' in s
        assert 'Acceptance' in s


# ═══════════════════════════════════════════════════════════════
# MCResult diagnostics
# ═══════════════════════════════════════════════════════════════

class TestDiagnostics:
    def test_autocorrelation_time_shape(self):
        r = _mcresult(walkers=3, n_samples=50)
        tau = r.autocorrelation_time('energy')
        assert tau.shape == (3,)
        assert np.all(np.isfinite(tau))

    def test_gelman_rubin_near_one_for_iid(self):
        # IID samples from same distribution → R̂ ≈ 1
        r = _mcresult(walkers=4, n_samples=200, seed=42)
        rhat = r.gelman_rubin('energy')
        assert 0.8 < rhat < 1.3

    def test_gelman_rubin_needs_two_walkers(self):
        r = _mcresult(walkers=1)
        with pytest.raises(ValueError):
            r.gelman_rubin()

    def test_effective_sample_size_shape(self):
        r = _mcresult(walkers=3, n_samples=50)
        neff = r.effective_sample_size('energy')
        assert neff.shape == (3,)

    def test_table(self):
        r = _mcresult(n_temps=2, walkers=2, n_samples=10)
        df = r.table(['energy'])
        assert 'temperature' in df.columns
        assert 'energy' in df.columns
        assert len(df) > 0


# ═══════════════════════════════════════════════════════════════
# MCResult.bin → HistogramResult
# ═══════════════════════════════════════════════════════════════

class TestBin:
    def test_bin_produces_per_condition_edges(self):
        r = _mcresult(n_temps=2, n_dmus=2, n_samples=30)
        h = r.bin(10)
        # edges keyed by (T, dmu) tuples
        assert all(isinstance(k, tuple) for k in h.edges)
        assert len(h.edges) == 4  # 2×2

    def test_bin_counts_sum_to_samples(self):
        nw, ns = 2, 30
        r = _mcresult(walkers=nw, n_samples=ns)
        h = r.bin(10)
        key = next(iter(h.counts))
        total = sum(c.sum() for c in h.counts[key]['energy'])
        assert total == nw * ns

    def test_bin_with_explicit_edges(self):
        r = _mcresult(n_samples=30)
        h = r.bin({'energy': np.linspace(-5, 5, 21)})
        key = next(iter(h.edges))
        assert len(h.edges[key]['energy']) == 21

    def test_bin_then_combine(self):
        a = _mcresult(n_samples=20, seed=0)
        b = _mcresult(n_samples=20, seed=1)
        ha = a.bin(10)
        hb = b.bin(ha.edges)  # reuse edges
        hc = ha.combine(hb)
        assert hc.sweeps == 40
        # counts are actually summed
        key = next(iter(ha.counts))
        for w in range(2):
            np.testing.assert_array_equal(
                hc.counts[key]['energy'][w],
                ha.counts[key]['energy'][w] + hb.counts[key]['energy'][w])


# ═══════════════════════════════════════════════════════════════
# HistogramResult
# ═══════════════════════════════════════════════════════════════

class TestHistogramResult:
    @pytest.fixture()
    def hist(self):
        return _mcresult(n_temps=2, n_dmus=2, n_samples=50).bin(15)

    def test_get_returns_centers_and_counts(self, hist):
        centers, counts = hist.get('energy')
        assert len(centers) == 15
        assert len(counts) == 15
        assert counts.sum() > 0

    def test_get_specific_condition(self, hist):
        keys = list(hist.edges.keys())
        assert len(keys) == 4  # 2T × 2dmu
        c1, cnt1 = hist.get('energy', T=keys[0][0], dmu=keys[0][1])
        c2, cnt2 = hist.get('energy', T=keys[-1][0], dmu=keys[-1][1])
        # different conditions can have different edges
        assert len(c1) == 15 and len(c2) == 15

    def test_get_per_walker(self, hist):
        _, cnt_all = hist.get('energy')
        _, cnt_w0 = hist.get('energy', walker=0)
        _, cnt_w1 = hist.get('energy', walker=1)
        np.testing.assert_array_equal(cnt_all, cnt_w0 + cnt_w1)

    def test_mean_finite(self, hist):
        mu = hist.mean('energy')
        assert np.isfinite(mu)

    def test_std_nonneg(self, hist):
        sd = hist.std('energy')
        assert sd >= 0

    def test_drop(self, hist):
        h2 = hist.drop('n_Au')
        assert 'n_Au' not in h2.observable_names
        assert 'energy' in h2.observable_names

    def test_summary(self, hist):
        s = hist.summary()
        assert 'Histogram' in s

    def test_repr(self, hist):
        assert 'HistogramResult' in repr(hist)


# ═══════════════════════════════════════════════════════════════
# _run_walker (free function)
# ═══════════════════════════════════════════════════════════════

class _FakeStruct:
    """Minimal stand-in for an ASE Atoms object."""
    def __init__(self, symbols):
        self.symbols = list(symbols)


class TestRunWalker:
    SYMBOLS = ['Au'] * 4 + ['Pt'] * 4

    def _make_proposal(self, accept_energy):
        """Proposal that always returns a fixed energy."""
        def proposal(struct, rng, elements, minimize, min_fmax, min_steps):
            return struct, accept_energy, Counter(struct.symbols)
        return proposal

    def _cfg(self, proposal_fns):
        from sgc._samplers import _WalkerCfg
        return _WalkerCfg(
            proposal_fns=tuple(proposal_fns),
            elements=np.array(['Au', 'Pt']),
            minimize=None, min_fmax=0.01, min_steps=100,
            elem_B='Pt',
        )

    def test_all_accepted_when_energy_drops(self):
        struct = _FakeStruct(self.SYMBOLS)
        rng = np.random.default_rng(0)
        proposal = self._make_proposal(-100.0)  # very low → always accept
        s, e, r, n_prop, n_acc, _ = _run_walker(
            struct, 0.0, 1.0, 0.0, rng, 10, self._cfg([proposal]))
        assert n_acc == n_prop == 10
        assert e == -100.0

    def test_none_accepted_when_energy_rises(self):
        struct = _FakeStruct(self.SYMBOLS)
        rng = np.random.default_rng(0)
        proposal = self._make_proposal(1e6)  # very high → never accept
        s, e, r, n_prop, n_acc, _ = _run_walker(
            struct, 0.0, 1000.0, 0.0, rng, 10, self._cfg([proposal]))
        assert n_prop == 10
        assert n_acc == 0
        assert e == 0.0  # unchanged

    def test_none_proposal_skipped(self):
        struct = _FakeStruct(self.SYMBOLS)
        rng = np.random.default_rng(0)
        none_proposal = lambda struct, rng, *a: None
        s, e, r, n_prop, n_acc, _ = _run_walker(
            struct, 0.0, 1.0, 0.0, rng, 10, self._cfg([none_proposal]))
        assert n_prop == 0
        assert n_acc == 0
        assert e == 0.0

    def test_returns_correct_tuple(self):
        struct = _FakeStruct(self.SYMBOLS)
        rng = np.random.default_rng(42)
        proposal = self._make_proposal(-1.0)
        result = _run_walker(struct, 0.0, 1.0, 0.0, rng, 5, self._cfg([proposal]))
        # struct, energy, rng, n_proposed, n_accepted, obs_values
        assert len(result) == 6


# ═══════════════════════════════════════════════════════════════
# _integrated_autocorr
# ═══════════════════════════════════════════════════════════════

class TestAutocorr:
    def test_iid_tau_near_one(self):
        x = np.random.default_rng(0).normal(size=5000)
        tau = _integrated_autocorr(x)
        assert 0.5 < tau < 2.0  # IID → τ ≈ 1

    def test_correlated_tau_larger(self):
        # AR(1) with ρ=0.9 → τ ≈ (1+ρ)/(1−ρ) = 19
        rng = np.random.default_rng(1)
        x = np.zeros(10000)
        for i in range(1, len(x)):
            x[i] = 0.9 * x[i - 1] + rng.normal()
        tau = _integrated_autocorr(x)
        assert tau > 5  # should be ~19, just check it's large

    def test_short_series_returns_float(self):
        x = np.random.default_rng(2).normal(size=50)
        tau = _integrated_autocorr(x)
        assert isinstance(tau, float) and np.isfinite(tau)

    def test_window_never_closes(self):
        # With a very large c, the window condition M >= c*tau[M]
        # never fires, triggering the taus[-1] fallback
        rng = np.random.default_rng(3)
        x = np.cumsum(rng.normal(size=20))
        tau = _integrated_autocorr(x, c=1e6)
        assert isinstance(tau, float)


class TestTauStride:
    def test_finite_tau(self):
        assert _tau_stride(3.7) == 4
        assert _tau_stride(1.0) == 1

    def test_nan_returns_one(self):
        assert _tau_stride(np.nan) == 1

    def test_inf_returns_one(self):
        assert _tau_stride(np.inf) == 1

    def test_small_tau_clamps_to_one(self):
        assert _tau_stride(0.3) == 1


# ═══════════════════════════════════════════════════════════════
# MCResult.get — auto_thin edge cases
# ═══════════════════════════════════════════════════════════════

class TestGetAutoThin:
    def test_auto_thin_specific_walker(self):
        r = _mcresult(walkers=3, n_samples=100)
        E_raw = r.get('energy', walker=1)
        E_thin = r.get('energy', walker=1, auto_thin=True)
        assert len(E_thin) <= len(E_raw)

    def test_auto_thin_flat_false(self):
        r = _mcresult(walkers=3, n_samples=100)
        E = r.get('energy', auto_thin=True, flat=False)
        assert E.ndim == 2
        assert E.shape[0] == 3
        assert E.shape[1] <= 100


# ═══════════════════════════════════════════════════════════════
# MCResult.table
# ═══════════════════════════════════════════════════════════════

class TestFilterConditionIndices:
    def test_no_filter(self):
        r = _mcresult(n_temps=2, n_dmus=2)
        pairs = r._filter_condition_indices()
        assert pairs == [(0, 0), (0, 1), (1, 0), (1, 1)]

    def test_filter_T_scalar(self):
        r = _mcresult(n_temps=2, n_dmus=1)
        T0 = float(r.conditions.temperatures[0])
        pairs = r._filter_condition_indices(T=T0)
        assert pairs == [(0, 0)]

    def test_filter_T_list(self):
        r = _mcresult(n_temps=3, n_dmus=1)
        T0 = float(r.conditions.temperatures[0])
        T2 = float(r.conditions.temperatures[2])
        pairs = r._filter_condition_indices(T=[T0, T2])
        assert pairs == [(0, 0), (2, 0)]

    def test_filter_dmu(self):
        r = _mcresult(n_temps=1, n_dmus=2)
        dmu1 = float(r.conditions.delta_mus[1])
        pairs = r._filter_condition_indices(dmu=dmu1)
        assert pairs == [(0, 1)]

    def test_filter_both(self):
        r = _mcresult(n_temps=2, n_dmus=2)
        T1 = float(r.conditions.temperatures[1])
        dmu0 = float(r.conditions.delta_mus[0])
        pairs = r._filter_condition_indices(T=T1, dmu=dmu0)
        assert pairs == [(1, 0)]

    def test_filter_no_match(self):
        r = _mcresult(n_temps=1, n_dmus=1)
        pairs = r._filter_condition_indices(T=999.0)
        assert pairs == []


class TestTable:
    def test_table_default_names(self):
        r = _mcresult(n_temps=2, walkers=2, n_samples=10)
        df = r.table()
        assert 'energy' in df.columns
        assert 'n_Au' in df.columns
        assert 'temperature' in df.columns
        assert 'delta_mu' in df.columns
        assert 'walker' in df.columns
        assert 'step' in df.columns

    def test_table_filter_temperature(self):
        r = _mcresult(n_temps=2, walkers=2, n_samples=10)
        T0 = r.conditions.temperatures[0]
        df = r.table(['energy'], T=T0)
        assert all(df['temperature'] == T0)

    def test_table_filter_dmu(self):
        r = _mcresult(n_temps=1, n_dmus=3, walkers=2, n_samples=10)
        dmu0 = r.conditions.delta_mus[0]
        df = r.table(['energy'], dmu=dmu0)
        assert all(np.isclose(df['delta_mu'], dmu0))

    def test_table_filter_both(self):
        r = _mcresult(n_temps=2, n_dmus=2, walkers=2, n_samples=10)
        T1 = r.conditions.temperatures[1]
        dmu1 = r.conditions.delta_mus[1]
        df = r.table(['energy'], T=T1, dmu=dmu1)
        assert all(df['temperature'] == T1)
        assert all(np.isclose(df['delta_mu'], dmu1))

    def test_table_no_auto_thin(self):
        r = _mcresult(walkers=2, n_samples=10)
        df = r.table(['energy'], auto_thin=False)
        assert len(df) == 2 * 10

    def test_table_empty_when_bad_filter(self):
        r = _mcresult()
        df = r.table(['energy'], T=99999.0)
        assert len(df) == 0

    def test_table_multiple_temperatures(self):
        r = _mcresult(n_temps=3, walkers=2, n_samples=10)
        ts = r.conditions.temperatures[:2].tolist()
        df = r.table(['energy'], T=ts)
        assert set(df['temperature'].unique()) == set(ts)


# ═══════════════════════════════════════════════════════════════
# Diagnostic edge cases
# ═══════════════════════════════════════════════════════════════

class TestDiagnosticEdges:
    def test_gelman_rubin_constant_chains(self):
        # All walkers return same constant → W=0 → inf
        chains = _flat_chains({
            'energy': [[5.0] * 20, [5.0] * 20],
            'n_Au': [[3] * 20, [3] * 20],
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=20,
        )
        assert r.gelman_rubin('energy') == np.inf

    def test_summary_with_tempering(self):
        r = _mcresult(n_temps=2, n_dmus=2, walkers=2, n_samples=50)
        s = r.summary()
        assert 'swap' in s.lower()

    def test_summary_single_walker(self):
        # summary should work even if gelman_rubin fails
        r = _mcresult(walkers=1, n_samples=50)
        s = r.summary()
        assert 'Steps' in s


# ═══════════════════════════════════════════════════════════════
# MCResult.bin — transformer, multi-dim, edge cases
# ═══════════════════════════════════════════════════════════════

class TestBinAdvanced:
    def test_bin_with_transformer(self):
        r = _mcresult(n_samples=30)
        h = r.bin(10, transformers={'energy': lambda val: val * 2})
        key = next(iter(h.counts))
        total = sum(c.sum() for c in h.counts[key]['energy'])
        assert total == 2 * 30

    def test_bin_unknown_transformer_key_raises(self):
        r = _mcresult(n_samples=5)
        with pytest.raises(ValueError, match='unknown observables'):
            r.bin(8, transformers={'bogus': lambda v: v})

    def test_bin_constant_observable(self):
        # zero ptp → auto_edges uses val ± 0.5
        chains = _flat_chains({'energy': [[1.0] * 10, [1.0] * 10]})
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=10,
        )
        h = r.bin(5)
        key = next(iter(h.counts))
        total = sum(c.sum() for c in h.counts[key]['energy'])
        assert total == 20  # 2 walkers × 10 samples

    def test_bin_multidim_observable(self):
        # chain with array values → expands to _0, _1, ...
        rng = np.random.default_rng(42)
        chains = {
            'energy': rng.normal(size=(1, 1, 2, 20)),
            'vec': rng.normal(size=(1, 1, 2, 20, 3)),
        }
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=20,
        )
        h = r.bin(8)
        key = next(iter(h.counts))
        # vec should expand to vec_0, vec_1, vec_2
        assert 'vec_0' in h.observable_names
        assert 'vec_1' in h.observable_names
        assert 'vec_2' in h.observable_names

    def test_bin_per_component_explicit_edges(self):
        # provide explicit edges via {name: edges} dict
        r = _mcresult(n_samples=30)
        edges = {'energy': np.linspace(-5, 5, 11),
                 'n_Au': np.linspace(-1, 11, 13)}
        h = r.bin(edges)
        key = next(iter(h.edges))
        assert len(h.edges[key]['energy']) == 11
        assert len(h.edges[key]['n_Au']) == 13

    def test_bin_normalise_edges_dict_spec(self):
        r = _mcresult(n_samples=30)
        spec = {'energy': {'n_bins': 10, 'range': (-3, 3)}}
        h = r.bin(spec)
        key = next(iter(h.edges))
        assert len(h.edges[key]['energy']) == 11
        np.testing.assert_allclose(h.edges[key]['energy'][0], -3)
        np.testing.assert_allclose(h.edges[key]['energy'][-1], 3)


# ═══════════════════════════════════════════════════════════════
# HistogramResult — additional edge cases
# ═══════════════════════════════════════════════════════════════

class TestHistogramResultEdges:
    def test_get_unknown_raises(self):
        h = _mcresult(n_samples=30).bin(10)
        with pytest.raises(KeyError, match='bogus'):
            h.get('bogus')

    def test_pickle_round_trip(self):
        h = _mcresult(n_temps=2, n_samples=30).bin(10)
        h2 = pickle.loads(pickle.dumps(h))
        assert h2.sweeps == h.sweeps
        assert h2.observable_names == h.observable_names
        key = next(iter(h.counts))
        np.testing.assert_array_equal(h2.counts[key]['energy'][0],
                                      h.counts[key]['energy'][0])

    def test_mean_std_empty(self):
        # Histogram with all zero counts
        cond = _conditions()
        key = (float(cond.temperatures[0]), float(cond.delta_mus[0]))
        edges = np.linspace(0, 1, 11)
        counts = {key: {'energy': [np.zeros(10, dtype=np.int64)]}}
        edge_dict = {key: {'energy': edges}}
        h = HistogramResult(
            counts=counts,
            edges=edge_dict,
            acceptance_rates=np.zeros((1, 1, 1)),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=1),
            sweeps=0,
        )
        assert np.isnan(h.mean('energy'))
        assert np.isnan(h.std('energy'))


# ═══════════════════════════════════════════════════════════════
# _normalise_edges
# ═══════════════════════════════════════════════════════════════

class TestNormaliseEdges:
    def test_ndarray_passthrough(self):
        e = np.linspace(0, 1, 11)
        assert _normalise_edges(e) is e

    def test_list_to_array(self):
        e = _normalise_edges([0, 1, 2, 3])
        assert isinstance(e, np.ndarray)
        assert e.dtype == float

    def test_dict_with_edges(self):
        e = _normalise_edges({'edges': [0, 1, 2]})
        np.testing.assert_array_equal(e, [0, 1, 2])

    def test_dict_with_n_bins_and_range(self):
        e = _normalise_edges({'n_bins': 5, 'range': (0, 10)})
        assert len(e) == 6
        np.testing.assert_allclose(e[0], 0)
        np.testing.assert_allclose(e[-1], 10)


# ═══════════════════════════════════════════════════════════════
# _condition_key
# ═══════════════════════════════════════════════════════════════

class TestConditionKey:
    def test_both_provided(self):
        keys = {(300.0, 0.1): None, (600.0, 0.2): None}
        assert _condition_key(keys, 600.0, 0.2) == (600.0, 0.2)

    def test_defaults_from_first(self):
        keys = {(300.0, 0.1): None, (600.0, 0.2): None}
        assert _condition_key(keys, None, None) == (300.0, 0.1)

    def test_partial_default_T(self):
        keys = {(300.0, 0.1): None}
        assert _condition_key(keys, None, 0.5) == (300.0, 0.5)

    def test_partial_default_dmu(self):
        keys = {(300.0, 0.1): None}
        assert _condition_key(keys, 800.0, None) == (800.0, 0.1)

    def test_coerces_to_float(self):
        keys = {(300.0, 0.1): None}
        result = _condition_key(keys, 300, 0)
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)


# ═══════════════════════════════════════════════════════════════
# _combine_stats
# ═══════════════════════════════════════════════════════════════

class TestTableEdges:
    def test_table_multidim_observable(self):
        # chain with array values → table wraps them in object column
        rng = np.random.default_rng(7)
        chains = {
            'energy': rng.normal(size=(1, 1, 2, 10)),
            'vec': rng.normal(size=(1, 1, 2, 10, 3)),
        }
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=10,
        )
        df = r.table(['energy', 'vec'], auto_thin=False)
        assert 'vec' in df.columns
        assert len(df) == 20  # 2 walkers × 10 samples


class TestDiagnosticEdges2:
    def test_gelman_rubin_empty_chains(self):
        chains = {
            'energy': np.zeros((1, 1, 2, 0)),
            'n_Au': np.zeros((1, 1, 2, 0)),
        }
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=0,
        )
        with pytest.raises(ValueError, match="No production"):
            r.gelman_rubin('energy')

    def test_summary_diagnostics_in_output(self):
        # With enough walkers and samples, summary includes R-hat, tau, N_eff
        r = _mcresult(walkers=3, n_samples=100)
        s = r.summary()
        assert 'R̂' in s
        assert 'τ' in s
        assert 'N_eff' in s


class TestBinEdgeCases:
    def test_bin_empty_walker_chains(self):
        # One observable has empty chains → bin skips it
        chains = {
            'energy': np.random.default_rng(0).normal(size=(1, 1, 2, 10)),
            'empty': np.zeros((1, 1, 2, 0)),
        }
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=10,
        )
        h = r.bin(5)
        key = next(iter(h.counts))
        assert 'energy' in h.counts[key]
        # empty chain has no edges → not in histogram
        assert 'empty' not in h.counts[key]


    def test_bin_per_expanded_component_edges(self):
        # Provide edges for individual expanded components (vec_0, vec_1)
        rng = np.random.default_rng(42)
        chains = {
            'energy': rng.normal(size=(1, 1, 2, 15)),
            'vec': rng.normal(size=(1, 1, 2, 15, 2)),
        }
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=15,
        )
        edges = {
            'energy': np.linspace(-5, 5, 11),
            'vec_0': np.linspace(-5, 5, 9),
            'vec_1': np.linspace(-5, 5, 7),
        }
        h = r.bin(edges)
        hk = next(iter(h.edges))
        assert len(h.edges[hk]['vec_0']) == 9
        assert len(h.edges[hk]['vec_1']) == 7


class TestSummaryDiagnostics:
    def test_summary_catches_autocorr_failure(self):
        # With only 1 sample, autocorrelation will fail internally
        # but summary() should still return without error
        chains = _flat_chains({
            'energy': [[1.0], [2.0]],
            'n_Au': [[3.0], [4.0]],
        })
        r = MCResult(
            chains=chains,
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=1,
        )
        s = r.summary()
        assert 'Steps' in s
        # With 1 sample gelman-rubin and autocorr may or may not appear
        # but it must not crash


class TestCombineStats:
    def test_weighted_average(self):
        a = _mcresult(n_samples=10)
        b = _mcresult(n_samples=30)
        stats = _combine_stats(a, b)
        assert stats['sweeps'] == 40
        # 10/40 * 0.5 + 30/40 * 0.5 = 0.5
        np.testing.assert_allclose(stats['acceptance_rates'], 0.5)
        assert stats['replica_swap_rates']['T'] == pytest.approx(0.6)

    def test_checkpoint_uses_other_structures(self):
        a = _mcresult(n_samples=10)
        b = _mcresult(n_samples=10)
        stats = _combine_stats(a, b)
        assert stats['checkpoint'].structures is b.checkpoint.structures


# ═══════════════════════════════════════════════════════════════
# _MCAccumulator
# ═══════════════════════════════════════════════════════════════
class TestMCAccumulator:
    def _make(self, walkers=2):
        observables = {'energy': lambda s: s, 'n_Au': lambda s: 3}
        expansion = {'energy': None, 'n_Au': None}
        chain_keys = ['energy', 'n_Au']
        temps = np.array([300.0])
        dmus = np.array([0.0])
        return _MCAccumulator(observables, expansion, chain_keys,
                              temps, dmus, walkers)

    def test_init_creates_empty_chains(self):
        acc = self._make()
        assert 'energy' in acc._data
        assert 'n_Au' in acc._data
        # _data[name] has shape [nT][nD][nW] = [1][1][2]
        assert len(acc._data['energy'][0][0]) == 2
        assert acc._data['energy'][0][0][0] == []

    def test_record_appends_values(self):
        acc = self._make()
        acc.record(0, 0, 0, 1.5, None)
        acc.record(0, 0, 1, 2.0, None)
        assert acc._data['energy'][0][0][0] == [1.5]
        assert acc._data['energy'][0][0][1] == [2.0]
        assert acc._data['n_Au'][0][0][0] == [3]

    def test_record_with_expansion(self):
        observables = {'vec': lambda s: {'x': 1, 'y': 2}}
        expansion = {'vec': ['x', 'y']}
        chain_keys = ['x', 'y']
        temps = np.array([300.0])
        dmus = np.array([0.0])
        acc = _MCAccumulator(observables, expansion, chain_keys,
                             temps, dmus, 1)
        acc.record(0, 0, 0, 0.0, None)
        assert acc._data['x'][0][0][0] == [1]
        assert acc._data['y'][0][0][0] == [2]

    def test_build_returns_mcresult(self):
        acc = self._make()
        acc.record(0, 0, 0, 1.0, None)
        acc.record(0, 0, 1, 2.0, None)
        result = acc.build(
            acceptance_rates=np.array([[[0.5, 0.5]]]),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=2),
            sweeps=1,
        )
        assert isinstance(result, MCResult)
        assert result.sweeps == 1


# ═══════════════════════════════════════════════════════════════
# _HistogramAccumulator
# ═══════════════════════════════════════════════════════════════
class TestHistogramAccumulator:
    def _make(self, walkers=1):
        observables = {'energy': lambda s: s}
        expansion = {'energy': None}
        chain_keys = ['energy']
        temps = np.array([300.0])
        dmus = np.array([0.0])
        edges = {(300.0, 0.0): {'energy': np.linspace(0, 10, 11)}}
        return _HistogramAccumulator(
            observables, expansion, chain_keys,
            temps, dmus, walkers, edges, transformers={})

    def test_init_creates_zero_counts(self):
        acc = self._make()
        key = (300.0, 0.0)
        assert key in acc.counts
        assert acc.counts[key]['energy'][0].shape == (10,)
        np.testing.assert_array_equal(acc.counts[key]['energy'][0], 0)

    def test_record_bins_value(self):
        acc = self._make()
        # Value 5.5 → bin index 5 (edges: 0,1,2,...,10)
        acc.record(0, 0, 0, 5.5, None)
        key = (300.0, 0.0)
        assert acc.counts[key]['energy'][0][5] == 1
        assert acc.counts[key]['energy'][0].sum() == 1

    def test_record_clips_out_of_range(self):
        acc = self._make()
        acc.record(0, 0, 0, -5.0, None)  # below range → bin 0
        acc.record(0, 0, 0, 15.0, None)  # above range → last bin
        key = (300.0, 0.0)
        assert acc.counts[key]['energy'][0][0] == 1
        assert acc.counts[key]['energy'][0][-1] == 1

    def test_record_with_transformer(self):
        observables = {'energy': lambda s: s}
        expansion = {'energy': None}
        edges = {(300.0, 0.0): {'energy': np.linspace(0, 10, 11)}}
        acc = _HistogramAccumulator(
            observables, expansion, ['energy'],
            np.array([300.0]), np.array([0.0]), 1,
            edges, transformers={'energy': lambda val: val * 2})
        acc.record(0, 0, 0, 2.0, None)  # doubled → 4.0 → bin 4
        key = (300.0, 0.0)
        assert acc.counts[key]['energy'][0][4] == 1

    def test_record_with_expansion(self):
        """Cover the dict-observable expansion path in _HistogramAccumulator.record."""
        observables = {'vec': lambda s: {'x': 3.0, 'y': 7.0}}
        expansion = {'vec': ['x', 'y']}
        chain_keys = ['x', 'y']
        temps = np.array([300.0])
        dmus = np.array([0.0])
        edges = {(300.0, 0.0): {
            'x': np.linspace(0, 10, 11),
            'y': np.linspace(0, 10, 11),
        }}
        acc = _HistogramAccumulator(
            observables, expansion, chain_keys,
            temps, dmus, 1, edges, transformers={})
        acc.record(0, 0, 0, 0.0, None)
        key = (300.0, 0.0)
        assert acc.counts[key]['x'][0][3] == 1   # x=3.0 → bin 3
        assert acc.counts[key]['y'][0][7] == 1   # y=7.0 → bin 7

    def test_unknown_transformer_key_raises(self):
        observables = {'energy': lambda s: s}
        expansion = {'energy': None}
        edges = {(300.0, 0.0): {'energy': np.linspace(0, 10, 11)}}
        with pytest.raises(ValueError, match='unknown observables'):
            _HistogramAccumulator(
                observables, expansion, ['energy'],
                np.array([300.0]), np.array([0.0]), 1,
                edges, transformers={'bogus': lambda v: v})

    def test_transformer_keyed_by_parent_receives_dict(self):
        """Transformer on a dict-returning observable receives the full dict."""
        seen = []
        def tr(val):
            seen.append(dict(val))
            return {'x': val['x'] * 2, 'y': val['y'] + 1}

        observables = {'vec': lambda s: {'x': 1.0, 'y': 2.0}}
        expansion = {'vec': ['x', 'y']}
        edges = {(300.0, 0.0): {
            'x': np.linspace(0, 10, 11),
            'y': np.linspace(0, 10, 11),
        }}
        acc = _HistogramAccumulator(
            observables, expansion, ['x', 'y'],
            np.array([300.0]), np.array([0.0]), 1,
            edges, transformers={'vec': tr})
        acc.record(0, 0, 0, 0.0, None)
        acc.record(0, 0, 0, 0.0, None)
        key = (300.0, 0.0)
        # x: 1*2 = 2 → bin 2; y: 2+1 = 3 → bin 3 (twice)
        assert acc.counts[key]['x'][0][2] == 2
        assert acc.counts[key]['y'][0][3] == 2
        assert len(seen) == 2 and seen[0] == {'x': 1.0, 'y': 2.0}

    def test_build_returns_histogram_result(self):
        acc = self._make()
        acc.record(0, 0, 0, 5.0, None)
        result = acc.build(
            acceptance_rates=np.array([[[0.5]]]),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=_checkpoint(walkers=1),
            sweeps=1,
        )
        assert isinstance(result, HistogramResult)


# ═══════════════════════════════════════════════════════════════
# HistogramResult extended tests
# ═══════════════════════════════════════════════════════════════
def _hist_result(walkers=2, n_bins=10):
    """Build a minimal HistogramResult for testing."""
    key = (300.0, 0.0)
    edges = {key: {'energy': np.linspace(0, 10, n_bins + 1)}}
    counts = {key: {'energy': [np.ones(n_bins, dtype=np.int64)
                                for _ in range(walkers)]}}
    return HistogramResult(
        counts=counts,
        edges=edges,
        acceptance_rates=np.array([[[0.5] * walkers]]),
        replica_swap_rates={'T': 0.0, 'dmu': 0.0},
        checkpoint=_checkpoint(walkers=walkers),
        sweeps=100,
    )


class TestHistogramResultExtended:
    def test_get_specific_walker(self):
        hr = _hist_result(walkers=2, n_bins=5)
        centers, cnt = hr.get('energy', walker=0)
        assert centers.shape == (5,)
        assert cnt.shape == (5,)
        np.testing.assert_array_equal(cnt, 1)

    def test_get_sums_walkers(self):
        hr = _hist_result(walkers=3, n_bins=5)
        _, cnt = hr.get('energy')
        np.testing.assert_array_equal(cnt, 3)

    def test_mean_and_std(self):
        hr = _hist_result(n_bins=10)
        mu = hr.mean('energy')
        sd = hr.std('energy')
        assert np.isfinite(mu)
        assert sd > 0

    def test_summary_returns_string(self):
        hr = _hist_result()
        s = hr.summary()
        assert 'Histogram' in s
        assert 'energy' in s

    def test_combine_sums_counts(self):
        a = _hist_result(walkers=1, n_bins=5)
        b = _hist_result(walkers=1, n_bins=5)
        c = a.combine(b)
        key = (300.0, 0.0)
        np.testing.assert_array_equal(c.counts[key]['energy'][0], 2)
        assert c.sweeps == 200

    def test_drop_removes_observable(self):
        hr = _hist_result()
        dropped = hr.drop('energy')
        assert 'energy' not in dropped.observable_names

    def test_combine_with_mcresult_bins_and_sums(self):
        """combine(mc) bins mc's chains using self.edges + self.transformers
        and adds the resulting counts into self.counts."""
        mc = _mcresult(walkers=2, n_samples=30, seed=1)
        h0 = mc.bin(8, transformers={'energy': lambda v: v + 1.0})
        # Bin a second independent MC into h0; counts should double for any
        # bin populated by both runs.
        mc2 = _mcresult(walkers=2, n_samples=30, seed=2)
        h1 = h0.combine(mc2)
        key = next(iter(h1.counts))
        # Total counts per chain == 2 * (nW * nS) since each call deposits
        # nW * nS samples per scalar observable.
        for name in h0.observable_names:
            total = sum(c.sum() for c in h1.counts[key][name])
            assert total == 2 * 2 * 30
        # Edges and transformers preserved from self.
        assert h1.edges is h0.edges
        assert h1.transformers is h0.transformers

    def test_combine_with_mcresult_missing_observable_raises(self):
        h = _hist_result(walkers=2)
        # _hist_result only has 'energy'; build an mc with the right grid
        # but no 'energy' chain.
        cp = _checkpoint(walkers=2)
        mc = MCResult(
            chains={'other': np.zeros((1, 1, 2, 5))},
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=cp,
            sweeps=5,
        )
        with pytest.raises(ValueError, match='missing observable'):
            h.combine(mc)

    def test_combine_with_mcresult_wrong_walkers_raises(self):
        h = _hist_result(walkers=2)
        mc = _mcresult(walkers=1, n_samples=5)
        with pytest.raises(ValueError, match='walkers'):
            h.combine(mc)

    def test_combine_with_mcresult_wrong_conditions_raises(self):
        h = _hist_result(walkers=2)
        # _hist_result uses (300, 0); build an mc at a different temperature.
        mc = MCResult(
            chains={'energy': np.zeros((1, 1, 2, 5))},
            acceptance_rates=np.full((1, 1, 2), 0.5),
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=Checkpoint(
                conditions=Conditions(
                    temperatures=[999.0], delta_mus=[0.0],
                    compositions=[[float('nan')]], elements=['Au', 'Pt'],
                ),
                structures=[[[None] * 2]],
            ),
            sweeps=5,
        )
        with pytest.raises(ValueError, match='condition grid mismatch'):
            h.combine(mc)

    def test_repr(self):
        hr = _hist_result(n_bins=20)
        r = repr(hr)
        assert 'HistogramResult' in r
        assert '20' in r


# ═══════════════════════════════════════════════════════════════
# __setstate__ migration (old pickle format)
# ═══════════════════════════════════════════════════════════════
class TestSetstateMigration:
    def test_old_nested_dict_format_migrates(self):
        """Pickles using old {(T,dmu): {name: [[samples]]}} format migrate."""
        cp = _checkpoint(n_temps=1, n_dmus=1, walkers=2)
        T = float(cp.conditions.temperatures[0])
        dmu = float(cp.conditions.delta_mus[0])
        # Build old-format chains: {(T, dmu): {name: [walker_list]}}
        old_chains = {
            (T, dmu): {
                'energy': [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            }
        }
        state = {
            'chains': old_chains,
            'checkpoint': cp,
            'acceptance_rates': np.array([[[0.5, 0.5]]]),
            'replica_swap_rates': {'T': 0.0, 'dmu': 0.0},
            'sweeps': 3,
        }
        result = MCResult.__new__(MCResult)
        result.__setstate__(state)
        assert 'energy' in result.chains
        assert result.chains['energy'].shape == (1, 1, 2, 3)
        np.testing.assert_array_equal(result.chains['energy'][0, 0, 0], [1, 2, 3])
        np.testing.assert_array_equal(result.chains['energy'][0, 0, 1], [4, 5, 6])

    def test_new_format_passes_through(self):
        """New-format pickles don't trigger migration."""
        r = _mcresult(n_samples=5)
        data = pickle.dumps(r)
        r2 = pickle.loads(data)
        assert isinstance(r2.chains['energy'], np.ndarray)
        assert r2.chains['energy'].shape == r.chains['energy'].shape


# ═══════════════════════════════════════════════════════════════
# Gelman-Rubin with multi-dimensional observables
# ═══════════════════════════════════════════════════════════════
class TestGelmanRubinMultiDim:
    def test_multidim_observable_flattens(self):
        """gelman_rubin reshapes >2D observables to (nW, nS*...)."""
        rng = np.random.default_rng(42)
        # Shape: (1T, 1D, 2W, 10S, 3) — e.g. a 3-component vector observable
        chains = {
            'vec': rng.normal(size=(1, 1, 2, 10, 3)),
        }
        cp = _checkpoint(n_temps=1, n_dmus=1, walkers=2)
        r = MCResult(chains=chains, checkpoint=cp,
                     acceptance_rates=np.array([[[0.5, 0.5]]]),
                     replica_swap_rates={'T': 0.0, 'dmu': 0.0},
                     sweeps=10)
        rhat = r.gelman_rubin('vec')
        assert np.isfinite(rhat)
        assert rhat > 0
