"""Hypothesis property-based tests for sgc internals."""
import pickle
import numpy as np
import pytest
from hypothesis import given, assume, settings, HealthCheck
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from sgc import (
    MCResult, HistogramResult, Conditions, Checkpoint,
    _integrated_autocorr, _tau_stride, _normalise_edges,
    _condition_key, _combine_stats,
    _MCAccumulator, _HistogramAccumulator,
)


# ═══════════════════════════════════════════════════════════════
# Strategies
# ═══════════════════════════════════════════════════════════════

finite_floats = st.floats(min_value=-1e6, max_value=1e6,
                          allow_nan=False, allow_infinity=False)

small_ints = st.integers(min_value=1, max_value=5)

n_samples_st = st.integers(min_value=1, max_value=50)


def conditions_st(n_temps=None, n_dmus=None):
    """Strategy for Conditions with small grids."""
    nt = st.just(n_temps) if n_temps else small_ints
    nd = st.just(n_dmus) if n_dmus else small_ints

    @st.composite
    def build(draw):
        n_t = draw(nt)
        n_d = draw(nd)
        temps = np.linspace(300, 300 * n_t, n_t)
        dmus = np.linspace(-0.5, 0.5, n_d) if n_d > 1 else np.zeros(1)
        comps = np.full((n_t, n_d), 0.5)
        return Conditions(temps, dmus, comps, np.array(['Au', 'Cu']))
    return build()


def checkpoint_st(n_temps=None, n_dmus=None, n_walkers=None):
    @st.composite
    def build(draw):
        cond = draw(conditions_st(n_temps, n_dmus))
        nw = draw(st.just(n_walkers) if n_walkers else small_ints)
        structs = [[[None for _ in range(nw)]
                    for _ in range(cond.n_dmus)]
                   for _ in range(cond.n_temps)]
        return Checkpoint(cond, structs)
    return build()


@st.composite
def mcresult_st(draw, max_temps=3, max_dmus=3, max_walkers=4, max_samples=30):
    """Strategy for synthetic MCResult."""
    n_t = draw(st.integers(1, max_temps))
    n_d = draw(st.integers(1, max_dmus))
    n_w = draw(st.integers(2, max_walkers))  # >=2 for gelman_rubin
    n_s = draw(st.integers(5, max_samples))
    rng = np.random.default_rng(draw(st.integers(0, 2**31)))
    chains = {
        'energy': rng.normal(size=(n_t, n_d, n_w, n_s)),
        'n_Au': rng.integers(0, 10, size=(n_t, n_d, n_w, n_s)).astype(float),
    }
    cond = Conditions(
        np.linspace(300, 300 * n_t, n_t),
        np.linspace(-0.5, 0.5, n_d) if n_d > 1 else np.zeros(1),
        np.full((n_t, n_d), 0.5),
        np.array(['Au', 'Cu']),
    )
    cp = Checkpoint(cond, [[[None] * n_w] * n_d] * n_t)
    return MCResult(
        chains=chains,
        acceptance_rates=rng.random((n_t, n_d, n_w)),
        replica_swap_rates={'T': rng.random(), 'dmu': rng.random()},
        checkpoint=cp,
        n_steps=n_s,
    )


# ═══════════════════════════════════════════════════════════════
# _tau_stride
# ═══════════════════════════════════════════════════════════════

class TestTauStrideProperties:
    @given(tau=st.floats(min_value=0.01, max_value=1e4))
    def test_always_at_least_one(self, tau):
        assert _tau_stride(tau) >= 1

    @given(tau=st.sampled_from([np.nan, np.inf, -np.inf]))
    def test_nonfinite_returns_one(self, tau):
        assert _tau_stride(tau) == 1

    @given(tau=st.floats(min_value=0.5, max_value=100.0))
    def test_stride_equals_round(self, tau):
        expected = max(1, round(tau))
        assert _tau_stride(tau) == expected


# ═══════════════════════════════════════════════════════════════
# _integrated_autocorr
# ═══════════════════════════════════════════════════════════════

class TestAutocorrProperties:
    @given(
        data=arrays(dtype=np.float64, shape=st.integers(20, 200),
                    elements=st.floats(-100, 100, allow_nan=False,
                                       allow_infinity=False)),
    )
    def test_always_nonneg(self, data):
        assume(np.std(data) > 1e-10)
        tau = _integrated_autocorr(data)
        assert tau >= -1e-14  # allow floating-point epsilon

    @given(
        data=arrays(dtype=np.float64, shape=st.integers(20, 200),
                    elements=st.floats(-100, 100, allow_nan=False,
                                       allow_infinity=False)),
    )
    def test_always_finite(self, data):
        assume(np.std(data) > 1e-10)
        tau = _integrated_autocorr(data)
        assert np.isfinite(tau)


# ═══════════════════════════════════════════════════════════════
# _normalise_edges
# ═══════════════════════════════════════════════════════════════

class TestNormaliseEdgesProperties:
    @given(n_bins=st.integers(1, 50),
           lo=st.floats(-100, 100, allow_nan=False, allow_infinity=False),
           width=st.floats(0.01, 100, allow_nan=False, allow_infinity=False))
    def test_dict_spec_produces_correct_length(self, n_bins, lo, width):
        spec = {'n_bins': n_bins, 'range': (lo, lo + width)}
        edges = _normalise_edges(spec)
        assert len(edges) == n_bins + 1
        assert np.isclose(edges[0], lo)
        assert np.isclose(edges[-1], lo + width)

    @given(edges=arrays(dtype=np.float64,
                        shape=st.integers(2, 20),
                        elements=st.floats(-100, 100,
                                           allow_nan=False,
                                           allow_infinity=False)))
    def test_array_passthrough_preserves_identity(self, edges):
        result = _normalise_edges(edges)
        assert result is edges

    @given(edges=st.lists(st.floats(-100, 100, allow_nan=False,
                                     allow_infinity=False),
                          min_size=2, max_size=20))
    def test_list_becomes_float_array(self, edges):
        result = _normalise_edges(edges)
        assert isinstance(result, np.ndarray)
        assert result.dtype == float


# ═══════════════════════════════════════════════════════════════
# Conditions
# ═══════════════════════════════════════════════════════════════

class TestConditionsProperties:
    @given(cond=conditions_st())
    def test_shapes_consistent(self, cond):
        assert cond.temperatures.shape == (cond.n_temps,)
        assert cond.delta_mus.shape == (cond.n_dmus,)
        assert cond.compositions.shape == (cond.n_temps, cond.n_dmus)

    @given(cond=conditions_st())
    def test_dtypes_are_float(self, cond):
        assert cond.temperatures.dtype == float
        assert cond.delta_mus.dtype == float
        assert cond.compositions.dtype == float


# ═══════════════════════════════════════════════════════════════
# MCResult invariants
# ═══════════════════════════════════════════════════════════════

class TestMCResultProperties:
    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_get_flat_length(self, result):
        """Flat get returns n_walkers * n_steps samples."""
        E = result.get('energy')
        n_w = result.n_walkers
        n_s = result.n_steps
        assert len(E) == n_w * n_s

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_get_per_walker_shape(self, result):
        E = result.get('energy', flat=False)
        assert E.shape == (result.n_walkers, result.n_steps)

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_auto_thin_never_longer(self, result):
        E_raw = result.get('energy')
        E_thin = result.get('energy', auto_thin=True)
        assert len(E_thin) <= len(E_raw)

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_gelman_rubin_positive(self, result):
        rhat = result.gelman_rubin('energy')
        assert rhat > 0

    @given(result=mcresult_st(max_samples=30))
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_effective_sample_size_finite(self, result):
        assume(result.n_steps >= 10)
        neff = result.effective_sample_size('energy')
        assert neff.shape == (result.n_walkers,)
        assert np.all(np.isfinite(neff))

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_pickle_round_trip(self, result):
        r2 = pickle.loads(pickle.dumps(result))
        assert r2.n_steps == result.n_steps
        assert r2.observable_names == result.observable_names
        for name in result.observable_names:
            np.testing.assert_array_equal(r2.chains[name],
                                          result.chains[name])

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_summary_does_not_crash(self, result):
        s = result.summary()
        assert isinstance(s, str)
        assert len(s) > 0

    @given(result=mcresult_st())
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_drop_preserves_other_chains(self, result):
        r2 = result.drop('n_Au')
        assert 'energy' in r2.observable_names
        assert 'n_Au' not in r2.observable_names
        np.testing.assert_array_equal(r2.chains['energy'],
                                      result.chains['energy'])


# ═══════════════════════════════════════════════════════════════
# MCResult.combine
# ═══════════════════════════════════════════════════════════════

class TestCombineProperties:
    @given(
        seed_a=st.integers(0, 2**31),
        seed_b=st.integers(0, 2**31),
        n_s_a=st.integers(5, 20),
        n_s_b=st.integers(5, 20),
    )
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_combine_n_steps_is_sum(self, seed_a, seed_b, n_s_a, n_s_b):
        def make(seed, n_s):
            rng = np.random.default_rng(seed)
            chains = {'energy': rng.normal(size=(1, 1, 2, n_s))}
            cond = Conditions([300.0], [0.0], [[0.5]], ['Au', 'Cu'])
            cp = Checkpoint(cond, [[[None, None]]])
            return MCResult(
                chains=chains,
                acceptance_rates=np.full((1, 1, 2), 0.5),
                replica_swap_rates={'T': 0.5, 'dmu': 0.5},
                checkpoint=cp, n_steps=n_s,
            )
        a, b = make(seed_a, n_s_a), make(seed_b, n_s_b)
        c = a.combine(b)
        assert c.n_steps == n_s_a + n_s_b

    @given(
        seed_a=st.integers(0, 2**31),
        seed_b=st.integers(0, 2**31),
    )
    @settings(max_examples=20, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_combine_chain_concatenation(self, seed_a, seed_b):
        def make(seed, n_s=10):
            rng = np.random.default_rng(seed)
            chains = {'energy': rng.normal(size=(1, 1, 2, n_s))}
            cond = Conditions([300.0], [0.0], [[0.5]], ['Au', 'Cu'])
            cp = Checkpoint(cond, [[[None, None]]])
            return MCResult(
                chains=chains,
                acceptance_rates=np.full((1, 1, 2), 0.5),
                replica_swap_rates={'T': 0.5, 'dmu': 0.5},
                checkpoint=cp, n_steps=n_s,
            )
        a, b = make(seed_a), make(seed_b)
        c = a.combine(b)
        for w in range(2):
            expected = np.concatenate([a.chains['energy'][0, 0, w],
                                       b.chains['energy'][0, 0, w]])
            np.testing.assert_array_equal(c.chains['energy'][0, 0, w],
                                          expected)


# ═══════════════════════════════════════════════════════════════
# MCResult.bin → HistogramResult
# ═══════════════════════════════════════════════════════════════

class TestBinProperties:
    @given(result=mcresult_st(max_temps=2, max_dmus=2),
           n_bins=st.integers(2, 30))
    @settings(max_examples=15, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_bin_total_counts_equals_samples(self, result, n_bins):
        """Total histogram counts must equal n_walkers * n_steps."""
        h = result.bin(n_bins)
        for key in h.counts:
            total = sum(c.sum() for c in h.counts[key]['energy'])
            assert total == result.n_walkers * result.n_steps

    @given(result=mcresult_st(max_temps=2, max_dmus=2),
           n_bins=st.integers(2, 20))
    @settings(max_examples=15, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_bin_edges_length(self, result, n_bins):
        h = result.bin(n_bins)
        for key in h.edges:
            for name, e in h.edges[key].items():
                assert len(e) == n_bins + 1

    @given(result=mcresult_st(max_temps=1, max_dmus=1, max_walkers=3,
                              max_samples=20),
           n_bins=st.integers(5, 20))
    @settings(max_examples=10, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_bin_per_walker_sums_to_total(self, result, n_bins):
        h = result.bin(n_bins)
        _, cnt_all = h.get('energy')
        per_walker = sum(h.get('energy', walker=w)[1]
                         for w in range(result.n_walkers))
        np.testing.assert_array_equal(cnt_all, per_walker)

    @given(result=mcresult_st(max_temps=1, max_dmus=1, max_walkers=2,
                              max_samples=15),
           n_bins=st.integers(5, 15))
    @settings(max_examples=10, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_histogram_mean_close_to_chain_mean(self, result, n_bins):
        """Histogram mean should approximate the chain mean."""
        h = result.bin(n_bins)
        chain_mean = result.get('energy').mean()
        hist_mean = h.mean('energy')
        # Histogram mean approximation error bounded by bin width
        key = next(iter(h.edges))
        bin_width = np.diff(h.edges[key]['energy']).max()
        assert abs(hist_mean - chain_mean) < bin_width

    @given(result=mcresult_st(max_temps=1, max_dmus=1, max_walkers=2,
                              max_samples=15),
           n_bins=st.integers(5, 15))
    @settings(max_examples=10, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_histogram_std_nonneg(self, result, n_bins):
        h = result.bin(n_bins)
        assert h.std('energy') >= 0


# ═══════════════════════════════════════════════════════════════
# HistogramResult.combine
# ═══════════════════════════════════════════════════════════════

class TestHistogramCombineProperties:
    @given(
        seed_a=st.integers(0, 2**31),
        seed_b=st.integers(0, 2**31),
        n_bins=st.integers(5, 20),
    )
    @settings(max_examples=15, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_combine_sums_counts(self, seed_a, seed_b, n_bins):
        def make(seed, n_s=10):
            rng = np.random.default_rng(seed)
            chains = {'energy': rng.normal(size=(1, 1, 2, n_s))}
            cond = Conditions([300.0], [0.0], [[0.5]], ['Au', 'Cu'])
            cp = Checkpoint(cond, [[[None, None]]])
            return MCResult(
                chains=chains,
                acceptance_rates=np.full((1, 1, 2), 0.5),
                replica_swap_rates={'T': 0.5, 'dmu': 0.5},
                checkpoint=cp, n_steps=n_s,
            )

        a, b = make(seed_a), make(seed_b)
        ha = a.bin(n_bins)
        hb = b.bin(ha.edges)
        hc = ha.combine(hb)

        key = next(iter(ha.counts))
        for w in range(2):
            expected = (np.asarray(ha.counts[key]['energy'][w])
                        + np.asarray(hb.counts[key]['energy'][w]))
            np.testing.assert_array_equal(
                hc.counts[key]['energy'][w], expected)


# ═══════════════════════════════════════════════════════════════
# _condition_key
# ═══════════════════════════════════════════════════════════════

class TestConditionKeyProperties:
    @given(T=finite_floats, dmu=finite_floats)
    def test_both_provided_returns_exact(self, T, dmu):
        keys = {(300.0, 0.0): None}
        result = _condition_key(keys, T, dmu)
        assert result == (float(T), float(dmu))

    @given(T=finite_floats)
    def test_none_dmu_defaults(self, T):
        keys = {(300.0, 0.5): None}
        result = _condition_key(keys, T, None)
        assert result == (float(T), 0.5)

    @given(dmu=finite_floats)
    def test_none_T_defaults(self, dmu):
        keys = {(300.0, 0.5): None}
        result = _condition_key(keys, None, dmu)
        assert result == (300.0, float(dmu))

    def test_both_none(self):
        keys = {(300.0, 0.5): None}
        assert _condition_key(keys, None, None) == (300.0, 0.5)


# ═══════════════════════════════════════════════════════════════
# MCResult.table
# ═══════════════════════════════════════════════════════════════

class TestTableProperties:
    @given(result=mcresult_st(max_temps=2, max_dmus=2,
                              max_walkers=3, max_samples=15))
    @settings(max_examples=15, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_table_has_required_columns(self, result):
        df = result.table(['energy'])
        assert set(['temperature', 'delta_mu', 'walker', 'step', 'energy']
                    ).issubset(df.columns)

    @given(result=mcresult_st(max_temps=2, max_dmus=2,
                              max_walkers=3, max_samples=15))
    @settings(max_examples=15, deadline=10000,
              suppress_health_check=[HealthCheck.too_slow])
    def test_table_no_auto_thin_row_count(self, result):
        df = result.table(['energy'], auto_thin=False)
        n_t = result.conditions.n_temps
        n_d = result.conditions.n_dmus
        n_w = result.n_walkers
        n_s = result.n_steps
        assert len(df) == n_t * n_d * n_w * n_s
