"""Unit tests for sgc internals — no simulations, no external calculators."""
import numpy as np
import pytest
from collections import Counter
from unittest.mock import MagicMock

from sgc import (
    MCResult, HistogramResult, Conditions, Checkpoint,
    _run_walker, _integrated_autocorr,
)


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

def _conditions(n_temps=1, n_dmus=1):
    temps = np.linspace(300, 300 * n_temps, n_temps)
    dmus = np.linspace(-0.1, 0.1, n_dmus) if n_dmus > 1 else np.zeros(1)
    comps = np.full((n_temps, n_dmus), 0.5)
    return Conditions(temps, dmus, comps, np.array(['Au', 'Pt']))


def _checkpoint(n_temps=1, n_dmus=1, n_walkers=2):
    cond = _conditions(n_temps, n_dmus)
    structs = [[[None for _ in range(n_walkers)]
                for _ in range(n_dmus)]
               for _ in range(n_temps)]
    return Checkpoint(cond, structs)


def _mcresult(n_temps=1, n_dmus=1, n_walkers=2, n_samples=20, seed=0):
    """Synthetic MCResult with random energy chains."""
    rng = np.random.default_rng(seed)
    cond = _conditions(n_temps, n_dmus)
    chains = {}
    for t in range(n_temps):
        for d in range(n_dmus):
            key = (float(cond.temperatures[t]), float(cond.delta_mus[d]))
            chains[key] = {
                'energy': [list(rng.normal(size=n_samples)) for _ in range(n_walkers)],
                'n_Au':   [list(rng.integers(0, 10, size=n_samples)) for _ in range(n_walkers)],
            }
    return MCResult(
        chains=chains,
        acceptance_rates=np.full((n_temps, n_dmus, n_walkers), 0.5),
        replica_swap_rates={'T': 0.6, 'dmu': 0.4},
        checkpoint=_checkpoint(n_temps, n_dmus, n_walkers),
        n_steps=n_samples,
    )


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
    def test_n_walkers(self):
        cp = _checkpoint(2, 3, 4)
        assert cp.n_walkers == 4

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
        r = _mcresult(n_walkers=3, n_samples=15)
        E = r.get('energy')
        assert E.shape == (3 * 15,)  # flat

    def test_get_per_walker(self):
        r = _mcresult(n_walkers=3, n_samples=15)
        E = r.get('energy', flat=False)
        assert E.shape == (3, 15)

    def test_get_specific_walker(self):
        r = _mcresult(n_walkers=3, n_samples=15)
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
        assert len(E) > 0

    def test_combine(self):
        a = _mcresult(n_samples=10, seed=0)
        b = _mcresult(n_samples=5, seed=1)
        c = a.combine(b)
        assert c.n_steps == 15
        E = c.get('energy')
        assert len(E) == 2 * 15  # 2 walkers × 15 samples

    def test_drop(self):
        r = _mcresult()
        r2 = r.drop('n_Au')
        assert 'n_Au' not in r2.observable_names
        assert 'energy' in r2.observable_names

    def test_repr(self):
        r = _mcresult()
        assert 'MCResult' in repr(r)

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
        r = _mcresult(n_walkers=3, n_samples=50)
        tau = r.autocorrelation_time('energy')
        assert tau.shape == (3,)
        assert np.all(np.isfinite(tau))

    def test_gelman_rubin_near_one_for_iid(self):
        # IID samples from same distribution → R̂ ≈ 1
        r = _mcresult(n_walkers=4, n_samples=200, seed=42)
        rhat = r.gelman_rubin('energy')
        assert 0.8 < rhat < 1.3

    def test_gelman_rubin_needs_two_walkers(self):
        r = _mcresult(n_walkers=1)
        with pytest.raises(ValueError):
            r.gelman_rubin()

    def test_effective_sample_size_shape(self):
        r = _mcresult(n_walkers=3, n_samples=50)
        neff = r.effective_sample_size('energy')
        assert neff.shape == (3,)

    def test_table(self):
        r = _mcresult(n_temps=2, n_walkers=2, n_samples=10)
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
        r = _mcresult(n_walkers=nw, n_samples=ns)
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
        assert hc.n_steps == 40


# ═══════════════════════════════════════════════════════════════
# HistogramResult
# ═══════════════════════════════════════════════════════════════

class TestHistogramResult:
    @pytest.fixture()
    def hist(self):
        return _mcresult(n_temps=2, n_samples=50).bin(15)

    def test_get_returns_centers_and_counts(self, hist):
        centers, counts = hist.get('energy')
        assert len(centers) == 15
        assert len(counts) == 15
        assert counts.sum() > 0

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

class TestRunWalker:
    def _make_proposal(self, accept_energy):
        """Proposal that always returns a fixed energy."""
        def proposal(struct, rng):
            return struct, accept_energy, Counter({'Au': 4, 'Pt': 4})
        return proposal

    def _log_accept(self, e_before, e_after, c_before, c_after, beta, dmu):
        return -beta * (e_after - e_before)

    def test_all_accepted_when_energy_drops(self):
        struct = MagicMock()
        struct.symbols = ['Au'] * 4 + ['Pt'] * 4
        rng = np.random.default_rng(0)
        proposal = self._make_proposal(-100.0)  # very low → always accept
        s, e, r, n_prop, n_acc = _run_walker(
            struct, 0.0, 1.0, 0.0, rng, 10,
            [proposal], self._log_accept)
        assert n_acc == n_prop == 10
        assert e == -100.0

    def test_none_accepted_when_energy_rises(self):
        struct = MagicMock()
        struct.symbols = ['Au'] * 4 + ['Pt'] * 4
        rng = np.random.default_rng(0)
        proposal = self._make_proposal(1e6)  # very high → never accept
        s, e, r, n_prop, n_acc = _run_walker(
            struct, 0.0, 1000.0, 0.0, rng, 10,
            [proposal], self._log_accept)
        assert n_prop == 10
        assert n_acc == 0
        assert e == 0.0  # unchanged

    def test_returns_correct_tuple(self):
        struct = MagicMock()
        struct.symbols = ['Au'] * 4 + ['Pt'] * 4
        rng = np.random.default_rng(42)
        proposal = self._make_proposal(-1.0)
        result = _run_walker(struct, 0.0, 1.0, 0.0, rng, 5,
                             [proposal], self._log_accept)
        assert len(result) == 5  # struct, energy, rng, n_proposed, n_accepted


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
