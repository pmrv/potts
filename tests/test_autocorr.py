"""Value-correctness tests for the autocorrelation estimator and the
thinning stride logic.

The estimator is checked against AR(1) processes, whose integrated
autocorrelation time has a closed form τ = (1 + φ) / (1 - φ).
"""
from __future__ import annotations

import numpy as np
import pytest

from potts._util import (
    _integrated_autocorr,
    _tau_stride,
    _thin_stride,
)


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    """Draw n samples from an AR(1) process x_t = phi * x_{t-1} + ε_t."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = eps[0] / np.sqrt(max(1.0 - phi * phi, 1e-12))  # stationary start
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def _ar1_tau(phi: float) -> float:
    """Closed-form integrated autocorrelation time of AR(1)."""
    return (1.0 + phi) / (1.0 - phi)


# ═══════════════════════════════════════════════════════════════
# _integrated_autocorr on AR(1)
# ═══════════════════════════════════════════════════════════════

class TestIntegratedAutocorrAR1:
    @pytest.mark.parametrize("phi", [0.0, 0.3, 0.5, 0.7, 0.9])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_estimate_within_factor_two(self, phi, seed):
        """τ̂ is within a factor of 2 of the closed-form τ.

        Sample size is chosen as max(2_000, 200 * τ_true) so the
        estimator has enough effectively-independent samples.
        """
        tau_true = _ar1_tau(phi)
        n = max(2_000, int(200 * tau_true))
        x = _ar1(phi, n, seed=seed)
        tau_hat = _integrated_autocorr(x)
        # iid limit (phi=0): τ_true = 1, allow a larger absolute slack.
        if phi == 0.0:
            assert 0.5 <= tau_hat <= 2.0, (tau_hat, tau_true)
        else:
            assert 0.5 * tau_true <= tau_hat <= 2.0 * tau_true, \
                (tau_hat, tau_true)

    @pytest.mark.parametrize("phi", [0.0, 0.3, 0.7])
    def test_estimate_finite_and_positive(self, phi):
        """τ̂ ≥ 0 and finite on a clean AR(1) sample."""
        tau_true = _ar1_tau(phi)
        n = max(2_000, int(200 * tau_true))
        x = _ar1(phi, n, seed=42)
        tau_hat = _integrated_autocorr(x)
        assert np.isfinite(tau_hat)
        assert tau_hat >= 0

    def test_iid_normal_tau_near_one(self):
        """For iid Gaussian (φ=0), the estimator should land near 1."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(10_000)
        tau_hat = _integrated_autocorr(x)
        assert 0.5 <= tau_hat <= 2.0


# ═══════════════════════════════════════════════════════════════
# Pathological inputs
# ═══════════════════════════════════════════════════════════════

class TestIntegratedAutocorrDegenerate:
    def test_constant_chain_returns_inf(self):
        """Regression: previously returned ≈ chain length due to FP drift
        in ``np.mean``, which collapsed downstream thinning. A constant
        chain has zero variance / zero effective samples → τ = +∞."""
        x = np.full(5000, 543.338496)
        tau = _integrated_autocorr(x)
        assert tau == float('inf')

    def test_tiny_constant_offset_returns_inf(self):
        """Same chain, just at a different magnitude."""
        x = np.full(5000, 1e-9)
        tau = _integrated_autocorr(x)
        assert tau == float('inf')

    def test_all_zero_chain_returns_inf(self):
        tau = _integrated_autocorr(np.zeros(100))
        assert tau == float('inf')

    def test_chain_with_tiny_jitter_above_floor_is_estimated(self):
        """A chain with std comparable to its magnitude is *not*
        flagged as degenerate (it's a genuine slow signal)."""
        rng = np.random.default_rng(0)
        x = 1.0 + 0.5 * rng.standard_normal(5000)
        tau = _integrated_autocorr(x)
        assert np.isfinite(tau)


# ═══════════════════════════════════════════════════════════════
# _tau_stride
# ═══════════════════════════════════════════════════════════════

class TestTauStride:
    def test_finite_tau_rounds(self):
        assert _tau_stride(3.4) == 3
        assert _tau_stride(3.6) == 4

    def test_below_one_floors_to_one(self):
        assert _tau_stride(0.4) == 1
        assert _tau_stride(0.0) == 1

    def test_nan_returns_one(self):
        assert _tau_stride(float('nan')) == 1

    def test_inf_returns_one(self):
        assert _tau_stride(float('inf')) == 1


# ═══════════════════════════════════════════════════════════════
# _thin_stride: aggregate τ across observables
# ═══════════════════════════════════════════════════════════════

class TestThinStride:
    def test_all_finite_uses_max(self):
        assert _thin_stride([2.0, 10.0, 5.0]) == 10

    def test_nan_entries_are_ignored(self):
        """A single NaN τ (e.g. constant observable) must not collapse
        the stride to its max — it should be filtered out."""
        # Regression for the volume-chain bug: previously the max
        # over a NaN-containing iterable propagated NaN → stride 1
        # silently *or* (worse) a degenerate τ = n → stride = n.
        assert _thin_stride([5.0, float('nan'), 10.0]) == 10

    def test_inf_entry_is_ignored(self):
        assert _thin_stride([5.0, float('inf'), 8.0]) == 8

    def test_all_nan_returns_one(self):
        assert _thin_stride([float('nan'), float('nan')]) == 1

    def test_empty_returns_one(self):
        assert _thin_stride([]) == 1

    def test_generator_input(self):
        # table() passes a generator, not a list — make sure that path works.
        assert _thin_stride(t for t in [2.0, 8.0, float('nan')]) == 8


# ═══════════════════════════════════════════════════════════════
# Structural invariants via hypothesis
# (cheap properties only; *not* value-correctness)
# ═══════════════════════════════════════════════════════════════

try:
    from hypothesis import given, settings, HealthCheck, strategies as st

    class TestThinStrideHypothesis:
        @given(taus=st.lists(
            st.one_of(
                st.floats(min_value=0.0, max_value=1e6,
                          allow_nan=False, allow_infinity=False),
                st.just(float('nan')),
                st.just(float('inf')),
            ),
            min_size=0, max_size=20))
        @settings(max_examples=100, deadline=None,
                  suppress_health_check=[HealthCheck.too_slow])
        def test_always_returns_positive_int(self, taus):
            s = _thin_stride(taus)
            assert isinstance(s, int)
            assert s >= 1

        @given(taus=st.lists(
            st.floats(min_value=0.0, max_value=1e6,
                      allow_nan=False, allow_infinity=False),
            min_size=1, max_size=20))
        @settings(max_examples=50, deadline=None,
                  suppress_health_check=[HealthCheck.too_slow])
        def test_monotone_in_finite_max(self, taus):
            """Without any nan/inf, the stride equals round(max τ) (≥1)."""
            s = _thin_stride(taus)
            expected = max(1, round(max(taus)))
            assert s == expected
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════
# End-to-end: MCResult.table no longer collapses on constant obs
# ═══════════════════════════════════════════════════════════════

class TestTableConstantObservableRegression:
    def test_table_ignores_constant_observable(self):
        """When one chain is constant (e.g. volume in fixed-cell MC),
        ``table(auto_thin=True)`` should still return roughly
        sweeps / τ_real rows per walker, not just 1.

        Regression for the bug where a constant observable's NaN/n-valued
        τ propagated through ``max(...)`` and collapsed every row.
        """
        from potts import MCResult, Conditions, Checkpoint

        # An "energy" chain that's mildly correlated (AR(1) φ=0.5),
        # walkers=2, sweeps=2000. A second observable "volume" is
        # constant — must not drive thinning.
        sweeps, walkers = 2000, 2
        cond = Conditions([300.0], [0.0], [[0.5]], ['Au', 'Cu'])
        cp = Checkpoint(cond, [[[None] * walkers]])
        key = cond.grid_keys()[0]
        chains = {
            key: {
                'energy': np.stack(
                    [_ar1(0.5, sweeps, seed=s) for s in range(walkers)]
                ),  # (nW, nS)
                'volume': np.full((walkers, sweeps), 543.338496),
            }
        }
        r = MCResult(
            chains=chains,
            acceptance_rates={key: np.full(walkers, 0.5)},
            replica_swap_rates={'T': 0.0, 'dmu': 0.0},
            checkpoint=cp,
            sweeps=sweeps,
        )
        # τ for AR(1) φ=0.5 is 3 → stride ≈ 3 → ~666 rows / walker.
        df = r.table(auto_thin=True)
        rows_per_walker = df.groupby('walker').size()
        # Before the fix this was 1 per walker. We don't pin the exact
        # number (autocorr is noisy) but assert it's substantially
        # larger than 1.
        assert rows_per_walker.min() > 100
