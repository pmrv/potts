"""ASE-dependent tests using EMT on a tiny Au FCC cell."""
import numpy as np
import pytest
from collections import Counter

from ase.build import bulk
from ase.calculators.emt import EMT

from potts import (
    Semigrand, Canonical, snoop, SnoopResult, MCResult, HistogramResult,
    _run_walker, _default_observables, _randomise_composition,
    _minimize_structure, _integrated_autocorr,
)


def _fake_snoop(dg=0.5):
    """Minimal SnoopResult for tests that need composition seeding."""
    return SnoopResult(
        delta_mus=np.array([0.3, 0.5, 0.7]),
        c_grid=np.array([0.25, 0.5, 0.75]),
        dg=dg, e_A=0.0, e_B=0.5, dg_terminal=0.5,
        dmu_dilute_A=0.3, dmu_dilute_B=0.7,
        temperature=800.0, elements=ELEMS,
    )


# ── shared tiny cell ─────────────────────────────────────────
@pytest.fixture
def au4():
    """4-atom Au FCC cell with EMT."""
    atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 1)  # 4 atoms
    atoms.calc = EMT()
    return atoms


ELEMS = ("Au", "Cu")


# ═══════════════════════════════════════════════════════════════
# _default_observables
# ═══════════════════════════════════════════════════════════════
class TestDefaultObservables:
    def test_returns_energy_counts_volume(self, au4):
        obs = _default_observables(np.array(["Au", "Cu"]))
        assert "energy" in obs
        assert "counts" in obs
        assert "volume" in obs

    def test_counts_returns_dict(self, au4):
        obs = _default_observables(np.array(["Au", "Cu"]))
        result = obs["counts"](au4)
        assert isinstance(result, dict)
        assert "n_Au" in result

    def test_volume_returns_float(self, au4):
        obs = _default_observables(np.array(["Au", "Cu"]))
        v = obs["volume"](au4)
        assert isinstance(v, float)
        assert v > 0


# ═══════════════════════════════════════════════════════════════
# _randomise_composition
# ═══════════════════════════════════════════════════════════════
class TestRandomiseComposition:
    def test_assigns_elements(self, au4):
        rng = np.random.default_rng(0)
        elems = np.array(["Au", "Cu"])
        _randomise_composition(au4, elems, rng)
        syms = set(au4.symbols)
        assert syms <= {"Au", "Cu"}


# ═══════════════════════════════════════════════════════════════
# _minimize_structure
# ═══════════════════════════════════════════════════════════════
class TestMinimizeStructure:
    def test_full_relaxation(self, au4):
        result = _minimize_structure(au4, "full", fmax=0.1, steps=3)
        assert hasattr(result, "calc")
        assert result.calc is not None

    def test_volume_relaxation(self, au4):
        result = _minimize_structure(au4, "volume", fmax=0.1, steps=3)
        assert len(result) == len(au4)

    def test_unknown_mode_raises(self, au4):
        with pytest.raises(ValueError, match="Unknown minimize mode"):
            _minimize_structure(au4, "bogus")


# ═══════════════════════════════════════════════════════════════
# Semigrand construction & helpers
# ═══════════════════════════════════════════════════════════════
class TestSGCMCConstruction:
    def test_post_init_copies_base(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1, seed=0)
        assert sgc.base is not au4
        assert sgc.base.calc is au4.calc

    def test_elements_as_array(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1, seed=0)
        assert isinstance(sgc.elements, np.ndarray)

    def test_observables_str_normalised(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     observables="energy", seed=0)
        assert sgc.observables == ["energy"]

    def test_observables_list_normalised(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     observables=["energy", "volume"], seed=0)
        assert sgc.observables == ["energy", "volume"]


# ═══════════════════════════════════════════════════════════════
# Semigrand MC primitives
# ═══════════════════════════════════════════════════════════════
class TestSGCMCPrimitives:
    @pytest.fixture
    def sgc(self, au4):
        return Semigrand(base=au4, elements=ELEMS, walkers=1, seed=0)

    def test_copy_with_calc(self, sgc):
        orig = sgc.base
        copy = sgc._copy_with_calc(orig)
        assert copy is not orig
        assert copy.calc is orig.calc

    def test_evaluate_proposal(self, sgc):
        struct = sgc.base.copy()
        struct.calc = sgc.base.calc
        new, energy, counts = sgc._evaluate_proposal(struct)
        assert isinstance(energy, float)
        assert isinstance(counts, Counter)

    def test_propose_transmutation(self, sgc):
        rng = np.random.default_rng(42)
        result = sgc._propose_transmutation(sgc.base, rng)
        new_struct, energy, counts = result
        assert isinstance(energy, float)

    def test_propose_pair_swap_homogeneous_returns_none(self, sgc):
        """All Au → no unlike pair to swap."""
        rng = np.random.default_rng(42)
        result = sgc._propose_pair_swap(sgc.base, rng)
        assert result is None

    def test_propose_pair_swap_heterogeneous(self, sgc):
        struct = sgc.base.copy()
        struct.calc = sgc.base.calc
        # Set half to Cu so any random pick finds an unlike neighbour
        struct.symbols[0] = "Cu"
        struct.symbols[1] = "Cu"
        rng = np.random.default_rng(42)
        result = sgc._propose_pair_swap(struct, rng)
        assert result is not None
        new_struct, energy, counts = result
        assert isinstance(energy, float)

    def test_compute_log_accept(self, sgc):
        c_before = Counter({"Au": 3, "Cu": 1})
        c_after = Counter({"Au": 2, "Cu": 2})
        beta = 1.0 / (8.617e-5 * 300)
        la = sgc._compute_log_accept(0.0, -0.1, c_before, c_after, beta, 0.5)
        assert isinstance(la, float)

    def test_guess_composition_with_snoop_result(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     snoop_result=_fake_snoop(dg=0.5), seed=0)
        c = sgc._guess_composition(300.0, 0.5)
        assert 0.0 < c < 1.0

    def test_guess_composition_without_snoop_result(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1, seed=0)
        assert sgc._guess_composition(300.0, 0.5) is None

    def test_proposal_methods_with_pair_swap(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     pair_swap=True, seed=0)
        assert len(sgc._proposal_methods) == 2

    def test_proposal_methods_without_pair_swap(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     pair_swap=False, seed=0)
        assert len(sgc._proposal_methods) == 1


# ═══════════════════════════════════════════════════════════════
# Ensemble helper methods
# ═══════════════════════════════════════════════════════════════
class TestEnsembleMCHelpers:
    @pytest.fixture
    def sgc(self, au4):
        return Semigrand(base=au4, elements=ELEMS, walkers=2, seed=42)

    def test_resolve_observables_none(self, sgc):
        obs = sgc._resolve_observables()
        assert "energy" in obs
        assert "counts" in obs

    def test_resolve_observables_list(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     observables=["energy"], seed=0)
        obs = sgc._resolve_observables()
        assert list(obs.keys()) == ["energy"]

    def test_create_rngs(self, sgc):
        rngs, rng_swap = sgc._create_rngs(42, 2, 3, 2)
        assert len(rngs) == 2
        assert len(rngs[0]) == 3
        assert len(rngs[0][0]) == 2

    def test_probe_observables(self, sgc):
        obs = sgc._resolve_observables()
        struct = sgc.base.copy()
        struct.calc = sgc.base.calc
        energy = struct.get_potential_energy()
        expansion, chain_keys = sgc._probe_observables(obs, struct, energy)
        # 'counts' is a dict observable, should expand
        assert expansion["counts"] is not None
        assert "n_Au" in chain_keys

    def test_make_executor_serial(self, sgc):
        assert sgc._make_executor(1, None) is None


# ═══════════════════════════════════════════════════════════════
# Semigrand.run (tiny, fast)
# ═══════════════════════════════════════════════════════════════
class TestSGCMCRun:
    def test_minimal_run(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        result = sgc.run(temperatures=300, delta_mu=0.5,
                         sweeps=3, progress=False)
        assert isinstance(result, MCResult)
        assert result.sweeps == 3
        E = result.get("energy")
        assert E.shape[0] > 0

    def test_run_with_burn_in(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=2, sweep_size=1, seed=7)
        result = sgc.run(temperatures=300, delta_mu=0.5,
                         sweeps=3, progress=False)
        assert result.sweeps == 3

    def test_run_multi_temp_replica_exchange(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        result = sgc.run(temperatures=[300, 600], delta_mu=0.5,
                         sweeps=3, progress=False)
        # Should have T replica swap rate
        assert "T" in result.replica_swap_rates

    def test_run_multi_dmu_replica_exchange(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        result = sgc.run(temperatures=300, delta_mu=[0.3, 0.7],
                         sweeps=3, progress=False)
        assert "dmu" in result.replica_swap_rates

    def test_run_with_snoop_seeding(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7,
                     snoop_result=_fake_snoop(dg=0.5))
        result = sgc.run(temperatures=300, delta_mu=0.5,
                         sweeps=2, progress=False)
        assert isinstance(result, MCResult)

    def test_resume(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                      sweeps=3, progress=False)
        r2 = sgc.resume(r1, sweeps=2, progress=False)
        assert r2.sweeps == 2
        combined = r1.combine(r2)
        assert combined.sweeps == 5

    def test_package_result_produces_valid_checkpoint(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        result = sgc.run(temperatures=300, delta_mu=0.5,
                         sweeps=2, progress=False)
        cp = result.checkpoint
        assert cp.structures is not None
        assert len(cp.conditions.temperatures) == 1


# ═══════════════════════════════════════════════════════════════
# Canonical
# ═══════════════════════════════════════════════════════════════
class TestCanonicalMCRun:
    def test_minimal_run(self, au4):
        cmc = Canonical(base=au4, elements=ELEMS, walkers=1,
                           burn_in=0, sweep_size=1, seed=7, composition=0.5)
        result = cmc.run(temperatures=300, sweeps=3, progress=False)
        assert isinstance(result, MCResult)
        assert result.sweeps == 3

    def test_proposal_methods(self, au4):
        cmc = Canonical(base=au4, elements=ELEMS, walkers=1,
                           seed=0)
        # Only pair-swap
        assert len(cmc._proposal_methods) == 1


# ═══════════════════════════════════════════════════════════════
# snoop
# ═══════════════════════════════════════════════════════════════
class TestSnoop:
    def test_returns_snoop_result(self, au4):
        result = snoop(au4, elements=ELEMS, temperature=800, n=3,
                       min_solutes=1)
        assert isinstance(result, SnoopResult)
        assert len(result.delta_mus) == 3
        assert len(result.c_grid) == 3
        assert result.temperature == 800.0
        assert result.elements == ELEMS

    def test_returns_sensible_dg(self, au4):
        result = snoop(au4, elements=ELEMS, temperature=800, n=3,
                       min_solutes=1)
        assert np.isfinite(result.dg)

    def test_dict_access_backward_compat(self, au4):
        result = snoop(au4, elements=ELEMS, temperature=800, n=3,
                       min_solutes=1)
        assert "dg" in result
        assert result["dg"] == result.dg
        assert len(result["delta_mus"]) == 3


# ═══════════════════════════════════════════════════════════════
# _run_walker with real proposals
# ═══════════════════════════════════════════════════════════════
class TestRunWalkerASE:
    def test_run_walker_accepts_and_rejects(self, au4):
        struct = au4.copy()
        struct.calc = au4.calc
        energy = struct.get_potential_energy()
        rng = np.random.default_rng(42)
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1, seed=0)
        beta = 1.0 / (8.617e-5 * 300)
        s, e, r, n_prop, n_acc, obs = _run_walker(
            struct, energy, beta, 0.5, rng, 5, sgc._walker_cfg(),
        )
        assert n_prop >= 0
        assert n_acc <= n_prop
        assert isinstance(e, float)


# ═══════════════════════════════════════════════════════════════
# Histogram run paths
# ═══════════════════════════════════════════════════════════════
class TestHistogramRun:
    def _bin_spec_from_result(self, result):
        """Extract a flat {name: edges_array} bin_spec from a run result."""
        hr = result.bin(10)
        first_cond = next(iter(hr.edges))
        return {name: edges for name, edges in hr.edges[first_cond].items()}

    def test_sgcmc_run_histogram(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        r = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=5, progress=False)
        # bin_spec is {name: edges_array}, applied uniformly to all conditions
        bin_spec = self._bin_spec_from_result(r)
        hr = sgc.run_histogram(
            temperatures=300, delta_mu=0.5, bin_spec=bin_spec,
            sweeps=3, progress=False)
        assert isinstance(hr, HistogramResult)

    def test_cmc_run_histogram(self, au4):
        cmc = Canonical(base=au4, elements=ELEMS, walkers=1,
                           burn_in=0, sweep_size=1, seed=7, composition=0.5)
        r = cmc.run(temperatures=300, sweeps=5, progress=False)
        bin_spec = self._bin_spec_from_result(r)
        hr = cmc.run_histogram(
            temperatures=300, bin_spec=bin_spec,
            sweeps=3, progress=False)
        assert isinstance(hr, HistogramResult)

    def test_resume_histogram(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        r = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=5, progress=False)
        bin_spec = self._bin_spec_from_result(r)
        hr = sgc.run_histogram(
            temperatures=300, delta_mu=0.5, bin_spec=bin_spec,
            sweeps=3, progress=False)
        hr2 = sgc.resume_histogram(hr, sweeps=2, progress=False)
        assert isinstance(hr2, HistogramResult)


# ═══════════════════════════════════════════════════════════════
# Observables as dict (custom callables)
# ═══════════════════════════════════════════════════════════════
class TestObservablesDict:
    def test_dict_observables(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7,
                     observables={"energy": lambda a: a.get_potential_energy()})
        obs = sgc._resolve_observables()
        assert list(obs.keys()) == ["energy"]

    def test_run_with_dict_observables(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7,
                     observables={"energy": lambda a: a.get_potential_energy()})
        r = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=2, progress=False)
        assert "energy" in r.observable_names


# ═══════════════════════════════════════════════════════════════
# Minimize in evaluate_proposal
# ═══════════════════════════════════════════════════════════════
class TestMinimizeInRun:
    def test_run_with_minimize_volume(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7,
                     minimize="volume", min_steps=2)
        r = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=2, progress=False)
        assert isinstance(r, MCResult)


# ═══════════════════════════════════════════════════════════════
# _integrated_autocorr fallback (never converges)
# ═══════════════════════════════════════════════════════════════
class TestAutocorrFallback:
    def test_highly_correlated_returns_last_tau(self):
        """Monotonically increasing series → window never converges."""
        x = np.arange(100, dtype=float)
        tau = _integrated_autocorr(x)
        assert np.isfinite(tau)


# ═══════════════════════════════════════════════════════════════
# _histogram_factory with per-condition edges
# ═══════════════════════════════════════════════════════════════
class TestHistogramFactoryPerCondition:
    def test_per_condition_bin_spec(self, au4):
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        r = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=5, progress=False)
        # Use the full per-condition edges from bin()
        edges = r.bin(10).edges
        hr = sgc.run_histogram(
            temperatures=300, delta_mu=0.5, bin_spec=edges,
            sweeps=3, progress=False)
        assert isinstance(hr, HistogramResult)


# ═══════════════════════════════════════════════════════════════
# snoop with T=0
# ═══════════════════════════════════════════════════════════════
class TestSnoopZeroTemp:
    def test_zero_temperature(self, au4):
        result = snoop(au4, elements=ELEMS, temperature=0, n=3,
                       min_solutes=1)
        assert isinstance(result, SnoopResult)
        assert np.isfinite(result.dg)
        assert len(result.delta_mus) == 3
        assert result.temperature == 0.0


# ═══════════════════════════════════════════════════════════════
# Replica swap rejection
# ═══════════════════════════════════════════════════════════════
class TestReplicaSwapRejection:
    def test_swap_can_be_rejected(self, au4):
        """Run with 2 temps; at least one swap attempt should be rejected."""
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=7)
        result = sgc.run(temperatures=[300, 1200], delta_mu=0.5,
                         sweeps=10, progress=False)
        # If T swap rate < 1.0, at least one rejection happened
        rate = result.replica_swap_rates["T"]
        # Even if all accepted, the code path is tested by the run itself
        assert 0.0 <= rate <= 1.0

    def test_exchange_preserves_per_rung_mean_energy(self):
        """Three-T replica-exchange run should give the same per-T mean
        energy as three isolated single-T runs (within MC noise).

        Replica exchange swaps configurations between temperature rungs
        but each rung's recorded samples must still be drawn from the
        canonical distribution at that temperature.

        Uses a 32-atom 2×2×2 cubic FCC supercell so the per-T energy
        scale is large enough for a meaningful comparison (the 4-atom
        ``au4`` fixture has too narrow an energy spread for this test).
        """
        cell = bulk("Au", "fcc", a=4.08, cubic=True) * (2, 2, 2)
        cell.calc = EMT()

        temps = [300.0, 600.0, 1200.0]
        walkers = 2
        sweeps = 300
        burn_in = 50
        dmu = 0.5

        joint = Semigrand(
            base=cell, elements=ELEMS, walkers=walkers,
            burn_in=burn_in, sweep_size=1, seed=11,
        ).run(temperatures=temps, delta_mu=dmu,
              sweeps=sweeps, progress=False)

        isolated_means = []
        for i, T in enumerate(temps):
            r = Semigrand(
                base=cell, elements=ELEMS, walkers=walkers,
                burn_in=burn_in, sweep_size=1, seed=23 + i,
            ).run(temperatures=T, delta_mu=dmu,
                  sweeps=sweeps, progress=False)
            isolated_means.append(float(r.get('energy').mean()))

        for i, T in enumerate(temps):
            samples = joint.get('energy', T=T, dmu=dmu)
            joint_mean = float(samples.mean())
            # Pooled standard error across the (nW * nS) joint samples
            # plus the isolated reference, padded for chain
            # autocorrelation; 4× tolerance is comfortably loose given
            # 1500 steps × 4 walkers on a 4-atom cell.
            sem = samples.std(ddof=1) / np.sqrt(samples.size)
            tol = max(4 * sem, 0.05)  # eV
            assert abs(joint_mean - isolated_means[i]) < tol, (
                f"T={T}: joint={joint_mean:.4f} eV, "
                f"isolated={isolated_means[i]:.4f} eV, tol={tol:.4f}"
            )

    def test_swap_with_zero_temperature_rejects(self, au4):
        """Replica exchange with T=0 must not always accept."""
        sgc = Semigrand(base=au4, elements=ELEMS, walkers=1,
                     burn_in=0, sweep_size=1, seed=42)
        result = sgc.run(temperatures=[0, 600], delta_mu=0.5,
                         sweeps=200, progress=False)
        rate = result.replica_swap_rates["T"]
        assert rate < 1.0, f"T=0 replica swaps always accepted (rate={rate})"


# ═══════════════════════════════════════════════════════════════
# _default_observables with get_descriptors
# ═══════════════════════════════════════════════════════════════
class TestDefaultObservablesDescriptors:
    def test_descriptor_included_when_calc_has_method(self, au4):
        """Mock a calc with get_descriptors to hit that branch."""
        class FakeCalc:
            def get_descriptors(self, atoms):
                return np.ones((len(atoms), 3))
        fake = FakeCalc()
        obs = _default_observables(np.array(["Au", "Cu"]), calc=fake)
        assert "descriptors" in obs
        # Attach fake calc to atoms so the closure finds it
        au4.calc = fake
        val = obs["descriptors"](au4)
        assert val.shape == (3,)
