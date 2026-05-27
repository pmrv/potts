"""Integration tests: fleche caching across repeated calls."""
import numpy as np
import pytest

from ase.build import bulk
from ase.calculators.emt import EMT

from sgc import SGCMC, CanonicalMC, snoop
from sgc._samplers import EnsembleMC
from sgc._snoop import snoop as _snoop_fn
from sgc._results import MCResult


ELEMS = ("Au", "Cu")


@pytest.fixture
def au4():
    """4-atom Au FCC cell with EMT."""
    atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 1)
    atoms.calc = EMT()
    return atoms


def _last_timestart(fn):
    """Return the timestart of the most recent cache entry for *fn*."""
    return fn.query().table()["timestart"].iloc[-1]


# ═══════════════════════════════════════════════════════════════
# _execute caching
# ═══════════════════════════════════════════════════════════════
class TestExecuteCache:
    """Both MC classes should hit the fleche cache on a repeated run()."""

    def test_sgcmc_second_run_hits_cache(self, au4):
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                     burn_in=0, sweep_size=1, seed=42)
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                      sweeps=3, progress=False)
        ts1 = _last_timestart(EnsembleMC._execute)
        r2 = sgc.run(temperatures=300, delta_mu=0.5,
                      sweeps=3, progress=False)
        ts2 = _last_timestart(EnsembleMC._execute)
        assert ts1 == ts2, "cache was overwritten instead of hit"
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))

    def test_canonical_second_run_hits_cache(self, au4):
        cmc = CanonicalMC(base=au4, elements=ELEMS, n_walkers=1,
                           burn_in=0, sweep_size=1, seed=42, composition=0.25)
        r1 = cmc.run(temperatures=300, sweeps=3, progress=False)
        ts1 = _last_timestart(EnsembleMC._execute)
        r2 = cmc.run(temperatures=300, sweeps=3, progress=False)
        ts2 = _last_timestart(EnsembleMC._execute)
        assert ts1 == ts2, "cache was overwritten instead of hit"
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))

    def test_n_workers_does_not_partition_cache(self, au4):
        """n_workers is execution-strategy only and lives in fleche's
        ignore= list; runs differing only in n_workers must share the
        cache entry."""
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                    burn_in=0, sweep_size=1, seed=42)
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=3, progress=False, n_workers=1)
        ts1 = _last_timestart(EnsembleMC._execute)
        r2 = sgc.run(temperatures=300, delta_mu=0.5,
                     sweeps=3, progress=False, n_workers=2)
        ts2 = _last_timestart(EnsembleMC._execute)
        assert ts1 == ts2, "n_workers leaked into cache key"
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))


# ═══════════════════════════════════════════════════════════════
# snoop caching
# ═══════════════════════════════════════════════════════════════
class TestSnoopCache:

    def test_second_snoop_hits_cache(self, au4):
        s1 = snoop(au4, elements=ELEMS, temperature=737, n=3,
                    min_solutes=1)
        ts1 = _last_timestart(_snoop_fn)
        s2 = snoop(au4, elements=ELEMS, temperature=737, n=3,
                    min_solutes=1)
        ts2 = _last_timestart(_snoop_fn)
        assert ts1 == ts2, "cache was overwritten instead of hit"
        np.testing.assert_array_equal(s1.delta_mus, s2.delta_mus)
        assert s1.dg == s2.dg


# ═══════════════════════════════════════════════════════════════
# MCResult.bin caching
# ═══════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════
# Parallel run loop — end-to-end correctness
# ═══════════════════════════════════════════════════════════════
class _EMTWithDescriptors(EMT):
    """EMT with a fake ``get_descriptors`` to exercise the calc-internal
    observable path in parallel mode."""
    def get_descriptors(self, atoms):
        # one descriptor channel per atom: the local atomic number
        return np.asarray(atoms.numbers, dtype=float).reshape(-1, 1)


class TestParallelEndToEnd:
    def test_parallel_matches_serial_default_observables(self, au4):
        """Same seed → identical chains for energy / counts / volume,
        whether the walkers ran in-process or across loky workers.
        As-completed is order-agnostic on the result write-back because
        each walker's slot is keyed by (t, d, w)."""
        sampler = SGCMC(base=au4, elements=ELEMS, n_walkers=2,
                        burn_in=0, sweep_size=1, seed=123)
        # Bypass fleche cache: n_workers is in ignore=, so both calls
        # share a cache key — without rerun the second would hit and
        # we'd never exercise the parallel path.
        serial = sampler.run.rerun(
            sampler,
            temperatures=[300.0, 500.0], delta_mu=[0.0, 0.4],
            sweeps=6, progress=False, n_workers=1)
        parallel = sampler.run.rerun(
            sampler,
            temperatures=[300.0, 500.0], delta_mu=[0.0, 0.4],
            sweeps=6, progress=False, n_workers=2)
        for key in ('energy', 'n_Au', 'n_Cu'):
            np.testing.assert_allclose(
                serial.get(key), parallel.get(key),
                err_msg=f"chain mismatch on {key!r}")

    def test_parallel_descriptors_observable(self):
        """`descriptors` reads ``atoms.calc.get_descriptors`` — under
        n_workers>1 we strip the live calc on return, so this observable
        must be evaluated in the worker before the swap.  Regression
        guard for that fix."""
        atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 1)
        atoms.calc = _EMTWithDescriptors()
        sgc = SGCMC(base=atoms, elements=ELEMS, n_walkers=2,
                    burn_in=0, sweep_size=1, seed=7)
        r = sgc.run(temperatures=300.0, delta_mu=0.5,
                    sweeps=4, progress=False, n_workers=2)
        # descriptors → ndarray, stored under the single chain key.
        desc = r.get('descriptors')
        # 2 walkers × 4 steps concatenated, 1 descriptor channel.
        assert desc.shape == (8, 1)
        assert np.all(np.isfinite(desc))
        # Each entry is mean atomic number → between Cu (29) and Au (79).
        assert np.all(desc >= 29) and np.all(desc <= 79)


class TestBinCache:

    def test_second_bin_hits_cache(self, au4):
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                     burn_in=0, sweep_size=1, seed=99)
        result = sgc.run(temperatures=300, delta_mu=0.5,
                          sweeps=5, progress=False)
        h1 = result.bin(13)
        ts1 = _last_timestart(MCResult.bin)
        h2 = result.bin(13)
        ts2 = _last_timestart(MCResult.bin)
        assert ts1 == ts2, "cache was overwritten instead of hit"
        first_cond = next(iter(h1.edges))
        first_obs = next(iter(h1.edges[first_cond]))
        np.testing.assert_array_equal(
            h1.edges[first_cond][first_obs],
            h2.edges[first_cond][first_obs],
        )
