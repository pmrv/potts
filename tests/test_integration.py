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
                     burn_in=0, thin=1, seed=42)
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        ts1 = _last_timestart(EnsembleMC._execute)
        r2 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        ts2 = _last_timestart(EnsembleMC._execute)
        assert ts1 == ts2, "cache was overwritten instead of hit"
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))

    def test_canonical_second_run_hits_cache(self, au4):
        cmc = CanonicalMC(base=au4, elements=ELEMS, n_walkers=1,
                           burn_in=0, thin=1, seed=42, composition=0.25)
        r1 = cmc.run(temperatures=300, n_steps=3, progress=False)
        ts1 = _last_timestart(EnsembleMC._execute)
        r2 = cmc.run(temperatures=300, n_steps=3, progress=False)
        ts2 = _last_timestart(EnsembleMC._execute)
        assert ts1 == ts2, "cache was overwritten instead of hit"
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
class TestBinCache:

    def test_second_bin_hits_cache(self, au4):
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                     burn_in=0, thin=1, seed=99)
        result = sgc.run(temperatures=300, delta_mu=0.5,
                          n_steps=5, progress=False)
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
