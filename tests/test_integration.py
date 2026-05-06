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


def _n_cached(fn):
    """Number of calls stored in the fleche cache for *fn*."""
    return sum(1 for _ in fn.query())


# ═══════════════════════════════════════════════════════════════
# _execute caching
# ═══════════════════════════════════════════════════════════════
class TestExecuteCache:
    """Both MC classes should hit the fleche cache on a repeated run()."""

    def test_sgcmc_second_run_hits_cache(self, au4):
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                     burn_in=0, thin=1, seed=42)
        n_before = _n_cached(EnsembleMC._execute)
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        assert _n_cached(EnsembleMC._execute) == n_before + 1
        r2 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        assert _n_cached(EnsembleMC._execute) == n_before + 1
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))

    def test_canonical_second_run_hits_cache(self, au4):
        cmc = CanonicalMC(base=au4, elements=ELEMS, n_walkers=1,
                           burn_in=0, thin=1, seed=42)
        n_before = _n_cached(EnsembleMC._execute)
        r1 = cmc.run(temperatures=300, composition=0.25,
                      n_steps=3, progress=False)
        assert _n_cached(EnsembleMC._execute) == n_before + 1
        r2 = cmc.run(temperatures=300, composition=0.25,
                      n_steps=3, progress=False)
        assert _n_cached(EnsembleMC._execute) == n_before + 1
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))


# ═══════════════════════════════════════════════════════════════
# snoop caching
# ═══════════════════════════════════════════════════════════════
class TestSnoopCache:

    def test_second_snoop_hits_cache(self, au4):
        # Use a unique temperature to avoid collisions with other tests
        s1 = snoop(au4, elements=ELEMS, temperature=737, n=3,
                    min_solutes=1)
        n_after_first = _n_cached(_snoop_fn)
        s2 = snoop(au4, elements=ELEMS, temperature=737, n=3,
                    min_solutes=1)
        # Cache hit: no new entry
        assert _n_cached(_snoop_fn) == n_after_first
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
        n_after_first = _n_cached(MCResult.bin)
        h2 = result.bin(13)
        # Cache hit: no new entry
        assert _n_cached(MCResult.bin) == n_after_first
        first_cond = next(iter(h1.edges))
        first_obs = next(iter(h1.edges[first_cond]))
        np.testing.assert_array_equal(
            h1.edges[first_cond][first_obs],
            h2.edges[first_cond][first_obs],
        )
