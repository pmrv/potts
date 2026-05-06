"""Integration tests: fleche caching across repeated runs."""
import numpy as np
import pytest

from ase.build import bulk
from ase.calculators.emt import EMT

from sgc import SGCMC, CanonicalMC
from sgc._samplers import EnsembleMC


ELEMS = ("Au", "Cu")


@pytest.fixture
def au4():
    """4-atom Au FCC cell with EMT."""
    atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 1)
    atoms.calc = EMT()
    return atoms


def _n_cached():
    """Number of calls stored in the fleche cache for _execute."""
    return sum(1 for _ in EnsembleMC._execute.query())


class TestFlecheCacheIntegration:
    """Both MC classes should hit the fleche cache on a repeated run()."""

    def test_sgcmc_second_run_hits_cache(self, au4):
        sgc = SGCMC(base=au4, elements=ELEMS, n_walkers=1,
                     burn_in=0, thin=1, seed=42)
        n_before = _n_cached()
        r1 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        assert _n_cached() == n_before + 1
        r2 = sgc.run(temperatures=300, delta_mu=0.5,
                      n_steps=3, progress=False)
        # Cache hit: no new entry
        assert _n_cached() == n_before + 1
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))

    def test_canonical_second_run_hits_cache(self, au4):
        cmc = CanonicalMC(base=au4, elements=ELEMS, n_walkers=1,
                           burn_in=0, thin=1, seed=42)
        n_before = _n_cached()
        r1 = cmc.run(temperatures=300, composition=0.25,
                      n_steps=3, progress=False)
        assert _n_cached() == n_before + 1
        r2 = cmc.run(temperatures=300, composition=0.25,
                      n_steps=3, progress=False)
        # Cache hit: no new entry
        assert _n_cached() == n_before + 1
        np.testing.assert_array_equal(r1.get("energy"), r2.get("energy"))
