"""
Ensemble Semi-Grand Canonical Monte Carlo
==========================================

Overview
--------
Samples a binary alloy in the semi-grand canonical ensemble (fixed N, T, Δμ)
using Metropolis MC with optional parallel tempering (replica exchange) across
a ladder of temperatures.

Design
------
- **EnsembleMC** — frozen attrs base class holding algorithmic parameters
  (walkers, steps, thinning, relaxation, RNG seed, ...).  Physical conditions
  are passed to ``run()``; the same sampler instance can be reused.
  **SGCMC** (semi-grand canonical) and **CanonicalMC** are concrete subclasses.

- **MCResult** — frozen attrs class returned by ``run()``.  Holds every
  recorded observable chain indexed as ``chains[name]`` with shape
  ``(n_temps, n_dmus, walkers, sweeps, ...)``, plus diagnostic methods
  (autocorrelation time, Gelman-Rubin R-hat, effective sample size).

- **Observables** — a ``dict[str, Callable[[Atoms], Any]]`` mapping names
  to functions evaluated on the current structure after each MC step
  (accept *or* reject).

  - ``'energy'`` is special-cased to reuse the cached MC energy.
  - If a callable returns a **dict**, each key-value pair is stored as
    a separate named chain.  The original observable name is consumed
    and does not appear in the result; only the dict keys do.  This is
    discovered once via a probe call before the main loop.

  Defaults::

      {
          'energy':      <cached MC energy>,
          'counts':      Counter(symbols) -> n_A, n_B, ...
          'volume':      cell volume,
          'descriptors': calc.get_descriptors (when supported by calc),
      }

Usage
-----
    sampler = SGCMC(base, elements=('A', 'B'), burn_in=500, sweep_size=5)
    result  = sampler.run(temperatures=[300, 600, 1200], delta_mu=-0.1, sweeps=5000)

    # Canonical MC (fixed composition):
    cmc    = CanonicalMC(base, elements=('A', 'B'), burn_in=500, sweep_size=5,
                         composition=0.25)
    result = cmc.run(temperatures=[300, 600], sweeps=5000)

    E     = result.get('energy')                    # 300 K, all walkers, flat
    n_A   = result.get('n_A')
    rhat  = result.gelman_rubin()
    E_ind = result.get('energy', auto_thin=True)    # thinned by tau
    df    = result.table(['energy', 'n_A', 'n_B'])  # long-form DataFrame
"""

from sgc._util import (
    kB,
    _integrated_autocorr,
    _tau_stride,
    _condition_key,
    _combine_stats,
    _normalise_edges,
    _default_observables,
    _randomise_composition,
    _minimize_structure,
)
from sgc._results import (
    GridKey,
    Conditions,
    Checkpoint,
    SnoopResult,
    MCResult,
    HistogramResult,
)
from sgc._accumulators import (
    _MCAccumulator,
    _HistogramAccumulator,
)
from sgc._samplers import (
    EnsembleMC,
    SGCMC,
    CanonicalMC,
    _run_walker,
)
from sgc._snoop import snoop

__all__ = [
    'kB',
    'GridKey',
    'Conditions',
    'Checkpoint',
    'SnoopResult',
    'MCResult',
    'HistogramResult',
    'EnsembleMC',
    'SGCMC',
    'CanonicalMC',
    'snoop',
]
