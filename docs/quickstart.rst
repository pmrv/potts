Quick Start
===========

Installation
------------

.. code-block:: bash

   pip install -e .

Dependencies: numpy, scipy, pandas, tqdm, ase, fleche, click.

Minimal example
---------------

.. code-block:: python

   from ase.build import bulk
   from ase.calculators.emt import EMT
   from sgc import Semigrand, snoop

   atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 2)
   atoms.calc = EMT()

   # 1. Scout the chemical-potential landscape
   sp = snoop(atoms, elements=("Au", "Cu"), temperature=800, n=7)

   # 2. Run semi-grand canonical MC
   sampler = Semigrand(
       base=atoms,
       elements=("Au", "Cu"),
       n_walkers=4,
       burn_in=200,
       thin=5,
       seed=42,
       snoop_result=sp,
   )
   result = sampler.run(
       temperatures=[600, 1200],
       delta_mu=sp.delta_mus,
       n_steps=5000,
   )

   # 3. Analyse
   E = result.get("energy")
   df = result.table(["energy", "n_Au", "n_Cu"])
   print(result.summary())


Ensembles
---------

**Semi-grand canonical** (``Semigrand``): fixed total N, variable composition.
Each step randomly picks between a transmutation (flip one atom) and a
Kawasaki pair swap (exchange two unlike atoms).

**Canonical** (``Canonical``): fixed composition.  Only pair-swap moves,
so the B-fraction is exactly conserved.


Parallel tempering
------------------

Multiple temperatures or Δμ values activate replica exchange.  After
every sweep, adjacent rungs attempt a swap.  Swap rates are reported in
``result.replica_swap_rates``.
