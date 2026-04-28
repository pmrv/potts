sgc documentation
=================

Ensemble (semi-)grand canonical Monte Carlo for binary alloys, built on
`ASE <https://wiki.fysik.dtu.dk/ase/>`_.

``sgc`` runs Metropolis MC with multiple independent walkers and optional
parallel tempering across temperature and chemical-potential ladders.
Results are returned as immutable, analysis-ready objects with built-in
diagnostics (autocorrelation time, Gelman--Rubin R-hat, effective sample
size).

.. toctree::
   :maxdepth: 2
   :caption: Contents

   quickstart
   api
   tutorials/01_quickstart
   tutorials/02_analysis
   tutorials/03_advanced
