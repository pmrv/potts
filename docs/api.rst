API Reference
=============

Samplers
--------

.. autoclass:: sgc.SGCMC
   :members: run, run_histogram, resume, resume_histogram

.. autoclass:: sgc.CanonicalMC
   :members: run, run_histogram, resume, resume_histogram

.. autoclass:: sgc.EnsembleMC
   :members:

Snoop
-----

.. autofunction:: sgc.snoop

Results
-------

.. autoclass:: sgc.MCResult
   :members:

.. autoclass:: sgc.HistogramResult
   :members:

.. autoclass:: sgc.SnoopResult
   :members:

Data containers
---------------

.. autoclass:: sgc.Conditions
   :members:

.. autoclass:: sgc.Checkpoint
   :members:

Constants
---------

.. autodata:: sgc.kB
