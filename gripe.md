# Gripes

Running log of small issues mentioned in passing, to be addressed later.
Format: `- YYYY-MM-DD — issue` (newest at bottom).

- 2026-05-20 — Add a `combine` flag to `resume` (and `resume_histogram`) so that `mcobject.resume(result, combine=True)` is equivalent to `result.combine(mcobject.resume(result))`.
- 2026-05-20 — Properly evaluate `test_exchange_preserves_per_rung_mean_energy` (tests/test_ase.py): chosen tolerance (4·SEM or 0.05 eV) is a rough heuristic; SEM ignores autocorrelation and the test isn't calibrated against a known-broken implementation. Want a principled tolerance (e.g. block bootstrap, or compare full energy distributions via KS), and a sanity check that an intentionally-broken exchange step fails the test.
- 2026-05-20 — `result.summary()` should print, not just return a string.
- 2026-05-22 — *Resolved.* Canonical MC results no longer carry a phantom `delta_mu` axis. The grid-major refactor (chains are `{GridKey: {obs: ndarray(walkers, sweeps, ...)}}`) keys results by `GridKey`, and canonical `GridKey`s omit `delta_mu` entirely; `Conditions.delta_mus` is empty for canonical. All result methods were updated to the grid-major layout.
- 2026-05-27 — *Resolved.* Dropped the `n_` prefix from public API: `n_walkers → walkers`, `n_workers → workers`, CLI flags `--n-walkers → --walkers`, `--n-workers → --workers`. `n_temps` and `n_dmus` kept their prefix (they disambiguate count vs. collection: `temperatures`/`delta_mus`).
- 2026-05-29 — Add (block) bootstrapping over results: resample chains (block-bootstrap to respect autocorrelation) to get error bars on means / derived quantities. Should work from an `MCResult` (per walker / per condition) and ideally feed `summary()` and `table()` uncertainty columns.
- 2026-05-27 — *Resolved.* `n_workers` was part of the sampler's fleche cache key. Filtering fields in `_attrs_digest` (e.g. via `metadata={'no_digest': True}`) does not work — fleche has two digest paths and the storage destructuring (`DigestedAttrs._field_items` in `fleche/storage/destructuring.py:155`) ignores `__digest__` overrides. Fix landed: moved `n_workers` off the sampler class entirely, threaded it through `run()` / `resume()` / `run_histogram()` / `_execute()` as a kwarg, and added it to each method's `@fl.fleche(ignore=('progress', 'n_workers'))`. Regression test `test_n_workers_does_not_partition_cache` guards it.
