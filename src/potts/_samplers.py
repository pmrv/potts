"""MC sampler classes: Ensemble (ABC), Semigrand, Canonical."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import attrs
from attrs import frozen, field
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import as_completed
from typing import Any, Callable, ClassVar, Dict, List, NamedTuple, Optional, Sequence, Tuple

import fleche as fl
from ase.calculators.singlepoint import SinglePointCalculator
from tqdm.auto import tqdm

from potts._util import (
    kB, _attrs_digest, _default_observables, _randomise_composition,
    _minimize_structure, _normalise_edges,
)
from potts._results import (
    GridKey, Conditions, Checkpoint, SnoopResult, MCResult, HistogramResult,
    _normalise_percondition_bins,
)
from potts._accumulators import _MCAccumulator, _HistogramAccumulator, _grid_key


# ═══════════════════════════════════════════════════════════════
# Worker process state
# ═══════════════════════════════════════════════════════════════
_WORKER_CALC = None  # set by _worker_init; reused across submits


def _worker_init(threads_per_worker, calc):
    """Called once per loky worker process.

    Caps BLAS/OpenMP threads and stashes the calculator in a module
    global so subsequent ``_run_walker`` calls can attach it to
    incoming structures without re-shipping the calc through IPC.
    """
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads_per_worker)
    global _WORKER_CALC
    _WORKER_CALC = calc


# ═══════════════════════════════════════════════════════════════
# Module-level MC primitives (no sampler reference → cheap to pickle)
# ═══════════════════════════════════════════════════════════════
def _evaluate_proposal_fn(new, minimize, min_fmax, min_steps):
    """Energy (+ optional relaxation) and counts for a mutated structure."""
    energy = new.get_potential_energy()
    if minimize is not None:
        new    = _minimize_structure(new, minimize, min_fmax, min_steps)
        energy = new.get_potential_energy()
    return new, energy, Counter(new.symbols)


def _copy_with_calc_fn(struct):
    """Deep-copy a structure, keeping the calculator reference."""
    new = struct.copy()
    new.calc = struct.calc
    return new


def _propose_pair_swap_fn(struct, rng, elements, minimize, min_fmax, min_steps):
    new = _copy_with_calc_fn(struct)
    atom_i = rng.integers(len(new))
    opposite_species_indices = np.flatnonzero(
        new.numbers != new.numbers[atom_i])
    if len(opposite_species_indices) == 0:
        return None
    atom_j = int(rng.choice(opposite_species_indices))
    sym_i, sym_j = str(new.symbols[atom_i]), str(new.symbols[atom_j])
    new.symbols[atom_i] = sym_j
    new.symbols[atom_j] = sym_i
    return _evaluate_proposal_fn(new, minimize, min_fmax, min_steps)


def _propose_transmutation_fn(struct, rng, elements, minimize, min_fmax, min_steps):
    new = _copy_with_calc_fn(struct)
    atom_i  = rng.integers(len(new))
    old_sym = str(new.symbols[atom_i])
    new_sym = str(elements[1]) if old_sym == str(elements[0]) else str(elements[0])
    new.symbols[atom_i] = new_sym
    return _evaluate_proposal_fn(new, minimize, min_fmax, min_steps)


def _compute_log_accept_fn(energy_before, energy_after,
                           counts_before, counts_after, beta, dmu, elem_B):
    delta_n_B = counts_after[elem_B] - counts_before[elem_B]
    delta     = energy_after - energy_before - dmu * delta_n_B
    if delta == 0:
        return 0.0
    return -beta * delta


class _WalkerCfg(NamedTuple):
    """Per-walker constants bundled for cheap pickling across IPC."""
    proposal_fns: tuple
    elements:    np.ndarray
    minimize:    Optional[str]
    min_fmax:    float
    min_steps:   int
    elem_B:      str
    observables: Optional[dict] = None


def _compute_observable_values(observables, struct, energy):
    """Evaluate every observable on *struct* once (calc must be live).

    'energy' is special-cased to avoid a redundant calc call.
    """
    return {
        name: (energy if name == 'energy' else fn(struct))
        for name, fn in observables.items()
    }


# ═══════════════════════════════════════════════════════════════
# Walker inner loop — free function, no access to sampler state
# ═══════════════════════════════════════════════════════════════
def _run_walker(struct, energy, beta, dmu, rng, sweeps, cfg,
                attach_worker_calc=False, record_observables=False):
    """Run *sweeps* MC moves for one walker at fixed (β, Δμ).

    Self-contained: all state is passed in and returned.  No access to
    the sampler instance or any shared mutable state is needed, so this
    function can be dispatched to a worker process as-is.

    Parameters
    ----------
    struct : ase.Atoms
        Current structure with calculator attached.
    energy : float
        Current potential energy (eV).
    beta : float
        Inverse temperature 1/(kB*T) in eV^-1.
    dmu : float
        Chemical-potential difference μ_B − μ_A in eV.
    rng : numpy.random.Generator
    sweeps : int
        Number of MC moves to perform.
    proposal_methods : list[callable]
        Each callable has signature ``(struct, rng) ->
        (new_struct, energy_after, counts_after) | None``.
    log_accept_fn : callable
        ``(E_before, E_after, counts_before, counts_after, beta, dmu)
        -> float``.

    Returns
    -------
    struct : ase.Atoms
        Structure after the last step (accepted or rejected).
    energy : float
        Energy of *struct*.
    rng : Generator
        Advanced random state.
    n_proposed : int
        Number of valid proposals (excludes invalid moves like
        single-species pair-swaps).
    n_accepted : int
        Number of accepted moves.
    """
    if attach_worker_calc:
        struct.calc = _WORKER_CALC
    n_proposed = n_accepted = 0
    proposal_fns = cfg.proposal_fns
    n_methods    = len(proposal_fns)
    for _ in range(sweeps):
        counts_before = Counter(struct.symbols)
        proposal_fn   = proposal_fns[rng.integers(n_methods)]
        result = proposal_fn(struct, rng, cfg.elements,
                             cfg.minimize, cfg.min_fmax, cfg.min_steps)
        if result is None:                       # invalid move
            continue
        new_struct, energy_after, counts_after = result
        n_proposed += 1
        log_a = _compute_log_accept_fn(
            energy, energy_after, counts_before, counts_after,
            beta, dmu, cfg.elem_B)
        if log_a >= 0 or (beta < np.inf and rng.random() < np.exp(log_a)):
            struct, energy = new_struct, energy_after
            n_accepted += 1
    # Observables must be evaluated while the live calc is still attached
    # (some observables, e.g. `descriptors`, depend on calc internals that
    # a SinglePointCalculator does not preserve).
    obs_values = None
    if record_observables and cfg.observables is not None:
        obs_values = _compute_observable_values(cfg.observables, struct, energy)
    if attach_worker_calc:
        # Replace the live calculator with a SinglePointCalculator carrying
        # just the final energy. Pickled return is then ~80 µs instead of
        # ~ms (initialised live calcs are large and slow to cloudpickle).
        # Main-proc code can still call .get_potential_energy() on the
        # returned structure.
        struct.calc = SinglePointCalculator(struct, energy=energy)
    return struct, energy, rng, n_proposed, n_accepted, obs_values


# ═══════════════════════════════════════════════════════════════
# Converters for Ensemble fields
# ═══════════════════════════════════════════════════════════════
def _copy_atoms(base):
    """Defensive copy of an ASE Atoms, preserving the calculator."""
    s = base.copy()
    s.calc = base.calc
    return s

def _normalise_observables(obs):
    """Coerce str/list/dict/None into the stored form."""
    if isinstance(obs, str):
        return [obs]
    if isinstance(obs, list):
        return list(obs)
    if obs is not None:
        return dict(obs)
    return obs


# ═══════════════════════════════════════════════════════════════
# Ensemble — base sampler (plumbing only)
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False, repr=False)
class Ensemble(ABC):
    """
    Immutable base sampler: algorithmic parameters and execution plumbing.

    Physical conditions (temperatures, composition / Δμ) are passed to
    ``run()``; the same instance can be reused across a parameter sweep.
    The calculator is assumed to be already attached to *base*; it is
    copied along with the structure at the start of each run.

    Subclasses must provide :attr:`_proposal_methods` and :meth:`run`.

    Parameters
    ----------
    base : ase.Atoms
        Template structure with calculator attached (defensively copied).
    elements : tuple[str, str]
        Element symbols ordered (A, B).
    walkers : int
        Independent chains per temperature rung.
    observables : dict[str, (Atoms) -> Any] | list[str] | str | None
        Quantities to record.  ``'energy'`` is special-cased.
        ``None`` -> all defaults.
    burn_in : int
        Steps to discard from the start.
    sweep_size : int
        MC moves per sweep.  One sample is recorded per production
        sweep; replica exchange is attempted after each sweep.
    minimize : 'full' | 'volume' | None
    min_fmax, min_steps : relaxation convergence.
    seed : int | None
        Fixed seed for reproducibility.
    """

    base: Any = field(converter=_copy_atoms)
    elements: Sequence = field(converter=np.asarray)
    burn_in: int = 0
    sweep_size: int = 1
    walkers: int = 4
    observables: Optional[Dict[str, Callable] | List[str] | str] = field(
        default=None, converter=_normalise_observables)
    minimize: Optional[str] = None
    min_fmax: float = 0.01
    min_steps: int = 100
    seed: Optional[int] = None

    __digest__ = _attrs_digest

    # Canonical samplers carry no μ axis; SGC ones do.  Drives whether
    # results emit temperature-only GridKeys and empty Conditions.delta_mus.
    _is_canonical: ClassVar[bool] = False

    # ── abstract interface ─────────────────────────────────────
    @abstractmethod
    def _guess_composition(self, T: float, dmu: float) -> Optional[float]:
        """Return an estimated B-fraction for a fresh walker at (T, Δμ).

        Called once per grid point in :meth:`_execute` before any walker is
        initialised.  Return ``None`` to draw a fully random composition
        instead of a targeted starting point.
        """

    @property
    @abstractmethod
    def _proposal_methods(self) -> list:
        """Return list of bound proposal callables for this ensemble.

        Retained for tests; not used in the hot path. Parallel and
        serial run loops use :attr:`_proposal_fns` (module-level
        functions) to avoid pickling ``self``.
        """

    @property
    @abstractmethod
    def _proposal_fns(self) -> tuple:
        """Return tuple of module-level proposal functions."""

    @abstractmethod
    def run(self, *args, **kwargs):
        """Execute an MC simulation.  Subclasses define the public signature."""

    # ── walker initialisation ─────────────────────────────────
    def _set_composition(self, struct, n_atoms_B, elements, rng):
        """Assign exactly *n_atoms_B* atoms of element B in random positions."""
        symbols = np.array(
            [str(elements[0])] * (len(struct) - n_atoms_B)
            + [str(elements[1])] * n_atoms_B
        )
        rng.shuffle(symbols)
        struct.set_chemical_symbols(symbols.tolist())

    def _init_fresh_walker(self, rng, elements, composition: Optional[float]):
        """Return a freshly initialised :class:`ase.Atoms` (no calc attached).

        *composition* is the value returned by :meth:`_guess_composition` for
        this grid point.  ``None`` means draw each atom's species independently
        at random; a float sets exactly that B-fraction.
        """
        struct = self.base.copy()
        if composition is not None:
            self._set_composition(struct, round(composition * len(struct)),
                                  elements, rng)
        else:
            _randomise_composition(struct, elements, rng)
        return struct

    def _init_walker(self, rng, initial_struct, elements,
                     composition: Optional[float]):
        """Prepare one walker: resume from *initial_struct* or call
        :meth:`_init_fresh_walker`.  Attaches the calculator and returns
        ``(struct, energy)``."""
        if initial_struct is not None:
            struct = initial_struct.copy()
        else:
            struct = self._init_fresh_walker(rng, elements, composition)
        struct.calc = self.base.calc
        return struct, struct.get_potential_energy()

    def _init_structures(self, n_temps, n_dmus, walkers, elements, rngs,
                         initial_structures, comp_grid):
        """Populate the walker grid.

        *comp_grid[t][d]* is the composition hint for that (T, Δμ) slot,
        pre-computed once by :meth:`_execute` via :meth:`_guess_composition`.
        All walkers at the same grid point share the same hint; each gets its
        own RNG for shuffling.
        """
        structures = []
        energies   = np.empty((n_temps, n_dmus, walkers))
        for t in range(n_temps):
            temp_structs = []
            for d in range(n_dmus):
                dmu_structs = []
                for w in range(walkers):
                    init = (initial_structures[t][d][w]
                            if initial_structures is not None else None)
                    struct, energy = self._init_walker(
                        rngs[t][d][w], init, elements, comp_grid[t][d])
                    dmu_structs.append(struct)
                    energies[t, d, w] = energy
                temp_structs.append(dmu_structs)
            structures.append(temp_structs)
        return structures, energies

    # ── shared continuations ───────────────────────────────────
    def _resume_delta_mus(self, conditions) -> np.ndarray:
        """Δμ grid to drive a continuation.

        Canonical results store no Δμ axis, but the internal loop still
        runs a single (Δμ = 0) column, so restore it here.
        """
        if self._is_canonical:
            return np.zeros(1)
        return conditions.delta_mus

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def resume(
        self,
        result: 'MCResult | HistogramResult',
        sweeps: int = 5000,
        progress: bool = True,
        workers: int = 1,
    ) -> 'MCResult':
        """
        Continue from final structures; return a fresh :class:`MCResult`.

        Physical conditions (temperatures, Δμ) are taken from *result*.
        No burn-in is applied.  Call ``result.combine(continuation)``
        explicitly to merge.
        """
        cp = result.checkpoint
        return self._execute(
            temps=cp.conditions.temperatures,
            delta_mus=self._resume_delta_mus(cp.conditions),
            sweeps=sweeps,
            burn_in=0,
            progress=progress,
            initial_structures=cp.structures,
            workers=workers,
        )

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def resume_histogram(
        self,
        result: 'HistogramResult',
        sweeps: int = 5000,
        progress: bool = True,
        workers: int = 1,
    ) -> 'HistogramResult':
        """
        Continue a histogram run from *result*'s final structures.

        Reuses *result*'s edges and transformers.  Returns a fresh
        :class:`HistogramResult`; call ``result.combine(continuation)``
        to merge counts.
        """
        transformer_map = dict(result.transformers)
        hist_factory = lambda obs, exp, keys, temps, dmus, nw, sweeps, canonical: \
            _HistogramAccumulator(obs, exp, keys, temps, dmus, nw, sweeps,
                                  result.edges, transformer_map, canonical)
        cp = result.checkpoint
        return self._execute(
            temps=cp.conditions.temperatures,
            delta_mus=self._resume_delta_mus(cp.conditions),
            sweeps=sweeps,
            burn_in=0,
            progress=progress,
            initial_structures=cp.structures,
            accumulator_factory=hist_factory,
            workers=workers,
        )

    # ── histogram helper ────────────────────────────────────────
    @staticmethod
    def _histogram_factory(bin_spec, transformers=None):
        """Build a ``_HistogramAccumulator`` factory from a bin specification.

        *bin_spec* can be:
        - ``{(T, dmu): {name: edges}}`` -- per-condition edges (passed through).
        - ``{name: edges_or_spec}`` -- flat spec, replicated for all conditions.
        """
        _per_condition = (bin_spec
                          and isinstance(next(iter(bin_spec)), (tuple, GridKey)))
        if _per_condition:
            edges = _normalise_percondition_bins(bin_spec)
        else:
            flat = {k: _normalise_edges(v) for k, v in bin_spec.items()}
        transformer_map = transformers or {}

        def factory(obs, exp, keys, temps, dmus, nw, sweeps, canonical):
            if _per_condition:
                full_edges = edges
            else:
                full_edges = {
                    _grid_key(temps, dmus, t, d, canonical): dict(flat)
                    for t in range(len(temps)) for d in range(len(dmus))
                }
            return _HistogramAccumulator(obs, exp, keys, temps, dmus, nw,
                                         sweeps, full_edges, transformer_map,
                                         canonical)
        return factory

    # ── MC primitives ─────────────────────────────────────────
    # Thin wrappers forwarding to module-level free functions. The free
    # functions are what the parallel hot path uses directly; binding
    # them to `self` would drag the entire sampler (and its calculator)
    # through cloudpickle on every submit.
    def _evaluate_proposal(self, new):
        return _evaluate_proposal_fn(
            new, self.minimize, self.min_fmax, self.min_steps)

    @staticmethod
    def _copy_with_calc(struct):
        return _copy_with_calc_fn(struct)

    def _propose_pair_swap(self, struct, rng):
        return _propose_pair_swap_fn(
            struct, rng, self.elements,
            self.minimize, self.min_fmax, self.min_steps)

    def _propose_transmutation(self, struct, rng):
        return _propose_transmutation_fn(
            struct, rng, self.elements,
            self.minimize, self.min_fmax, self.min_steps)

    def _compute_log_accept(self, energy_before, energy_after,
                            counts_before, counts_after, beta, dmu):
        return _compute_log_accept_fn(
            energy_before, energy_after, counts_before, counts_after,
            beta, dmu, str(self.elements[1]))

    def _walker_cfg(self, observables=None):
        """Build the constants bundle passed to ``_run_walker``."""
        return _WalkerCfg(
            proposal_fns=tuple(self._proposal_fns),
            elements=self.elements,
            minimize=self.minimize,
            min_fmax=self.min_fmax,
            min_steps=self.min_steps,
            elem_B=str(self.elements[1]),
            observables=observables,
        )

    def _try_replica_swap(self, t1, d1, t2, d2, w,
                          betas, delta_mus, structures, energies, rng_swap):
        """Attempt replica exchange between (t1,d1,w) and (t2,d2,w).

        Criterion:
            log α = (β1−β2)(E1−E2) + (N_B1−N_B2)(β2·Δμ2 − β1·Δμ1)

        Returns ``True`` if the swap was accepted.
        Mutates *structures* and *energies* in place.
        """
        elem_B   = str(self.elements[1])
        beta_1, beta_2 = betas[t1], betas[t2]
        dmu_1,  dmu_2  = delta_mus[d1], delta_mus[d2]
        energy_1 = energies[t1, d1, w]
        energy_2 = energies[t2, d2, w]
        n_B_1    = Counter(structures[t1][d1][w].symbols)[elem_B]
        n_B_2    = Counter(structures[t2][d2][w].symbols)[elem_B]
        # Guard against inf*0=nan when beta is inf (T=0).
        d_beta = beta_1 - beta_2
        d_E    = energy_1 - energy_2
        d_N    = n_B_1 - n_B_2
        # beta*dmu products: 0*inf → 0
        bdmu_1 = 0.0 if dmu_1 == 0 else beta_1 * dmu_1
        bdmu_2 = 0.0 if dmu_2 == 0 else beta_2 * dmu_2
        d_bdmu = bdmu_2 - bdmu_1
        term_E = 0.0 if d_beta == 0 or d_E == 0 else d_beta * d_E
        term_N = 0.0 if d_N == 0 or d_bdmu == 0 else d_N * d_bdmu
        # inf + (-inf) → reject (competing infinite terms are unresolvable)
        if np.isinf(term_E) and np.isinf(term_N) and np.sign(term_E) != np.sign(term_N):
            return False
        log_accept = term_E + term_N
        if log_accept > 0 or (np.isfinite(log_accept)
                              and rng_swap.random() < np.exp(log_accept)):
            (structures[t1][d1][w],
             structures[t2][d2][w]) = (structures[t2][d2][w],
                                       structures[t1][d1][w])
            energies[t1, d1, w], energies[t2, d2, w] = energy_2, energy_1
            return True
        return False

    def _mc_sweep(self, sweep_size,
                  betas, delta_mus, structures, energies,
                  rngs, rng_swap, n_accepted, n_proposed,
                  accumulator, n_temps, n_dmus, walkers,
                  executor, cfg, record_idx):
        """One full sweep: *sweep_size* MC moves per walker, then replica exchange.

        When *record_idx* is not ``None`` the final state of each walker is
        passed to the accumulator at that production-sample index.  Returns
        ``(t_acc, t_att, dmu_acc, dmu_att)`` replica-exchange counts for
        this sweep.
        """
        record = record_idx is not None

        def _apply(t, d, w, struct, energy, rng, n_proposed_, n_accepted_,
                   obs_values):
            rngs[t][d][w] = rng
            structures[t][d][w] = struct
            energies[t, d, w]   = energy
            n_proposed[t, d, w] += n_proposed_
            n_accepted[t, d, w] += n_accepted_
            if record:
                accumulator.record_values(t, d, w, obs_values, record_idx)

        if executor is None:
            for t in range(n_temps):
                for d in range(n_dmus):
                    for w in range(walkers):
                        _apply(t, d, w, *_run_walker(
                            structures[t][d][w], energies[t, d, w],
                            betas[t], delta_mus[d], rngs[t][d][w],
                            sweep_size, cfg,
                            attach_worker_calc=False,
                            record_observables=record))
        else:
            # Strip live calc before submit: struct.copy() yields a fresh
            # Atoms with .calc = None, so the live (initialised) calculator
            # is not pickled per call. Workers re-attach the module-global
            # _WORKER_CALC set by _worker_init.
            # Observables are evaluated in the worker too (while the live
            # calc is still attached); otherwise observables like
            # `descriptors` that rely on calc internals would fail because
            # the returned struct only carries a SinglePointCalculator.
            futures = {
                executor.submit(_run_walker,
                                structures[t][d][w].copy(),
                                energies[t, d, w],
                                betas[t], delta_mus[d], rngs[t][d][w],
                                sweep_size, cfg, True, record): (t, d, w)
                for t in range(n_temps)
                for d in range(n_dmus)
                for w in range(walkers)
            }
            for fut in as_completed(futures):
                t, d, w = futures[fut]
                _apply(t, d, w, *fut.result())

        return self._replica_exchange(
            n_temps, n_dmus, walkers,
            betas, delta_mus, structures, energies, rng_swap,
        )

    def _replica_exchange(self, n_temps, n_dmus, walkers,
                          betas, delta_mus, structures, energies, rng_swap):
        """Attempt replica swaps along T and Δμ ladders.

        Returns ``(t_acc, t_att, dmu_acc, dmu_att)``.
        """
        t_accepts = t_attempts = 0
        if n_temps > 1:
            for d in range(n_dmus):
                for t in range(n_temps - 1):
                    for w in range(walkers):
                        t_attempts += 1
                        if self._try_replica_swap(
                            t, d, t+1, d, w,
                            betas, delta_mus, structures, energies,
                            rng_swap,
                        ):
                            t_accepts += 1
        dmu_accepts = dmu_attempts = 0
        if n_dmus > 1:
            for t in range(n_temps):
                for d in range(n_dmus - 1):
                    for w in range(walkers):
                        dmu_attempts += 1
                        if self._try_replica_swap(
                            t, d, t, d+1, w,
                            betas, delta_mus, structures, energies,
                            rng_swap,
                        ):
                            dmu_accepts += 1
        return t_accepts, t_attempts, dmu_accepts, dmu_attempts

    # ── internal engine ───────────────────────────────────────
    def _resolve_observables(self):
        """Turn self.observables (None, list, or dict) into a callable dict."""
        obs_spec = self.observables
        calc = self.base.calc
        include_volume = self.minimize is not None
        if obs_spec is None:
            return _default_observables(
                self.elements, calc, include_volume=include_volume)
        if isinstance(obs_spec, list):
            all_defaults = _default_observables(
                self.elements, calc, include_volume=True)
            return {k: all_defaults[k] for k in obs_spec}
        return obs_spec

    @staticmethod
    def _create_rngs(seed, n_temps, n_dmus, walkers):
        """Build a deterministic 3-D RNG grid plus a swap RNG."""
        raw_seed = seed if seed is not None else np.random.SeedSequence().entropy
        child_seeds = np.random.SeedSequence(raw_seed).spawn(
            n_temps * n_dmus * walkers + 1)
        rngs = [
            [
                [np.random.Generator(np.random.MT19937(
                    child_seeds[(t * n_dmus + d) * walkers + w]))
                 for w in range(walkers)]
                for d in range(n_dmus)
            ]
            for t in range(n_temps)
        ]
        rng_swap = np.random.Generator(np.random.MT19937(child_seeds[-1]))
        return rngs, rng_swap

    @staticmethod
    def _probe_observables(observables, probe_struct, probe_energy):
        """Discover which observables return dicts (expansion map)."""
        expansion: Dict[str, Optional[List[str]]] = {}
        chain_keys: List[str] = []
        for obs_name, fn in observables.items():
            val = probe_energy if obs_name == 'energy' else fn(probe_struct)
            if isinstance(val, dict):
                keys = list(val.keys())
                expansion[obs_name] = keys
                chain_keys.extend(keys)
            else:
                expansion[obs_name] = None
                chain_keys.append(obs_name)
        return expansion, chain_keys

    @staticmethod
    def _make_executor(workers, calc):
        """Return a loky executor or None for serial execution.

        The calc is shipped once per worker via ``_worker_init`` and
        cached as a module global; subsequent submits never re-pickle it.
        """
        if workers > 1:
            import os
            from joblib.externals.loky import get_reusable_executor
            threads_per_worker = max(1, (os.cpu_count() or 1) // workers)
            return get_reusable_executor(
                max_workers=workers,
                initializer=_worker_init,
                initargs=(threads_per_worker, calc),
            )
        return None

    @staticmethod
    def _package_result(accumulator, n_accepted, n_proposed, structures,
                        temps, delta_mus, elements, comp_grid,
                        n_temps, n_dmus, walkers, sweeps,
                        t_accepts, t_attempts, dmu_accepts, dmu_attempts,
                        expansion, canonical):
        """Bundle mutable state into a frozen result object."""
        rates = n_accepted / np.maximum(n_proposed, 1)   # (nT, nD, nW)
        acceptance_rates = {
            _grid_key(temps, delta_mus, t, d, canonical): rates[t, d]
            for t in range(n_temps)
            for d in range(n_dmus)
        }
        final_structures = [
            [[structures[t][d][w].copy() for w in range(walkers)]
             for d in range(n_dmus)]
            for t in range(n_temps)
        ]
        if canonical:
            # No μ axis: drop delta_mus and the per-μ composition column.
            result_delta_mus = np.empty(0)
            comp_array = np.empty((n_temps, 0))
        else:
            result_delta_mus = delta_mus
            comp_array = np.array(
                [[float(comp_grid[t][d]) if comp_grid[t][d] is not None else np.nan
                  for d in range(n_dmus)]
                 for t in range(n_temps)],
                dtype=float,
            )
        checkpoint = Checkpoint(
            conditions=Conditions(
                temperatures=temps, delta_mus=result_delta_mus,
                compositions=comp_array, elements=elements,
            ),
            structures=final_structures,
        )
        return accumulator.build(
            acceptance_rates=acceptance_rates,
            replica_swap_rates={
                'T':   t_accepts / t_attempts if t_attempts > 0 else 0.0,
                'dmu': dmu_accepts / dmu_attempts if dmu_attempts > 0 else 0.0,
            },
            checkpoint=checkpoint,
            sweeps=sweeps,
            expansion=expansion,
        )

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def _execute(
        self,
        temps: np.ndarray,
        delta_mus: np.ndarray,
        sweeps: int,
        burn_in: int,
        progress: bool,
        initial_structures: Optional[List[List[List[Any]]]],
        accumulator_factory=None,
        composition: Optional[float] = None,
        workers: int = 1,
    ) -> 'MCResult | HistogramResult':
        elements  = self.elements
        sweep_size = self.sweep_size
        with np.errstate(divide='ignore'):
            betas = np.where(temps > 0, 1.0 / (kB * temps), np.inf)
        n_temps   = len(temps)
        n_dmus    = len(delta_mus)
        walkers = self.walkers

        executor    = self._make_executor(workers, self.base.calc)
        observables = self._resolve_observables()
        cfg         = self._walker_cfg(observables=observables)

        rngs, rng_swap = self._create_rngs(
            self.seed, n_temps, n_dmus, walkers)

        if composition is not None:
            comp_grid = [[composition] * n_dmus for _ in range(n_temps)]
        else:
            comp_grid = [
                [self._guess_composition(float(temps[t]), float(delta_mus[d]))
                 for d in range(n_dmus)]
                for t in range(n_temps)
            ]
        structures, energies = self._init_structures(
            n_temps, n_dmus, walkers, elements, rngs,
            initial_structures, comp_grid=comp_grid,
        )
        n_accepted = np.zeros((n_temps, n_dmus, walkers), dtype=np.intp)
        n_proposed = np.zeros((n_temps, n_dmus, walkers), dtype=np.intp)

        expansion, chain_keys = self._probe_observables(
            observables, structures[0][0][0], energies[0, 0, 0])

        canonical = self._is_canonical
        if accumulator_factory is None:
            accumulator_factory = _MCAccumulator
        accumulator = accumulator_factory(
            observables, expansion, chain_keys, temps, delta_mus, walkers,
            sweeps, canonical)

        t_accepts = t_attempts = dmu_accepts = dmu_attempts = 0
        total_sweeps = burn_in + sweeps

        # ── main loop ─────────────────────────────────────────
        iterator = (tqdm(range(total_sweeps), desc="MC ensemble")
                    if progress else range(total_sweeps))

        for sweep in iterator:
            ta, tat, da, dat = self._mc_sweep(
                sweep_size,
                betas, delta_mus, structures, energies,
                rngs, rng_swap, n_accepted, n_proposed,
                accumulator, n_temps, n_dmus, walkers,
                executor, cfg,
                record_idx=(sweep - burn_in if sweep >= burn_in else None),
            )
            t_accepts    += ta
            t_attempts   += tat
            dmu_accepts  += da
            dmu_attempts += dat

        return self._package_result(
            accumulator, n_accepted, n_proposed, structures,
            temps, delta_mus, elements, comp_grid,
            n_temps, n_dmus, walkers, sweeps,
            t_accepts, t_attempts, dmu_accepts, dmu_attempts,
            expansion=expansion, canonical=canonical,
        )


# ═══════════════════════════════════════════════════════════════
# Semigrand — semi-grand canonical sampler
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False)
class Semigrand(Ensemble):
    """
    Semi-grand canonical MC (fixed N, T, Δμ).

    Transmutation moves change one atom's identity; optional Kawasaki
    pair-swap moves preserve composition.  Parallel tempering across
    both T and Δμ ladders is supported.

    Parameters
    ----------
    pair_swap : bool
        Enable Kawasaki pair-swap moves.  When ``True``, each MC step
        randomly picks (50/50) between a transmutation (identity flip,
        changes composition) and a pair swap (exchange two unlike atoms,
        preserves composition).  The pair-swap acceptance uses only the
        energy change (Δμ drops out because dn = 0).
    snoop_result : SnoopResult or None
        Output of :func:`snoop`.  When set, ``snoop_result.dg`` is used
        to seed fresh walkers at the predicted equilibrium B-fraction
        ``c = 1 / (1 + exp[β(Δg − Δμ)])``, which can significantly
        reduce effective burn-in time.
        ``None`` (default) draws each atom's species uniformly at random.
    """

    pair_swap: bool = True
    snoop_result: Optional['SnoopResult'] = None

    def _guess_composition(self, T: float, dmu: float) -> Optional[float]:
        if self.snoop_result is None:
            return None
        dg = self.snoop_result.dg
        beta = 1.0 / (kB * T) if T > 0 else np.inf
        return 1.0 / (1.0 + np.exp(beta * (dg - dmu)))

    @property
    def _proposal_methods(self):
        if self.pair_swap:
            return [self._propose_pair_swap, self._propose_transmutation]
        return [self._propose_transmutation]

    @property
    def _proposal_fns(self):
        if self.pair_swap:
            return (_propose_pair_swap_fn, _propose_transmutation_fn)
        return (_propose_transmutation_fn,)

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def run(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        delta_mu: float | list[float] | npt.NDArray[float],
        sweeps: int = 5000,
        progress: bool = True,
        workers: int = 1,
    ) -> 'MCResult':
        """
        Execute a SGC-MC simulation.  Returns a frozen :class:`MCResult`.

        Passing multiple temperatures or ``delta_mu`` values activates
        replica exchange across those ladders.

        Parameters
        ----------
        temperatures : float or sequence (K).
        delta_mu     : Δμ = μ_B − μ_A (eV), scalar or sequence.
        sweeps       : Production sweeps per walker (excluding burn-in).
        progress     : Show tqdm bar.
        workers    : Worker processes for parallel walker dispatch.
                       1 = serial.  Excluded from the cache key (this
                       knob changes wall-time but not the chain).
        """
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        dmus  = np.atleast_1d(np.asarray(delta_mu,     dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=dmus,
            sweeps=sweeps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            workers=workers,
        )

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def run_histogram(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        delta_mu: float | list[float] | npt.NDArray[float],
        bin_spec: dict,
        sweeps: int = 5000,
        transformers: Optional[dict] = None,
        progress: bool = True,
        workers: int = 1,
    ) -> 'HistogramResult':
        """Run SGC-MC and accumulate samples into histograms in-flight."""
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        dmus  = np.atleast_1d(np.asarray(delta_mu,     dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=dmus,
            sweeps=sweeps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            accumulator_factory=self._histogram_factory(bin_spec, transformers),
            workers=workers,
        )


# ═══════════════════════════════════════════════════════════════
# Canonical — canonical sampler
# ═══════════════════════════════════════════════════════════════
@frozen(eq=False)
class Canonical(Ensemble):
    """
    Canonical MC (fixed N, V, T, composition).

    Only Kawasaki pair-swap moves are used; composition is exactly
    conserved throughout the run.

    Parameters
    ----------
    composition : float
        B-fraction (0-1).  All walkers start here; conserved by
        construction (pair-swap moves only).
    """

    composition: float = 0.5

    _is_canonical: ClassVar[bool] = True

    def _guess_composition(self, T: float, dmu: float) -> Optional[float]:
        return None  # composition is set on the instance

    @property
    def _proposal_methods(self):
        return [self._propose_pair_swap]

    @property
    def _proposal_fns(self):
        return (_propose_pair_swap_fn,)

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def run(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        sweeps: int = 5000,
        progress: bool = True,
        workers: int = 1,
    ) -> 'MCResult':
        """
        Execute a canonical MC simulation.  Returns a frozen :class:`MCResult`.

        Parameters
        ----------
        temperatures : float or sequence (K).
        sweeps       : Production sweeps per walker (excluding burn-in).
        progress     : Show tqdm bar.
        workers    : Worker processes for parallel walker dispatch.
                       1 = serial.  Excluded from the cache key.
        """
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=np.zeros(1),
            sweeps=sweeps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            composition=self.composition,
            workers=workers,
        )

    @fl.fleche(hash_code=True, ignore=('progress', 'workers'))
    def run_histogram(
        self,
        temperatures: float | list[float] | npt.NDArray[float],
        bin_spec: dict,
        sweeps: int = 5000,
        transformers: Optional[dict] = None,
        progress: bool = True,
        workers: int = 1,
    ) -> 'HistogramResult':
        """Run canonical MC and accumulate samples into histograms in-flight."""
        temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
        return self._execute(
            temps=temps,
            delta_mus=np.zeros(1),
            sweeps=sweeps,
            burn_in=self.burn_in,
            progress=progress,
            initial_structures=None,
            accumulator_factory=self._histogram_factory(bin_spec, transformers),
            composition=self.composition,
            workers=workers,
        )
