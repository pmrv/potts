#!/usr/bin/env python
"""
Benchmark & cProfile spot-checks for sgc.

Runs small workloads through the main code paths, prints wall-clock times
and cProfile top-20 cumulative hotspots.  The goal is to catch obvious
regressions or unexpected hotspots, not to produce publication-quality
timings.

Workloads
---------
1. snoop              — 4-atom cell, EMT
2. Semigrand.run          — 4-atom cell, 2T×3dmu×2w, 200 steps
3. Canonical.run    — 4-atom cell, 2T×2w, 200 steps
4. MCResult.bin       — bin a 1000-sample result into 50 bins
5. MCResult.table     — build a long-form DataFrame
6. _run_walker        — raw inner loop, 1000 steps

Usage
-----
    python benchmark/bench.py              # all benchmarks
    python benchmark/bench.py --profile    # + cProfile dumps per workload
    python benchmark/bench.py --workload snoop run_sgcmc  # subset
"""
from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time
from collections import Counter
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from potts import (
    Semigrand, Canonical, snoop, MCResult, _run_walker,
)

# ── helpers ──────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent / "results"


def _atoms():
    """Small 32-atom Au FCC supercell with EMT."""
    atoms = bulk("Au", "fcc", a=4.08) * (2, 2, 2)
    atoms.calc = EMT()
    return atoms


def _timed(label, fn, *, profile=False):
    """Run *fn*, print elapsed time, optionally cProfile it."""
    if profile:
        pr = cProfile.Profile()
        t0 = time.perf_counter()
        pr.enable()
        result = fn()
        pr.disable()
        elapsed = time.perf_counter() - t0
        print(f"  {label:30s}  {elapsed:8.3f}s")
        _print_profile(pr, label)
        _save_profile(pr, label)
    else:
        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        print(f"  {label:30s}  {elapsed:8.3f}s")
    return result


def _print_profile(pr, label, n=20):
    """Print top-N cumulative hotspots."""
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(n)
    print(f"\n  ── cProfile top-{n} ({label}) ──")
    for line in s.getvalue().splitlines():
        print(f"    {line}")
    print()


def _save_profile(pr, label):
    """Dump .prof file for later inspection with snakeviz / pstats."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = label.replace(" ", "_").replace("/", "_")
    path = RESULTS_DIR / f"{safe}.prof"
    pr.dump_stats(str(path))
    print(f"    Saved {path}")


# ── workloads ────────────────────────────────────────────────

def bench_snoop(profile=False):
    atoms = _atoms()
    return _timed("snoop", lambda: snoop(
        atoms, elements=("Au", "Cu"), temperature=800, n=7,
    ), profile=profile)


def bench_run_sgcmc(profile=False):
    atoms = _atoms()
    sp = snoop(atoms, elements=("Au", "Cu"), temperature=800, n=3)
    sampler = Semigrand(
        base=atoms, elements=("Au", "Cu"),
        walkers=2, burn_in=50, thin=5, seed=0, snoop_result=sp,
    )

    def go():
        return sampler.run(
            temperatures=[600, 1200], delta_mu=sp.delta_mus,
            n_steps=200, progress=False,
        )
    return _timed("Semigrand.run (2T×3dmu×2w×200)", go, profile=profile)


def bench_run_cmc(profile=False):
    atoms = _atoms()
    sampler = Canonical(
        base=atoms, elements=("Au", "Cu"),
        walkers=2, burn_in=50, thin=5, seed=0,
        composition=0.5,
    )

    def go():
        return sampler.run(temperatures=[600, 1200],
                           n_steps=200, progress=False)
    return _timed("Canonical.run (2T×2w×200)", go, profile=profile)


def bench_bin(profile=False):
    """Bin a moderately-sized MCResult."""
    atoms = _atoms()
    sampler = Semigrand(
        base=atoms, elements=("Au", "Cu"),
        walkers=4, burn_in=0, thin=1, seed=0,
    )
    result = sampler.run(temperatures=800, delta_mu=0.0,
                         n_steps=1000, progress=False)
    return _timed("MCResult.bin(50)", lambda: result.bin(50),
                  profile=profile)


def bench_table(profile=False):
    """Build a long-form DataFrame from a moderately-sized result."""
    atoms = _atoms()
    sampler = Semigrand(
        base=atoms, elements=("Au", "Cu"),
        walkers=4, burn_in=0, thin=1, seed=0,
        observables=["energy", "counts"],
    )
    result = sampler.run(temperatures=[600, 1200],
                         delta_mu=[0.0, 0.5],
                         n_steps=500, progress=False)
    return _timed("MCResult.table (2T×2dmu×4w×500)",
                  lambda: result.table(["energy", "n_Au", "n_Cu"]),
                  profile=profile)


def bench_run_walker(profile=False):
    """Raw inner loop with a trivial calculator stand-in."""
    class _FakeStruct:
        def __init__(self, symbols):
            self.symbols = list(symbols)

    symbols = ["Au"] * 2 + ["Cu"] * 2
    struct = _FakeStruct(symbols)
    rng = np.random.default_rng(0)

    def proposal(struct, rng):
        return struct, -1.0, Counter(struct.symbols)

    def log_accept(e_before, e_after, c_before, c_after, beta, dmu):
        return -beta * (e_after - e_before)

    def go():
        return _run_walker(struct, 0.0, 1.0, 0.0, rng, 10_000,
                           [proposal], log_accept)
    return _timed("_run_walker (10k steps)", go, profile=profile)


# ── registry ─────────────────────────────────────────────────

WORKLOADS = {
    "snoop":       bench_snoop,
    "run_sgcmc":   bench_run_sgcmc,
    "run_cmc":     bench_run_cmc,
    "bin":         bench_bin,
    "table":       bench_table,
    "run_walker":  bench_run_walker,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", action="store_true",
                        help="Enable cProfile for each workload")
    parser.add_argument("--workload", nargs="*", default=None,
                        choices=list(WORKLOADS), metavar="NAME",
                        help="Run only these workloads (default: all)")
    args = parser.parse_args()

    names = args.workload or list(WORKLOADS)
    print(f"\n{'=' * 52}")
    print(f"  sgc benchmarks  (profile={'ON' if args.profile else 'off'})")
    print(f"{'=' * 52}")

    for name in names:
        WORKLOADS[name](profile=args.profile)

    print(f"{'=' * 52}\n")


if __name__ == "__main__":
    main()
