# sgc benchmarks

Quick performance spot-checks with cProfile.  Not publication-quality
benchmarks — just enough to catch regressions or unexpected hotspots.

## Usage

```bash
python benchmark/bench.py                          # wall-clock times only
python benchmark/bench.py --profile                # + cProfile top-20
python benchmark/bench.py --workload run_sgcmc     # single workload
python benchmark/bench.py --profile --workload bin table  # subset
```

`.prof` files are saved to `benchmark/results/` when `--profile` is used.
Inspect them with `snakeviz` or `python -m pstats`.

## Workloads

| Name         | What it does                                        |
|--------------|-----------------------------------------------------|
| `snoop`      | Δμ reconnaissance on 8-atom EMT cell                |
| `run_sgcmc`  | Semigrand.run: 2T × 3Δμ × 2 walkers × 200 steps       |
| `run_cmc`    | Canonical.run: 2T × 2 walkers × 200 steps        |
| `bin`        | MCResult.bin(50) on a 4-walker × 1000-step result   |
| `table`      | MCResult.table on a 2T × 2Δμ × 4-walker × 500 run  |
| `run_walker` | Raw _run_walker loop (10k steps, fake calculator)    |

All workloads use a 2×2×2 FCC Au supercell (8 atoms) with ASE's EMT
calculator.

## Baseline results (2026-05-04, EMT on 8-atom cell)

```
snoop                              0.011s
Semigrand.run (2T×3dmu×2w×200)       39.606s
Canonical.run (2T×2w×200)      13.379s
MCResult.bin(50)                   0.070s
MCResult.table (2T×2dmu×4w×500)    0.008s
_run_walker (10k steps)            0.022s
```

## Profile summary

Nearly all time in `Semigrand.run` is spent in the ASE calculator:

```
  44%  neighborlist.build (Python neighbor list construction)
  22%  emt.calculate (pair-potential evaluation)
  14%  emt._get_neighbors (neighbor list queries)
   4%  calculator.check_state / compare_atoms
```

**sgc overhead is negligible** — `_run_walker` loop housekeeping is 0.17s
out of 50s (0.3%).  `Counter(symbols)` per step, proposal generation,
and Metropolis acceptance are all fast.

**`MCResult.bin`** spends time in a Python loop calling `np.searchsorted`
+ `np.clip` per sample.  At ~0.07s for 4000 samples (4w × 1000s) this
is fine, but for very large sample counts vectorizing the binning would
help.

**`MCResult.table`** is dominated by repeated `autocorrelation_time()`
calls (one per walker per condition per chain).  The FFT-based
autocorrelation itself is fast; the overhead is in the number of calls.
For 2T × 2Δμ × 4w × 3 chains = 48 calls total, this is 0.008s — not
a concern.

## Takeaways

1. **No sgc-side bottlenecks**.  The MC plumbing adds <1% overhead.
2. **Calculator cost dominates**.  For real workloads (MLIPs instead of
   EMT), the neighbor list cost may differ but the calculator will still
   dominate.
3. **`bin()` is O(n_samples) in Python** — could be vectorized with
   `np.digitize` if it ever becomes a bottleneck on large runs.
4. **`table()` autocorrelation calls scale with grid × walkers × chains**
   — acceptable for typical grids, would need caching for very large grids.
