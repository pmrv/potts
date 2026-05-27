"""CLI entry point for the sgc package."""
from sgc import SGCMC, CanonicalMC, snoop

import os
import pickle
import sys
import click
import fleche as fl
from fleche.config import cache_from_config
from pathlib import Path

# ── helpers ───────────────────────────────────────────────

def _load_structure(path):
    try:
        from ase.io import read
    except ImportError:
        click.echo("ASE is required: pip install ase", err=True)
        sys.exit(1)
    try:
        return read(path)
    except Exception as e:
        raise click.BadParameter(f"Cannot read structure '{path}': {e}",
                                 param_hint="STRUCTURE")

def _load_calc(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        raise click.BadParameter(f"Cannot unpickle calculator '{path}': {e}",
                                 param_hint="--calc")

def _load_result(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def _save(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    click.echo(f"Saved {path}")

# ── output naming ────────────────────────────────────────

def _fmt_floats(values, precision=2):
    """Compact representation of a list of floats for filenames."""
    if len(values) == 1:
        return f"{values[0]:.{precision}f}"
    return f"{values[0]:.{precision}f}-{values[-1]:.{precision}f}"

def _result_stem(calc_path, structure_path, temperatures, delta_mus=None,
                 composition=None):
    """Build a descriptive filename stem from run parameters."""
    calc_name = Path(calc_path).stem
    struct_name = Path(structure_path).stem
    t_part = f"T{_fmt_floats(sorted(temperatures), 0)}"
    if composition is not None:
        grid_part = f"x{composition:.2f}"
    elif delta_mus is not None:
        grid_part = f"dmu{_fmt_floats(sorted(delta_mus))}"
    else:
        grid_part = ""
    parts = [calc_name, struct_name, t_part]
    if grid_part:
        parts.append(grid_part)
    return "_".join(parts)

# Common sampler options shared by run / run-cmc
_sampler_opts = [
    click.option('--calc',       required=True, metavar='PATH',
                 help='Pickled ASE calculator.'),
    click.option('--n-walkers',  default=4,     show_default=True,
                 help='Independent walkers per grid point.'),
    click.option('--burn-in',    default=0,     show_default=True,
                 help='Steps discarded at the start.'),
    click.option('--sweep-size',       default=1,     show_default=True,
                 help='MC moves per sweep (one sample recorded per sweep).'),
    click.option('--sweeps',    default=500,  show_default=True,
                 help='Production steps per walker.'),
    click.option('--epochs',     default=1,     show_default=True,
                 help='Number of sequential runs.  Epoch 1 uses run(), '
                      'subsequent epochs resume from the previous checkpoint.  '
                      'Each epoch\'s MCResult is saved individually; the final '
                      'output is an accumulated HistogramResult.  '
                      'When epochs=1 the raw MCResult is saved instead.'),
    click.option('--bins',       default=100,   show_default=True,
                 help='Histogram bins per observable (used when --epochs > 1).'),
    click.option('--minimize',   default=None,
                 type=click.Choice(['full', 'volume']),
                 help='Relax after each accepted move.'),
    click.option('--min-fmax',   default=0.01,  show_default=True,
                 help='Relaxation convergence force (eV/Å).'),
    click.option('--min-steps',  default=100,   show_default=True,
                 help='Max relaxation steps.'),
    click.option('--n-workers',  default=1,     show_default=True,
                 help='Worker processes for parallel move evaluation.  '
                      '1 = serial.  >1 uses joblib loky process pool.'),
    click.option('--seed',       default=None,  type=int,
                 help='RNG seed for reproducibility.'),
    click.option('--outdir', '-o', default='results', show_default=True,
                 help='Output directory for result pickles.'),
    click.option('--progress/--no-progress', default=True, show_default=True,
                 help='Show tqdm progress bar.'),
]

def _add_options(options):
    def decorator(fn):
        for opt in reversed(options):
            fn = opt(fn)
        return fn
    return decorator

# ── settings printer ──────────────────────────────────────

def _print_settings(**kwargs):
    width = max(len(k) for k in kwargs) + 2
    click.echo("\n" + "═" * 42)
    click.echo("  Settings")
    click.echo("═" * 42)
    for k, v in kwargs.items():
        click.echo(f"  {k:<{width}}: {v}")
    click.echo("═" * 42 + "\n")

# ── epoch accumulation helper ──────────────────────────────

def _run_epochs(sampler, first_result, epochs, bins, sweeps, outdir, stem,
                progress, n_workers=1):
    """Save per-epoch results and accumulate a HistogramResult.

    When ``epochs == 1`` the raw :class:`MCResult` is saved as
    ``{stem}.pkl``.  When ``epochs > 1`` each epoch's MCResult is
    written as ``{stem}_epoch_NNN.pkl`` and the accumulated
    HistogramResult is written as ``{stem}.pkl``.
    """
    if epochs == 1:
        _save(first_result, os.path.join(outdir, f"{stem}.pkl"))
        return

    _save(first_result, os.path.join(outdir, f"{stem}_epoch_001.pkl"))
    hist = first_result.bin(bins)

    result = first_result
    for epoch in range(2, epochs + 1):
        click.echo(f"Epoch {epoch}/{epochs}")
        result = sampler.resume(result, sweeps=sweeps, progress=progress,
                                n_workers=n_workers)
        _save(result, os.path.join(outdir, f"{stem}_epoch_{epoch:03d}.pkl"))
        hist = hist.combine(result.bin(hist.edges))
    _save(hist, os.path.join(outdir, f"{stem}.pkl"))

# ── fleche cache setup ────────────────────────────────────

_DEFAULT_CACHE_DIR = os.path.join('.sgc', 'cache')

def _sgc_cache(cache_dir: str) -> fl.caches.BaseCache:
    """Build a persistent fleche cache rooted under *cache_dir*."""
    return cache_from_config({
        'values': {'type': 'cloudpickle', 'root': os.path.join(cache_dir, 'values')},
        'calls':  {'type': 'cloudpickle', 'root': os.path.join(cache_dir, 'calls')},
    })

# ── CLI root ──────────────────────────────────────────────

@click.group()
@click.option('--cache-dir', default=_DEFAULT_CACHE_DIR, show_default=True,
              envvar='SGC_CACHE_DIR',
              help='Fleche cache directory for memoised MC results.')
@click.pass_context
def cli(ctx, cache_dir):
    """Ensemble (Semi-)Grand Canonical Monte Carlo."""
    ctx.ensure_object(dict)
    sgc_cache = _sgc_cache(cache_dir)
    cm = fl.cache(sgc_cache)
    cm.__enter__()
    ctx.call_on_close(lambda: cm.__exit__(None, None, None))

# ── run ───────────────────────────────────────────────────

@cli.command('run')
@click.argument('structure', metavar='STRUCTURE')
@click.option('-T', '--temperatures', multiple=True, type=float, required=True,
              help='Temperature(s) in K.  Repeat for a ladder.')
@click.option('--dmu', multiple=True, type=float, default=(),
              help='Δμ values in eV.  Repeat for a ladder.  '
                   'Omit to auto-determine via snoop.')
@click.option('--elements', required=True,
              help='Comma-separated element pair "A,B".')
@click.option('--pair-swap/--no-pair-swap', default=True, show_default=True,
              help='Add Kawasaki pair-swap moves alongside transmutations.')
@click.option('--n-grid',     default=7, show_default=True,
              help='Grid points returned by snoop (ignored when --dmu is given).')
@click.option('--snoop-temp', default=None, type=float,
              help='Temperature (K) for the snoop sigmoid fit.  '
                   'Defaults to max(--temperatures).  Ignored when --dmu is given.')
@_add_options(_sampler_opts)
def run_sgc(structure, temperatures, dmu, elements, pair_swap,
            n_grid, snoop_temp,
            calc, n_walkers, burn_in, sweep_size, sweeps, epochs, bins,
            minimize, min_fmax, min_steps, n_workers, seed,
            outdir, progress):
    """Run a semi-grand canonical MC simulation.

    When --dmu is omitted, snoop runs first to determine the Δμ grid
    and composition seeding.  When --dmu is given explicitly,
    snoop is skipped.
    """
    atoms = _load_structure(structure)
    atoms.calc = _load_calc(calc)
    elems = tuple(e.strip() for e in elements.split(','))

    if dmu:
        delta_mus = list(dmu)
        snoop_result = None
    else:
        t_snoop = snoop_temp if snoop_temp is not None else max(temperatures)
        snoop_result = snoop(
            base=atoms,
            elements=elems,
            temperature=t_snoop,
            n=n_grid,
            min_solutes=2,
            minimize=minimize,
            min_fmax=min_fmax,
            min_steps=min_steps,
        )
        delta_mus = snoop_result.delta_mus.tolist()

    stem = _result_stem(calc, structure, list(temperatures),
                        delta_mus=delta_mus)

    _print_settings(
        structure=structure,
        elements=elements,
        temperatures=list(temperatures),
        delta_mu=delta_mus,
        pair_swap=pair_swap,
        n_walkers=n_walkers,
        sweeps=sweeps,
        burn_in=burn_in,
        sweep_size=sweep_size,
        epochs=epochs,
        bins=bins,
        minimize=minimize,
        min_fmax=min_fmax,
        min_steps=min_steps,
        n_workers=n_workers,
        seed=seed,
        outdir=outdir,
    )
    sampler = SGCMC(
        base=atoms,
        elements=elems,
        burn_in=burn_in,
        sweep_size=sweep_size,
        n_walkers=n_walkers,
        minimize=minimize,
        min_fmax=min_fmax,
        min_steps=min_steps,
        seed=seed,
        pair_swap=pair_swap,
        snoop_result=snoop_result,
    )
    first = sampler.run(
        temperatures=list(temperatures),
        delta_mu=delta_mus,
        sweeps=sweeps,
        progress=progress,
        n_workers=n_workers,
    )
    _run_epochs(sampler, first, epochs, bins, sweeps, outdir, stem, progress,
                n_workers=n_workers)

# ── run-cmc ───────────────────────────────────────────────

@cli.command('run-cmc')
@click.argument('structure', metavar='STRUCTURE')
@click.option('-T', '--temperatures', multiple=True, type=float, required=True,
              help='Temperature(s) in K.  Repeat for a ladder.')
@click.option('--composition', required=True, type=float,
              help='B-fraction (0–1), conserved throughout.')
@click.option('--elements', required=True,
              help='Comma-separated element pair "A,B".')
@_add_options(_sampler_opts)
def run_cmc(structure, temperatures, composition, elements,
            calc, n_walkers, burn_in, sweep_size, sweeps, epochs, bins,
            minimize, min_fmax, min_steps, n_workers, seed,
            outdir, progress):
    """Run a canonical MC simulation (fixed composition)."""
    atoms = _load_structure(structure)
    atoms.calc = _load_calc(calc)
    elems = tuple(e.strip() for e in elements.split(','))

    stem = _result_stem(calc, structure, list(temperatures),
                        composition=composition)

    _print_settings(
        structure=structure,
        elements=elements,
        temperatures=list(temperatures),
        composition=composition,
        n_walkers=n_walkers,
        sweeps=sweeps,
        burn_in=burn_in,
        sweep_size=sweep_size,
        epochs=epochs,
        bins=bins,
        minimize=minimize,
        min_fmax=min_fmax,
        min_steps=min_steps,
        n_workers=n_workers,
        seed=seed,
        outdir=outdir,
    )
    sampler = CanonicalMC(
        base=atoms,
        elements=elems,
        burn_in=burn_in,
        sweep_size=sweep_size,
        n_walkers=n_walkers,
        minimize=minimize,
        min_fmax=min_fmax,
        min_steps=min_steps,
        seed=seed,
        composition=composition,
    )
    first = sampler.run(
        temperatures=list(temperatures),
        sweeps=sweeps,
        progress=progress,
        n_workers=n_workers,
    )
    _run_epochs(sampler, first, epochs, bins, sweeps, outdir, stem, progress,
                n_workers=n_workers)

# ── resume ────────────────────────────────────────────────

@cli.command()
@click.argument('result_file', metavar='RESULT')
@click.argument('structure',   metavar='STRUCTURE')
@click.option('--calc',        required=True, metavar='PATH',
              help='Pickled ASE calculator.')
@click.option('--sweeps',     default=500,  show_default=True)
@click.option('--n-workers',  default=1,    show_default=True,
              help='Worker processes for parallel walker dispatch. '
                   '1 = serial.  Excluded from the cache key.')
@click.option('--outdir', '-o', default='results', show_default=True,
              help='Output directory for result pickles.')
@click.option('--progress/--no-progress', default=True)
def resume(result_file, structure, calc, sweeps, n_workers, outdir, progress):
    """Continue from a previous result's checkpoint structures."""
    atoms = _load_structure(structure)
    atoms.calc = _load_calc(calc)
    prev = _load_result(result_file)

    cond = prev.checkpoint.conditions
    stem = _result_stem(calc, structure,
                        cond.temperatures.tolist(),
                        delta_mus=cond.delta_mus.tolist())
    outpath = os.path.join(outdir, f"{stem}_resumed.pkl")

    _print_settings(
        result=result_file,
        structure=structure,
        sweeps=sweeps,
        n_workers=n_workers,
        outdir=outdir,
    )
    sampler = SGCMC(
        base=atoms,
        elements=cond.elements.tolist(),
        n_walkers=prev.n_walkers,
    )
    continuation = sampler.resume(prev, sweeps=sweeps, progress=progress,
                                  n_workers=n_workers)
    combined = prev.combine(continuation)
    _save(combined, outpath)

if __name__ == '__main__':
    cli()
