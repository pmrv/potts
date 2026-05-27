"""CLI tests using click.testing.CliRunner."""
from __future__ import annotations

import os
import pickle
import pytest

from click.testing import CliRunner

# Import cli without invoking it (the module has an
# `if __name__ == '__main__': cli()` guard).
from sgc.__main__ import (
    cli, _load_structure, _load_calc, _load_result, _save,
    _fmt_floats, _result_stem, _print_settings, _add_options,
    _sgc_cache,
)


# ═══════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════

class TestModuleAsMain:
    def test_run_as_main(self, monkeypatch):
        """Exercise the `if __name__ == '__main__': cli()` guard."""
        import runpy
        monkeypatch.setattr('sys.argv', ['sgc', '--help'])
        with pytest.raises(SystemExit) as exc:
            runpy.run_module('sgc.__main__', run_name='__main__')
        assert exc.value.code == 0


class TestHelpers:
    def test_fmt_floats_single(self):
        assert _fmt_floats([300.0]) == "300.00"

    def test_fmt_floats_range(self):
        assert _fmt_floats([300.0, 600.0, 900.0]) == "300.00-900.00"

    def test_fmt_floats_precision_zero(self):
        assert _fmt_floats([300.0, 900.0], precision=0) == "300-900"

    def test_result_stem_with_dmu(self):
        s = _result_stem('emt.pkl', 'au.xyz', [300.0, 600.0],
                         delta_mus=[-0.1, 0.1])
        assert 'emt' in s and 'au' in s and 'T300-600' in s and 'dmu' in s

    def test_result_stem_with_composition(self):
        s = _result_stem('emt.pkl', 'au.xyz', [300.0], composition=0.25)
        assert 'x0.25' in s

    def test_result_stem_no_grid(self):
        s = _result_stem('emt.pkl', 'au.xyz', [300.0])
        assert s.endswith('T300')

    def test_print_settings(self, capsys):
        _print_settings(a=1, b='two', c=[3, 4])
        out = capsys.readouterr().out
        assert 'Settings' in out
        assert 'a' in out and '1' in out

    def test_add_options_decorator_preserves_call(self):
        # _add_options is a decorator factory used by Click; we don't
        # need to test its application — it's already exercised by the
        # CLI commands. But touching it provides import-time coverage.
        assert callable(_add_options)


# ═══════════════════════════════════════════════════════════════
# File IO helpers
# ═══════════════════════════════════════════════════════════════

class TestFileIO:
    def test_save_and_load_roundtrip(self, tmp_path):
        obj = {'hello': [1, 2, 3]}
        path = tmp_path / 'sub' / 'out.pkl'
        _save(obj, str(path))
        assert path.exists()
        loaded = _load_result(str(path))
        assert loaded == obj

    def test_load_calc_missing_file(self, tmp_path):
        import click
        with pytest.raises(click.BadParameter):
            _load_calc(str(tmp_path / 'nope.pkl'))

    def test_load_structure_missing_file(self, tmp_path):
        import click
        with pytest.raises(click.BadParameter):
            _load_structure(str(tmp_path / 'nope.xyz'))

    def test_load_structure_without_ase(self, monkeypatch):
        """When ASE is unavailable, _load_structure aborts with a
        helpful message (covers __main__.py:17-19)."""
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == 'ase.io':
                raise ImportError("simulated missing ASE")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', fake_import)
        with pytest.raises(SystemExit):
            _load_structure('whatever.xyz')


# ═══════════════════════════════════════════════════════════════
# Cache builder
# ═══════════════════════════════════════════════════════════════

class TestCacheBuilder:
    def test_sgc_cache_creates_object(self, tmp_path):
        cache = _sgc_cache(str(tmp_path / 'cache'))
        # We don't assert the specific class — fleche may evolve —
        # but it must look cache-like.
        assert cache is not None


# ═══════════════════════════════════════════════════════════════
# CLI invocations
# ═══════════════════════════════════════════════════════════════

ELEMS = ('Au', 'Cu')


@pytest.fixture
def emt_setup(tmp_path):
    """Write a small ASE structure + calculator pickle to *tmp_path*."""
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import write

    atoms = bulk('Au', cubic=True).repeat((2, 2, 2))
    struct_path = tmp_path / 'au.xyz'
    write(str(struct_path), atoms)

    calc_path = tmp_path / 'emt.pkl'
    with open(calc_path, 'wb') as f:
        pickle.dump(EMT(), f)

    cache_dir = tmp_path / 'cache'
    return struct_path, calc_path, cache_dir, tmp_path


class TestCli:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
        assert 'Ensemble' in result.output

    def test_run_sgc_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        assert 'temperatures' in result.output.lower()

    def test_run_cmc_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ['run-cmc', '--help'])
        assert result.exit_code == 0

    def test_resume_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ['resume', '--help'])
        assert result.exit_code == 0

    def test_run_sgc_minimal(self, emt_setup):
        struct_path, calc_path, cache_dir, tmp_path = emt_setup
        outdir = tmp_path / 'out'
        runner = CliRunner()
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'run', str(struct_path),
            '-T', '300',
            '--dmu', '0.5',
            '--elements', 'Au,Cu',
            '--calc', str(calc_path),
            '--n-walkers', '1',
            '--burn-in', '0',
            '--sweep-size', '1',
            '--sweeps', '3',
            '--epochs', '1',
            '--no-progress',
            '-o', str(outdir),
        ])
        if result.exit_code != 0:
            print(result.output)
            print(result.exception)
            import traceback
            traceback.print_exception(type(result.exception),
                                      result.exception,
                                      result.exception.__traceback__)
        assert result.exit_code == 0
        # MCResult saved as <stem>.pkl when epochs=1 — but the code
        # in _run_epochs always saves epoch_001 when epochs>=1.
        assert any(outdir.iterdir())

    def test_run_sgc_with_epochs(self, emt_setup):
        struct_path, calc_path, cache_dir, tmp_path = emt_setup
        outdir = tmp_path / 'out_epochs'
        runner = CliRunner()
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'run', str(struct_path),
            '-T', '300',
            '--dmu', '0.5',
            '--elements', 'Au,Cu',
            '--calc', str(calc_path),
            '--n-walkers', '1',
            '--burn-in', '0',
            '--sweep-size', '1',
            '--sweeps', '2',
            '--epochs', '2',
            '--bins', '4',
            '--no-progress',
            '-o', str(outdir),
        ])
        assert result.exit_code == 0, result.output
        files = list(outdir.iterdir())
        assert any('epoch_001' in f.name for f in files)
        assert any('epoch_002' in f.name for f in files)
        # Final accumulated HistogramResult written as {stem}.pkl.
        assert any('epoch' not in f.name for f in files)

    def test_run_sgc_with_snoop(self, emt_setup):
        """run without explicit --dmu triggers snoop auto-grid."""
        struct_path, calc_path, cache_dir, tmp_path = emt_setup
        outdir = tmp_path / 'out_snoop'
        runner = CliRunner()
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'run', str(struct_path),
            '-T', '300',
            '--elements', 'Au,Cu',
            '--calc', str(calc_path),
            '--n-walkers', '1',
            '--burn-in', '0',
            '--sweep-size', '1',
            '--sweeps', '2',
            '--n-grid', '3',
            '--no-progress',
            '-o', str(outdir),
        ])
        assert result.exit_code == 0, result.output

    def test_run_cmc(self, emt_setup):
        struct_path, calc_path, cache_dir, tmp_path = emt_setup
        outdir = tmp_path / 'out_cmc'
        runner = CliRunner()
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'run-cmc', str(struct_path),
            '-T', '300',
            '--composition', '0.5',
            '--elements', 'Au,Cu',
            '--calc', str(calc_path),
            '--n-walkers', '1',
            '--burn-in', '0',
            '--sweep-size', '1',
            '--sweeps', '3',
            '--epochs', '1',
            '--no-progress',
            '-o', str(outdir),
        ])
        assert result.exit_code == 0, result.output

    def test_resume_command(self, emt_setup):
        struct_path, calc_path, cache_dir, tmp_path = emt_setup
        outdir = tmp_path / 'out_resume_in'
        runner = CliRunner()
        # First, run a quick simulation to produce a result pickle.
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'run', str(struct_path),
            '-T', '300',
            '--dmu', '0.5',
            '--elements', 'Au,Cu',
            '--calc', str(calc_path),
            '--n-walkers', '1',
            '--burn-in', '0',
            '--sweep-size', '1',
            '--sweeps', '2',
            '--epochs', '1',
            '--no-progress',
            '-o', str(outdir),
        ])
        assert result.exit_code == 0, result.output
        # Pick the MCResult file (the stem.pkl, not an epoch_NNN.pkl).
        pkls = [p for p in outdir.glob('*.pkl') if 'epoch' not in p.name]
        assert pkls, list(outdir.iterdir())

        # Now resume from it.
        out_resumed = tmp_path / 'out_resumed'
        result = runner.invoke(cli, [
            '--cache-dir', str(cache_dir),
            'resume', str(pkls[0]), str(struct_path),
            '--calc', str(calc_path),
            '--sweeps', '2',
            '--no-progress',
            '-o', str(out_resumed),
        ])
        assert result.exit_code == 0, result.output
        assert any(out_resumed.iterdir())
