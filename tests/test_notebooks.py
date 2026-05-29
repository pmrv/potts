"""Execute tutorial notebooks as integration tests."""
import pytest
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))


@pytest.fixture(scope="module")
def _check_nbclient():
    pytest.importorskip("nbclient")


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_executes(notebook, _check_nbclient, tmp_path):
    """Each tutorial notebook should execute without errors."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(notebook, as_version=4)
    client = NotebookClient(
        nb,
        # Generous per-cell budget: the quickstart's main run cell does a
        # full multi-replica MC run (~10 min on EMT) in one cell and sits
        # close to the old 600s limit under load.
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    )
    client.execute()
