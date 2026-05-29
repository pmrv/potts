"""Sphinx configuration for sgc documentation."""

project = "potts"
author = ""
release = "0.3.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "nbsphinx",
]

autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "ase": ("https://wiki.fysik.dtu.dk/ase/", None),
}

nbsphinx_execute = "never"

exclude_patterns = ["_build"]

html_theme = "sphinx_rtd_theme"
