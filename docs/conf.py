"""Sphinx configuration for the godec documentation."""

from datetime import datetime

import godec

# -- Project information -----------------------------------------------------------------------
project = "godec"
author = "godec developers"
copyright = f"2021-{datetime.now().year}, {author}"
release = godec.__version__
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "numpydoc",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
    "sphinxarg.ext",
    "sphinxcontrib.bibtex",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
default_role = "obj"
nitpicky = True

# -- Options for the API documentation ---------------------------------------------------------
autosummary_generate = True
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_xref_param_type = False

# -- Options for references --------------------------------------------------------------------
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"
bibtex_footbibliography_header = ""

# -- Options for links to other projects -------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "nibabel": ("https://nipy.org/nibabel", None),
    "nilearn": ("https://nilearn.github.io/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pywt": ("https://pywavelets.readthedocs.io/en/latest", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

# -- Options for the example gallery -----------------------------------------------------------
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "backreferences_dir": "generated",
    "doc_module": ("godec",),
    "reference_url": {"godec": None},
    "remove_config_comments": True,
    "download_all_examples": False,
    "capture_repr": (),
}

# -- Options for HTML output -------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_baseurl = "https://me-ica.github.io/godec/"
html_static_path = ["_static"]
html_theme_options = {"navigation_depth": 3}
html_context = {
    "display_github": True,
    "github_user": "ME-ICA",
    "github_repo": "godec",
    "github_version": "main",
    "conf_py_path": "/docs/",
}


def linkcode_resolve(domain, info):
    """Point the "[source]" links in the API documentation to GitHub."""
    if domain != "py" or not info["module"]:
        return None

    filename = info["module"].replace(".", "/")
    return f"https://github.com/ME-ICA/godec/blob/main/src/{filename}.py"
