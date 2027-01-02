"""Sphinx configuration for ethnicolr2."""

import sys
import tomllib
from pathlib import Path

from py_canon.sphinx import configure

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


configure(globals())
extensions = [*globals()["extensions"], "sphinx_design"]
master_doc = "index"

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "substitution",
    "tasklist",
    "attrs_inline",
    "linkify",
]

# Enable cross-referencing
myst_heading_anchors = 3
myst_all_links_external = False

# Autodoc configuration
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "special-members": "__init__",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

# Autosummary configuration - disabled to avoid RST generation
autosummary_generate = False
autosummary_imported_members = False

# Napoleon configuration (for Google/NumPy style docstrings)
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False

# Intersphinx configuration (links to other documentation)
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

with (ROOT / "pyproject.toml").open("rb") as source:
    repository_url = tomllib.load(source)["project"]["urls"]["Repository"]
author = globals()["author"]

html_theme_options = {
    "dark_logo": "logo-dark.png",
    "source_repository": repository_url,
    "source_branch": "main",
    "source_directory": "docs/source/",
    "navigation_with_keys": True,
    "top_of_page_buttons": ["edit", "view"],
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# -- Options for HTMLHelp output ------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = "ethnicolr2doc"


# -- Options for LaTeX output ---------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #
    # 'papersize': 'letterpaper',
    # The font size ('10pt', '11pt' or '12pt').
    #
    # 'pointsize': '10pt',
    # Additional stuff for the LaTeX preamble.
    #
    # 'preamble': '',
    # Latex figure (float) alignment
    #
    # 'figure_align': 'htbp',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (
        master_doc,
        "ethnicolr.tex",
        "ethnicolr2 Documentation",
        "Rajashekar Chintalapati, Suriyan Laohaprapanon, Gaurav Sood",
        "manual",
    ),
]


# -- Options for manual page output ---------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [(master_doc, "ethnicolr2", "ethnicolr2 Documentation", [author], 1)]


# -- Options for Texinfo output -------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (
        master_doc,
        "ethnicolr2",
        "ethnicolr2 Documentation",
        author,
        "ethnicolr2",
        "Predict Race and Ethnicity from Names",
        "Miscellaneous",
    ),
]
