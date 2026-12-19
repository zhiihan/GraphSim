from __future__ import annotations

import importlib.metadata
from typing import Any

project = "graphstatesim"
author = "Zhihua Han"
version = release = importlib.metadata.version("graphstatesim")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinxcontrib.katex",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
    "sphinx_codeautolink",
]

# Link names in the Python examples to their API entries. Each page's examples
# run as one session, as they do as doctests (docs/conftest.py).
codeautolink_concat_default = True
codeautolink_global_preface = "import graphsim"
codeautolink_warn_on_failed_resolve = False


def _document_classes_under_graphsim() -> None:
    """Give the classes from graphsim._core the module they are documented in.

    Without this, sphinx-codeautolink looks methods up as
    graphsim._core.GraphRegister.H, finds no API entry, and links only the
    class names in the examples.
    """
    import graphsim

    for obj in vars(graphsim).values():
        if isinstance(obj, type) and obj.__module__ == "graphsim._core":
            obj.__module__ = "graphsim"


_document_classes_under_graphsim()

# Strip the >>> and ... prompts when an example is copied.
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True
copybutton_only_copy_prompt_lines = True

bibtex_bibfiles = ["references.bib"]
bibtex_reference_style = "author_year"
bibtex_default_style = "plain"

source_suffix = [".rst", ".md"]
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    "Thumbs.db",
    ".DS_Store",
    ".env",
    ".venv",
]

autoclass_content = "both"

autodoc_member_order = "bysource"

html_theme = "furo"

html_theme_options: dict[str, Any] = {
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/org/package",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
    "source_repository": "https://github.com/org/package",
    "source_branch": "main",
    "source_directory": "docs/",
}

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "dollarmath",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

nitpick_ignore = [
    ("py:class", "_io.StringIO"),
    ("py:class", "_io.BytesIO"),
]
# graphsim.sinter's signatures name sinter and stim classes, which have no
# Sphinx inventory to link to.
nitpick_ignore_regex = [
    ("py:class", r"(sinter|stim)\..*"),
    ("py:class", r"collections\.abc\.Mapping"),
]

always_document_param_types = True

nbsphinx_execute = "auto"

nbsphinx_execute_arguments = [
    "--InlineBackend.figure_formats={'png2x'}",
    "--InlineBackend.rc=figure.dpi=96",
]

nbsphinx_kernel_name = "python3"


def _resolve_core_reference(app, env, node, contnode):
    """Link graphsim._core.X in signatures to graphsim.X, where X is documented."""
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target.startswith("graphsim._core."):
        return None
    target = "graphsim." + target.removeprefix("graphsim._core.")
    return env.get_domain("py").resolve_xref(
        env, node["refdoc"], app.builder, node["reftype"], target, node, contnode
    )


def setup(app):
    app.connect("missing-reference", _resolve_core_reference)
