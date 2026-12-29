"""Build curated documentation without importing scientific runtimes."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from docutils import nodes
from sphinx import addnodes
from sphinx.util import logging

if TYPE_CHECKING:
    from sphinx.application import Sphinx

repository_root = Path(__file__).resolve().parent.parent
with (repository_root / "pyproject.toml").open("rb") as metadata_file:
    metadata = tomllib.load(metadata_file)["project"]
project = "Coral"
author = "Victor Gabillon"
release = metadata["version"]
extensions = ["myst_parser", "sphinx.ext.extlinks"]
root_doc = "index"
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
include_patterns = [
    "index.rst",
    "docs/getting_started.md",
    "docs/concepts.md",
    "docs/positions.md",
    "docs/models.md",
    "docs/entities.md",
    "docs/checkpoints.md",
    "docs/api.rst",
    "docs/ecosystem.md",
    "docs/history.md",
    "docs/README.md",
]
exclude_patterns = ["**/_build/**", "**/.tox/**", "**/.venv/**"]
myst_heading_anchors = 4
html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["coral.css"]
html_js_files = ["copy-code.js"]
html_favicon = "_static/brand/Coral.svg"
pygments_style = "friendly"
pygments_dark_style = "monokai"
html_title = f"{project} {release}"
html_show_copyright = False
html_theme_options = {
    "light_logo": "brand/Coral-horizontal.svg",
    "dark_logo": "brand/Coral-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#B52B3C",
        "color-brand-content": "#B52B3C",
        "color-background-primary": "#FFFFFF",
        "color-background-secondary": "#F7F8FA",
        "color-foreground-primary": "#24292F",
        "color-foreground-secondary": "#57606A",
        "color-background-border": "#DDE1E6",
    },
    "dark_css_variables": {
        "color-brand-primary": "#FF8D99",
        "color-brand-content": "#FF8D99",
        "color-background-primary": "#181A1D",
        "color-background-secondary": "#222529",
        "color-foreground-primary": "#ECEFF2",
        "color-foreground-secondary": "#BFC6CE",
        "color-background-border": "#3D444D",
    },
}

source_revision = (
    os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
    or os.environ.get("GITHUB_SHA")
    or "main"
)
extlinks = {
    "source": (
        f"https://github.com/victorgabillon/coral/blob/{source_revision}/%s",
        "%s",
    )
}


def _link_retained_sources(app: Sphinx, doctree: nodes.document) -> None:
    """Link excluded Markdown/RST to exact Git source without publishing it as a guide."""
    prefix = extlinks["source"][0].split("%s", 1)[0]
    for reference in doctree.findall(nodes.reference):
        uri = reference.get("refuri", "")
        if uri.startswith(prefix):
            target = uri[len(prefix) :].split("#", 1)[0]
            if not (repository_root / target).is_file():
                logging.getLogger(__name__).warning(
                    "Missing API source: %s", target, location=reference
                )
    for node in doctree.findall(addnodes.pending_xref):
        target = node.get("reftarget", "")
        if node.get("refdomain") != "doc" or target in app.env.found_docs:
            continue
        for suffix in (".md", ".rst"):
            path = repository_root / (target + suffix)
            if not path.is_file() or not path.resolve().is_relative_to(repository_root):
                continue
            relative = path.relative_to(repository_root).as_posix()
            fragment = node.get("reftargetid")
            url = extlinks["source"][0] % relative
            if fragment:
                url += "#" + fragment
            node.replace_self(nodes.reference("", "", *node.children, refuri=url))
            break


def setup(app: Sphinx) -> dict[str, bool]:
    """Keep archived sources reachable; unresolved or missing links still warn."""
    app.connect("doctree-read", _link_retained_sources)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_context = {
    "display_github": True,
    "github_user": "victorgabillon",
    "github_repo": "coral",
    "github_version": source_revision,
    "conf_py_path": "/",
}
