# Documentation maintenance

The Sphinx source directory is the repository root; configuration lives in
`docs/conf.py`. `index.rst` is the landing page. Add maintained pages to both
`include_patterns` and navigation so local links remain checked. Keep dated
reports and historical release notes unchanged; link them through [history](history.md)
or an explicitly versioned reference.

## Build the site

Reuse a compatible tools environment with the pins in `docs/requirements.txt`.
If you need to create one, obtain any required local setup approval separately.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html -c docs . docs/_build/html
```

The strict build is the same command used by CI and Read the Docs. Documentation
tools do not install Coral or import Torch. The curated API reference links source
definitions instead of importing the scientific runtime or mocking its dependencies.

## Write from a concrete problem

Show what the reader is trying to do, give a complete runnable example, explain
its result, then introduce the technical vocabulary. Keep installation and execution
before implementation detail. Mark fragments explicitly and exclude them from copy
buttons with `code-fragment`; reference signatures use `api-signature`.

The four complete programs live in `docs/examples/` and are included directly in
the tutorials. In a compatible Python 3.14 / Torch 2.16+ environment with Coral,
run each program normally and with `python -O`. Their explicit checks remain active
in optimized execution. The README first example should match `first_prediction.py`.
These tiny CPU examples verify interface behavior, not model quality or scientific
qualification. Runtime and installed-package acceptance remain separate.

## Preserve the visual identity

The original supplied assets live in `_static/brand/`: light and dark horizontal
SVGs and the transparent mascot SVG used as the favicon. Keep their geometry and
colors intact. Furo handles navigation and theme switching. `coral.css` keeps
reading surfaces neutral; coral tones belong on links and small accents.

Inspect desktop and narrow mobile widths in both themes. Check keyboard navigation,
search, code copy buttons, downloads, diagrams and the transparent favicon.
The position diagram uses responsive HTML and works without JavaScript. The only
custom script is the optional code-copy aid; all examples remain selectable.

## Versions and hosting

`latest` follows the default branch. `stable` follows an eligible released tag;
match documentation to the installed package. A docs update is not a package
release. Never retag a release or rewrite historical results to refresh its site.
Read the Docs administration is separate from repository content.

Keep the final source identity, pinned tool versions and validation results with
the build artifact. The dedicated documentation workflow already records these.
Use [AGENTS.md](../AGENTS.md), [Tox](../pyproject.toml) and existing runtime tests
for code changes. No notebook execution, scientific launch or broad linkcheck crawl
is part of the small documentation gate.
