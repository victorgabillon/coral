# Installation and quickstart

This guide targets the planned **0.3.0** release. Installation commands
are prospective until that version is published on PyPI; a source checkout
does not establish publication. Preserve existing scientific environments.

The Python requirement and runtime dependencies are declared in
[project metadata](../pyproject.toml). Examples target Python 3.14; a higher version is not automatically qualified.
Select a released version deliberately; a development checkout can differ from PyPI.

Follow the [repository installation guide](https://github.com/victorgabillon/coral#installation)
for a selected released package and the separately reviewed Torch backend.
Do not resolve this application into a frozen scientific environment.

Application installation is separate from building these docs.
Inspect resolved dependencies and reuse an existing compatible environment where
possible. Preserve frozen scientific environments and record actual package origins.

Select the PyTorch CPU/CUDA/ROCm backend for the actual machine before resolving
application dependencies. These documentation requirements do not install Torch.
Coral 0.3.0 requires Torch >= 2.16.0 and Valanga 0.3.0. Installed acceptance
covers Torch 2.16.0+cpu, not arbitrary future versions or accelerators.
This release does not permit resuming historical experiments with different producers.

See the [existing contextual-encoder example](https://github.com/victorgabillon/coral#contextual-entity-representations).
It uses `encode_entities`, preserves entity indices and validity masks, and keeps
the scalar value head distinct from an application-owned action head. An evaluator
estimates state value; Coral does not select actions, train an actor or activate
scientific models. In Coral 0.3.0, evaluators use the original eager module.
Remove the `script` constructor option and replace `scripted_net` with `net`.
Save a raw state dictionary with `torch.save(model.state_dict(), path)`; strict
loading uses `weights_only=True` and accepts modern ZIP state dictionaries only.
Legacy non-ZIP files and whole-model pickles are rejected without an unsafe retry.
See the [current evaluator contract](../README.md#eager-evaluation-and-checkpoint-contract-030).
