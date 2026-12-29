# Coral

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/victorgabillon/coral/main/docs/_static/brand/Coral-dark.svg">
  <img src="https://raw.githubusercontent.com/victorgabillon/coral/main/docs/_static/brand/Coral-horizontal.svg" alt="Coral — neural models for game positions" width="440">
</picture>

**Coral is a Python library for neural evaluation of game positions.**
You describe a position with numbers. Coral provides PyTorch models that turn
those numbers into a score, and adapters that give the score a consistent meaning.

Use a small neural network with a fixed feature vector, or describe individual
pieces, points and their relationships with an entity Transformer. Your application
chooses the features and training objective. Coral works independently of Chipiron.

[Start here](https://algorhino-coral.readthedocs.io/en/latest/docs/getting_started.html) ·
[Documentation: latest](https://algorhino-coral.readthedocs.io/en/latest/) ·
[Stable](https://algorhino-coral.readthedocs.io/en/stable/) ·
[API](https://algorhino-coral.readthedocs.io/en/latest/docs/api.html)

[![PyPI](https://img.shields.io/pypi/v/algorhino-coral)](https://pypi.org/project/algorhino-coral/)
[![CI](https://github.com/victorgabillon/coral/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/victorgabillon/coral/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation: latest](https://img.shields.io/badge/docs-latest-blue)](https://algorhino-coral.readthedocs.io/en/latest/)
[![Python compatibility](https://img.shields.io/badge/Python-3.14%2B-blue)](https://pypi.org/project/algorhino-coral/)

## Installation

Requires **Python 3.14+**, **PyTorch 2.16.0+** and **Valanga 0.3.0**.
Install `algorhino-coral`; import `coral`.

Choose the [PyTorch backend for your machine](https://pytorch.org/get-started/locally/)
first, or reuse a compatible installation. A CPU build is enough for the examples;
default dependency resolution can otherwise select a large GPU runtime download.

```bash
python -m pip install algorhino-coral
```

## Your first prediction

Imagine describing a position by your piece count and your opponent's. This
complete example sends two such descriptions through a small network and checks
that each gets one output.

**The weights are random. These are interface checks, not useful game judgments.**
Your application supplies the data, targets and training loop that make predictions
meaningful. The final `tanh` bounds the output; it does not make it a probability.

```python
"""Run two illustrative positions through an untrained Coral model on CPU."""

import torch

from coral.neural_networks.factory import create_nn
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType

model = create_nn(
    MultiLayerPerceptronArgs(
        type=NNModelType.MULTI_LAYER_PERCEPTRON,
        number_neurons_per_layer=[2, 8, 1],
        list_of_activation_functions=[
            ActivationFunctionType.RELU,
            ActivationFunctionType.TANGENT_HYPERBOLIC,
        ],
    )
).to(device="cpu", dtype=torch.float32)
model.eval()

# Two illustrative positions: [own pieces / 8, opposing pieces / 8].
positions = torch.tensor(
    [[5 / 8, 3 / 8], [2 / 8, 6 / 8]], dtype=torch.float32, device="cpu"
)
with torch.inference_mode():
    scores = model(positions)

if scores.shape != (2, 1) or not bool(torch.isfinite(scores).all()):
    message = "Expected one finite score for each position."
    raise RuntimeError(message)
print("Output shape:", tuple(scores.shape))
print("All scores finite:", bool(torch.isfinite(scores).all()))
print("Device:", scores.device)
```

```text
Output shape: (2, 1)
All scores finite: True
Device: cpu
```

Continue with [your own position objects](https://algorhino-coral.readthedocs.io/en/latest/docs/positions.html),
[choosing a model](https://algorhino-coral.readthedocs.io/en/latest/docs/models.html),
or [saving weights](https://algorhino-coral.readthedocs.io/en/latest/docs/checkpoints.html).

## Contextual entity representations

The same piece can matter differently depending on nearby pieces. The entity
models' `encode_entities` method returns one contextual vector per original
object, so your application can reuse the value model's encoder in its own head.
Coral supplies no action-selection policy or actor-training recipe.

Input `T × F` becomes `T × d_model`; batched input `B × T × F` becomes
`B × T × d_model`. Original indices are preserved and the internal learned value
token is excluded. No pooling, value head or output activation is applied.
The method shares the model's encoder parameters and preserves gradients.

The [complete entity guide](https://algorhino-coral.readthedocs.io/en/latest/docs/entities.html)
includes a runnable example for both models, exact padding behavior, validity masks,
directed relation triples, additive duplicate relations and empty relation lists.
Keep the input mask: zero output vectors alone do not identify padding.
The original [0.2.1 release notes](https://github.com/victorgabillon/coral/blob/main/docs/releases/0.2.1.md)
retain their version-specific compatibility evidence.

## Eager evaluation and checkpoint contract (0.3.0)

Evaluators use their original `net` directly in evaluation/inference mode.
The `script` constructor option and `scripted_net` attribute were removed in
0.3.0. There is no compiler or export replacement. Training uses the same module's
ordinary autograd interface; call `model.train()` before resuming training.

Save a raw state dictionary with `torch.save(model.state_dict(), path)`.
`ChiNN` loads modern ZIP checkpoints with `weights_only=True` and strict keys.
Legacy non-ZIP weights and full-module pickles are rejected without an unsafe retry.
Parameter names are unchanged. Historical artifacts are not converted.

[The checkpoint guide](https://algorhino-coral.readthedocs.io/en/latest/docs/checkpoints.html)
provides a complete round trip. Your application owns optimizer/RNG recovery,
provenance checks, candidate acceptance and actual model activation.

## Using Coral with other libraries

Coral can supply evaluators to [Anemone](https://algorhino-anemone.readthedocs.io/en/latest/)
searches or your own application. [Valanga](https://valanga.readthedocs.io/en/latest/)
defines shared game and value interfaces; [Atomheart](https://atomheart.readthedocs.io/en/latest/)
provides game implementations. See the [ecosystem guide](https://algorhino-coral.readthedocs.io/en/latest/docs/ecosystem.html)
for the responsibilities of the sibling libraries.

`latest` follows development; `stable` follows a released tag. Match the documentation
to the package you use. Recorded installed compatibility acceptance covers CPython
3.14.10 and CPU Torch 2.16.0; it does not establish GPU or cross-platform compatibility.
See [release notes](https://github.com/victorgabillon/coral/releases) before upgrading.

## Development

Start with the [documentation guide](https://github.com/victorgabillon/coral/blob/main/docs/README.md),
[entity encoding tests](https://github.com/victorgabillon/coral/blob/main/tests/test_entity_encoding.py) and
[agent guidance](https://github.com/victorgabillon/coral/blob/main/AGENTS.md). If a change touches the shared encoder,
check scalar evaluation as well. Tox and pinned checks are declared in
[pyproject.toml](https://github.com/victorgabillon/coral/blob/main/pyproject.toml) and
[validation requirements](https://github.com/victorgabillon/coral/blob/main/requirements/validation-py314.txt).
Reuse a compatible environment and inspect setup before running checks.

## Project structure

```text
src/coral/
├── board_evaluation.py       # Point-of-view and evaluation types
├── chi_nn.py                # Base network and state-dictionary loading
└── neural_networks/
    ├── factory.py           # Model and evaluator construction
    ├── nn_state_evaluator.py
    ├── models/              # MLP, chess and entity Transformers
    ├── input_converters/    # Position → tensor
    └── output_converters/   # Model output → evaluation
```

## License

[GPL-3.0-only](https://github.com/victorgabillon/coral/blob/main/LICENSE)
