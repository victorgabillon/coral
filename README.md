# Coral

Coral provides PyTorch models for evaluating game positions. It brings together
neural architectures, input conversion and interpretation of model outputs, so a
game application can use the same evaluation interface with different models.

Use a multilayer perceptron for a fixed feature vector, or an entity-token
Transformer when a position is naturally described as a set of pieces, points or
other objects. The relation model can also represent directed relationships
between those entities. Applications define the features and their meaning.

[Encoder example](#contextual-entity-representations) ·
[Documentation](https://algorhino-coral.readthedocs.io/en/stable/) ·
[PyPI](https://pypi.org/project/algorhino-coral/) ·
[Build and contribute](https://github.com/victorgabillon/coral/blob/main/docs/README.md)

[![PyPI](https://img.shields.io/pypi/v/algorhino-coral)](https://pypi.org/project/algorhino-coral/)
[![CI](https://github.com/victorgabillon/coral/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/victorgabillon/coral/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation: stable](https://img.shields.io/badge/docs-stable-blue)](https://algorhino-coral.readthedocs.io/en/stable/)
[![Python compatibility](https://img.shields.io/badge/Python-3.14%2B-blue)](https://pypi.org/project/algorhino-coral/)

## Installation

Requires **Python 3.14+**, **PyTorch 2.16.0+** and **Valanga 0.3.0**.
Install `algorhino-coral`; import `coral`.

Choose the PyTorch backend for your machine first and reuse a compatible existing
installation where possible. Generic dependency resolution can otherwise select
a large GPU runtime download.

```bash
python -m pip install algorhino-coral
```

Recorded installed compatibility acceptance covers CPython 3.14.10 and CPU Torch
2.16.0; it does not establish equivalent GPU or cross-platform qualification.
See [project metadata](https://github.com/victorgabillon/coral/blob/main/pyproject.toml) for dependencies and
[release notes](https://github.com/victorgabillon/coral/releases) before upgrading.

## Contextual entity representations

An entity representation describes one object in the context of the others.
For example, the same piece can matter differently depending on nearby pieces.
`encode_entities` exposes these contextual vectors so an application can reuse
the value model's encoder in its own downstream head. Coral supplies no action
selection policy or actor-training recipe.

The entity-token value models also expose their encoder output. This small CPU
example uses two valid entities and one padding slot:

```python
import torch

from coral.neural_networks.models.entity_token_transformer_value_net import (
    EntityTokenTransformerValueNet,
    EntityTokenTransformerValueNetArgs,
)
from coral.neural_networks.models.relation_biased_entity_token_transformer_value_net import (
    RelationBiasedEntityTokenTransformerValueNet,
    RelationBiasedEntityTokenTransformerValueNetArgs,
)

options = dict(input_feature_dim=3, d_model=8, n_head=2, n_layer=1)
model = EntityTokenTransformerValueNet(EntityTokenTransformerValueNetArgs(**options))
relational_model = RelationBiasedEntityTokenTransformerValueNet(
    RelationBiasedEntityTokenTransformerValueNetArgs(**options, num_relation_types=2)
)
model.eval()
relational_model.eval()
tokens = torch.tensor([[0.2, 0.4, 1.0], [0.0, 0.0, 0.0], [0.3, 0.1, 1.0]])
relation_triples = torch.tensor([[0, 2, 1]], dtype=torch.long)
with torch.inference_mode():
    entities = model.encode_entities(tokens)
    related_entities = relational_model.encode_entities(tokens, relation_triples)
assert entities.shape == related_entities.shape == (3, 8)
assert torch.count_nonzero(entities[1]) == torch.count_nonzero(related_entities[1]) == 0
```

For `T x F` input, the result is `T x d_model`; for `B x T x F` input,
it is `B x T x d_model`. Output entity `i` always corresponds to input entity
`i`. The internally prepended learned value token is excluded. No pooling,
value head or output activation is applied. These methods reuse the value
model's encoder and retain gradients, device, and train/eval behavior.
Independent calls sample dropout independently in training mode.

With a validity feature, values greater than `0.5` identify valid entities.
Invalid output positions are exact zero vectors, including all-padding rows;
without a validity feature, every entity is valid. Supply finite input features
and at least one entity slot. Consumers must retain the input validity mask:
a zero output vector alone does not identify padding.

The relation model requires integer triples shaped `R x 3` or `B x R x 3`
on the token device. Each row is `[source, destination, relation_type]` in the
original entity indices, with no value-token offset. Type-zero rows are ignored;
active relations must reference valid entities. Directed per-head biases remain
additive, including duplicate rows. Empty relation lists are supported.

Existing scalar `forward` behavior, parameter names and state dictionaries are
unchanged. This API introduces no scoring head or additional parameters.

See the [0.2.1 release notes](https://github.com/victorgabillon/coral/blob/main/docs/releases/0.2.1.md) for compatibility and validation.

## Eager evaluation and checkpoint contract (0.3.0)

Evaluators call their original `net` directly in evaluation/inference mode.
Training still uses that same module's ordinary autograd and optimizer interfaces.
The `script` constructor option and `scripted_net` attribute are removed; callers
must remove either use. No compiler or export replacement is introduced.
Parameter names and strict state-dictionary loading are unchanged.

Save weights with `torch.save(model.state_dict(), path)`. `ChiNN` accepts modern
ZIP checkpoints through `torch.load(..., weights_only=True)` and strict loading.
Legacy non-ZIP weights and full-module pickles are outside this new contract;
they are rejected without an unsafe retry. Historical artifacts and their frozen
readers remain independent evidence. This change performs no conversion and
does not relax any application's checkpoint provenance or recovery checks.

Evaluation puts the shared module in evaluation mode. Call `model.train()` before
resuming training when training-mode behavior is needed. Applications remain
responsible for optimizer/RNG recovery and scientific model activation.

## Using Coral with other libraries

Coral can supply evaluators to [Anemone](https://github.com/victorgabillon/anemone)
searches or to your own application. [Valanga](https://github.com/victorgabillon/valanga)
defines the shared game and value interfaces; the application supplies its game
features and training loop. Using Coral does not require adopting Chipiron.

## Development

Start with the [documentation guide](https://github.com/victorgabillon/coral/blob/main/docs/README.md) and
[entity encoding tests](https://github.com/victorgabillon/coral/blob/main/tests/test_entity_encoding.py). The
[agent guidance](https://github.com/victorgabillon/coral/blob/main/AGENTS.md) maps changes to encoder, gradient and checkpoint
checks. If a change touches the shared encoder, check scalar evaluation as well.
Tox and validation pins are declared in [pyproject.toml](https://github.com/victorgabillon/coral/blob/main/pyproject.toml) and
[validation requirements](https://github.com/victorgabillon/coral/blob/main/requirements/validation-py314.txt); inspect setup before
running them in an existing compatible environment.

## Project structure

```
src/coral/
├── board_evaluation.py          # Point-of-view and evaluation types
├── chi_nn.py                     # Base neural network class
└── neural_networks/
    ├── factory.py                # NN factory pattern
    ├── nn_state_evaluator.py     # Board evaluation with NNs
    ├── models/                   # NN architectures (MLP, Transformer)
    ├── input_converters/         # Board to tensor conversion
    └── output_converters/        # NN output to evaluation conversion
```

## License

GPL-3.0-only
