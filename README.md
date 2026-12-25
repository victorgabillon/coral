# Coral

[Documentation](index.rst) · [Build and contribute](docs/README.md)

A PyTorch-based neural network library for board game evaluation.

## Overview

Coral supplies neural models, input conversion and output interpretation for
board-game evaluation. Applications own game-specific tokenization, action scoring,
training recipes and scientific activation.

## Features

- **Multiple NN Architectures**: Multi-layer perceptrons, transformers, and custom models
- **Flexible Input/Output Conversion**: Modular converters for different board representations and evaluation formats
- **Point-of-View Evaluation**: Support for evaluating positions from different player perspectives
- **PyTorch Integration**: Eager `nn.Module` inference and safe, strict `state_dict` loading

## Installation

This guide targets the planned **0.3.0** release. Installation commands
are prospective until that version is published on PyPI; a source checkout
does not establish publication. Preserve existing scientific environments.

```bash
pip install algorhino-coral==0.3.0
```

Coral **0.3.0** uses the published `valanga==0.3.0`. Run
`tox --workdir /path/to/private/coral-tox` for complete validation.
`requirements/validation-py314.txt` pins the verified public Valanga wheel and
stable CPU PyTorch artifact by URL and SHA-256 for both local tox and CI.

### Requirements

- Python >= 3.14; validated with standard CPython 3.14.10, GIL enabled, `PYTHON_JIT=0`
- PyTorch >= 2.16.0; installed compatibility acceptance covers CPU 2.16.0
- Valanga 0.3.0

## Contextual entity representations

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

See the [0.2.1 release notes](docs/releases/0.2.1.md) for compatibility and validation.

## Development

See the [contributor guidance](AGENTS.md) for encoder, gradient and checkpoint
checks. For a change to the entity API, start with
[the entity encoding tests](tests/test_entity_encoding.py). Check scalar
evaluation separately if the change affects the shared encoder.

## Project Structure

```
src/coral/
├── board_evaluation.py          # Point-of-view and evaluation types
├── chi_nn.py                     # Base neural network class
└── neural_networks/
    ├── factory.py                # NN factory pattern
    ├── nn_state_evaluator.py   # Board evaluation with NNs
    ├── models/                   # NN architectures (MLP, Transformer)
    ├── input_converters/         # Board to tensor conversion
    └── output_converters/        # NN output to evaluation conversion
```

## License

GPL-3.0-only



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
