# Coral

A PyTorch-based neural network library for board game evaluation.

## Overview

Coral provides a flexible framework for building and deploying neural networks to evaluate board game positions. It includes modular components for input conversion, neural network architectures, and output interpretation.

## Features

- **Multiple NN Architectures**: Multi-layer perceptrons, transformers, and custom models
- **Flexible Input/Output Conversion**: Modular converters for different board representations and evaluation formats
- **Point-of-View Evaluation**: Support for evaluating positions from different player perspectives
- **PyTorch Integration**: Built on PyTorch with JIT compilation support for optimized inference

## Installation

```bash
pip install algorhino-coral==0.2.1
```

Release 0.2.1 uses the published `valanga==0.3.0`. Run
`tox --workdir /path/to/private/coral-tox` for complete validation.
`requirements/validation-py314.txt` pins the verified public Valanga wheel and
stable CPU PyTorch artifact by URL and SHA-256 for both local tox and CI.

### Requirements

- Python >= 3.14; validated with standard CPython 3.14.10, GIL enabled, `PYTHON_JIT=0`
- PyTorch >= 2.14.1 (2.14.1+cpu is validated; no release candidate)
- Valanga 0.3.0

## Contextual entity representations

The entity-token value models also expose their encoder output:

```python
entities = model.encode_entities(tokens)  # EntityTokenTransformerValueNet
entities = relational_model.encode_entities(tokens, relation_triples)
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


