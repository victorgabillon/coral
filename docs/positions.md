# Connect your own position

Your game probably stores a position as a Python object, not as a tensor.
This tutorial connects a small position record to the model from the
[first tutorial](getting_started.md). It also solves a common ambiguity:
**whose point of view does the score represent?**

We will store White's piece count, Black's piece count and whose turn it is.
This is a position adapter, not a complete playable game: it has no legal-move
logic and does not train a model.

## Run the complete example

With Coral installed, save {download}`evaluate_position.py <examples/evaluate_position.py>`
and run:

```bash
python evaluate_position.py
```

Expected output:

```text
Score is finite.
Black's score was converted to White's point of view.
```

```{literalinclude} examples/evaluate_position.py
:language: python
```

## Describe the position

`Position` is an ordinary dataclass. The input function `to_features` chooses the
order `[own pieces / 8, opposing pieces / 8]`. If Black is to move, Black's count
comes first. This makes the description relative to the player about to move.

You decide what the features mean. Every training example and every later
prediction must use that same convention. The function's parameter is named
`state` because Coral calls it with the keyword `state=`.

## Give the score a meaning

Suppose a model predicts **+0.4 for Black**. From White's point of view, that same
prediction is **−0.4**. This is a sign-conversion example, not a measured result
from our untrained model.

`PlayerToMoveValueToValueWhiteConverter` performs that conversion. It leaves the
score unchanged when White moves, negates it when Black moves, and marks the
returned Valanga `Value` as an estimate. It assumes that the model output is
already mover-relative; the converter cannot determine that from the tensor.

The program checks the sign relationship against the actual raw output. It does
not assume that a randomly initialized network understands the position.

## Assemble the evaluator

`NNBWStateEvaluator` brings together three things:

| Argument | Responsibility |
| --- | --- |
| `net` | Your original neural network |
| `content_to_input_convert` | Position → tensor |
| `output_and_value_converter` | Tensor output → a value with a known point of view |

`evaluate(position)` runs all three stages. This adapter expects **one scalar
output per call**. For several positions at once, batch their tensors through
the model directly, as in the first tutorial.

The evaluator uses the exact module you pass; it does not copy the weights.
It calls `net.eval()` at construction and before evaluation, then runs under
`torch.inference_mode()`. If you train that same module later, call `model.train()`
first and use normal gradient-enabled execution.

**Next:** [choose a model](models.md) for your position representation, or read
[what Coral owns](concepts.md) before connecting an evaluator to a search.
