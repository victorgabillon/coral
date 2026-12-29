# Models, evaluators and searches

Suppose your game-playing program must choose a move. It can try several legal
moves, inspect the resulting positions and compare their prospects. Coral helps
with the **position-scoring** part of that process.

## A model answers a numerical question

A neural model takes a tensor and returns a prediction. It knows neither your
board representation nor what its output means. Your application establishes
those conventions through feature conversion and training.

A model's weights encode what it has learned. Creating the model builds the
architecture and initializes weights; it does not train it. A finite output or
the correct shape establishes an interface property, not prediction quality.

## An evaluator connects the model to your game

An evaluator converts a position into model inputs, calls the model and interprets
the output. The [position tutorial](positions.md) demonstrates this with
`NNBWStateEvaluator` and a converter that returns a White-relative estimate.
A prediction remains an estimate; it is not proof of a game's outcome.

## A search decides what to examine

A search explores possible moves and uses evaluations to guide its work.
Coral does not implement that exploration or choose an action. You can use
[Anemone](https://algorhino-anemone.readthedocs.io/en/latest/) or your own search,
provided its evaluation contract matches the adapter you supply.

Game rules and legal actions belong to the game implementation. Training targets,
data collection, loss functions and optimizer steps belong to the application.
So do deciding whether a candidate model is acceptable and actually activating it.
Saving weights or constructing an evaluator performs neither of those decisions.

## Share parameters deliberately

Calling `encode_entities` on an existing value model reuses its encoder and
preserves the gradient path. Constructing another model and copying weights gives
it separate parameters. Equal tensor values do not establish shared ownership.
See [entity vectors](entities.md) for the shapes, padding and relation contracts.

## Keep inference and training distinct

`NNBWStateEvaluator` evaluates the original module in evaluation/inference mode.
That affects the shared module's mode. Before subsequent training, call
`model.train()` and run outside `torch.inference_mode()` so gradients can be recorded.

A weights file restores model parameters. Resuming a training process may also
require optimizer state, random-number state and application provenance.
Those responsibilities remain with your application; see [checkpoints](checkpoints.md).
