"""Connect a small position record to Coral's White-relative evaluator."""

import math
from dataclasses import dataclass

import torch
from valanga import Color

from coral.neural_networks.factory import create_nn
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType
from coral.neural_networks.nn_state_evaluator import NNBWStateEvaluator
from coral.neural_networks.output_converters.output_value_converter import (
    PlayerToMoveValueToValueWhiteConverter,
)


@dataclass(frozen=True)
class Position:
    """Store piece counts and whose turn it is; this is not a full game."""

    white_pieces: int
    black_pieces: int
    turn: Color


def to_features(state: Position) -> torch.Tensor:
    """Describe a position from the point of view of the player to move."""
    own, opposing = state.white_pieces, state.black_pieces
    if state.turn == Color.BLACK:
        own, opposing = opposing, own
    return torch.tensor([own / 8, opposing / 8], dtype=torch.float32, device="cpu")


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

evaluator = NNBWStateEvaluator(
    net=model,
    output_and_value_converter=PlayerToMoveValueToValueWhiteConverter(),
    content_to_input_convert=to_features,
)
position = Position(white_pieces=5, black_pieces=3, turn=Color.BLACK)
with torch.inference_mode():
    mover_score = model(to_features(position)).item()
evaluation = evaluator.evaluate(position)
if not math.isfinite(evaluation.score):
    message = "Expected a finite score."
    raise RuntimeError(message)
if not math.isclose(evaluation.score, -mover_score, rel_tol=0, abs_tol=1e-7):
    message = "Expected Black's score to be negated for White."
    raise RuntimeError(message)
print("Score is finite.")
print("Black's score was converted to White's point of view.")
