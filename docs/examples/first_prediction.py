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
