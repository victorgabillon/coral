"""Save a raw state dictionary and verify a strict round trip on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coral.neural_networks.factory import create_nn
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType

args = MultiLayerPerceptronArgs(
    type=NNModelType.MULTI_LAYER_PERCEPTRON,
    number_neurons_per_layer=[2, 8, 1],
    list_of_activation_functions=[
        ActivationFunctionType.RELU,
        ActivationFunctionType.TANGENT_HYPERBOLIC,
    ],
)
model = create_nn(args).to(device="cpu", dtype=torch.float32)
model.eval()
position = torch.tensor([5 / 8, 3 / 8], dtype=torch.float32, device="cpu")
with TemporaryDirectory() as folder:
    path = Path(folder) / "weights.pt"
    torch.save(model.state_dict(), path)
    restored = create_nn(args).to(device="cpu", dtype=torch.float32)
    restored.load_weights_from_file(path)
    restored.eval()
    with torch.inference_mode():
        expected = model(position)
        actual = restored(position)
    if not torch.equal(actual, expected):
        message = "Restored weights changed the prediction."
        raise RuntimeError(message)
print("Restored weights give the same prediction.")
