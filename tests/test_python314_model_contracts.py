"""Runtime annotation, model artifact and evaluator contracts on Python 3.14."""

from typing import TYPE_CHECKING, get_type_hints

import pytest
import torch
from valanga import Color

from coral.neural_networks import factory
from coral.neural_networks.input_converters.content_to_input import (
    ContentToInputFunction,
)
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptron,
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.models.transformer_one import TransformerArgs, TransformerOne
from coral.neural_networks.neural_net_architecture_args import NeuralNetArchitectureArgs
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType
from coral.neural_networks.nn_state_evaluator import NNBWStateEvaluator
from coral.neural_networks.output_converters.model_output_type import ModelOutputType
from coral.neural_networks.output_converters.output_value_converter import (
    IdentityConverter,
)

if TYPE_CHECKING:
    from pathlib import Path


def _args() -> MultiLayerPerceptronArgs:
    return MultiLayerPerceptronArgs(
        type=NNModelType.MULTI_LAYER_PERCEPTRON,
        number_neurons_per_layer=[5, 8, 1],
        list_of_activation_functions=[
            ActivationFunctionType.PARAMETRIC_RELU,
            ActivationFunctionType.TANGENT_HYPERBOLIC,
        ],
    )


def _model() -> MultiLayerPerceptron:
    return MultiLayerPerceptron(_args())


def test_deferred_public_annotations_resolve_at_runtime() -> None:
    """Keep dacite and evaluator introspection working with native annotations."""
    assert get_type_hints(NeuralNetArchitectureArgs)["model_type_args"] is not None
    assert get_type_hints(ModelOutputType)["point_of_view"] is not None
    input_type = ContentToInputFunction.__type_params__[1]
    assert input_type.__default__ is torch.Tensor
    assert get_type_hints(ContentToInputFunction.__call__)["return"] is input_type
    for target in (
        factory.create_nn,
        factory.create_nn_from_param_path_and_architecture_args,
        factory.create_nn_from_folder_path_and_existing_model,
        factory.create_nn_content_eval_from_folder_path_and_existing_model,
        factory.create_nn_state_eval_from_nn_and_architecture_args,
        factory.create_nn_state_eval_from_architecture_args,
        factory.create_nn_state_eval_from_nn_parameters_file_and_existing_model,
        NNBWStateEvaluator,
        NNBWStateEvaluator.__init__,
        NNBWStateEvaluator.evaluate,
    ):
        assert get_type_hints(target)


def test_existing_state_dictionary_roundtrip(tmp_path: Path) -> None:
    """Restore modern weights strictly without changing parameters or predictions."""
    torch.manual_seed(314)
    original = _model().eval()
    inputs = torch.randn(4, 5)
    weights = tmp_path / "weights.pt"
    torch.save(original.state_dict(), weights)
    restored = _model().eval()
    restored.load_weights_from_file(weights)
    with torch.no_grad():
        torch.testing.assert_close(restored(inputs), original(inputs), rtol=0, atol=0)
    assert list(restored.state_dict()) == list(original.state_dict())


def test_legacy_state_dictionary_is_explicitly_rejected(tmp_path: Path) -> None:
    """Keep the old format as a rejection fixture, never use unsafe loading."""
    weights = tmp_path / "legacy.pt"
    torch.save(_model().state_dict(), weights, _use_new_zipfile_serialization=False)
    with pytest.raises(ValueError, match="modern ZIP state_dict"):
        _model().load_weights_from_file(weights)


class _Position:
    turn = Color.WHITE


def test_evaluator_inference_retains_values_and_input_gradients() -> None:
    """Return the same scalar without changing the caller's autograd context."""
    model = _model()
    inputs = torch.randn(5, requires_grad=True)

    def convert(state: _Position) -> torch.Tensor:
        assert state.turn == Color.WHITE
        return inputs

    evaluator = NNBWStateEvaluator(model, IdentityConverter(), convert)
    with torch.no_grad():
        expected = model(inputs).item()
    model.train()
    assert evaluator.evaluate(_Position()).score == expected
    assert not model.training
    assert evaluator.evaluate_tensor(inputs, _Position()).score == expected
    assert torch.is_grad_enabled()
    assert inputs.requires_grad
    assert inputs.grad is None


def test_full_module_pickle_is_rejected_by_safe_loader(tmp_path: Path) -> None:
    """Full-module pickles are not part of the state-dictionary contract."""
    import pickle

    artifact = tmp_path / "module.pt"
    torch.save(_model(), artifact)
    with pytest.raises(pickle.UnpicklingError):
        _model().load_weights_from_file(artifact)


def test_existing_indexed_transformer_evaluator_contract() -> None:
    """Keep the legacy indexed-input evaluator operational with precise typing."""
    model = TransformerOne(TransformerArgs(n_embd=12, n_head=3, n_layer=1)).eval()
    indices = [list(range(65))]

    def convert(state: _Position) -> list[list[int]]:
        assert state.turn == Color.WHITE
        return indices

    evaluator = NNBWStateEvaluator(model, IdentityConverter(), convert)
    with torch.no_grad():
        expected = model(indices).item()
    assert evaluator.evaluate(_Position()).score == expected


def test_factory_uses_original_eager_module_and_preserves_gradients() -> None:
    """The public consumer path shares parameters, without a compiler wrapper."""
    from coral.board_evaluation import PointOfView

    model = _model()
    reference = _model()
    reference.load_state_dict(model.state_dict(), strict=True)
    inputs = torch.randn(5, requires_grad=True)
    other = inputs.detach().clone().requires_grad_()
    evaluator = factory.create_nn_state_eval_from_nn_and_architecture_args(
        NeuralNetArchitectureArgs(
            _args(), ModelOutputType(point_of_view=PointOfView.WHITE)
        ),
        lambda state: inputs,
        model,
    )
    assert evaluator.net is model
    assert [id(p) for p in evaluator.net.parameters()] == [
        id(p) for p in model.parameters()
    ]
    model.train()
    assert evaluator.evaluate(_Position()).score == reference(other).item()
    assert not model.training
    model(inputs).sum().backward()
    reference(other).sum().backward()
    torch.testing.assert_close(inputs.grad, other.grad, rtol=0, atol=0)
    for actual, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


def test_adam_state_and_rng_resume_exactly(tmp_path: Path) -> None:
    """A safe tensor-only checkpoint reproduces the next synthetic training step."""
    torch.manual_seed(216)
    model = _model().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def step(net: MultiLayerPerceptron, adam: torch.optim.Adam) -> torch.Tensor:
        adam.zero_grad(set_to_none=True)
        loss = net(torch.randn(4, 5)).square().mean()
        loss.backward()
        adam.step()
        return loss.detach()

    step(model, optimizer)
    checkpoint = tmp_path / "training.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "adam": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
        },
        checkpoint,
    )
    expected_loss = step(model, optimizer)
    restored = _model().train()
    restored_adam = torch.optim.Adam(restored.parameters(), lr=0.01)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    restored.load_state_dict(state["model"], strict=True)
    restored_adam.load_state_dict(state["adam"])
    torch.set_rng_state(state["rng"])
    torch.testing.assert_close(
        step(restored, restored_adam), expected_loss, rtol=0, atol=0
    )
    for actual, expected in zip(restored.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored_adam.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    for actual, expected in zip(
        restored_adam.state.values(), optimizer.state.values(), strict=True
    ):
        assert actual.keys() == expected.keys()
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_missing_weight_file_retains_failure_contract(tmp_path: Path) -> None:
    """Missing files are not confused with an unsupported legacy format."""
    with pytest.raises(SystemExit):
        _model().load_weights_from_file(tmp_path / "missing.pt")


def test_state_dictionary_keys_remain_strict(tmp_path: Path) -> None:
    """Modern serialization never excuses an incomplete parameter mapping."""
    state = _model().state_dict()
    state.pop(next(iter(state)))
    weights = tmp_path / "incomplete.pt"
    torch.save(state, weights)
    with pytest.raises(RuntimeError, match="Missing key"):
        _model().load_weights_from_file(weights)
