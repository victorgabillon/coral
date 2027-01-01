"""Public contextual entity representations and evaluator compatibility."""

from contextlib import nullcontext
from typing import Any
from unittest.mock import patch

import pytest
import torch

from coral.neural_networks.models.entity_token_transformer_value_net import (
    EntityTokenTransformerValueNet,
    EntityTokenTransformerValueNetArgs,
)
from coral.neural_networks.models.relation_biased_entity_token_transformer_value_net import (
    RelationBiasedEntityTokenTransformerValueNet,
    RelationBiasedEntityTokenTransformerValueNetArgs,
)


def _model(
    relational: bool, value_token: bool, **overrides: Any
) -> EntityTokenTransformerValueNet:
    options: dict[str, Any] = {
        "input_feature_dim": 5,
        "d_model": 8,
        "n_head": 2,
        "n_layer": 1,
        "dim_feedforward": 12,
        "use_value_token": value_token,
        "pooling": "value_token" if value_token else "masked_mean",
    }
    options.update(overrides)
    torch.manual_seed(41)
    if relational:
        model = RelationBiasedEntityTokenTransformerValueNet(
            RelationBiasedEntityTokenTransformerValueNetArgs(
                **options, num_relation_types=4, relation_bias_scale=0.25
            )
        )
        with torch.no_grad():
            model.relation_bias.weight[1:].copy_(
                torch.tensor([[2.0, -3.0], [-4.0, 5.0], [1.0, 3.0]])
            )
        return model
    return EntityTokenTransformerValueNet(EntityTokenTransformerValueNetArgs(**options))


def _inputs(batched: bool) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 10
    # First and last entities are valid; interior padding cannot shift indices.
    x[:, -1] = torch.tensor([1.0, 0.0, 0.5, 0.75])
    relations = torch.tensor([[0, 3, 1], [3, 0, 2], [0, 3, 1], [99, -1, 0]])
    if batched:
        return torch.stack([x, x.flip(0)]), torch.stack([relations, relations])
    return x, relations


def _encode(
    model: EntityTokenTransformerValueNet, x: torch.Tensor, relations: torch.Tensor
) -> torch.Tensor:
    if isinstance(model, RelationBiasedEntityTokenTransformerValueNet):
        return model.encode_entities(x, relations)
    return model.encode_entities(x)


def _legacy_encoding(
    model: EntityTokenTransformerValueNet, x: torch.Tensor, relations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Use the pre-API forward sequence as a positional and numerical oracle."""
    hidden, padding, valid, unbatched = model._prepare_encoder_inputs(x)
    attention = None
    if isinstance(model, RelationBiasedEntityTokenTransformerValueNet):
        triples = model._normalize_relation_triples(
            relations,
            batch_size=hidden.shape[0],
            was_unbatched=unbatched,
            expected_device=hidden.device,
        )
        attention = model._build_relation_attention_mask(
            relation_triples=triples,
            valid_entity_tokens=valid,
            sequence_length=hidden.shape[1],
            dtype=hidden.dtype,
            device=hidden.device,
        )
    return model._encode(hidden, padding, attention_mask=attention), valid, unbatched


def _assert_encoding_work(encodings: int, value_heads: int, *, entities: bool) -> None:
    """Protect useful computation as well as numerically identical results."""
    assert encodings == 1, "one encoder execution per public call"
    assert value_heads == (0 if entities else 1), "value head only for value output"


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("value_token", [False, True])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mode", ["train", "eval", "inference"])
def test_original_entity_alignment_and_forward_parity(
    relational: bool, value_token: bool, batched: bool, mode: str
) -> None:
    """Keep first/last positions, padding and evaluator values in every mode."""
    model = _model(relational, value_token, dropout_ratio=0.2)
    model.train(mode == "train")
    x, relations = _inputs(batched)
    with torch.inference_mode() if mode == "inference" else nullcontext():
        torch.manual_seed(73)
        encoded, valid, unbatched = _legacy_encoding(model, x, relations)
        expected_entity_rng = torch.get_rng_state()
        expected_value = model._finalize_output(encoded, valid, unbatched)
        expected_value_rng = torch.get_rng_state()
        expected_entities = encoded[:, 1:] if value_token else encoded
        expected_entities = expected_entities.masked_fill(~valid.unsqueeze(-1), 0)
        if unbatched:
            expected_entities = expected_entities.squeeze(0)
        torch.manual_seed(73)
        with (
            patch.object(model, "_encode", wraps=model._encode) as encoder,
            patch.object(
                model.value_head, "forward", wraps=model.value_head.forward
            ) as head,
        ):
            actual = _encode(model, x, relations)
        _assert_encoding_work(encoder.call_count, head.call_count, entities=True)
        assert torch.equal(torch.get_rng_state(), expected_entity_rng)
        torch.testing.assert_close(actual, expected_entities, rtol=0, atol=0)
        assert actual.shape == (*x.shape[:-1], model.args.d_model)
        assert torch.isfinite(actual).all()
        assert actual[..., [0, 3], :].abs().sum() > 0
        assert torch.count_nonzero(actual[..., 1:3, :]) == 0
        torch.manual_seed(73)
        with (
            patch.object(model, "_encode", wraps=model._encode) as encoder,
            patch.object(
                model.value_head, "forward", wraps=model.value_head.forward
            ) as head,
        ):
            value = model(x, relations) if relational else model(x)
        _assert_encoding_work(encoder.call_count, head.call_count, entities=False)
        assert torch.equal(torch.get_rng_state(), expected_value_rng)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("entities", [False, True])
def test_redundant_encoding_is_detected_despite_identical_output(
    relational: bool, entities: bool
) -> None:
    """A discarded encoding must fail the same guard used by the real APIs."""
    model = _model(relational, True).eval()
    x, relations = _inputs(True)
    original = model._encode_inputs

    def redundant(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        original(*args, **kwargs)
        return result

    def call() -> torch.Tensor:
        if entities:
            return _encode(model, x, relations)
        return model(x, relations) if relational else model(x)

    with torch.inference_mode():
        before = torch.get_rng_state()
        expected = call()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(before)
        with (
            patch.object(model, "_encode_inputs", side_effect=redundant),
            patch.object(model, "_encode", wraps=model._encode) as encoder,
            patch.object(
                model.value_head, "forward", wraps=model.value_head.forward
            ) as head,
        ):
            actual = call()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert encoder.call_count == 2
        with pytest.raises(AssertionError, match="one encoder execution"):
            _assert_encoding_work(
                encoder.call_count, head.call_count, entities=entities
            )


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("value_token", [False, True])
@pytest.mark.parametrize("validity_index", [0, -1, None])
def test_zero_layer_positions(
    relational: bool, value_token: bool, validity_index: int | None
) -> None:
    """Without attention every valid entity is exactly its input projection."""
    model = _model(
        relational,
        value_token,
        n_layer=0,
        use_validity_feature=validity_index is not None,
        validity_feature_index=validity_index or 0,
    )
    x, _ = _inputs(False)
    if validity_index == 0:
        x = x.roll(1, dims=-1)
    valid = (
        x[:, validity_index] > 0.5
        if validity_index is not None
        else torch.ones(4, dtype=torch.bool)
    )
    columns = [i for i in range(5) if validity_index is None or i != validity_index % 5]
    expected = model.input_projection(x[:, columns]).masked_fill(~valid[:, None], 0)
    actual = _encode(model, x, torch.empty(0, 3, dtype=torch.long))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("value_token", [False, True])
def test_padding_and_entity_permutation(relational: bool, value_token: bool) -> None:
    """Invalid features are inert and relation indices follow entity permutations."""
    model = _model(relational, value_token).eval()
    x, relations = _inputs(True)
    with torch.inference_mode():
        expected = _encode(model, x, relations)
        changed = x.clone()
        changed[:, 1:3, :-1] = 100_000
        torch.testing.assert_close(_encode(model, changed, relations), expected)
        permutation = torch.tensor([3, 1, 0, 2])
        inverse = permutation.argsort()
        moved_relations = relations.clone()
        moved_relations[:, :3, :2] = inverse[relations[:, :3, :2]]
        actual = _encode(model, x[:, permutation], moved_relations)
        torch.testing.assert_close(actual, expected[:, permutation])
        padded = torch.cat([x, torch.zeros(2, 2, 5)], dim=1)
        longer = _encode(model, padded, relations)
        torch.testing.assert_close(longer[:, :4], expected)
        assert torch.count_nonzero(longer[:, 4:]) == 0


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("value_token", [False, True])
def test_all_padding_and_encoder_gradients(relational: bool, value_token: bool) -> None:
    """Padding stays zero; valid entities train the encoder but not the value head."""
    model = _model(relational, value_token)
    x, relations = _inputs(True)
    x[1, :, -1] = 0
    relations[1, :, 2] = 0
    x.requires_grad_()
    result = _encode(model, x, relations)
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[1]) == 0
    result.square().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, [0, 3], :-1].abs().sum() > 0
    assert torch.count_nonzero(x.grad[1]) == 0
    assert torch.count_nonzero(x.grad[0, 1:3]) == 0
    for name, parameter in model.named_parameters():
        if name.startswith("value_head"):
            assert parameter.grad is None
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("value_token", [False, True])
@pytest.mark.parametrize("mode", ["train", "eval", "inference"])
def test_nonzero_relation_bias_changes_entities(value_token: bool, mode: str) -> None:
    """Additive relation magnitudes remain effective on every execution path."""
    model = _model(True, value_token)
    assert isinstance(model, RelationBiasedEntityTokenTransformerValueNet)
    model.train(mode == "train")
    x, relations = _inputs(False)
    with torch.inference_mode() if mode == "inference" else nullcontext():
        biased = model.encode_entities(x, relations)
        with torch.no_grad():
            model.relation_bias.weight.zero_()
        unbiased = model.encode_entities(x, relations)
        assert not torch.allclose(biased, unbiased)


@pytest.mark.parametrize("value_token", [False, True])
@pytest.mark.parametrize("bad", ["missing", "rank", "float", "padding", "bounds"])
def test_entity_api_preserves_relation_validation(value_token: bool, bad: str) -> None:
    """The contextual path enforces the same sparse relation input contract."""
    model = _model(True, value_token)
    assert isinstance(model, RelationBiasedEntityTokenTransformerValueNet)
    x, relations = _inputs(False)
    if bad == "missing":
        with pytest.raises(TypeError):
            model.encode_entities(x)
        return
    if bad == "rank":
        relations = relations.unsqueeze(0)
    elif bad == "float":
        relations = relations.float()
    elif bad == "padding":
        relations[0, 1] = 1
    elif bad == "bounds":
        relations[0, 1] = 4
    with pytest.raises(ValueError):
        model.encode_entities(x, relations)


@pytest.mark.parametrize("relational", [False, True])
@pytest.mark.parametrize("value_token", [False, True])
def test_state_dict_roundtrip(relational: bool, value_token: bool) -> None:
    """Contextual calls add no parameters or buffers and strict reload preserves them."""
    model = _model(relational, value_token).eval()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    x, relations = _inputs(False)
    expected = _encode(model, x, relations)
    assert list(model.state_dict()) == list(before)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    restored = _model(relational, value_token).eval()
    restored.load_state_dict(before, strict=True)
    torch.testing.assert_close(
        _encode(restored, x, relations), expected, rtol=0, atol=0
    )
