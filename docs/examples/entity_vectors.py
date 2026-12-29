"""Encode two entities and a padding slot, with and without a relation."""

import torch

from coral.neural_networks.models.entity_token_transformer_value_net import (
    EntityTokenTransformerValueNet,
    EntityTokenTransformerValueNetArgs,
)
from coral.neural_networks.models.relation_biased_entity_token_transformer_value_net import (
    RelationBiasedEntityTokenTransformerValueNet,
    RelationBiasedEntityTokenTransformerValueNetArgs,
)

options = {"input_feature_dim": 3, "d_model": 8, "n_head": 2, "n_layer": 1}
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
if entities.shape != (3, 8) or related_entities.shape != (3, 8):
    message = "Expected three entity slots with eight values each."
    raise RuntimeError(message)
if torch.count_nonzero(entities[1]) or torch.count_nonzero(related_entities[1]):
    message = "Expected exact zeros at the padding slot."
    raise RuntimeError(message)
print("Entity vectors:", tuple(entities.shape))
print("Related entity vectors:", tuple(related_entities.shape))
print("Padding slot is zero in both models.")
