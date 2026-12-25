Coral public API entrypoints
============================

This is a curated source reference, not an automatically generated inventory of
private modules. Follow the linked definitions for signatures and docstrings.
The documentation builder does not import these modules or mock missing scientific
dependencies. Existing runtime/typing/installed-package CI validates imports and
behavior separately; a successful prose build does not replace those checks.

``coral.neural_networks.factory``
  Model/evaluator construction; application supplies game-specific conversion.
  :source:`Source <src/coral/neural_networks/factory.py>`.

``EntityTokenTransformerValueNet``
  Value model and contextual entity encoding.
  :source:`Source <src/coral/neural_networks/models/entity_token_transformer_value_net.py>`.

``RelationBiasedEntityTokenTransformerValueNet``
  Directed typed relations and contextual entity encoding.
  :source:`Source <src/coral/neural_networks/models/relation_biased_entity_token_transformer_value_net.py>`.

``coral.chi_nn.ChiNN``
  Module/state-dict handling. Loading contracts are version-specific.
  :source:`Source <src/coral/chi_nn.py>`.

``NNBWStateEvaluator``
  Eager inference with the original module; use ``net``, not the removed
  ``scripted_net`` alias. Constructors no longer accept ``script``.
  :source:`Source <src/coral/neural_networks/nn_state_evaluator.py>`.
