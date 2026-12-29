API reference
=============

Find the entrypoint for your task, then follow its source definition for the full
signature and docstring. This curated reference does not import the runtime during
a documentation build.

.. list-table:: Where to start
   :header-rows: 1
   :widths: 35 65

   * - Task
     - Entrypoint
   * - Construct a model
     - ``coral.neural_networks.factory.create_nn``
   * - Predict from a fixed feature vector
     - ``MultiLayerPerceptron`` / ``MultiLayerPerceptronArgs``
   * - Encode objects or predict their value
     - ``EntityTokenTransformerValueNet``
   * - Include directed typed relations
     - ``RelationBiasedEntityTokenTransformerValueNet``
   * - Evaluate a Python position object
     - ``NNBWStateEvaluator`` + an input/output converter
   * - Restore model weights
     - ``coral.chi_nn.ChiNN.load_weights_from_file``

Model construction
------------------

``coral.neural_networks.factory``
  ``create_nn(nn_type_args)`` returns a ``ChiNN`` subclass selected by the argument
  dataclass. Other factory helpers construct models from architecture files and
  assemble evaluators with application-supplied input conversion.
  :source:`Factory source <src/coral/neural_networks/factory.py>`.

``MultiLayerPerceptron`` / ``MultiLayerPerceptronArgs``
  Import from ``coral.neural_networks.models.multi_layer_perceptron``.
  Set ``type=NNModelType.MULTI_LAYER_PERCEPTRON``,
  ``number_neurons_per_layer`` and ``list_of_activation_functions``.
  Provide one activation per layer transition. With sizes ``[F, H, 1]``,
  input ``F`` produces ``1`` and input ``B × F`` produces ``B × 1``.
  :source:`MLP source <src/coral/neural_networks/models/multi_layer_perceptron.py>` ·
  :doc:`Complete example <getting_started>`.

``ActivationFunctionType`` / ``NNModelType``
  Model and activation choices used by the argument dataclasses.
  :source:`Enum definitions <src/coral/neural_networks/nn_model_type.py>`.

.. _transformer:

``Transformer`` / ``TransformerArgs``
  A chess-oriented indexed-occupancy model in
  ``coral.neural_networks.models.transformer_one``. Its embedding table and output
  head use the chess-board constants in that module. It is not a drop-in model
  for arbitrary feature sequences; use the entity models for generic object inputs.
  :source:`Sequence Transformer source <src/coral/neural_networks/models/transformer_one.py>`.

Entity models
-------------

``EntityTokenTransformerValueNet``
  Import with ``EntityTokenTransformerValueNetArgs`` from
  ``coral.neural_networks.models.entity_token_transformer_value_net``.
  ``forward(tokens)`` returns a scalar value per position;
  ``encode_entities(tokens)`` returns one contextual vector per entity slot.
  :source:`Entity model source <src/coral/neural_networks/models/entity_token_transformer_value_net.py>`.

``RelationBiasedEntityTokenTransformerValueNet``
  Import with ``RelationBiasedEntityTokenTransformerValueNetArgs`` from
  ``coral.neural_networks.models.relation_biased_entity_token_transformer_value_net``.
  ``forward(tokens, relation_triples)`` and
  ``encode_entities(tokens, relation_triples)`` add directed typed relations.
  :source:`Relation model source <src/coral/neural_networks/models/relation_biased_entity_token_transformer_value_net.py>`.

.. list-table:: Entity tensor contract
   :header-rows: 1

   * - Quantity
     - One position
     - Batch of B positions
   * - Input tokens
     - ``T × F``
     - ``B × T × F``
   * - Entity vectors
     - ``T × d_model``
     - ``B × T × d_model``
   * - Relation triples
     - ``R × 3``
     - ``B × R × 3``

Common arguments include ``input_feature_dim``, ``d_model``, ``n_head``, ``n_layer``,
``dim_feedforward``, ``dropout_ratio``, ``use_validity_feature``,
``validity_feature_index``, ``use_value_token``, ``pooling`` and ``output_tanh``.
``d_model`` must be divisible by ``n_head``. Validity defaults to the final feature;
values greater than 0.5 identify real entities. The relation model also needs
``num_relation_types``.

Read :doc:`entities` for exact masks, original indices, shared parameters,
empty relations and additive duplicate relations. These details matter when
reusing encoder outputs in another head.

Position evaluators
-------------------

``NNBWStateEvaluator``
  Import from ``coral.neural_networks.nn_state_evaluator``.
  Construct with ``net``, ``output_and_value_converter`` and
  ``content_to_input_convert``. ``evaluate(state)`` calls the input function with
  ``state=state``, evaluates the original module, then converts the result to a
  Valanga ``Value``. The original module is put in evaluation mode; model execution
  uses ``torch.inference_mode()``.
  :source:`Evaluator source <src/coral/neural_networks/nn_state_evaluator.py>` ·
  :doc:`Complete adapter example <positions>`.

``PlayerToMoveValueToValueWhiteConverter``
  Import from
  ``coral.neural_networks.output_converters.output_value_converter``.
  Interprets one scalar as mover-relative, negates it for Black and returns a
  White-relative ``Value`` marked as an estimate. It consumes one scalar, not a
  batch of scores.
  :source:`Output converter source <src/coral/neural_networks/output_converters/output_value_converter.py>`.

Weights
-------

``coral.chi_nn.ChiNN``
  Base PyTorch module for Coral models. ``load_weights_from_file(path_to_param_file)``
  restores a modern ZIP state dictionary with ``weights_only=True`` and strict keys.
  Use the matching architecture; the method does not restore optimizer or RNG state.
  :source:`ChiNN source <src/coral/chi_nn.py>` ·
  :doc:`Complete checkpoint example <checkpoints>`.
