# Choose a model

Start with how your application describes a position. A fixed list of numbers and
a set of interacting objects need different input contracts; neither is inherently
better for every game.

| Your description | Coral model | Start here |
| --- | --- | --- |
| A fixed feature vector | `MultiLayerPerceptron` | [First prediction](getting_started.md) |
| Chess occupancy indices | `Transformer` | [API and source](api.rst#transformer) |
| Pieces, points or other objects | `EntityTokenTransformerValueNet` | [Entity vectors](entities.md) |
| Objects with explicit directed relationships | `RelationBiasedEntityTokenTransformerValueNet` | [Relations](entities.md#describe-relationships) |

## A fixed feature vector

An MLP combines a known number of features. The first tutorial uses two counts;
a real application could include material, mobility or other measurements that
it can calculate from a position. Keep the ordering, scale and meaning stable
between training and evaluation.

`MultiLayerPerceptronArgs` specifies the layer sizes and one activation per
transition. `[2, 8, 1]` creates two linear layers with an eight-value intermediate
representation. Coral's `create_nn` factory constructs the corresponding model.
The application chooses a suitable output interpretation and training objective.

## A set of objects

A board position may be easier to describe one object at a time: one row per
piece or point, with columns for its properties. An entity-token Transformer
lets each object's representation depend on the other objects.

By default, the value model uses an internally learned token to produce a scalar prediction.
Its `encode_entities` method instead returns one contextual vector per original
object, useful when your application needs a separate downstream head.

## Explicit relationships

If your objects have meaningful directed connections, the relation model accepts
triples such as `[0, 2, 1]`: an edge of type 1 from object 0 to object 2. Your
application defines the relation types. Coral adds learned per-head biases to
attention; it does not discover the relation list for you.

The attention bias is dense and uses memory quadratic in sequence length even
when your supplied relation list is sparse. Start with small examples and assess
the actual application's memory needs before choosing large inputs.

## Decide with your application

Coral provides architectures and tensor contracts, not pretrained weights or a
universal feature representation. Validate a model on your own data and objective.
A larger network, a relation list or a more elaborate representation does not by
itself establish better predictions or stronger play.
