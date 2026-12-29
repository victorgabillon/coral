# Work with entity vectors

Imagine describing a board one piece at a time. A piece's importance depends on
what surrounds it, so a useful representation should include information about
the other pieces. Coral's entity models produce one such vector for each object.
These are **contextual entity representations**.

You can reuse them in your application's own downstream head. Coral supplies no
action-selection policy or actor-training recipe.

## Run a small example

With Coral installed, save {download}`entity_vectors.py <examples/entity_vectors.py>`
and run:

```bash
python entity_vectors.py
```

The example has two real objects and a padding slot between them. The third input
column marks whether each row is valid. Both models return three eight-value
vectors; the middle vector is exactly zero.

```text
Entity vectors: (3, 8)
Related entity vectors: (3, 8)
Padding slot is zero in both models.
```

PyTorch may also print a notice about its nested-tensor optimization. It does
not change this example's expected shapes or padding behavior.

```{literalinclude} examples/entity_vectors.py
:language: python
```

The models are independently initialized. This example verifies their shapes
and padding behavior, not equal representations or useful learned features.

## Keep each object's identity

| Input tokens | `encode_entities` result |
| --- | --- |
| `T × F` | `T × d_model` |
| `B × T × F` | `B × T × d_model` |

`T` is the number of entity slots, `F` the number of features and `B` the batch size.
Output entity `i` always corresponds to input entity `i`. The internally prepended
learned value token is excluded. No pooling, value head or output activation is
applied by `encode_entities`.

These methods reuse the value model's encoder and retain gradients, device and
train/eval behavior. Reusing the method on one model **shares its encoder
parameters**; copying parameters to another model creates independent weights.
A shared encoder does not imply shared downstream heads or application policy.
Independent calls sample dropout independently in training mode.

## Preserve the input validity mask

With a validity feature, values greater than `0.5` identify valid entities.
Invalid output positions are exact zero vectors, including all-padding rows.
Without a validity feature, every entity is valid. Supply finite input features
and at least one entity slot.

Keep the original mask when consuming these vectors. A zero output vector alone
cannot tell you whether an input was padding.

## Describe relationships

The relation model requires integer triples shaped `R × 3` or `B × R × 3` on
the token device. Each row is `[source, destination, relation_type]` in the
original entity indices, with no offset for the learned value token.

For `[0, 2, 1]`, entity 0 is the attention query and entity 2 is the key. This is
directed: the reverse connection would be a separate row. Type-zero rows are
ignored; active relations must reference valid entities. Learned per-head biases
are additive, including duplicate rows. Empty relation lists are supported.

## Compatibility

The encoder API introduced in 0.2.1 did not change scalar `forward` behavior,
parameter names or state dictionaries. It added no scoring head or parameters.
The [original 0.2.1 release notes](releases/0.2.1.md) retain their version-specific
validation evidence. Current [eager evaluation and checkpoint contracts](checkpoints.md)
apply from 0.3.0.
