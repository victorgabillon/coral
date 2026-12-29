# Save and restore weights

You have a model and want to use its weights later. Save its **state dictionary**:
the mapping from parameter names to tensors. Restore it into the same architecture.

## A complete round trip

Save {download}`save_weights.py <examples/save_weights.py>` and run it in an
environment with Coral installed:

```bash
python save_weights.py
```

After the loader's informational log messages, the program prints:

```text
Restored weights give the same prediction.
```

The example writes only inside a temporary directory, which it removes on exit.
It uses freshly initialized weights to demonstrate persistence, not training.

```{literalinclude} examples/save_weights.py
:language: python
```

## What the loader accepts

`ChiNN.load_weights_from_file` accepts a raw state dictionary in the modern ZIP
format produced by `torch.save(model.state_dict(), path)`. It loads with
`weights_only=True` and checks keys strictly. Construct the matching architecture
before loading; a weights file is not an architecture description.

Legacy non-ZIP weights and full-module pickles are outside the 0.3.0 contract and
are rejected without an unsafe retry. A training-bundle envelope is not a raw
state dictionary either. Historical artifacts and their frozen readers remain
independent evidence; this interface performs no conversion.

## Eager evaluation in 0.3.0

Evaluators call their original `net` directly in evaluation/inference mode.
Training uses that same module's ordinary autograd and optimizer interfaces.
The `script` constructor option and `scripted_net` attribute were removed in
0.3.0; callers must remove either use. No compiler or export replacement was
introduced. Parameter names and strict state-dictionary loading are unchanged.

Evaluation puts the shared module in evaluation mode. Call `model.train()` before
resuming training when training-mode behavior is needed.

## Weights are only part of recovery

Model weights alone do not restore an optimizer, random-number state, training
position or scientific provenance. Your application must save and verify the
additional state it needs. Loading a model does not accept a scientific candidate
or activate it in a running search. Preserve the application's own recovery and
activation checks.
