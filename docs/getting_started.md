# Your first prediction

Run two small game-position descriptions through a neural network and get one
number for each. This example uses a CPU and needs no dataset or downloaded model.
**Its weights are random: the outputs demonstrate the interface, not useful game judgments.**

## Install

Use **Python 3.14 or newer**. Coral requires **PyTorch 2.16.0 or newer** and
**Valanga 0.3.0**. Install the distribution `algorhino-coral`; import `coral`.

Choose the [PyTorch installation for your machine](https://pytorch.org/get-started/locally/)
first, or reuse a compatible installation. A CPU build is enough here; default
package resolution can otherwise select a large GPU runtime download.

```bash
python -m pip install algorhino-coral
```

## Download and run

Save {download}`first_prediction.py <examples/first_prediction.py>` in a working
folder, then run:

```bash
python first_prediction.py
```

You should see:

```text
Output shape: (2, 1)
All scores finite: True
Device: cpu
```

That means two positions went in and one score per position came out. The program
checks these properties explicitly, including when Python runs with `-O`.

## The complete program

You can also copy this entire program into `first_prediction.py`:

```{literalinclude} examples/first_prediction.py
:language: python
```

## What just happened?

1. **Describe two positions.** Each row contains your piece count and your
   opponent's, divided by eight. This is a deliberately small, illustrative
   description; it leaves out board layout, legal moves and other game rules.
2. **Construct a model.** `[2, 8, 1]` means two input features, eight intermediate
   values and one output. This architecture is a *multilayer perceptron* (MLP).
   The two activation functions correspond to its two layer transitions.
3. **Ask for predictions.** `model(positions)` processes both rows together.
   `model.eval()` selects evaluation behavior; `torch.inference_mode()` avoids
   recording gradients because this example is not training.
4. **Inspect the shape.** `(2, 1)` means two rows, one prediction each. The final
   `tanh` activation limits each output to −1 through +1. It does not turn the
   output into a probability or a reliable measure of playing strength.

Your application supplies training examples, target scores and a training loop.
The model supports ordinary PyTorch autograd; call `model.train()` before training.

## If it does not run

- **No matching distribution:** check `python --version`; Coral requires Python 3.14+.
- **No module named `coral`:** install into the same interpreter you use to run the
  file, with `python -m pip`. The package name and import name differ.
- **Unexpected keyword `script` or missing `scripted_net`:** these were removed in
  Coral 0.3.0. Use the original `net`; see [eager evaluation](checkpoints.md#eager-evaluation-in-030).
- **Different numeric scores:** expected for freshly initialized weights. This
  example deliberately checks shapes and finite outputs instead of a fixed score.

Recorded installed compatibility acceptance covers CPython 3.14.10 and CPU Torch
2.16.0. That evidence does not establish accelerator or cross-platform compatibility.
Use documentation matching your package: [latest](https://algorhino-coral.readthedocs.io/en/latest/)
follows development; [stable](https://algorhino-coral.readthedocs.io/en/stable/)
follows a release.

**Next:** [connect your own position](positions.md), so you can pass an ordinary
Python object to an evaluator instead of building tensors at every call site.
