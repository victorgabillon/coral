Coral
=====

**Coral is a Python library for neural evaluation of game positions.**
You describe a position with numbers. Coral provides neural networks that turn
those numbers into a score, and adapters that give the score a consistent meaning.

From a position to a prediction
-------------------------------

Imagine a game where each player has a few pieces. Your program needs an estimate
of how promising the current position is, without playing every possible move.

You might start with two numbers: how many pieces you have and how many your
opponent has. A neural network combines them to produce one number: its prediction.
These inputs are called **features**. Real games usually need a richer description.

.. raw:: html

   <figure class="position-flow" aria-label="A game position becomes two numbers, which a model turns into one score.">
     <div class="flow-step"><strong>Your position</strong><span class="flow-number">5 : 3</span><span>Your pieces : opponent's pieces</span></div>
     <span class="flow-arrow" aria-hidden="true">→</span>
     <div class="flow-step"><strong>Describe it</strong><code>[5/8, 3/8]</code><span>Two numbers you choose</span></div>
     <span class="flow-arrow" aria-hidden="true">→</span>
     <div class="flow-step"><strong>Ask a model</strong><span class="flow-number">?</span><span>One predicted score</span></div>
     <figcaption>Coral supplies the model. Your application defines the features, what a score means, and how the model learns.</figcaption>
   </figure>

A newly created network has random weights. It becomes useful only after training
on suitable examples. Coral does not ship a trained game player or choose moves
for you.

Run your first prediction
-------------------------

The first tutorial runs two positions through a small network on your CPU.
You will see one output per position, then learn what each part of the program does.

**Start with** :doc:`docs/getting_started` **→**

Requires Python 3.14+ and PyTorch 2.16.0+. The package is ``algorhino-coral``;
the Python import is ``coral``. No GPU is needed for these examples.

Build from there
----------------

.. container:: learning-path

   * :doc:`Connect your own position <docs/positions>`

     Turn an ordinary Python object into features and interpret the result from a player's point of view.

   * :doc:`Choose a model <docs/models>`

     Start with a fixed feature vector, or describe individual objects and their relationships.

   * :doc:`Work with entity vectors <docs/entities>`

     Reuse a model's internal representation of each object in your own downstream head.

   * :doc:`Save and restore weights <docs/checkpoints>`

     Keep model weights separate from the rest of your application's training state.

Reference and versions
----------------------

Use the :doc:`API reference <docs/api>` for entrypoints and tensor shapes, and
:doc:`concepts <docs/concepts>` for the boundary between a model, an evaluator and a search.
Coral works independently; the :doc:`ecosystem guide <docs/ecosystem>` shows how
it can fit alongside the other libraries.

`latest <https://algorhino-coral.readthedocs.io/en/latest/>`_ follows development.
`stable <https://algorhino-coral.readthedocs.io/en/stable/>`_ follows a released tag;
check the selected version against your installed package.

.. toctree::
   :hidden:
   :caption: Learn Coral

   docs/getting_started
   docs/positions
   docs/models
   docs/entities
   docs/checkpoints

.. toctree::
   :hidden:
   :caption: Understand and reference

   docs/concepts
   docs/api
   docs/ecosystem

.. toctree::
   :hidden:
   :caption: Contribute

   docs/README
   docs/history
