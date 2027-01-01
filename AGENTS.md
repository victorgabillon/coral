# Working in Coral

Coral owns reusable neural models, conversions and tensor contracts. Trace the
[factory](src/coral/neural_networks/factory.py) and the model's callers before
changing a signature. Leave game-specific action selection and training recipes
with the application, including targets and acceptance policy.

Compose encoders, conversions and heads behind explicit tensor contracts. Reusing
one model's `encode_entities` shares its encoder; distinguish that from an
independent parameter copy. Equal tensor values do not establish shared weights.
State which is intended and preserve the gradient path.
Use [entity tests](tests/test_entity_encoding.py) to check masks, entity order,
shapes, gradients and device behavior; a reused encoder does not imply a shared
value head or application policy.
Those tests also protect one encoder execution per public call and no value head
for entity-only output, including a redundant-work negative control. Preserve the
computational contract through the actual API, not only helper-output equality;
record and measure any intentional relaxation. Reuse this test before adding an
encoding cache: separate calls deliberately retain independent dropout and RNG.

- For [entity encoding](tests/test_entity_encoding.py), preserve input indices,
  omit the learned value token from returned entities and zero invalid positions.
  Use the input validity mask. A zero vector alone cannot prove padding.
- Exercise the [relation model](src/coral/neural_networks/models/relation_biased_entity_token_transformer_value_net.py)
  with directed edges, duplicates and an empty relation tensor. Check both
  unbatched and batched shapes and gradients through the shared encoder.
- When claiming an unchanged evaluator, load the same old state dict strictly,
  match input, mode, device and initial RNG, and compare scalar output, gradients
  and final RNG. Report any tolerance and any untested device explicitly.
- For generic APIs, exercise [valid](tests/typing/contracts.py) and
  [invalid](tests/typing/invalid.py) callers. Use installed-package evidence
  for claims about the released interface.

## Review and validation

Read the caller and its regression test before adding an abstraction. Use the
smallest check that distinguishes the behavior, then the relevant environments
in [Tox](pyproject.toml) and [CI](.github/workflows/ci.yaml). Source tests do not
replace installed-package evidence. Follow applicable local execution policies.

Preserve scientific results, provenance and frozen dependencies. Prefer removing
obsolete designs through recoverable history over speculative compatibility;
require a named consumer and tested need for any compatibility layer. Report the
exact revision, checks and consumer follow-up, distinguishing a merge from a
package release. Check unique work, live users and dependencies before cleanup.

## Dependency maintenance

[Dependabot](.github/dependabot.yml) proposes monthly grouped updates; security
fixes follow repository settings independently. Review scientific and internal
library changes explicitly; never update frozen consumers or automerge them.
Keep Ruff revisions in pre-commit, project extras and Tox aligned. Dependabot
can rewrite matching duplicate pins in embedded Tox configuration. Verify Tox
minimum versions, workflow shell pins, documentation requirements, hooks and
constraints explicitly; bot proposals do not establish coherent tool identities.
Whole-repository Ruff checks in Tox and pre-commit must remain non-mutating.
Review Torch CPU constraints and hash-qualified validation wheel URLs
together; automated version proposals do not qualify a new scientific runtime.

Use `increase-if-necessary` for pip proposals: exact tool pins remain eligible
for updates, while an already compatible runtime range keeps its supported
minimum. Raising a minimum requires an identified consumer or compatibility need.
