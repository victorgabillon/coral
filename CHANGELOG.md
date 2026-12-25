# Changelog

## 0.3.0 (unreleased candidate)

- Use the original eager module for neural evaluator inference; remove the
  `script` constructor option, `scripted_net` alias and unused batch duplicate.
- Target Torch 2.16 with a hash-pinned CPU validation artifact.
- Keep strict parameter names and safe `weights_only=True` loading. The new
  loader explicitly accepts modern ZIP state dictionaries and rejects non-ZIP
  files and full-module pickles; no historical artifact is converted.
- Cover public factory inference, gradients, safe restoration and exact Adam/RNG
  continuation. Existing entity/relational model implementations are unchanged.
