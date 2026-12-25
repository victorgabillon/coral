# Concepts and ownership

Coral owns neural models, tensor conversion and evaluator adapters.

Models convert tensors to predictions. Applications own representations,
scientific targets and action policies. Contextual entity encodings exclude the
internal value token and retain original entity indices. Padding validity must
be read from the mask, not inferred from a zero feature vector. Copy parameters
into independent storage when independence is required; matching initial values
do not establish shared or independent ownership by themselves.
