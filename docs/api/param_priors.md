# Param: priors

Priors on the leaves of a model, in the package `sesmax-param` (import `sesmax_param`). A prior is attached to the leaf it describes, so a parameter and its uncertainty travel together in the pytree, and an estimation problem is built from the model instead of being written twice.

`with_prior(value, prior)` wraps a leaf in a `WithPrior`, a paramax wrapper that `Model` unwraps before its methods run, so the model computes with the plain value. `lognormal(median, std)` stores a positive leaf as its logarithm with a Gaussian prior there. `priors(model)` walks the pytree and returns each prior by the dotted path of its leaf, such as `"params.F"` or `"terms.terms.3.coefficient"`; a leaf without a prior is fixed. The prior travels through `jit`, `eqx.tree_at` and an optimiser's partition, and `trainable_mask` leaves it out of the update. `Gaussian` is diagonal. `OperatorGaussian(scale, mean)` is a prior whose square root is an operator, $z = \mu + L \omega$ with $\Sigma = L L^\top$, built on gaussx's `GaussianPrior`: L may be a Kronecker product of a temporal and a spatial factor, a low-rank update or a triangular factor, and every map goes through its structure. A diagonal scale $L = \mathrm{diag}(\sigma)$ is `Gaussian(mean, sigma)`. This is decision SP-8 of the param design (sesmax#268).

::: sesmax_param.priors
