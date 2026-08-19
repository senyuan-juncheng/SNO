matern_cholesky.npy caches the Cholesky factor for the fixed Matérn GP used to generate X and is shared across all seeds and operators. Delete it only if the GP covariance settings or dense grid are changed, so that it can be regenerated.

Production simulation settings:
- 50 replications by default (seeds 10, 20, ..., 500).
- Train/validation/test sizes: 500/200/500.
- X observation count: Uniform{80,...,120}; Y observation count: Uniform{60,...,90}.
- Observation locations are sampled independently from Unif(0,1) and sorted.
