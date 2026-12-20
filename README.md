# vbart

Bayesian additive regression with random Voronoi partitions.

vbart models a numeric response as a sum of many random partitions of predictor space, in the spirit of BART. Each "tree" is a Voronoi partition: 1 + Poisson(`delta`) centers are placed uniformly over the range of the predictors, every observation belongs to its nearest center, and each cell gets its own mean. The sampler is written in Rust and called from R.

Distances are standardized Euclidean by default. A longitude/latitude pair can use great-circle (haversine) distance instead, and spatial and non-spatial predictors can be mixed in one model.

## Installation

You need R (4.2 or later) and Rust's `cargo`. Install Rust from <https://rustup.rs>, then:

```r
# install.packages("remotes")
remotes::install_github("juanyjuan4/vbart")
```

## Example

```r
library(vbart)

set.seed(1)
n <- 200
X <- data.frame(
  lon  = runif(n, -111.2, -109.3),   # degrees
  lat  = runif(n, 40.5, 41.0),       # degrees
  elev = runif(n, 6000, 11000),      # feet
  aspect = runif(n, 0, 360)          # degrees
)
# Circular predictors work best as sine and cosine.
X$sin_aspect <- sin(X$aspect * pi / 180)
X$cos_aspect <- cos(X$aspect * pi / 180)
X$aspect <- NULL

y <- 5 + 3 * (X$elev > 8500) + 2 * (X$lon > -110.25) + rnorm(n)

fit <- vbart(y, X, haversine = c("lon", "lat"), seed = 1)
fit

head(fitted(fit))               # posterior mean at each observation
predict(fit, X[1:5, ])          # posterior mean at new points
predict(fit, X[1:5, ], draws = TRUE)  # every kept draw
```

## Main options

| Argument | Default | Meaning |
| --- | --- | --- |
| `haversine` | `NULL` | Two columns of `X` (longitude, then latitude, in degrees) to measure by great-circle distance. |
| `geo_scale` | `NULL` | Meters of great-circle distance that count as one standardized unit when mixed with other columns. Defaults to the standard deviation of distances from the geographic centroid. |
| `standardize` | `TRUE` | Divide each Euclidean column by its standard deviation. |
| `n_trees` | 50 | Number of partitions summed. |
| `delta` | 2 | Mean number of extra centers per partition. |
| `k` | 2 | Shrinkage of cell means. Larger values give smoother fits. |
| `n_samples`, `burn_in`, `thin` | 1000, 250, 1 | Kept draws, discarded iterations, and thinning. |
| `seed` | `NULL` | Seed for reproducible results. |

See `?vbart` for the full model and priors.

## Authors

John Whetten, Daniel Smith and Benjamin Dahl. The Rust/R bridge uses the roxido framework by David B. Dahl.
