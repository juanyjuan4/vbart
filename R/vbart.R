#' Fit a vBart model
#'
#' Fits a sum of random Voronoi partitions ("trees") by MCMC. In each tree,
#' 1 + Poisson(`delta`) centers are drawn uniformly over the range of the
#' predictors, each observation belongs to its nearest center, and each cell
#' has its own mean. The response is modeled as the sum of the trees plus
#' normal noise.
#'
#' Distances are standardized Euclidean by default: each column is divided by
#' its standard deviation. Use `haversine` to name a longitude and latitude
#' pair, in degrees, that should be measured by great-circle distance instead.
#' When there are other columns too, the great-circle distance is divided by
#' `geo_scale` meters and combined with the Euclidean part.
#'
#' As in BART, `y` is rescaled internally to the range -0.5 to 0.5. Each cell
#' mean has prior N(0, (0.5 / (k sqrt(n_trees)))^2), so the sum of the trees
#' has prior standard deviation 0.5 / `k` on that scale. The noise variance
#' has a scaled inverse chi-squared prior with `sigma_df` degrees of freedom,
#' set so that the prior probability that the noise standard deviation is
#' below the standard deviation of `y` is `sigma_quant`.
#'
#' @param y A numeric response vector, with no missing values.
#' @param X A numeric matrix or data frame of predictors, one row per element
#'   of `y`. Every column is used. Circular variables such as aspect in degrees
#'   are best entered as their sine and cosine.
#' @param n_samples Number of posterior draws to keep.
#' @param burn_in Number of initial iterations to discard.
#' @param thin Keep every `thin`-th iteration after the burn-in. The sampler
#'   runs `burn_in + n_samples * thin` iterations in total.
#' @param n_trees Number of partitions summed in the model.
#' @param delta Mean of the Poisson prior on the number of centers per tree,
#'   beyond the first.
#' @param k Shrinkage of the cell means. Larger values pull the fit more
#'   strongly toward the mean of `y`.
#' @param sigma_df,sigma_quant Degrees of freedom and quantile of the prior on
#'   the noise variance, as described above.
#' @param haversine `NULL` for Euclidean distance only, or two column names or
#'   indices of `X`: longitude first, then latitude, both in degrees.
#' @param geo_scale Meters of great-circle distance that count as one unit when
#'   combined with the other columns. `NULL` uses the standard deviation of
#'   each row's distance from the geographic centroid. Ignored without
#'   `haversine`.
#' @param standardize If `TRUE`, divide each Euclidean column by its standard
#'   deviation so that no column dominates because of its units.
#' @param seed An integer seed for reproducible results. If `NULL`, one is
#'   drawn from R's random number generator, so [set.seed()] also works.
#'
#' @return An object of class `vbart`, used with [fitted.vbart()],
#'   [predict.vbart()] and [print.vbart()].
#' @export
#' @examples
#' set.seed(1)
#' X <- data.frame(lon = runif(80, -111.2, -109.3),
#'                 lat = runif(80, 40.5, 41.0),
#'                 elev = runif(80, 6000, 11000))
#' y <- ifelse(X$elev > 8500, 2, 0) + rnorm(80, sd = 0.25)
#' fit <- vbart(y, X, n_samples = 200, burn_in = 100, n_trees = 20,
#'              haversine = c("lon", "lat"), seed = 1)
#' fit
#' head(fitted(fit))
#' predict(fit, data.frame(lon = -110, lat = 40.7, elev = c(7000, 10000)))
vbart <- function(y, X, n_samples = 1000, burn_in = 250, thin = 1,
                  n_trees = 50, delta = 2, k = 2, sigma_df = 3, sigma_quant = 0.9,
                  haversine = NULL, geo_scale = NULL, standardize = TRUE,
                  seed = NULL) {
  call <- match.call()
  y <- as.double(y)
  X <- as_predictor_matrix(X)
  if (nrow(X) != length(y)) stop("'X' must have one row per element of 'y'.")
  if (anyNA(y)) stop("'y' must not contain missing values.")
  if (anyNA(X)) stop("'X' must not contain missing values.")
  geo_cols <- haversine_columns(haversine, X)
  if (!is.null(geo_scale) && (!is.numeric(geo_scale) || length(geo_scale) != 1L ||
                              !is.finite(geo_scale) || geo_scale <= 0)) {
    stop("'geo_scale' must be NULL or a single positive number.")
  }
  if (diff(range(y)) <= 0) stop("'y' must have at least two different values.")
  if (!(sigma_quant > 0 && sigma_quant < 1)) stop("'sigma_quant' must be between 0 and 1.")
  if (!(sigma_df > 0)) stop("'sigma_df' must be positive.")
  for (arg in c("n_samples", "thin", "n_trees")) {
    if (get(arg) < 1) stop("'", arg, "' must be at least 1.")
  }
  if (burn_in < 0) stop("'burn_in' must not be negative.")
  # Noise prior on the internal scale: sigma^2 ~ sigma_df * lambda / chisq(sigma_df).
  sd_scaled <- stats::sd(y) / diff(range(y))
  lambda <- sd_scaled^2 * stats::qchisq(1 - sigma_quant, sigma_df) / sigma_df
  if (is.null(seed)) seed <- sample.int(.Machine$integer.max, 1L)
  fit <- .Call(.vbart_sampler, y, X, n_samples, burn_in, thin, n_trees,
               as.double(delta), as.double(k), sigma_df / 2, sigma_df * lambda / 2,
               geo_cols, if (is.null(geo_scale)) NA_real_ else as.double(geo_scale),
               isTRUE(standardize), seed)
  structure(
    list(fit = fit, call = call, n = length(y), columns = colnames(X),
         haversine = if (length(geo_cols)) colnames(X)[geo_cols + 1L] else NULL,
         n_samples = n_samples, burn_in = burn_in, thin = thin,
         n_trees = n_trees, delta = delta, k = k),
    class = "vbart"
  )
}

#' Fitted values from a vBart model
#'
#' @param object A fitted model from [vbart()].
#' @param draws If `FALSE`, the posterior mean for each observation. If `TRUE`,
#'   a matrix with one row per kept draw and one column per observation.
#' @param ... Not used.
#'
#' @return A numeric vector, or a matrix when `draws = TRUE`.
#' @export
fitted.vbart <- function(object, draws = FALSE, ...) {
  summarize_draws(.Call(.get_yhat_mat, object$fit), draws)
}

#' Predictions from a vBart model
#'
#' @param object A fitted model from [vbart()].
#' @param newdata A matrix or data frame with the same columns as the training
#'   predictors. Columns are matched by name when the training data had names.
#' @param draws If `FALSE`, the posterior mean prediction for each row. If
#'   `TRUE`, a matrix with one row per kept draw and one column per row of
#'   `newdata`.
#' @param ... Not used.
#'
#' @return A numeric vector, or a matrix when `draws = TRUE`.
#' @export
predict.vbart <- function(object, newdata, draws = FALSE, ...) {
  new_x <- as_predictor_matrix(newdata)
  if (!is.null(object$columns) && !is.null(colnames(new_x))) {
    missing <- setdiff(object$columns, colnames(new_x))
    if (length(missing)) {
      stop("'newdata' is missing columns: ", paste(missing, collapse = ", "))
    }
    new_x <- new_x[, object$columns, drop = FALSE]
  }
  if (ncol(new_x) != length(object$columns)) {
    stop("'newdata' must have ", length(object$columns), " columns.")
  }
  if (anyNA(new_x)) stop("'newdata' must not contain missing values.")
  summarize_draws(.Call(.predict_vbart, object$fit, new_x), draws)
}

#' Print a vBart model
#'
#' Shows the data size, the number of trees and draws, the distance setup, and
#' the posterior mean of the noise standard deviation.
#'
#' @param x A fitted model from [vbart()].
#' @param ... Not used.
#'
#' @return `x`, invisibly.
#' @export
print.vbart <- function(x, ...) {
  sigma <- 1 / sqrt(.Call(.get_tau, x$fit))
  cat("vBart fit:", x$n, "observations,", length(x$columns), "predictors,",
      x$n_trees, "trees\n")
  cat("Draws:", x$n_samples, "kept after", x$burn_in, "burn-in iterations",
      if (x$thin > 1) paste0("(thinned by ", x$thin, ")"), "\n")
  if (is.null(x$haversine)) {
    cat("Distance: Euclidean\n")
  } else {
    others <- length(x$columns) - 2L
    cat("Distance: haversine on ", paste(x$haversine, collapse = ", "),
        if (others > 0) paste0(" plus Euclidean on ", others, " other column(s)"),
        "\n", sep = "")
  }
  cat("Noise sd (posterior mean):", format(mean(sigma), digits = 4), "\n")
  invisible(x)
}

as_predictor_matrix <- function(X) {
  if (is.data.frame(X)) {
    bad <- !vapply(X, is.numeric, logical(1))
    if (any(bad)) {
      stop("All predictor columns must be numeric. Not numeric: ",
           paste(names(X)[bad], collapse = ", "))
    }
    X <- as.matrix(X)
  }
  if (is.null(dim(X))) X <- matrix(X, ncol = 1L)
  if (!is.numeric(X)) stop("Predictors must be numeric.")
  storage.mode(X) <- "double"
  if (is.null(colnames(X))) colnames(X) <- paste0("x", seq_len(ncol(X)))
  X
}

haversine_columns <- function(haversine, X) {
  if (is.null(haversine)) return(integer(0))
  if (length(haversine) != 2L) {
    stop("'haversine' must name two columns: longitude, then latitude.")
  }
  idx <- if (is.character(haversine)) match(haversine, colnames(X)) else as.integer(haversine)
  if (anyNA(idx) || any(idx < 1L | idx > ncol(X)) || idx[1] == idx[2]) {
    stop("'haversine' must name two different columns of 'X'.")
  }
  lon <- X[, idx[1]]
  lat <- X[, idx[2]]
  if (any(abs(lat) > 90) || any(abs(lon) > 180)) {
    stop("The haversine columns must be longitude and latitude in degrees, in that order.")
  }
  idx - 1L
}

summarize_draws <- function(m, draws) {
  if (isTRUE(draws)) m else colMeans(m)
}
