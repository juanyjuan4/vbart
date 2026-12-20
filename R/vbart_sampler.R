#' Fit the vBart model
#'
#' Runs the MCMC sampler for a sum of random Voronoi partitions ("trees") over
#' geographic locations. In each tree, the number of centers is
#' 1 + Poisson(\code{delta}), drawn uniformly over the range of the data, each
#' observation belongs to its nearest center by great-circle distance, and each
#' cell has its own mean.
#'
#' @param y A numeric vector of responses, with no missing values.
#' @param n_samples Number of MCMC iterations to run, including the initial state.
#' @param n_trees Number of partitions summed in the model.
#' @param delta Mean of the Poisson prior on the number of centers per tree, beyond the first.
#' @param lon A numeric vector of longitudes in degrees, the same length as \code{y}.
#' @param lat A numeric vector of latitudes in degrees, the same length as \code{y}.
#' @param seed An integer seed for reproducible results. If \code{NULL}, one is
#'   drawn from R's random number generator, so \code{set.seed()} also works.
#'
#' @return A fitted model as a JSON string, for use with [get_yhat_mat()] and
#'   [predict_vbart()].
#' @export
#' @examples
#' set.seed(1)
#' lon <- runif(50, -111.2, -109.3)
#' lat <- runif(50, 40.5, 41.0)
#' y <- ifelse(lon > -110.25, 2, 0) + rnorm(50, sd = 0.25)
#' fit <- vbart_sampler(y, 200, 10, 2, lon, lat, seed = 1)
#' yhat <- get_yhat_mat(fit)
vbart_sampler <- function(y, n_samples, n_trees, delta, lon, lat, seed = NULL) {
  y <- as.double(y)
  lon <- as.double(lon)
  lat <- as.double(lat)
  if (anyNA(y) || anyNA(lon) || anyNA(lat)) {
    stop("'y', 'lon' and 'lat' must not contain missing values.")
  }
  if (is.null(seed)) seed <- sample.int(.Machine$integer.max, 1)
  .Call(.vbart_sampler, y, cbind(lon, lat), n_samples, n_trees, as.double(delta),
        0:1, NA_real_, TRUE, seed)
}
