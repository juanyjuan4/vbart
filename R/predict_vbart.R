#' Predict from a fitted vBart model
#'
#' @param vbart_obj A fitted model from [vbart_sampler()].
#' @param new_lon A numeric vector of longitudes in degrees.
#' @param new_lat A numeric vector of latitudes in degrees.
#'
#' @return A matrix with one row per MCMC iteration and one column per new point.
#' @export
#' @examples
#' set.seed(1)
#' lon <- runif(50, -111.2, -109.3)
#' lat <- runif(50, 40.5, 41.0)
#' y <- ifelse(lon > -110.25, 2, 0) + rnorm(50, sd = 0.25)
#' fit <- vbart_sampler(y, 200, 10, 2, lon, lat, seed = 1)
#' pred <- predict_vbart(fit, c(-111, -109.5), c(40.7, 40.7))
predict_vbart <- function(vbart_obj, new_lon, new_lat) {
  new_x <- cbind(as.double(new_lon), as.double(new_lat))
  .Call(.predict_vbart, vbart_obj, new_x)
}
