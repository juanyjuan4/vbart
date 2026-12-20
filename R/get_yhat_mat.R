#' Fitted values from a vBart model
#'
#' @param vbart_obj A fitted model from [vbart_sampler()].
#'
#' @return A matrix with one row per MCMC iteration and one column per
#'   observation. Row 1 is the initial state.
#' @export
#' @examples
#' set.seed(1)
#' lon <- runif(50, -111.2, -109.3)
#' lat <- runif(50, 40.5, 41.0)
#' y <- ifelse(lon > -110.25, 2, 0) + rnorm(50, sd = 0.25)
#' fit <- vbart_sampler(y, 200, 10, 2, lon, lat, seed = 1)
#' yhat <- get_yhat_mat(fit)
get_yhat_mat <- function(vbart_obj) {
  .Call(.get_yhat_mat, vbart_obj)
}
