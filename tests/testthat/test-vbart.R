make_data <- function(n = 60) {
  set.seed(1)
  lon <- runif(n, -111.2, -109.3)
  lat <- runif(n, 40.5, 41.0)
  y <- ifelse(lon > -110.25, 2, 0) + rnorm(n, sd = 0.25)
  list(y = y, lon = lon, lat = lat)
}

test_that("fitted values have one row per iteration and a real first row", {
  d <- make_data()
  fit <- vbart_sampler(d$y, 50, 5, 2, d$lon, d$lat, seed = 1)
  yhat <- get_yhat_mat(fit)
  expect_equal(dim(yhat), c(50L, length(d$y)))
  expect_false(all(yhat[1, ] == 0))
})

test_that("the same seed gives the same fit", {
  d <- make_data()
  expect_identical(
    vbart_sampler(d$y, 30, 5, 2, d$lon, d$lat, seed = 9),
    vbart_sampler(d$y, 30, 5, 2, d$lon, d$lat, seed = 9)
  )
})

test_that("predicting at the training points reproduces the fitted values", {
  d <- make_data()
  fit <- vbart_sampler(d$y, 40, 5, 2, d$lon, d$lat, seed = 2)
  expect_equal(predict_vbart(fit, d$lon, d$lat), get_yhat_mat(fit))
})

test_that("missing values are rejected", {
  d <- make_data()
  d$y[3] <- NA
  expect_error(vbart_sampler(d$y, 10, 5, 2, d$lon, d$lat), "missing")
})
