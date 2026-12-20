make_data <- function(n = 60) {
  set.seed(1)
  X <- data.frame(lon = runif(n, -111.2, -109.3),
                  lat = runif(n, 40.5, 41.0),
                  elev = runif(n, 6000, 11000))
  y <- ifelse(X$lon > -110.25, 2, 0) + rnorm(n, sd = 0.25)
  list(y = y, X = X)
}

test_that("only kept draws are returned, and fitted() averages them", {
  d <- make_data()
  fit <- vbart(d$y, d$X, n_samples = 50, burn_in = 20, thin = 3, n_trees = 5, seed = 1)
  expect_s3_class(fit, "vbart")
  draws <- fitted(fit, draws = TRUE)
  expect_equal(dim(draws), c(50L, length(d$y)))
  expect_equal(fitted(fit), colMeans(draws))
})

test_that("the fit is on the scale of y and does not overfit pure noise", {
  set.seed(11)
  n <- 100
  X <- data.frame(a = runif(n), b = runif(n))
  y <- 1000 + rnorm(n, sd = 5)
  fit <- vbart(y, X, n_samples = 300, burn_in = 200, n_trees = 20, seed = 11)
  sigma <- 1 / sqrt(.Call(vbart:::.get_tau, fit$fit))
  expect_gt(mean(sigma), 4)
  expect_lt(mean(sigma), 6.5)
  expect_lt(sd(fitted(fit)), 2)
  expect_equal(mean(fitted(fit)), mean(y), tolerance = 0.01)
})

test_that("the same seed gives the same fit", {
  d <- make_data()
  a <- vbart(d$y, d$X, n_samples = 30, n_trees = 5, seed = 9)
  b <- vbart(d$y, d$X, n_samples = 30, n_trees = 5, seed = 9)
  expect_identical(a$fit, b$fit)
})

test_that("predicting at the training data reproduces the fitted values", {
  d <- make_data()
  for (hav in list(NULL, c("lon", "lat"))) {
    fit <- vbart(d$y, d$X, n_samples = 40, n_trees = 5, haversine = hav, seed = 2)
    expect_equal(predict(fit, d$X, draws = TRUE), fitted(fit, draws = TRUE))
  }
})

test_that("newdata columns are matched by name", {
  d <- make_data()
  fit <- vbart(d$y, d$X, n_samples = 40, n_trees = 5, seed = 3)
  expect_equal(predict(fit, d$X[, c("elev", "lat", "lon")]), predict(fit, d$X))
  expect_error(predict(fit, d$X[, c("lon", "lat")]), "missing columns: elev")
})

test_that("a plain vector or matrix works as X", {
  d <- make_data()
  fit <- vbart(d$y, d$X$elev, n_samples = 20, n_trees = 5, seed = 4)
  expect_length(predict(fit, c(7000, 9000)), 2)
  fit2 <- vbart(d$y, as.matrix(d$X), n_samples = 20, n_trees = 5,
                haversine = 1:2, geo_scale = 5000, seed = 4)
  expect_equal(fit2$haversine, c("lon", "lat"))
})

test_that("bad inputs are rejected", {
  d <- make_data()
  y_na <- d$y; y_na[3] <- NA
  expect_error(vbart(y_na, d$X, n_samples = 10), "missing")
  expect_error(vbart(d$y, d$X, haversine = c("lon", "nope")), "two different columns")
  expect_error(vbart(d$y, d$X, haversine = c("elev", "lat")), "longitude and latitude")
  expect_error(vbart(d$y, d$X, haversine = c("lon", "lat"), geo_scale = -1), "geo_scale")
  expect_error(vbart(d$y, data.frame(d$X, site = "a")), "Not numeric: site")
  expect_error(vbart(d$y[-1], d$X), "one row per element")
  expect_error(vbart(rep(1, 60), d$X), "two different values")
  expect_error(vbart(d$y, d$X, sigma_quant = 1), "sigma_quant")
})

test_that("print shows the setup", {
  d <- make_data()
  fit <- vbart(d$y, d$X, n_samples = 20, n_trees = 5, haversine = c("lon", "lat"), seed = 5)
  expect_output(print(fit), "haversine on lon, lat plus Euclidean on 1 other")
})
