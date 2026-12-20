//! Core vBart sampler, free of any R types so it can be unit tested with `cargo test`.
//!
//! Model: y = mean(y) + sum_j g_j(location) + e, e ~ N(0, 1/tau).
//! Each g_j is piecewise constant on a random Voronoi partition: the number of
//! random centers is Poisson(delta), each observation belongs to its nearest
//! center, and each cell has a mean mu ~ N(0, 1). tau ~ Gamma(2, rate = 2).

use geo::prelude::*;
use geo::Point;
use rand::Rng;
use rand_distr::{Distribution, Gamma, Normal, Poisson, Uniform};
use serde::{Deserialize, Serialize};

// Region the random centers are drawn from (lon, lat in degrees), plus a fixed
// anchor center. These are specific to the original Uinta data and are
// replaced by data-driven bounds in the generalization step.
const LON_RANGE: (f64, f64) = (-111.2, -109.3);
const LAT_RANGE: (f64, f64) = (40.5, 41.0);
const ANCHOR: (f64, f64) = (-110.25, 40.75); // (lon, lat)

// Prior on tau: Gamma(shape = TAU_A, rate = TAU_B).
const TAU_A: f64 = 2.0;
const TAU_B: f64 = 2.0;

/// One partition: its centers, stored as `[lat, lon]` to keep the JSON layout of earlier versions.
#[derive(Clone, Serialize, Deserialize)]
pub struct Sobj {
    pub s_mat: Vec<Vec<f64>>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Retval {
    pub s_list: Vec<Vec<Sobj>>,
    pub mu_list: Vec<Vec<Vec<f64>>>,
    pub tau_vec: Vec<f64>,
    pub yhat_mat: Vec<Vec<f64>>,
    pub ymean: f64,
}

/// Great-circle distance in meters between (lon, lat) points given in degrees.
pub fn haversine(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    Point::new(lon1, lat1).haversine_distance(&Point::new(lon2, lat2))
}

/// Index of the center (each `[lat, lon]`) nearest to the point.
pub fn nearest_center(lon: f64, lat: f64, centers: &[Vec<f64>]) -> usize {
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for (j, c) in centers.iter().enumerate() {
        let d = haversine(lon, lat, c[1], c[0]);
        if d < best_d {
            best_d = d;
            best = j;
        }
    }
    best
}

/// Draw centers from the prior: the anchor plus Poisson(delta) uniform centers.
pub fn draw_centers<R: Rng>(rng: &mut R, delta: f64) -> Vec<Vec<f64>> {
    let b = if delta > 0.0 {
        Poisson::new(delta).unwrap().sample(rng) as usize
    } else {
        0
    };
    let lon_dist = Uniform::new(LON_RANGE.0, LON_RANGE.1);
    let lat_dist = Uniform::new(LAT_RANGE.0, LAT_RANGE.1);
    let mut centers = Vec::with_capacity(b + 1);
    centers.push(vec![ANCHOR.1, ANCHOR.0]);
    for _ in 0..b {
        let lon = lon_dist.sample(rng);
        let lat = lat_dist.sample(rng);
        centers.push(vec![lat, lon]);
    }
    centers
}

/// A partition together with each observation's cell.
#[derive(Clone)]
pub struct Partition {
    pub centers: Vec<Vec<f64>>,
    pub cell: Vec<usize>,
}

impl Partition {
    pub fn new(centers: Vec<Vec<f64>>, lon: &[f64], lat: &[f64]) -> Self {
        let cell = lon
            .iter()
            .zip(lat)
            .map(|(&x, &y)| nearest_center(x, y, &centers))
            .collect();
        Partition { centers, cell }
    }

    /// Per-cell residual sums and counts.
    pub fn cell_stats(&self, r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k = self.centers.len();
        let mut sums = vec![0.0; k];
        let mut counts = vec![0.0; k];
        for (i, &c) in self.cell.iter().enumerate() {
            sums[c] += r[i];
            counts[c] += 1.0;
        }
        (sums, counts)
    }
}

/// Log marginal likelihood of the residuals given a partition, with the cell
/// means integrated out, dropping terms that are the same for every partition.
pub fn log_marginal(sums: &[f64], counts: &[f64], tau: f64) -> f64 {
    sums.iter()
        .zip(counts)
        .map(|(&s, &n)| {
            let prec = 1.0 + tau * n;
            -prec.ln() + tau * tau * s * s / prec
        })
        .sum::<f64>()
        / 2.0
}

/// Gibbs draw of the cell means given the residual sums and counts.
pub fn sample_mu<R: Rng>(rng: &mut R, sums: &[f64], counts: &[f64], tau: f64) -> Vec<f64> {
    sums.iter()
        .zip(counts)
        .map(|(&s, &n)| {
            let prec = 1.0 + tau * n;
            Normal::new(tau * s / prec, 1.0 / prec.sqrt())
                .unwrap()
                .sample(rng)
        })
        .collect()
}

/// Gibbs draw of the noise precision.
pub fn sample_tau<R: Rng>(rng: &mut R, yhat: &[f64], dy: &[f64]) -> f64 {
    let sse: f64 = dy.iter().zip(yhat).map(|(a, b)| (a - b).powi(2)).sum();
    let shape = TAU_A + yhat.len() as f64 / 2.0;
    let rate = TAU_B + sse / 2.0;
    Gamma::new(shape, 1.0 / rate).unwrap().sample(rng)
}

/// One Metropolis-Hastings update of a partition. The proposal is a fresh draw
/// from the prior, so the acceptance ratio is the ratio of marginal likelihoods.
/// Both are evaluated at the current residuals and tau.
pub fn update_partition<R: Rng>(
    rng: &mut R,
    current: &Partition,
    r: &[f64],
    tau: f64,
    delta: f64,
    lon: &[f64],
    lat: &[f64],
) -> Partition {
    let proposal = Partition::new(draw_centers(rng, delta), lon, lat);
    let (s0, n0) = current.cell_stats(r);
    let (s1, n1) = proposal.cell_stats(r);
    let log_ratio = log_marginal(&s1, &n1, tau) - log_marginal(&s0, &n0, tau);
    if log_ratio > rng.gen::<f64>().ln() {
        proposal
    } else {
        current.clone()
    }
}

/// Run the sampler. Row `s` of `yhat_mat` holds the fitted values after scan `s`.
pub fn run<R: Rng>(
    rng: &mut R,
    y: &[f64],
    lon: &[f64],
    lat: &[f64],
    n_samples: usize,
    n_trees: usize,
    delta: f64,
    mut progress: impl FnMut(usize),
) -> Retval {
    let n = y.len();
    assert!(lon.len() == n && lat.len() == n, "y, lon and lat must have the same length");
    assert!(n_samples >= 1 && n_trees >= 1);
    let ymean = y.iter().sum::<f64>() / n as f64;
    let dy: Vec<f64> = y.iter().map(|v| v - ymean).collect();

    let mut tau = 1.0;
    let mut tau_vec = Vec::with_capacity(n_samples);
    let mut s_list = Vec::with_capacity(n_samples);
    let mut mu_list = Vec::with_capacity(n_samples);
    let mut yhat_mat = Vec::with_capacity(n_samples);

    // Initial state: partitions from the prior, cell means fit to zero residuals.
    let zeros = vec![0.0; n];
    let mut trees: Vec<Partition> = Vec::with_capacity(n_trees);
    let mut mus: Vec<Vec<f64>> = Vec::with_capacity(n_trees);
    let mut contribution = vec![vec![0.0; n]; n_trees];
    let mut yhat = vec![0.0; n];
    for t in 0..n_trees {
        let p = Partition::new(draw_centers(rng, delta), lon, lat);
        let (s, c) = p.cell_stats(&zeros);
        let mu = sample_mu(rng, &s, &c, tau);
        for i in 0..n {
            contribution[t][i] = mu[p.cell[i]];
            yhat[i] += contribution[t][i];
        }
        trees.push(p);
        mus.push(mu);
    }
    s_list.push(trees.iter().map(|p| Sobj { s_mat: p.centers.clone() }).collect());
    mu_list.push(mus.clone());
    yhat_mat.push(yhat.iter().map(|v| v + ymean).collect());
    tau_vec.push(tau);

    let mut r = vec![0.0; n];
    for scan in 1..n_samples {
        progress(scan);
        for t in 0..n_trees {
            // Partial residual: data minus the fit of every other tree.
            for i in 0..n {
                r[i] = dy[i] - (yhat[i] - contribution[t][i]);
            }
            trees[t] = update_partition(rng, &trees[t], &r, tau, delta, lon, lat);
            let (s, c) = trees[t].cell_stats(&r);
            mus[t] = sample_mu(rng, &s, &c, tau);
            for i in 0..n {
                let new = mus[t][trees[t].cell[i]];
                yhat[i] += new - contribution[t][i];
                contribution[t][i] = new;
            }
        }
        tau = sample_tau(rng, &yhat, &dy);
        s_list.push(trees.iter().map(|p| Sobj { s_mat: p.centers.clone() }).collect());
        mu_list.push(mus.clone());
        yhat_mat.push(yhat.iter().map(|v| v + ymean).collect());
        tau_vec.push(tau);
    }

    Retval { s_list, mu_list, tau_vec, yhat_mat, ymean }
}

/// Predictions at new points: one row per stored scan, one column per point.
pub fn predict(fit: &Retval, new_lon: &[f64], new_lat: &[f64]) -> Vec<Vec<f64>> {
    fit.s_list
        .iter()
        .zip(&fit.mu_list)
        .map(|(trees, mus)| {
            new_lon
                .iter()
                .zip(new_lat)
                .map(|(&x, &y)| {
                    fit.ymean
                        + trees
                            .iter()
                            .zip(mus)
                            .map(|(s, mu)| mu[nearest_center(x, y, &s.s_mat)])
                            .sum::<f64>()
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_pcg::Pcg64Mcg;

    #[test]
    fn haversine_known_distances() {
        // One degree of longitude on the equator, with geo's mean Earth radius.
        let one_deg = 6_371_008.8 * std::f64::consts::PI / 180.0;
        assert!((haversine(0.0, 0.0, 1.0, 0.0) - one_deg).abs() < 1.0);
        // Across the north pole: (0, 89) to (180, 89) is 2 degrees of arc.
        // This would be far off if longitude and latitude were swapped.
        assert!((haversine(0.0, 89.0, 180.0, 89.0) - 2.0 * one_deg).abs() < 1.0);
    }

    #[test]
    fn nearest_center_matches_brute_force() {
        let mut rng = Pcg64Mcg::seed_from_u64(1);
        for _ in 0..50 {
            let centers = draw_centers(&mut rng, 6.0);
            let lon = rng.gen_range(LON_RANGE.0..LON_RANGE.1);
            let lat = rng.gen_range(LAT_RANGE.0..LAT_RANGE.1);
            let got = nearest_center(lon, lat, &centers);
            let d: Vec<f64> = centers.iter().map(|c| haversine(lon, lat, c[1], c[0])).collect();
            assert!(d.iter().all(|&x| d[got] <= x));
        }
    }

    #[test]
    fn log_marginal_matches_numerical_integral() {
        // One cell: r_i ~ N(mu, 1/tau), mu ~ N(0, 1). Compare differences between two
        // residual vectors of equal sum of squares, so the dropped terms cancel.
        let tau = 1.7;
        let r1 = [0.3, -0.4, 1.1];
        let r2 = [0.8, 0.1, -0.9];
        let ss = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
        let integral = |r: &[f64]| {
            let (lo, hi, m) = (-10.0, 10.0, 200_000);
            let h = (hi - lo) / m as f64;
            (0..m)
                .map(|k| {
                    let mu = lo + (k as f64 + 0.5) * h;
                    let ll: f64 = r.iter().map(|v| -0.5 * tau * (v - mu).powi(2)).sum();
                    (ll - 0.5 * mu * mu).exp() * h
                })
                .sum::<f64>()
                .ln()
        };
        let lm = |r: &[f64]| log_marginal(&[r.iter().sum()], &[r.len() as f64], tau) - 0.5 * tau * ss(r);
        let numeric = integral(&r1) - integral(&r2);
        let closed = lm(&r1) - lm(&r2);
        assert!((numeric - closed).abs() < 1e-6, "{numeric} vs {closed}");
    }

    #[test]
    fn partition_chain_samples_prior_when_likelihood_is_flat() {
        // With tau = 0 the likelihood is flat, so the partition chain must sample
        // the prior: number of centers = 1 + Poisson(delta).
        let mut rng = Pcg64Mcg::seed_from_u64(2);
        let delta = 3.0;
        let lon = [-110.5, -110.0];
        let lat = [40.7, 40.8];
        let r = [0.5, -0.5];
        let mut p = Partition::new(draw_centers(&mut rng, delta), &lon, &lat);
        let m = 20_000;
        let ks: Vec<f64> = (0..m)
            .map(|_| {
                p = update_partition(&mut rng, &p, &r, 0.0, delta, &lon, &lat);
                p.centers.len() as f64
            })
            .collect();
        let mean = ks.iter().sum::<f64>() / m as f64;
        let var = ks.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / m as f64;
        assert!((mean - (1.0 + delta)).abs() < 0.1, "mean {mean}");
        assert!((var - delta).abs() < 0.2, "var {var}");
    }

    #[test]
    fn same_seed_same_result() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let lon = [-110.9, -110.3, -109.8, -109.5];
        let lat = [40.6, 40.7, 40.8, 40.9];
        let a = run(&mut Pcg64Mcg::seed_from_u64(7), &y, &lon, &lat, 20, 5, 2.0, |_| {});
        let b = run(&mut Pcg64Mcg::seed_from_u64(7), &y, &lon, &lat, 20, 5, 2.0, |_| {});
        assert_eq!(a.yhat_mat, b.yhat_mat);
        assert_eq!(a.tau_vec, b.tau_vec);
    }

    #[test]
    fn recovers_a_spatial_step_and_predicts_consistently() {
        // East half of the box is 2 higher than the west half, plus N(0, 0.25^2) noise.
        let mut rng = Pcg64Mcg::seed_from_u64(3);
        let n = 300;
        let noise = Normal::new(0.0, 0.25).unwrap();
        let lon: Vec<f64> = (0..n).map(|_| rng.gen_range(LON_RANGE.0..LON_RANGE.1)).collect();
        let lat: Vec<f64> = (0..n).map(|_| rng.gen_range(LAT_RANGE.0..LAT_RANGE.1)).collect();
        let truth: Vec<f64> = lon.iter().map(|&x| if x > -110.25 { 2.0 } else { 0.0 }).collect();
        let y: Vec<f64> = truth.iter().map(|t| t + noise.sample(&mut rng)).collect();

        let n_samples = 600;
        let burn = 200;
        let fit = run(&mut rng, &y, &lon, &lat, n_samples, 20, 4.0, |_| {});

        // Every observation contributes to the fit (checks the residual loop).
        let post_mean: Vec<f64> = (0..n)
            .map(|i| fit.yhat_mat[burn..].iter().map(|row| row[i]).sum::<f64>() / (n_samples - burn) as f64)
            .collect();
        let rmse = (post_mean.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!(rmse < 0.35, "rmse {rmse}");

        // Noise standard deviation is recovered.
        let sd = fit.tau_vec[burn..].iter().map(|t| 1.0 / t.sqrt()).sum::<f64>() / (n_samples - burn) as f64;
        assert!((sd - 0.25).abs() < 0.1, "sd {sd}");

        // Predicting at the training points reproduces the stored fitted values.
        let pred = predict(&fit, &lon, &lat);
        for s in [0, n_samples / 2, n_samples - 1] {
            for i in 0..n {
                assert!((pred[s][i] - fit.yhat_mat[s][i]).abs() < 1e-9);
            }
        }
    }
}
