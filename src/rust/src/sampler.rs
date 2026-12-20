//! Core vBart sampler, free of any R types so it can be unit tested with `cargo test`.
//!
//! Model: y = mean(y) + sum_j g_j(x) + e, e ~ N(0, 1/tau).
//! Each g_j is piecewise constant on a random Voronoi partition of predictor
//! space: there are 1 + Poisson(delta) centers drawn uniformly over the range of
//! the data, each observation belongs to its nearest center under a `Metric`,
//! and each cell has a mean mu ~ N(0, 1 / mu_prec). tau ~ Gamma(tau_a, rate = tau_b).
//! As in BART, y is rescaled internally to [-0.5, 0.5], and the priors are on
//! that scale.

use geo::prelude::*;
use geo::Point;
use rand::Rng;
use rand_distr::{Distribution, Gamma, Normal, Poisson, Uniform};
use serde::{Deserialize, Serialize};

// Each side of the region centers are drawn from extends past the data by this
// fraction of the data's range.
const BOUNDS_PAD: f64 = 0.05;

/// Great-circle distance in meters between (lon, lat) points given in degrees.
pub fn haversine(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    Point::new(lon1, lat1).haversine_distance(&Point::new(lon2, lat2))
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn sd(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() as f64 - 1.0).max(1.0)).sqrt()
}

/// How distances between a point and a center are measured.
///
/// The squared distance is (haversine / geo_scale)^2 over the optional pair of
/// geographic columns, plus the sum of ((x_k - c_k) / scale_k)^2 over every
/// other column.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    /// Column indices of (longitude, latitude), in degrees, if haversine is used.
    pub geo: Option<(usize, usize)>,
    /// Meters that count as one unit when combined with the other columns.
    pub geo_scale: f64,
    /// Columns measured with Euclidean distance, and the scale of each.
    pub euclid: Vec<usize>,
    pub scale: Vec<f64>,
}

impl Metric {
    /// Build a metric from the training rows.
    ///
    /// `standardize` divides each Euclidean column by its standard deviation.
    /// `geo_scale` overrides the default geographic scale, which is the standard
    /// deviation of each row's haversine distance from the geographic centroid.
    pub fn new(
        rows: &[Vec<f64>],
        geo: Option<(usize, usize)>,
        standardize: bool,
        geo_scale: Option<f64>,
    ) -> Result<Self, String> {
        let p = rows.first().map_or(0, |r| r.len());
        if let Some((lon, lat)) = geo {
            if lon >= p || lat >= p || lon == lat {
                return Err("The haversine columns must be two different columns of the predictors.".into());
            }
        }
        let euclid: Vec<usize> = (0..p)
            .filter(|&k| geo.map_or(true, |(lon, lat)| k != lon && k != lat))
            .collect();
        let scale = euclid
            .iter()
            .map(|&k| {
                let s = if standardize {
                    sd(&rows.iter().map(|r| r[k]).collect::<Vec<_>>())
                } else {
                    1.0
                };
                if s > 0.0 && s.is_finite() { s } else { 1.0 }
            })
            .collect();
        let geo_scale = match (geo, geo_scale) {
            (_, Some(s)) if s > 0.0 && s.is_finite() => s,
            (_, Some(_)) => return Err("'geo_scale' must be a positive number.".into()),
            (Some((lon, lat)), None) => {
                let clon = mean(&rows.iter().map(|r| r[lon]).collect::<Vec<_>>());
                let clat = mean(&rows.iter().map(|r| r[lat]).collect::<Vec<_>>());
                let d: Vec<f64> = rows.iter().map(|r| haversine(r[lon], r[lat], clon, clat)).collect();
                let s = sd(&d);
                if s > 0.0 { s } else if mean(&d) > 0.0 { mean(&d) } else { 1.0 }
            }
            (None, None) => 1.0,
        };
        Ok(Metric { geo, geo_scale, euclid, scale })
    }

    /// Squared distance between a point and a center.
    pub fn dist2(&self, x: &[f64], c: &[f64]) -> f64 {
        let mut d2 = 0.0;
        if let Some((lon, lat)) = self.geo {
            d2 += (haversine(x[lon], x[lat], c[lon], c[lat]) / self.geo_scale).powi(2);
        }
        for (&k, &s) in self.euclid.iter().zip(&self.scale) {
            d2 += ((x[k] - c[k]) / s).powi(2);
        }
        d2
    }

    /// Index of the center nearest to the point.
    pub fn nearest(&self, x: &[f64], centers: &[Vec<f64>]) -> usize {
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        for (j, c) in centers.iter().enumerate() {
            let d = self.dist2(x, c);
            if d < best_d {
                best_d = d;
                best = j;
            }
        }
        best
    }
}

/// Lower and upper limits, per column, of the region centers are drawn from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bounds {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl Bounds {
    /// The range of each column, padded on both sides.
    pub fn from_data(rows: &[Vec<f64>]) -> Self {
        let p = rows.first().map_or(0, |r| r.len());
        let mut lower = vec![f64::INFINITY; p];
        let mut upper = vec![f64::NEG_INFINITY; p];
        for r in rows {
            for k in 0..p {
                lower[k] = lower[k].min(r[k]);
                upper[k] = upper[k].max(r[k]);
            }
        }
        for k in 0..p {
            let range = upper[k] - lower[k];
            let pad = if range > 0.0 { BOUNDS_PAD * range } else { 0.5 };
            lower[k] -= pad;
            upper[k] += pad;
        }
        Bounds { lower, upper }
    }
}

/// Draw centers from the prior: 1 + Poisson(delta) points, uniform within the bounds.
pub fn draw_centers<R: Rng>(rng: &mut R, delta: f64, bounds: &Bounds) -> Vec<Vec<f64>> {
    let b = if delta > 0.0 {
        Poisson::new(delta).unwrap().sample(rng) as usize
    } else {
        0
    };
    let dists: Vec<Uniform<f64>> = bounds
        .lower
        .iter()
        .zip(&bounds.upper)
        .map(|(&lo, &hi)| Uniform::new_inclusive(lo, hi))
        .collect();
    (0..=b)
        .map(|_| dists.iter().map(|d| d.sample(rng)).collect())
        .collect()
}

/// A partition together with each observation's cell.
#[derive(Clone)]
pub struct Partition {
    pub centers: Vec<Vec<f64>>,
    pub cell: Vec<usize>,
}

impl Partition {
    pub fn new(centers: Vec<Vec<f64>>, rows: &[Vec<f64>], metric: &Metric) -> Self {
        let cell = rows.iter().map(|x| metric.nearest(x, &centers)).collect();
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

/// Prior settings, on the internal [-0.5, 0.5] scale of y.
#[derive(Clone, Copy, Debug)]
pub struct Prior {
    /// Prior precision of each cell mean.
    pub mu_prec: f64,
    /// Gamma(shape, rate) prior on the noise precision.
    pub tau_a: f64,
    pub tau_b: f64,
}

impl Prior {
    /// BART's cell-mean prior: sd 0.5 / (k sqrt(n_trees)), so the sum of the
    /// trees has prior sd 0.5 / k on the [-0.5, 0.5] scale.
    pub fn bart(k: f64, n_trees: usize, tau_a: f64, tau_b: f64) -> Self {
        let sd = 0.5 / (k * (n_trees as f64).sqrt());
        Prior { mu_prec: 1.0 / (sd * sd), tau_a, tau_b }
    }
}

/// Log marginal likelihood of the residuals given a partition, with the cell
/// means integrated out, dropping terms that are the same for every partition.
/// The ln(mu_prec) term depends on the number of cells, so it is kept.
pub fn log_marginal(sums: &[f64], counts: &[f64], tau: f64, mu_prec: f64) -> f64 {
    sums.iter()
        .zip(counts)
        .map(|(&s, &n)| {
            let prec = mu_prec + tau * n;
            (mu_prec / prec).ln() + tau * tau * s * s / prec
        })
        .sum::<f64>()
        / 2.0
}

/// Gibbs draw of the cell means given the residual sums and counts.
pub fn sample_mu<R: Rng>(rng: &mut R, sums: &[f64], counts: &[f64], tau: f64, mu_prec: f64) -> Vec<f64> {
    sums.iter()
        .zip(counts)
        .map(|(&s, &n)| {
            let prec = mu_prec + tau * n;
            Normal::new(tau * s / prec, 1.0 / prec.sqrt())
                .unwrap()
                .sample(rng)
        })
        .collect()
}

/// Gibbs draw of the noise precision.
pub fn sample_tau<R: Rng>(rng: &mut R, yhat: &[f64], dy: &[f64], prior: &Prior) -> f64 {
    let sse: f64 = dy.iter().zip(yhat).map(|(a, b)| (a - b).powi(2)).sum();
    let shape = prior.tau_a + yhat.len() as f64 / 2.0;
    let rate = prior.tau_b + sse / 2.0;
    Gamma::new(shape, 1.0 / rate).unwrap().sample(rng)
}

/// Everything the partition update needs besides the residuals and tau.
pub struct Space<'a> {
    pub rows: &'a [Vec<f64>],
    pub metric: &'a Metric,
    pub bounds: &'a Bounds,
    pub delta: f64,
    pub mu_prec: f64,
}

/// One Metropolis-Hastings update of a partition. The proposal is a fresh draw
/// from the prior, so the acceptance ratio is the ratio of marginal likelihoods.
/// Both are evaluated at the current residuals and tau.
pub fn update_partition<R: Rng>(
    rng: &mut R,
    current: &Partition,
    r: &[f64],
    tau: f64,
    space: &Space,
) -> Partition {
    let centers = draw_centers(rng, space.delta, space.bounds);
    let proposal = Partition::new(centers, space.rows, space.metric);
    let (s0, n0) = current.cell_stats(r);
    let (s1, n1) = proposal.cell_stats(r);
    let log_ratio = log_marginal(&s1, &n1, tau, space.mu_prec) - log_marginal(&s0, &n0, tau, space.mu_prec);
    if log_ratio > rng.gen::<f64>().ln() {
        proposal
    } else {
        current.clone()
    }
}

/// One partition's centers, each a vector in the predictors' column order.
#[derive(Clone, Serialize, Deserialize)]
pub struct Sobj {
    pub s_mat: Vec<Vec<f64>>,
}

/// A fitted model. Only kept draws (after burn-in and thinning) are stored.
/// Cell means are on the internal scale; fitted values and tau are in the
/// original units of y.
#[derive(Clone, Serialize, Deserialize)]
pub struct Retval {
    pub metric: Metric,
    pub bounds: Bounds,
    pub y_min: f64,
    pub y_range: f64,
    pub s_list: Vec<Vec<Sobj>>,
    pub mu_list: Vec<Vec<Vec<f64>>>,
    pub tau_vec: Vec<f64>,
    pub yhat_mat: Vec<Vec<f64>>,
}

impl Retval {
    fn to_original(&self, scaled: f64) -> f64 {
        self.y_min + self.y_range * (scaled + 0.5)
    }
}

/// Sampler settings. The sampler runs `burn_in + n_samples * thin` iterations
/// and keeps every `thin`-th one after the burn-in.
pub struct Settings {
    pub n_samples: usize,
    pub burn_in: usize,
    pub thin: usize,
    pub n_trees: usize,
    pub delta: f64,
    pub prior: Prior,
}

/// Rescale y to [-0.5, 0.5]. Returns the scaled values, the minimum and the range.
pub fn scale_y(y: &[f64]) -> Result<(Vec<f64>, f64, f64), String> {
    let lo = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = hi - lo;
    if !(range > 0.0 && range.is_finite()) {
        return Err("'y' must have at least two different finite values.".into());
    }
    Ok((y.iter().map(|v| (v - lo) / range - 0.5).collect(), lo, range))
}

/// Run the sampler on `rows` (one predictor vector per observation).
/// Row `s` of `yhat_mat` holds the fitted values of the `s`-th kept draw.
pub fn run<R: Rng>(
    rng: &mut R,
    y: &[f64],
    rows: &[Vec<f64>],
    metric: Metric,
    bounds: Bounds,
    settings: &Settings,
    mut progress: impl FnMut(usize, usize),
) -> Result<Retval, String> {
    let n = y.len();
    let Settings { n_samples, burn_in, thin, n_trees, delta, prior } = *settings;
    if rows.len() != n {
        return Err("'y' and the predictors must have the same number of rows.".into());
    }
    if n_samples < 1 || n_trees < 1 || thin < 1 {
        return Err("'n_samples', 'n_trees' and 'thin' must be at least 1.".into());
    }
    let (dy, y_min, y_range) = scale_y(y)?;
    let space = Space { rows, metric: &metric, bounds: &bounds, delta, mu_prec: prior.mu_prec };
    let total = burn_in + n_samples * thin;
    let unscale = |v: f64| y_min + y_range * (v + 0.5);

    let mut tau = prior.tau_a / prior.tau_b;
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
        let p = Partition::new(draw_centers(rng, delta, &bounds), rows, &metric);
        let (s, c) = p.cell_stats(&zeros);
        let mu = sample_mu(rng, &s, &c, tau, prior.mu_prec);
        for i in 0..n {
            contribution[t][i] = mu[p.cell[i]];
            yhat[i] += contribution[t][i];
        }
        trees.push(p);
        mus.push(mu);
    }

    let mut r = vec![0.0; n];
    for iter in 1..=total {
        progress(iter, total);
        for t in 0..n_trees {
            // Partial residual: data minus the fit of every other tree.
            for i in 0..n {
                r[i] = dy[i] - (yhat[i] - contribution[t][i]);
            }
            trees[t] = update_partition(rng, &trees[t], &r, tau, &space);
            let (s, c) = trees[t].cell_stats(&r);
            mus[t] = sample_mu(rng, &s, &c, tau, prior.mu_prec);
            for i in 0..n {
                let new = mus[t][trees[t].cell[i]];
                yhat[i] += new - contribution[t][i];
                contribution[t][i] = new;
            }
        }
        tau = sample_tau(rng, &yhat, &dy, &prior);
        if iter > burn_in && (iter - burn_in) % thin == 0 {
            s_list.push(trees.iter().map(|p| Sobj { s_mat: p.centers.clone() }).collect());
            mu_list.push(mus.clone());
            yhat_mat.push(yhat.iter().map(|&v| unscale(v)).collect());
            tau_vec.push(tau / (y_range * y_range));
        }
    }

    Ok(Retval { metric, bounds, y_min, y_range, s_list, mu_list, tau_vec, yhat_mat })
}

/// Predictions at new rows: one row per kept draw, one column per new row.
pub fn predict(fit: &Retval, new_rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    fit.s_list
        .iter()
        .zip(&fit.mu_list)
        .map(|(trees, mus)| {
            new_rows
                .iter()
                .map(|x| {
                    let scaled: f64 = trees
                        .iter()
                        .zip(mus)
                        .map(|(s, mu)| mu[fit.metric.nearest(x, &s.s_mat)])
                        .sum();
                    fit.to_original(scaled)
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

    fn random_rows<R: Rng>(rng: &mut R, n: usize, lo: &[f64], hi: &[f64]) -> Vec<Vec<f64>> {
        (0..n)
            .map(|_| lo.iter().zip(hi).map(|(&a, &b)| rng.gen_range(a..b)).collect())
            .collect()
    }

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
    fn euclidean_metric_standardizes_columns() {
        // Column 1 has 100 times the spread of column 0.
        let rows = vec![vec![0.0, 0.0], vec![1.0, 100.0], vec![2.0, 200.0]];
        let m = Metric::new(&rows, None, true, None).unwrap();
        assert_eq!(m.euclid, vec![0, 1]);
        assert!((m.scale[0] - 1.0).abs() < 1e-12 && (m.scale[1] - 100.0).abs() < 1e-12);
        // One standard deviation in each column counts the same.
        assert!((m.dist2(&[0.0, 0.0], &[1.0, 0.0]) - m.dist2(&[0.0, 0.0], &[0.0, 100.0])).abs() < 1e-12);
        assert!((m.dist2(&[0.0, 0.0], &[3.0, 400.0]) - 25.0).abs() < 1e-12);
        let raw = Metric::new(&rows, None, false, None).unwrap();
        assert!((raw.dist2(&[0.0, 0.0], &[3.0, 4.0]) - 25.0).abs() < 1e-12);
    }

    #[test]
    fn haversine_only_metric_ranks_by_great_circle_distance() {
        // Columns given as (lat, lon) to check that column roles are respected.
        let mut rng = Pcg64Mcg::seed_from_u64(4);
        let rows = random_rows(&mut rng, 30, &[40.5, -111.2], &[41.0, -109.3]);
        let m = Metric::new(&rows, Some((1, 0)), true, None).unwrap();
        assert!(m.euclid.is_empty());
        for x in &rows {
            let got = m.nearest(x, &rows[..5]);
            let d: Vec<f64> = rows[..5].iter().map(|c| haversine(x[1], x[0], c[1], c[0])).collect();
            assert!(d.iter().all(|&v| d[got] <= v));
        }
    }

    #[test]
    fn mixed_metric_combines_scaled_parts() {
        let rows = vec![
            vec![-110.0, 40.6, 9000.0],
            vec![-110.5, 40.9, 10000.0],
            vec![-109.6, 40.7, 11000.0],
        ];
        let m = Metric::new(&rows, Some((0, 1)), true, Some(5000.0)).unwrap();
        assert_eq!(m.euclid, vec![2]);
        assert_eq!(m.geo_scale, 5000.0);
        let (x, c) = (&rows[0], &rows[1]);
        let expect = (haversine(x[0], x[1], c[0], c[1]) / 5000.0).powi(2) + ((x[2] - c[2]) / 1000.0).powi(2);
        assert!((m.dist2(x, c) - expect).abs() < 1e-9);
        // Default scale: standard deviation of distances from the centroid.
        let d = Metric::new(&rows, Some((0, 1)), true, None).unwrap();
        let (clon, clat) = (mean(&[-110.0, -110.5, -109.6]), mean(&[40.6, 40.9, 40.7]));
        let dist: Vec<f64> = rows.iter().map(|r| haversine(r[0], r[1], clon, clat)).collect();
        assert!((d.geo_scale - sd(&dist)).abs() < 1e-9);
        // Bad inputs are rejected.
        assert!(Metric::new(&rows, Some((0, 0)), true, None).is_err());
        assert!(Metric::new(&rows, Some((0, 3)), true, None).is_err());
        assert!(Metric::new(&rows, Some((0, 1)), true, Some(-1.0)).is_err());
    }

    #[test]
    fn centers_fall_within_padded_data_range() {
        let mut rng = Pcg64Mcg::seed_from_u64(5);
        let rows = random_rows(&mut rng, 40, &[0.0, -5.0, 100.0], &[1.0, 5.0, 200.0]);
        let b = Bounds::from_data(&rows);
        for k in 0..3 {
            let lo = rows.iter().map(|r| r[k]).fold(f64::INFINITY, f64::min);
            let hi = rows.iter().map(|r| r[k]).fold(f64::NEG_INFINITY, f64::max);
            assert!((b.lower[k] - (lo - 0.05 * (hi - lo))).abs() < 1e-12);
            assert!((b.upper[k] - (hi + 0.05 * (hi - lo))).abs() < 1e-12);
        }
        for _ in 0..100 {
            for c in draw_centers(&mut rng, 3.0, &b) {
                assert_eq!(c.len(), 3);
                assert!((0..3).all(|k| c[k] >= b.lower[k] && c[k] <= b.upper[k]));
            }
        }
        // A constant column still gets a region of positive width.
        let flat = Bounds::from_data(&[vec![2.0], vec![2.0]]);
        assert!(flat.lower[0] < 2.0 && flat.upper[0] > 2.0);
    }

    #[test]
    fn log_marginal_matches_numerical_integral() {
        // One cell: r_i ~ N(mu, 1/tau), mu ~ N(0, 1/a). The closed form drops only
        // -tau/2 * sum(r^2) and the per-observation normal constants, which are the
        // same for every partition, so it must match the integral exactly. This
        // includes the ln(a) term that matters when partitions have different
        // numbers of cells.
        let tau = 1.7;
        let ss = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
        for a in [1.0, 3.0, 40.0] {
            for r in [vec![0.3, -0.4, 1.1], vec![0.8, 0.1, -0.9, 0.2]] {
                let (lo, hi, m) = (-10.0, 10.0, 200_000);
                let h = (hi - lo) / m as f64;
                let numeric = (0..m)
                    .map(|k| {
                        let mu = lo + (k as f64 + 0.5) * h;
                        let ll: f64 = r.iter().map(|v| -0.5 * tau * (v - mu).powi(2)).sum();
                        let prior = (a / (2.0 * std::f64::consts::PI)).sqrt() * (-0.5 * a * mu * mu).exp();
                        ll.exp() * prior * h
                    })
                    .sum::<f64>()
                    .ln();
                let closed = log_marginal(&[r.iter().sum()], &[r.len() as f64], tau, a) - 0.5 * tau * ss(&r);
                assert!((numeric - closed).abs() < 1e-6, "a = {a}: {numeric} vs {closed}");
            }
        }
    }

    #[test]
    fn bart_prior_scales_with_k_and_trees() {
        let p = Prior::bart(2.0, 50, 1.5, 0.1);
        // sd = 0.5 / (2 * sqrt(50)), so precision = 800.
        assert!((p.mu_prec - 800.0).abs() < 1e-9);
        let (ys, lo, range) = scale_y(&[3.0, 5.0, 11.0]).unwrap();
        assert_eq!((lo, range), (3.0, 8.0));
        assert_eq!(ys, vec![-0.5, -0.25, 0.5]);
        assert!(scale_y(&[2.0, 2.0]).is_err());
    }

    #[test]
    fn partition_chain_samples_prior_when_likelihood_is_flat() {
        // With tau = 0 the likelihood is flat, so the partition chain must sample
        // the prior: number of centers = 1 + Poisson(delta).
        let mut rng = Pcg64Mcg::seed_from_u64(2);
        let delta = 3.0;
        let rows = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        let metric = Metric::new(&rows, None, true, None).unwrap();
        let bounds = Bounds::from_data(&rows);
        let space = Space { rows: &rows, metric: &metric, bounds: &bounds, delta, mu_prec: 800.0 };
        let r = [0.5, -0.5];
        let mut p = Partition::new(draw_centers(&mut rng, delta, &bounds), &rows, &metric);
        let m = 20_000;
        let ks: Vec<f64> = (0..m)
            .map(|_| {
                p = update_partition(&mut rng, &p, &r, 0.0, &space);
                p.centers.len() as f64
            })
            .collect();
        let mean_k = mean(&ks);
        let var_k = ks.iter().map(|k| (k - mean_k).powi(2)).sum::<f64>() / m as f64;
        assert!((mean_k - (1.0 + delta)).abs() < 0.1, "mean {mean_k}");
        assert!((var_k - delta).abs() < 0.2, "var {var_k}");
    }

    #[test]
    fn same_seed_same_result() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let rows = vec![vec![0.1, 5.0], vec![0.3, 4.0], vec![0.6, 2.0], vec![0.9, 1.0]];
        let settings = Settings { n_samples: 20, burn_in: 5, thin: 2, n_trees: 5, delta: 2.0, prior: Prior::bart(2.0, 5, 1.5, 0.1) };
        let fit = |seed| {
            let metric = Metric::new(&rows, None, true, None).unwrap();
            run(&mut Pcg64Mcg::seed_from_u64(seed), &y, &rows, metric, Bounds::from_data(&rows), &settings, |_, _| {}).unwrap()
        };
        let (a, b) = (fit(7), fit(7));
        assert_eq!(a.yhat_mat, b.yhat_mat);
        assert_eq!(a.tau_vec, b.tau_vec);
        // Only kept draws are stored.
        assert_eq!(a.yhat_mat.len(), 20);
        assert_eq!(a.s_list.len(), 20);
        assert_eq!(a.tau_vec.len(), 20);
    }

    /// Fit y = truth + N(0, 0.25^2) and check the fit, the noise level, and that
    /// predicting at the training rows reproduces the stored fitted values.
    /// `sd_tol` is how far the noise estimate may be from 0.25. Irrelevant
    /// columns make the random cells less efficient at carving out the signal,
    /// so the leftover error is partly absorbed into the noise estimate.
    fn check_recovery(rows: Vec<Vec<f64>>, truth: Vec<f64>, metric: Metric, seed: u64, sd_tol: f64) {
        let mut rng = Pcg64Mcg::seed_from_u64(seed);
        let n = rows.len();
        let noise = Normal::new(0.0, 0.25).unwrap();
        let y: Vec<f64> = truth.iter().map(|t| t + noise.sample(&mut rng)).collect();
        // Noise prior calibrated as in the R code: shape 3/2, with 10% prior
        // probability that the noise sd exceeds the sd of y.
        let (ys, _, _) = scale_y(&y).unwrap();
        let tau_b = 3.0 * sd(&ys).powi(2) * 0.584_374_4 / 3.0 / 2.0;
        let settings = Settings { n_samples: 400, burn_in: 200, thin: 1, n_trees: 20, delta: 4.0, prior: Prior::bart(2.0, 20, 1.5, tau_b) };
        let bounds = Bounds::from_data(&rows);
        let fit = run(&mut rng, &y, &rows, metric, bounds, &settings, |_, _| {}).unwrap();

        let kept = &fit.yhat_mat;
        let post_mean: Vec<f64> = (0..n).map(|i| kept.iter().map(|row| row[i]).sum::<f64>() / kept.len() as f64).collect();
        let rmse = (post_mean.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!(rmse < 0.35, "rmse {rmse}");
        let sd_hat = mean(&fit.tau_vec.iter().map(|t| 1.0 / t.sqrt()).collect::<Vec<_>>());
        assert!((sd_hat - 0.25).abs() < sd_tol, "sd {sd_hat}");

        let pred = predict(&fit, &rows);
        assert_eq!(pred.len(), settings.n_samples);
        for s in [0, settings.n_samples / 2, settings.n_samples - 1] {
            for i in 0..n {
                assert!((pred[s][i] - fit.yhat_mat[s][i]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn recovers_a_spatial_step_with_haversine() {
        // East half of the region is 2 higher than the west half.
        let mut rng = Pcg64Mcg::seed_from_u64(3);
        let rows = random_rows(&mut rng, 300, &[-111.2, 40.5], &[-109.3, 41.0]);
        let truth = rows.iter().map(|r| if r[0] > -110.25 { 2.0 } else { 0.0 }).collect();
        let metric = Metric::new(&rows, Some((0, 1)), true, None).unwrap();
        check_recovery(rows, truth, metric, 3, 0.1);
    }

    #[test]
    fn recovers_a_step_in_five_euclidean_dimensions() {
        // Only the third of five columns matters; columns have very different units.
        let mut rng = Pcg64Mcg::seed_from_u64(6);
        let rows = random_rows(&mut rng, 300, &[0.0, -50.0, 0.0, 1000.0, -1.0], &[1.0, 50.0, 10.0, 2000.0, 1.0]);
        let truth = rows.iter().map(|r| if r[2] > 5.0 { 2.0 } else { 0.0 }).collect();
        let metric = Metric::new(&rows, None, true, None).unwrap();
        check_recovery(rows, truth, metric, 6, 0.25);
    }

    #[test]
    fn recovers_a_step_with_mixed_distance() {
        // Location plus elevation; the signal depends on elevation only.
        let mut rng = Pcg64Mcg::seed_from_u64(8);
        let rows = random_rows(&mut rng, 300, &[-111.2, 40.5, 6000.0], &[-109.3, 41.0, 11000.0]);
        let truth = rows.iter().map(|r| if r[2] > 8500.0 { 2.0 } else { 0.0 }).collect();
        let metric = Metric::new(&rows, Some((0, 1)), true, None).unwrap();
        check_recovery(rows, truth, metric, 8, 0.15);
    }
}
