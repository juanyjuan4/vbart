roxido_registration!();
use roxido::*;

mod sampler;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use sampler::{Bounds, Metric, Retval, Settings};

/// Rows of a column-major R matrix.
fn matrix_rows(x: &RMatrix<f64>) -> Vec<Vec<f64>> {
    let (n, p) = (x.nrow(), x.ncol());
    let data = x.slice();
    (0..n).map(|i| (0..p).map(|k| data[i + n * k]).collect()).collect()
}

/// Fit the model.
///
/// `geo_cols` is empty for no haversine, or the 0-based (longitude, latitude)
/// columns of `x`. A `geo_scale` that is NA uses the default scale.
#[roxido]
fn vbart_sampler(
    y: &RVector<f64>,
    x: &RMatrix<f64>,
    n_samples: usize,
    n_trees: usize,
    delta: f64,
    geo_cols: &RVector<i32>,
    geo_scale: f64,
    standardize: bool,
    seed: usize,
) {
    if x.nrow() != y.len() {
        stop!("'y' and the predictors must have the same number of rows.");
    }
    if x.ncol() < 1 {
        stop!("At least one predictor is needed.");
    }
    if n_samples < 1 || n_trees < 1 {
        stop!("'n_samples' and 'n_trees' must be at least 1.");
    }
    let geo = match geo_cols.slice() {
        [] => None,
        [lon, lat] if *lon >= 0 && *lat >= 0 => Some((*lon as usize, *lat as usize)),
        _ => stop!("'geo_cols' must be empty or two non-negative column indices."),
    };
    let geo_scale = if geo_scale.is_nan() { None } else { Some(geo_scale) };
    let rows = matrix_rows(x);
    let metric = Metric::new(&rows, geo, standardize, geo_scale).stop();
    let bounds = Bounds::from_data(&rows);
    let settings = Settings { n_samples, n_trees, delta };
    let mut rng = Pcg64Mcg::seed_from_u64(seed as u64);
    let retval = sampler::run(&mut rng, y.slice(), &rows, metric, bounds, &settings, |scan| {
        if (scan + 1) % 100 == 0 {
            rprintln!("Iteration {} of {}", scan + 1, n_samples);
        }
    });
    serde_json::to_string(&retval).stop().as_str().to_r(pc)
}

#[roxido]
fn predict_vbart(vbart_obj: &RScalar<char>, new_x: &RMatrix<f64>) {
    let fit: Retval = serde_json::from_str(vbart_obj.get().stop()).stop();
    let p = fit.bounds.lower.len();
    if new_x.ncol() != p {
        stop!("The new data must have {} columns, the same as the training data.", p);
    }
    let preds = sampler::predict(&fit, &matrix_rows(new_x));
    let ret = RMatrix::from_value(0.0, preds.len(), new_x.nrow(), pc);
    for (s, row) in preds.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            ret.set(s, j, v).stop();
        }
    }
    ret
}

#[roxido]
fn get_yhat_mat(vbart_obj: &RScalar<char>) {
    let fit: Retval = serde_json::from_str(vbart_obj.get().stop()).stop();
    let nrow = fit.yhat_mat.len();
    let ncol = fit.yhat_mat.first().map_or(0, |r| r.len());
    let ret = RMatrix::from_value(0.0, nrow, ncol, pc);
    for (i, row) in fit.yhat_mat.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            ret.set(i, j, v).stop();
        }
    }
    ret
}

#[roxido]
fn get_tau(vbart_obj: &RScalar<char>) {
    let fit: Retval = serde_json::from_str(vbart_obj.get().stop()).stop();
    let ret = RVector::from_value(0.0, fit.tau_vec.len(), pc);
    for (i, &t) in fit.tau_vec.iter().enumerate() {
        ret.set(i, t).stop();
    }
    ret
}
