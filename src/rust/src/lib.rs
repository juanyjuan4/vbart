roxido_registration!();
use roxido::*;

mod sampler;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use sampler::{Bounds, Metric, Prior, Retval, Settings};

/// Read a fit stored by `vbart_sampler`.
fn load(vbart_obj: &RVector<u8>) -> Retval {
    bincode::deserialize(vbart_obj.slice())
        .map_err(|_| "This is not a fitted vbart model, or it was made by an incompatible version.")
        .stop()
}

/// Rows of a column-major R matrix.
fn matrix_rows(x: &RMatrix<f64>) -> Vec<Vec<f64>> {
    let (n, p) = (x.nrow(), x.ncol());
    let data = x.slice();
    (0..n).map(|i| (0..p).map(|k| data[i + n * k]).collect()).collect()
}

/// Fit the model.
///
/// `geo_cols` is empty for no haversine, or the 0-based (longitude, latitude)
/// columns of `x`. A `geo_scale` that is NA uses the default scale. `k`,
/// `tau_a` and `tau_b` set the priors on the internal [-0.5, 0.5] scale of y.
#[roxido]
fn vbart_sampler(
    y: &RVector<f64>,
    x: &RMatrix<f64>,
    n_samples: usize,
    burn_in: usize,
    thin: usize,
    n_trees: usize,
    delta: f64,
    k: f64,
    tau_a: f64,
    tau_b: f64,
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
    if !(k > 0.0 && tau_a > 0.0 && tau_b > 0.0) {
        stop!("'k' and the noise prior parameters must be positive.");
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
    let prior = Prior::bart(k, n_trees, tau_a, tau_b);
    let settings = Settings { n_samples, burn_in, thin, n_trees, delta, prior };
    let mut rng = Pcg64Mcg::seed_from_u64(seed as u64);
    let retval = sampler::run(&mut rng, y.slice(), &rows, metric, bounds, &settings, |iter, total| {
        if iter % 100 == 0 {
            if R::check_user_interrupt() {
                stop!("Interrupted by the user.");
            }
            if iter % 1000 == 0 || iter == total {
                rprintln!("Iteration {} of {}", iter, total);
            }
        }
    })
    .stop();
    let bytes = bincode::serialize(&retval).stop();
    let ret = RVector::<u8>::new(bytes.len(), pc);
    ret.slice_mut().copy_from_slice(&bytes);
    ret
}

#[roxido]
fn predict_vbart(vbart_obj: &RVector<u8>, new_x: &RMatrix<f64>) {
    let fit = load(vbart_obj);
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
fn get_yhat_mat(vbart_obj: &RVector<u8>) {
    let fit = load(vbart_obj);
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
fn get_tau(vbart_obj: &RVector<u8>) {
    let fit = load(vbart_obj);
    let ret = RVector::from_value(0.0, fit.tau_vec.len(), pc);
    for (i, &t) in fit.tau_vec.iter().enumerate() {
        ret.set(i, t).stop();
    }
    ret
}
