roxido_registration!();
use roxido::*;

mod sampler;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use sampler::Retval;

#[roxido]
fn vbart_sampler(
    y: &RVector<f64>,
    n_samples: usize,
    n_trees: usize,
    delta: f64,
    lon: &RVector<f64>,
    lat: &RVector<f64>,
    seed: usize,
) {
    if lon.len() != y.len() || lat.len() != y.len() {
        stop!("'y', 'lon' and 'lat' must have the same length.");
    }
    if n_samples < 1 || n_trees < 1 {
        stop!("'n_samples' and 'n_trees' must be at least 1.");
    }
    let mut rng = Pcg64Mcg::seed_from_u64(seed as u64);
    let retval = sampler::run(
        &mut rng,
        y.slice(),
        lon.slice(),
        lat.slice(),
        n_samples,
        n_trees,
        delta,
        |scan| {
            if (scan + 1) % 100 == 0 {
                rprintln!("Iteration {} of {}", scan + 1, n_samples);
            }
        },
    );
    serde_json::to_string(&retval).stop().as_str().to_r(pc)
}

#[roxido]
fn predict_vbart(vbart_obj: &RScalar<char>, new_lon: &RVector<f64>, new_lat: &RVector<f64>) {
    if new_lon.len() != new_lat.len() {
        stop!("'new_lon' and 'new_lat' must have the same length.");
    }
    let fit: Retval = serde_json::from_str(vbart_obj.get().stop()).stop();
    let preds = sampler::predict(&fit, new_lon.slice(), new_lat.slice());
    let ret = RMatrix::from_value(0.0, preds.len(), new_lon.len(), pc);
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
