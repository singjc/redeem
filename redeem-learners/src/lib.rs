//! Pluggable rescoring models for [`redeem_scoring`]. Each model implements
//! [`redeem_scoring::Learner`]; [`rescore_with`] picks one by name and reads its
//! hyperparameters from JSON, so the CLI and the `bench` example share one model list.
//!
//! Adding a model: implement `Learner` (with `serde::Deserialize` and `Default` for its
//! hyperparameters) in a new module, then add one arm to [`rescore_with`] and its name to
//! [`MODELS`].

pub mod gbdt;
pub mod mlp;

pub use gbdt::{Gbdt, GbdtModel};
pub use mlp::{Mlp, MlpModel};

use redeem_scoring::{rescore, Lda, MfnOpts, Pin, RescoreConfig, Scored, Svm};
use serde::de::DeserializeOwned;
use serde_json::Value;

/// The model names [`rescore_with`] accepts.
pub const MODELS: &[&str] = &["svm", "lda", "gbdt", "mlp"];

/// Rescores `pin` with the model named `model`. `params` is a JSON object of the model's
/// hyperparameters (null or missing fields take the defaults). `svm` is the generic
/// fixed-C [`Svm`] (`cpos`, `cneg`), not the Percolator port.
pub fn rescore_with(
    pin: &Pin,
    model: &str,
    params: &Value,
    cfg: &RescoreConfig,
) -> Result<Scored, String> {
    match model.to_ascii_lowercase().as_str() {
        "svm" => {
            let c = |k: &str| params.get(k).and_then(Value::as_f64).unwrap_or(1.0);
            let svm = Svm {
                opts: MfnOpts::default(),
                cpos: c("cpos"),
                cneg: c("cneg"),
            };
            rescore(pin, &svm, cfg)
        }
        "lda" => rescore(pin, &Lda, cfg),
        "gbdt" => {
            let gbdt = parse::<Gbdt>(params)?;
            if !(gbdt.subsample > 0.0 && gbdt.subsample <= 1.0) {
                return Err(format!(
                    "gbdt subsample must be in (0, 1], got {}",
                    gbdt.subsample
                ));
            }
            rescore(pin, &gbdt, cfg)
        }
        "mlp" => rescore(pin, &parse::<Mlp>(params)?, cfg),
        other => Err(format!(
            "unknown model {other:?}, expected one of {MODELS:?}"
        )),
    }
}

fn parse<T: DeserializeOwned>(params: &Value) -> Result<T, String> {
    let params = if params.is_null() {
        Value::Object(Default::default())
    } else {
        params.clone()
    };
    serde_json::from_value(params).map_err(|e| format!("model parameters: {e}"))
}
