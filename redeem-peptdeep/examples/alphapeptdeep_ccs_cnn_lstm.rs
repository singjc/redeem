use anyhow::Result;
use candle_core::Device;
use redeem_core::predict::{PredictionInput, PredictionModel};
use redeem_peptdeep::pretrained::{load_pretrained_model, PretrainedModel};

fn main() -> Result<()> {
    let model = load_pretrained_model(PretrainedModel::AlphapeptdeepCcsCnnLstm, Device::Cpu)?;
    let outputs = model.predict_batch(&[
        PredictionInput::unmodified("PEPTIDEK"),
        PredictionInput::unmodified("AGHCEWQMKYR"),
        PredictionInput::unmodified("QPYAVSELAGHQTSAESWGTGR"),
    ])?;
    for (peptide, output) in ["PEPTIDEK", "AGHCEWQMKYR", "QPYAVSELAGHQTSAESWGTGR"]
        .iter()
        .zip(outputs)
    {
        println!("{peptide}: {:?}", output.ccs);
    }
    Ok(())
}
