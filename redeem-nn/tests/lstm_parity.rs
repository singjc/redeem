//! `Lstm` against `torch.nn.LSTM` outputs saved by `fixtures/lstm_reference.py`.
use candle_core::{safetensors, DType, Device, Result, Tensor};
use candle_nn::VarBuilder;
use redeem_nn::lstm::{Lstm, LstmConfig};

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.max_all()?.to_scalar()
}

#[test]
fn matches_pytorch() -> Result<()> {
    let device = Device::Cpu;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/lstm_small.safetensors"
    );
    let tensors = safetensors::load(path, &device)?;
    let vb = VarBuilder::from_tensors(tensors.clone(), DType::F32, &device);
    for (tag, bidirectional) in [("bi", true), ("uni", false)] {
        let config = LstmConfig {
            num_layers: 2,
            bidirectional,
        };
        let lstm = Lstm::new(5, 4, config, vb.pp(tag).pp("rnn"))?;
        let zero = Tensor::zeros((2 * config.directions(), 1, 4), DType::F32, &device)?;
        let (y, (hn, cn)) = lstm.forward_with_state(&tensors[&format!("{tag}.x")], &zero, &zero)?;
        for (got, name) in [(y, "y"), (hn, "hn"), (cn, "cn")] {
            let diff = max_diff(&got, &tensors[&format!("{tag}.{name}")])?;
            assert!(diff < 1e-5, "{tag}.{name}: {diff}");
        }
    }
    Ok(())
}
