//! Focused tests for relational residue-embedding distillation.
//!
//! This file is included by `training.rs` as a sibling test module, so private
//! training helpers remain directly testable without widening their visibility.

use super::*;
use candle_core::{DType, Device, Result, Tensor, Var};

fn eye_embeddings(width: usize, device: &Device) -> Result<Tensor> {
    let mut values = vec![0.0f32; width * width];
    for index in 0..width {
        values[index * width + index] = 1.0;
    }
    Tensor::from_vec(values, (1, width, width), device)
}

fn mask(length: usize, valid: usize, device: &Device) -> Result<Tensor> {
    let mut values = vec![0.0f32; length];
    values[..valid].fill(1.0);
    Tensor::from_vec(values, (1, length), device)
}

fn assert_finite(value: &Tensor) -> Result<()> {
    let scalar = value.to_scalar::<f32>()?;
    assert!(scalar.is_finite(), "non-finite tensor scalar: {scalar}");
    Ok(())
}

#[test]
fn matching_embeddings_have_zero_relational_loss_across_widths() -> Result<()> {
    let device = Device::Cpu;
    let teacher = eye_embeddings(5, &device)?;
    let student = Tensor::from_vec(
        vec![
            1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        (1, 5, 5),
        &device,
    )?;
    let loss = residue_relational_distillation(
        &student,
        &teacher,
        &Tensor::ones((1, 5), DType::F32, &device)?,
    )?;
    assert_finite(&loss)?;
    assert!(loss.to_scalar::<f32>()? <= 1e-10);

    let narrow = eye_embeddings(3, &device)?;
    let mut extended = vec![0.0f32; 3 * 5];
    for row in 0..3 {
        extended[row * 5 + row] = 1.0;
    }
    let extended = Tensor::from_vec(extended, (1, 3, 5), &device)?;
    let loss = residue_relational_distillation(
        &narrow,
        &extended,
        &Tensor::ones((1, 3), DType::F32, &device)?,
    )?;
    assert!(loss.to_scalar::<f32>()? <= 1e-10);
    Ok(())
}

#[test]
fn jointly_permuted_embeddings_preserve_relational_loss() -> Result<()> {
    let device = Device::Cpu;
    let teacher = Tensor::from_vec(
        vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        (1, 3, 3),
        &device,
    )?;
    let student = Tensor::from_vec(
        vec![0.0f32, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        (1, 3, 3),
        &device,
    )?;
    let loss = residue_relational_distillation(
        &student,
        &teacher,
        &Tensor::ones((1, 3), DType::F32, &device)?,
    )?;
    assert!(loss.to_scalar::<f32>()? <= 1e-10);
    Ok(())
}

#[test]
fn padded_embedding_values_do_not_change_valid_loss() -> Result<()> {
    let device = Device::Cpu;
    let student = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, 10.0, -7.0], (1, 3, 2), &device)?;
    let teacher = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, -99.0, 42.0], (1, 3, 2), &device)?;
    let valid = mask(3, 2, &device)?;
    let changed_student = Tensor::from_vec(
        vec![1.0f32, 0.0, 0.0, 1.0, 1.0e20, -1.0e20],
        (1, 3, 2),
        &device,
    )?;
    let changed_teacher = Tensor::from_vec(
        vec![1.0f32, 0.0, 0.0, 1.0, -1.0e20, 1.0e20],
        (1, 3, 2),
        &device,
    )?;
    let before = residue_relational_distillation(&student, &teacher, &valid)?;
    let after = residue_relational_distillation(&changed_student, &changed_teacher, &valid)?;
    assert!((before.to_scalar::<f32>()? - after.to_scalar::<f32>()?).abs() <= 1e-7);
    Ok(())
}

#[test]
fn relational_loss_rejects_incompatible_shapes() -> Result<()> {
    let device = Device::Cpu;
    let student = Tensor::zeros((1, 3, 4), DType::F32, &device)?;
    let teacher = Tensor::zeros((1, 2, 5), DType::F32, &device)?;
    let residue_mask = Tensor::ones((1, 3), DType::F32, &device)?;
    assert!(residue_relational_distillation(&student, &teacher, &residue_mask).is_err());
    let teacher = Tensor::zeros((1, 3, 5), DType::F32, &device)?;
    let bad_mask = Tensor::ones((1, 2), DType::F32, &device)?;
    assert!(residue_relational_distillation(&student, &teacher, &bad_mask).is_err());
    Ok(())
}
#[test]
fn zero_and_all_masked_embeddings_have_finite_loss_and_student_gradient() -> Result<()> {
    let device = Device::Cpu;
    for residue_mask in [
        Tensor::ones((1, 3), DType::F32, &device)?,
        Tensor::zeros((1, 3), DType::F32, &device)?,
    ] {
        let student = Var::zeros((1, 3, 4), DType::F32, &device)?;
        let teacher = Tensor::zeros((1, 3, 6), DType::F32, &device)?;
        let loss = residue_relational_distillation(student.as_tensor(), &teacher, &residue_mask)?;
        assert_finite(&loss)?;
        let gradients = loss.backward()?;
        let gradient = gradients.get(student.as_tensor()).expect("student gradient");
        assert_finite(&gradient.sqr()?.sum_all()?)?;
    }
    Ok(())
}

#[test]
fn relational_loss_detaches_teacher_gradient() -> Result<()> {
    let device = Device::Cpu;
    let student = Var::new(&[[[1.0f32, 0.5], [0.0, 1.0]]], &device)?;
    let teacher = Var::new(&[[[1.0f32, 0.0], [0.0, 1.0]]], &device)?;
    let loss = residue_relational_distillation(
        student.as_tensor(),
        teacher.as_tensor(),
        &Tensor::ones((1, 2), DType::F32, &device)?,
    )?;
    let gradients = loss.backward()?;
    assert!(gradients.get(student.as_tensor()).is_some());
    assert!(gradients.get(teacher.as_tensor()).is_none());
    Ok(())
}

#[test]
fn distillation_embedding_gate_and_legacy_defaults_are_safe() -> Result<()> {
    let mut config = FoundationDistillationConfig::default();
    assert_eq!(config.embedding_weight, 0.0);
    assert!(config.validate().is_ok());
    config.embedding_weight = -1.0;
    assert!(config.validate().is_err());
    config.embedding_weight = f64::NAN;
    assert!(config.validate().is_err());

    let mut value = serde_yaml::to_value(FoundationDistillationConfig::default()).unwrap();
    value
        .as_mapping_mut()
        .expect("mapping")
        .remove(&serde_yaml::Value::String("embedding_weight".into()));
    let restored: FoundationDistillationConfig = serde_yaml::from_value(value).unwrap();
    assert_eq!(restored.embedding_weight, 0.0);

    let training = FoundationTrainingConfig::default();
    assert_eq!(training.distillation.embedding_weight, 0.0);
    Ok(())
}

#[test]
fn embedding_distillation_requires_teacher_checkpoint() {
    let mut config = FoundationTrainingConfig::default();
    config.distillation.embedding_weight = 0.1;
    let error = config.validate().unwrap_err().to_string();
    assert!(error.contains("requires teacher_checkpoint"), "{error}");
    config.teacher_checkpoint = Some(PathBuf::from("teacher"));
    assert!(config.validate().is_ok());
}
