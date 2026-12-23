use crate::TensorData;
use candle_core::{DType, Tensor};
use std::collections::HashMap;

/// Model-agnostic checkpoint tensor and initializer table.
#[derive(Debug, Clone)]
pub struct TensorTable {
    tensors: HashMap<String, Tensor>,
}

impl TensorTable {
    pub fn from_tensors(tensors: HashMap<String, Tensor>) -> Self {
        Self { tensors }
    }

    pub fn tensor(&self, name: &str) -> candle_core::Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing checkpoint tensor `{name}`")))
    }

    pub fn cloned_tensors(&self) -> HashMap<String, Tensor> {
        self.tensors.clone()
    }

    pub fn tensors_mut(&mut self) -> &mut HashMap<String, Tensor> {
        &mut self.tensors
    }

    pub fn initializer(
        &self,
        checkpoint_name: &str,
        initializer_name: &str,
    ) -> candle_core::Result<TensorData> {
        let tensor = self.tensor(checkpoint_name)?;
        let dims = tensor
            .dims()
            .iter()
            .map(|&dim| dim as i64)
            .collect::<Vec<_>>();
        let result = match tensor.dtype() {
            DType::F32 => TensorData::from_f32(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::F64 => TensorData::from_f64(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::U8 => TensorData::from_u8(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::U32 => TensorData::from_u32(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::I64 => TensorData::from_i64(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            dtype => {
                return Err(candle_core::Error::Msg(format!(
                    "unsupported checkpoint initializer dtype {dtype:?}"
                )))
            }
        };
        result.map_err(|error| candle_core::Error::Msg(error.to_string()))
    }
}
