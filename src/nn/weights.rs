//! Checkpoint loading: safetensors shards and per-tensor quantization settings.

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::Array;
use serde_json::Value;
use tracing::{debug, info};

use crate::error::{Error, Result};

/// Affine quantization settings of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantParams {
    /// Bits per weight.
    pub bits: i32,
    /// Weights sharing one scale and bias.
    pub group_size: i32,
}

/// The `quantization` block of an MLX `config.json`: a default plus per-layer overrides.
#[derive(Debug, Clone, Default)]
pub struct QuantConfig {
    /// Settings for layers without an override; `None` for an unquantized checkpoint.
    default: Option<QuantParams>,
    /// Overrides keyed by layer path (the tensor name without `.weight`).
    overrides: HashMap<String, Option<QuantParams>>,
}

impl QuantConfig {
    /// Parses the `quantization` value of a config; a missing value means unquantized.
    pub fn from_config(config: &Value) -> Result<Self> {
        let Some(block) = config.get("quantization").and_then(Value::as_object) else {
            return Ok(Self::default());
        };
        let parse = |v: &Value| -> Result<Option<QuantParams>> {
            match v {
                Value::Bool(false) => Ok(None),
                Value::Object(o) => {
                    if let Some(mode) = o.get("mode").and_then(Value::as_str)
                        && mode != "affine"
                    {
                        return Err(Error::Config(format!("quantization mode {mode:?}")));
                    }
                    let field = |k: &str| {
                        o.get(k)
                            .and_then(Value::as_i64)
                            .and_then(|n| i32::try_from(n).ok())
                            .ok_or_else(|| Error::Config(format!("quantization lacks {k}")))
                    };
                    Ok(Some(QuantParams {
                        bits: field("bits")?,
                        group_size: field("group_size")?,
                    }))
                }
                other => Err(Error::Config(format!("quantization entry {other}"))),
            }
        };
        let default = if block.contains_key("bits") {
            parse(&Value::Object(
                block
                    .iter()
                    .filter(|(_, v)| !v.is_object() && !v.is_boolean())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ))?
        } else {
            None
        };
        let mut overrides = HashMap::new();
        for (key, value) in block {
            if value.is_object() || value.is_boolean() {
                overrides.insert(key.clone(), parse(value)?);
            }
        }
        Ok(Self { default, overrides })
    }

    /// Settings for the layer at `path`, or `None` if it is stored unquantized.
    pub fn params(&self, path: &str) -> Option<QuantParams> {
        self.overrides.get(path).copied().unwrap_or(self.default)
    }
}

/// All tensors of a checkpoint, keyed by name, taken out one by one while building a model.
pub struct WeightStore {
    /// Tensors not yet claimed by a layer.
    tensors: HashMap<String, Array>,
    /// Quantization settings from the config.
    quant: QuantConfig,
}

impl WeightStore {
    /// Loads every `*.safetensors` file in `dir`. MLX maps them lazily; nothing is read
    /// until the arrays are evaluated.
    pub fn load(dir: &Path, quant: QuantConfig) -> Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(Error::Config(format!(
                "no safetensors files in {}",
                dir.display()
            )));
        }
        let mut tensors = HashMap::new();
        for file in &files {
            debug!(file = %file.display(), "loading safetensors");
            tensors.extend(Array::load_safetensors(file)?);
        }
        info!(
            files = files.len(),
            tensors = tensors.len(),
            "checkpoint mapped"
        );
        Ok(Self { tensors, quant })
    }

    /// Builds a store from in-memory tensors.
    #[cfg(test)]
    pub fn from_tensors(tensors: HashMap<String, Array>, quant: QuantConfig) -> Self {
        Self { tensors, quant }
    }

    /// Removes and returns the tensor `name`.
    pub fn take(&mut self, name: &str) -> Result<Array> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// Removes and returns the tensor `name` if present.
    pub fn take_optional(&mut self, name: &str) -> Option<Array> {
        self.tensors.remove(name)
    }

    /// Whether the store still holds `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Quantization settings of the layer at `path`, if its scales are in the checkpoint.
    pub fn quant_params(&self, path: &str) -> Option<QuantParams> {
        if self.contains(&format!("{path}.scales")) {
            self.quant.params(path)
        } else {
            None
        }
    }

    /// Drops every remaining tensor whose name starts with `prefix` (unused heads, towers).
    pub fn discard_prefix(&mut self, prefix: &str) -> usize {
        let before = self.tensors.len();
        self.tensors.retain(|k, _| !k.starts_with(prefix));
        before - self.tensors.len()
    }

    /// Reads the remaining tensors from disk now instead of at their first use.
    pub fn read_all(&self) -> Result<()> {
        Ok(mlx_rs::transforms::eval(self.tensors.values())?)
    }

    /// Names of the tensors no layer claimed.
    pub fn remaining(&self) -> Vec<&str> {
        let mut names: Vec<_> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }
}
