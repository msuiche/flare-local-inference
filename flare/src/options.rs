//! Typed prepared-core acquisition options.

use std::path::PathBuf;

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct HubOptions {
    pub revision: Option<String>,
    pub filename: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub token_file: Option<PathBuf>,
    pub offline: bool,
    pub tensor_parallel: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    #[serde(alias = "model_cache", alias = "package_cache")]
    pub core_cache: Option<PathBuf>,
    #[serde(skip)]
    pub hub_cache: Option<PathBuf>,
    /// Compatible local GPU count detected when neither `--gpus` nor `--tensor-parallel` was given.
    /// Kept distinct from an explicit GPU count so multi-deployment acquisition selects the widest
    /// fitting deployment without breaking explicit `--gpus` exact-TP validation.
    #[serde(skip)]
    pub auto_gpu_count: Option<usize>,
}
