//! Typed host configuration independent of frontend argument parsing.
use flare_helios::{
    execution::{IdleSleepLevel, parse_sleep_on_idle, roce_fabric},
    offload::{KvCompression, parse_drain_on_shutdown, parse_max_age, parse_size},
    runtime_core::{KvCacheExtend, PoolMemoryLimit},
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs,
    net::IpAddr,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};
type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Configuration {
    pub server: Server,
    pub defaults: Model,
    pub models: HashMap<String, Model>,
    pub memory: Memory,
    pub prefix_cache: PrefixCache,
    pub paths: Paths,
    pub roce: Roce,
    pub preparation: Preparation,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Server {
    pub host: Option<IpAddr>,
    pub port: Option<std::num::NonZeroU16>,
    pub api_key: Option<String>,
    /// Whether a non-loopback HTTP endpoint is advertised over mDNS. Unset, `flare run`
    /// advertises and the desktop application does not.
    pub advertise: Option<bool>,
    pub thinking_token_budget: Option<std::num::NonZeroU32>,
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,
    pub sleep_on_idle: Option<String>,
    pub sleep_on_idle_level: Option<String>,
    pub wake_on_request: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Model {
    pub max_concurrency: Option<NonZeroUsize>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Memory {
    pub reserve: Option<String>,
    pub pool_vram: Option<String>,
    pub pool_ram: Option<String>,
    pub kv_cache_extend: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefixCache {
    pub memory: Option<String>,
    pub disk_limit: Option<String>,
    pub drain_on_shutdown: Option<String>,
    pub max_age: Option<String>,
    pub compression: Option<String>,
    pub background_batch_bytes: Option<String>,
}

/// `[roce]`: which of this host's RDMA devices multi-host serving, core distribution, agent
/// transfers and preparation use, and the IP traffic class of their RoCE queue pairs. Each host
/// reads its own section; ranks do not forward it.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Roce {
    /// Device names, such as `rocep1s0f1`; empty selects every eligible device.
    pub devices: Vec<String>,
    /// DSCP in the upper six bits and ECN in the lower two; absent or 0 sends best-effort traffic.
    pub traffic_class: u8,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Paths {
    #[serde(alias = "package_cache")]
    pub core_cache: Option<String>,
    pub prefix_cache: Option<String>,
    pub hub_cache: Option<String>,
    pub video_dir: Option<String>,
    pub audio_voices_dir: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Preparation {
    pub checkout: Option<String>,
}

impl Configuration {
    pub fn load(path: &Path, required: bool) -> Result<Self, Failure> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if !required && error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(format!("cannot read {}: {error}", path.display()).into()),
        };
        Self::parse(&text).map_err(|error| format!("{}: {error}", path.display()).into())
    }

    pub fn parse(text: &str) -> Result<Self, Failure> {
        let configuration: Self = toml::from_str(text)?;
        if configuration
            .server
            .scheduler_checkpoint_extra_work_fraction
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err("server.scheduler_checkpoint_extra_work_fraction must be finite and between zero and one".into());
        }
        configuration.sleep_on_idle()?;
        configuration.sleep_on_idle_level()?;
        size(configuration.memory.reserve.as_deref(), "memory.reserve")?;
        if let Some(value) = nonempty(configuration.memory.pool_vram.as_deref()) {
            value
                .parse::<PoolMemoryLimit>()
                .map_err(|error| format!("memory.pool_vram: {error}"))?;
        }
        if let Some(value) = nonempty(configuration.memory.pool_ram.as_deref()) {
            value
                .parse::<PoolMemoryLimit>()
                .map_err(|error| format!("memory.pool_ram: {error}"))?;
        }
        if let Some(value) = nonempty(configuration.memory.kv_cache_extend.as_deref()) {
            value
                .parse::<KvCacheExtend>()
                .map_err(|error| format!("memory.kv_cache_extend: {error}"))?;
        }
        size(
            nonempty(configuration.prefix_cache.memory.as_deref()),
            "prefix_cache.memory",
        )?;
        if let Some(bytes) = size(
            nonempty(configuration.prefix_cache.background_batch_bytes.as_deref()),
            "prefix_cache.background_batch_bytes",
        )? {
            flare_helios::offload::validate_background_batch_bytes(bytes)
                .map_err(|error| format!("prefix_cache.background_batch_bytes: {error}"))?;
        }
        size(
            nonempty(configuration.prefix_cache.disk_limit.as_deref()),
            "prefix_cache.disk_limit",
        )?;
        if let Some(value) = nonempty(configuration.prefix_cache.drain_on_shutdown.as_deref()) {
            parse_drain_on_shutdown(value)
                .map_err(|error| format!("prefix_cache.drain_on_shutdown: {error}"))?;
        }
        if let Some(value) = nonempty(configuration.prefix_cache.max_age.as_deref()) {
            parse_max_age(value).map_err(|error| format!("prefix_cache.max_age: {error}"))?;
        }
        if let Some(value) = nonempty(configuration.prefix_cache.compression.as_deref()) {
            value
                .parse::<KvCompression>()
                .map_err(|error| format!("prefix_cache.compression: {error}"))?;
        }
        configuration
            .roce_selection()
            .validate()
            .map_err(|problem| format!("roce.devices {problem}"))?;
        Ok(configuration)
    }

    /// The RoCE devices and traffic class this host's `[roce]` section selects.
    pub fn roce_selection(&self) -> roce_fabric::Selection {
        roce_fabric::Selection {
            devices: self.roce.devices.clone(),
            traffic_class: self.roce.traffic_class,
        }
    }

    pub fn core_cache(&self, home: &Path) -> Option<PathBuf> {
        nonempty(self.paths.core_cache.as_deref()).map(|path| expand(home, Path::new(path)))
    }

    /// Hugging Face hub cache that prepared-core acquisition may borrow from.
    pub fn hub_cache(&self, home: &Path) -> Option<PathBuf> {
        nonempty(self.paths.hub_cache.as_deref()).map(|path| expand(home, Path::new(path)))
    }

    /// Checkout directory whose `.venv` runs `ignition` for Orbit-managed preparation.
    pub fn preparation_checkout(&self, home: &Path) -> Option<PathBuf> {
        nonempty(self.preparation.checkout.as_deref())
            .map(|path| expand(home, Path::new(path.trim())))
    }

    /// Directory storing `/v1/videos` job records and completed MP4 clips.
    pub fn video_dir(&self, home: &Path) -> Option<PathBuf> {
        nonempty(self.paths.video_dir.as_deref()).map(|path| expand(home, Path::new(path)))
    }
    /// Directory storing `/v1/audio/voices` uploaded reference audio and metadata.
    pub fn audio_voices_dir(&self, home: &Path) -> Option<PathBuf> {
        nonempty(self.paths.audio_voices_dir.as_deref()).map(|path| expand(home, Path::new(path)))
    }

    pub fn api_key(&self, file: Option<&Path>) -> Result<String, Failure> {
        match file {
            Some(path) => fs::read_to_string(path)
                .map(|value| value.trim().to_owned())
                .map_err(|error| {
                    format!("cannot read API key file {}: {error}", path.display()).into()
                }),
            None => Ok(self.server.api_key.clone().unwrap_or_default()),
        }
    }

    pub fn thinking_token_budget(&self) -> Option<u32> {
        self.server
            .thinking_token_budget
            .map(std::num::NonZeroU32::get)
    }

    pub fn sleep_on_idle(&self) -> Result<Option<std::time::Duration>, Failure> {
        nonempty(self.server.sleep_on_idle.as_deref())
            .map(parse_sleep_on_idle)
            .transpose()
            .map_err(|error| format!("server.sleep_on_idle: {error}").into())
    }

    pub fn sleep_on_idle_level(&self) -> Result<Option<IdleSleepLevel>, Failure> {
        nonempty(self.server.sleep_on_idle_level.as_deref())
            .map(|value| {
                value
                    .parse::<IdleSleepLevel>()
                    .map_err(|error| format!("server.sleep_on_idle_level: {error}").into())
            })
            .transpose()
    }

    pub fn wake_on_request(&self) -> bool {
        self.server.wake_on_request.unwrap_or(false)
    }
}

pub fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.trim().is_empty())
}

pub fn size(value: Option<&str>, key: &str) -> Result<Option<u64>, Failure> {
    value
        .map(|value| parse_size(value).map_err(|error| format!("{key}: {error}").into()))
        .transpose()
}

pub fn expand(home: &Path, path: &Path) -> PathBuf {
    match path.strip_prefix("~") {
        Ok(rest) => home.join(rest),
        Err(_) => path.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_checkout_trims_whitespace_before_tilde_expansion() {
        let cfg: Configuration = toml::from_str(
            r#"
[preparation]
checkout = "  ~/src/hyperflare-inference  "
"#,
        )
        .unwrap();
        let home = Path::new("/tmp/test-home");
        assert_eq!(
            cfg.preparation_checkout(home),
            Some(home.join("src/hyperflare-inference"))
        );
    }
}
