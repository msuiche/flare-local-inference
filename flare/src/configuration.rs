//! Typed host configuration independent of frontend argument parsing.
use flare_helios::{
    engram::Storage,
    execution::{IdleSleepLevel, parse_sleep_on_idle, roce_fabric},
    offload::{
        KvCompression, PoolOptions, parse_drain_on_shutdown, parse_max_age, parse_pool_address,
        parse_size,
    },
    runtime_core::{KvCacheExtend, KvCacheLimit, MemoryLimit, PoolMemoryLimit},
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
    pub defaults: Defaults,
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
    pub api_key_file: Option<String>,
    /// Whether a non-loopback HTTP endpoint is advertised over mDNS. Unset, `flare run`
    /// advertises and the desktop application does not.
    pub advertise: Option<bool>,
    pub scheduler_policy: Option<String>,
    pub thinking_token_budget: Option<std::num::NonZeroU32>,
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,
    pub sleep_on_idle: Option<String>,
    pub sleep_on_idle_level: Option<String>,
    pub wake_on_request: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Defaults {
    pub max_concurrency: Option<NonZeroUsize>,
    pub embedding_table_storage: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Model {
    pub max_concurrency: Option<NonZeroUsize>,
    pub served_model_name: Option<String>,
    pub embedding_table_storage: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Memory {
    pub reserve: Option<String>,
    pub limit: Option<String>,
    pub kv_cache_limit: Option<String>,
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
    pub pool: Option<String>,
    pub pool_ca: Option<String>,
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
        if nonempty(configuration.server.api_key.as_deref()).is_some()
            && nonempty(configuration.server.api_key_file.as_deref()).is_some()
        {
            return Err(
                "server.api_key and server.api_key_file are mutually exclusive; set only one".into(),
            );
        }
        configuration.scheduler_policy()?;
        if configuration
            .server
            .scheduler_checkpoint_extra_work_fraction
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err("server.scheduler_checkpoint_extra_work_fraction must be finite and between zero and one".into());
        }
        configuration.sleep_on_idle()?;
        configuration.sleep_on_idle_level()?;
        if let Some(value) = nonempty(configuration.defaults.embedding_table_storage.as_deref()) {
            parse_embedding_storage(value, "defaults.embedding_table_storage")?;
        }
        for (name, model) in &configuration.models {
            if let Some(value) = nonempty(model.embedding_table_storage.as_deref()) {
                parse_embedding_storage(
                    value,
                    &format!("models.{name}.embedding_table_storage"),
                )?;
            }
            if let Some(alias) = model.served_model_name.as_deref()
                && alias.trim().is_empty()
            {
                return Err(format!("models.{name}.served_model_name must not be empty").into());
            }
        }
        configuration.memory_limit()?;
        configuration.kv_cache_limit()?;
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
        let pool_addr = nonempty(configuration.prefix_cache.pool.as_deref())
            .map(|value| {
                parse_pool_address(value).map_err(|error| format!("prefix_cache.pool: {error}"))
            })
            .transpose()?;
        if nonempty(configuration.prefix_cache.pool_ca.as_deref()).is_some()
            && !pool_addr.as_deref().is_some_and(|addr| addr.starts_with("tls:"))
        {
            return Err("prefix_cache.pool_ca requires a tls: prefix_cache.pool address".into());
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
        let home = crate::environment::home_directory().ok();
        self.api_key_with_home(file, home.as_deref())
    }

    pub fn api_key_with_home(
        &self,
        file: Option<&Path>,
        home: Option<&Path>,
    ) -> Result<String, Failure> {
        if let Some(path) = file {
            return fs::read_to_string(path)
                .map(|value| value.trim().to_owned())
                .map_err(|error| {
                    format!("cannot read API key file {}: {error}", path.display()).into()
                });
        }
        if let Some(configured) = nonempty(self.server.api_key_file.as_deref()) {
            let expanded = match home {
                Some(h) => expand(h, Path::new(configured.trim())),
                None => PathBuf::from(configured.trim()),
            };
            return fs::read_to_string(&expanded)
                .map(|value| value.trim().to_owned())
                .map_err(|error| {
                    format!("cannot read API key file {}: {error}", expanded.display()).into()
                });
        }
        Ok(self.server.api_key.clone().unwrap_or_default())
    }

    pub fn scheduler_policy(&self) -> Result<Option<&str>, Failure> {
        let Some(raw) = nonempty(self.server.scheduler_policy.as_deref()) else {
            return Ok(None);
        };
        let normalized = raw.trim();
        match normalized {
            "balanced" | "throughput" | "interactive" => Ok(Some(normalized)),
            _ => Err(format!(
                "server.scheduler_policy: expected balanced, throughput, or interactive (got {normalized:?})"
            )
            .into()),
        }
    }

    pub fn memory_limit(&self) -> Result<Option<MemoryLimit>, Failure> {
        let reserve = self.memory.reserve.as_deref();
        let limit = nonempty(self.memory.limit.as_deref());
        if reserve.is_some() && nonempty(reserve).is_none() {
            size(reserve, "memory.reserve")?;
        }
        if nonempty(reserve).is_some() && limit.is_some() {
            return Err(
                "memory.limit and memory.reserve are mutually exclusive; set only one (use memory.limit = \"-<SIZE>\" for a reserve)".into(),
            );
        }
        if let Some(value) = limit {
            let parsed = value
                .parse::<MemoryLimit>()
                .map_err(|error| format!("memory.limit: {error}"))?;
            return Ok(Some(parsed));
        }
        size(reserve, "memory.reserve").map(|opt| opt.map(MemoryLimit::Reserve))
    }

    pub fn kv_cache_limit(&self) -> Result<Option<KvCacheLimit>, Failure> {
        nonempty(self.memory.kv_cache_limit.as_deref())
            .map(|value| {
                value
                    .trim()
                    .parse::<KvCacheLimit>()
                    .map_err(|error| format!("memory.kv_cache_limit: {error}").into())
            })
            .transpose()
    }

    pub fn default_embedding_table_storage(&self) -> Result<Option<Option<Storage>>, Failure> {
        nonempty(self.defaults.embedding_table_storage.as_deref())
            .map(|value| parse_embedding_storage(value, "defaults.embedding_table_storage"))
            .transpose()
    }

    pub fn model_embedding_table_storage(
        &self,
        model: &str,
    ) -> Result<Option<Option<Storage>>, Failure> {
        let Some(entry) = self.models.get(model) else {
            return Ok(None);
        };
        nonempty(entry.embedding_table_storage.as_deref())
            .map(|value| {
                parse_embedding_storage(
                    value,
                    &format!("models.{model}.embedding_table_storage"),
                )
            })
            .transpose()
    }

    pub fn served_model_name(&self, model: &str) -> Option<&str> {
        self.models
            .get(model)
            .and_then(|entry| nonempty(entry.served_model_name.as_deref()))
            .map(str::trim)
    }

    pub fn prefix_cache_pool(&self, home: &Path) -> Result<Option<PoolOptions>, Failure> {
        let Some(raw) = nonempty(self.prefix_cache.pool.as_deref()) else {
            return Ok(None);
        };
        let address =
            parse_pool_address(raw).map_err(|error| format!("prefix_cache.pool: {error}"))?;
        let ca = nonempty(self.prefix_cache.pool_ca.as_deref())
            .map(|path| expand(home, Path::new(path.trim())));
        Ok(Some(PoolOptions { address, ca }))
    }

    pub fn wake_on_request_override(&self) -> Option<bool> {
        self.server.wake_on_request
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

pub fn parse_embedding_storage(value: &str, key: &str) -> Result<Option<Storage>, Failure> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "disk" => Ok(Some(Storage::Disk)),
        "ram" => Ok(Some(Storage::Ram)),
        _ => Err(format!("{key} must be auto, disk, or ram").into()),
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

    #[test]
    fn parity_keys_parse_and_validate() {
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("api.key");
        std::fs::write(&key_file, "file-secret\n").unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(
            &config_path,
            format!(
                r#"
[server]
api_key_file = "{}"
scheduler_policy = "throughput"

[defaults]
embedding_table_storage = "ram"

[memory]
limit = "48G"
kv_cache_limit = "concurrency"

[prefix_cache]
pool = "tls:127.0.0.1:9443"
pool_ca = "~/ca.pem"

[models."demo"]
served_model_name = "demo-alias"
embedding_table_storage = "disk"
"#,
                key_file.display()
            ),
        )
        .unwrap();
        let cfg = Configuration::load(&config_path, true).unwrap();
        assert_eq!(
            cfg.api_key_with_home(None, Some(dir.path())).unwrap(),
            "file-secret"
        );
        assert_eq!(cfg.scheduler_policy().unwrap(), Some("throughput"));
        assert_eq!(
            cfg.memory_limit().unwrap(),
            Some(MemoryLimit::Bytes(48 << 30))
        );
        assert_eq!(
            cfg.kv_cache_limit().unwrap(),
            Some(KvCacheLimit::Concurrency)
        );
        assert_eq!(
            cfg.default_embedding_table_storage().unwrap(),
            Some(Some(Storage::Ram))
        );
        assert_eq!(
            cfg.model_embedding_table_storage("demo").unwrap(),
            Some(Some(Storage::Disk))
        );
        assert_eq!(cfg.served_model_name("demo"), Some("demo-alias"));
        let pool = cfg.prefix_cache_pool(dir.path()).unwrap().unwrap();
        assert_eq!(pool.ca, Some(dir.path().join("ca.pem")));
    }

    #[test]
    fn parity_keys_reject_mutually_exclusive_and_invalid_combinations() {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in [
            (
                "both_keys.toml",
                "[server]\napi_key = \"inline\"\napi_key_file = \"/tmp/key\"\n",
            ),
            (
                "both_memory.toml",
                "[memory]\nlimit = \"32G\"\nreserve = \"8G\"\n",
            ),
            (
                "ca_without_tls.toml",
                "[prefix_cache]\npool = \"unix:/tmp/selene.sock\"\npool_ca = \"/tmp/ca.pem\"\n",
            ),
            (
                "hybrid_embedding_storage.toml",
                "[defaults]\nembedding_table_storage = \"hybrid\"\n",
            ),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, text).unwrap();
            assert!(
                Configuration::load(&path, true).is_err(),
                "{name} should fail validation"
            );
        }
        // Empty `memory.limit = ""` matches Python Ignition's built-in unset default.
        let empty_limit = Configuration::parse("[memory]\nlimit = \"\"\n").unwrap();
        assert_eq!(empty_limit.memory_limit().unwrap(), None);
        let empty_limit_with_reserve =
            Configuration::parse("[memory]\nlimit = \"\"\nreserve = \"0\"\n").unwrap();
        assert_eq!(
            empty_limit_with_reserve.memory_limit().unwrap(),
            Some(MemoryLimit::Reserve(0))
        );
        // Whitespace-padded `memory.kv_cache_limit` matches Python Ignition's `text.strip()`.
        let padded_kv =
            Configuration::parse("[memory]\nkv_cache_limit = \" concurrency \"\n").unwrap();
        assert_eq!(
            padded_kv.kv_cache_limit().unwrap(),
            Some(KvCacheLimit::Concurrency)
        );
    }
}
