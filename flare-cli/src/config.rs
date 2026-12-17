/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host configuration defaults for native serving and prepared-model acquisition.

use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use clap::{ArgMatches, parser::ValueSource};
use flare_helios::{
    offload::{parse_drain_on_shutdown, parse_max_age},
    runtime_core::{KvCacheExtend, PoolMemoryLimit},
};

use crate::cli;

pub use flare::configuration::expand;
use flare::configuration::{nonempty, size};
type Failure = Box<dyn std::error::Error + Send + Sync>;
#[derive(Default)]
pub(crate) struct Configuration(flare::configuration::Configuration);
impl std::ops::Deref for Configuration {
    type Target = flare::configuration::Configuration;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl Configuration {
    pub(crate) fn load(path: &Path, required: bool) -> Result<Self, Failure> {
        Ok(Self(flare::configuration::Configuration::load(
            path, required,
        )?))
    }
    #[cfg(test)]
    pub(crate) fn parse(text: &str) -> Result<Self, Failure> {
        Ok(Self(flare::configuration::Configuration::parse(text)?))
    }
    pub(crate) fn apply(
        &self,
        cli: &mut cli::Cli,
        matches: &ArgMatches,
        home: &Path,
    ) -> Result<(), Failure> {
        let cache = self
            .core_cache(home)
            .unwrap_or_else(|| crate::cache_support::default_core_root(home));
        // Resolve the acquisition Hub cache here, from the configuration this
        // process selected, so acquisition never reloads a configuration file and
        // `--config` keeps deciding it.
        let hub_cache = self
            .hub_cache(home)
            .unwrap_or_else(|| crate::cache_support::hub_cache_default(home));
        match &mut cli.command {
            cli::Command::Run(run) => {
                let matches = matches.subcommand_matches("run").expect("run matches");
                if matches.value_source("host") != Some(ValueSource::CommandLine) {
                    if let Some(host) = self.server.host {
                        run.host = host;
                    }
                }
                if matches.value_source("port") != Some(ValueSource::CommandLine) {
                    if let Some(port) = self.server.port {
                        run.port = port.get();
                    }
                }
                if self.server.advertise == Some(false) {
                    run.no_advertise = true;
                }
                if matches.value_source("scheduler_policy") != Some(ValueSource::CommandLine) {
                    if let Some(policy) = self.scheduler_policy()? {
                        run.scheduler_policy = policy.to_owned();
                    }
                }
                if run.sleep_on_idle.is_none() {
                    if let Some(idle) = self.sleep_on_idle()? {
                        run.sleep_on_idle = Some(idle);
                        run.sleep_on_idle_from_config = true;
                    }
                }
                if run.sleep_on_idle_level.is_none() {
                    run.sleep_on_idle_level = self.sleep_on_idle_level()?;
                }
                if !run.wake_on_request && !run.no_wake_on_request {
                    match self.wake_on_request_override() {
                        Some(true) => {
                            run.wake_on_request = true;
                            run.wake_on_request_from_config = true;
                        }
                        Some(false) => {
                            run.no_wake_on_request = true;
                            run.wake_on_request_from_config = true;
                        }
                        None => {}
                    }
                }
                if run.serving.memory_limit.is_none() {
                    run.config_memory_limit = self.memory_limit()?;
                }
                let serving = &mut run.serving;
                if matches.value_source("kv_cache_limit") != Some(ValueSource::CommandLine) {
                    if let Some(limit) = self.kv_cache_limit()? {
                        serving.kv_cache_limit = limit;
                    }
                }
                if serving.pool_vram.is_none() {
                    serving.pool_vram = nonempty(self.memory.pool_vram.as_deref())
                        .map(|value| {
                            value
                                .parse::<PoolMemoryLimit>()
                                .map_err(|error| format!("memory.pool_vram: {error}"))
                        })
                        .transpose()?;
                }
                if serving.pool_ram.is_none() {
                    serving.pool_ram = nonempty(self.memory.pool_ram.as_deref())
                        .map(|value| {
                            value
                                .parse::<PoolMemoryLimit>()
                                .map_err(|error| format!("memory.pool_ram: {error}"))
                        })
                        .transpose()?;
                }
                if serving.kv_cache_extend.is_none() {
                    serving.kv_cache_extend = nonempty(self.memory.kv_cache_extend.as_deref())
                        .map(|value| {
                            value
                                .parse::<KvCacheExtend>()
                                .map_err(|error| format!("memory.kv_cache_extend: {error}"))
                        })
                        .transpose()?;
                }
                if serving.prefix_cache_memory.is_none() {
                    serving.prefix_cache_memory = size(
                        nonempty(self.prefix_cache.memory.as_deref()),
                        "prefix_cache.memory",
                    )?;
                }
                if serving.prefix_cache_background_batch_bytes.is_none() {
                    serving.prefix_cache_background_batch_bytes = nonempty(
                        self.prefix_cache.background_batch_bytes.as_deref(),
                    )
                    .map(|value| {
                        cli::parse_background_batch_bytes(value)
                            .map_err(|error| format!("prefix_cache.background_batch_bytes: {error}"))
                    })
                    .transpose()?;
                }
                if serving.prefix_cache_disk_limit.is_none() {
                    serving.prefix_cache_disk_limit = size(
                        nonempty(self.prefix_cache.disk_limit.as_deref()),
                        "prefix_cache.disk_limit",
                    )?;
                }
                if serving.prefix_cache_drain_on_shutdown.is_none() {
                    serving.prefix_cache_drain_on_shutdown =
                        nonempty(self.prefix_cache.drain_on_shutdown.as_deref())
                            .map(parse_drain_on_shutdown)
                            .transpose()?;
                }
                if serving.prefix_cache_max_age.is_none() {
                    serving.prefix_cache_max_age = nonempty(self.prefix_cache.max_age.as_deref())
                        .map(parse_max_age)
                        .transpose()?;
                }
                if serving.lossless_kv_compression.is_none() {
                    serving.lossless_kv_compression =
                        nonempty(self.prefix_cache.compression.as_deref())
                            .map(|value| {
                                value
                                    .parse()
                                    .map_err(|error| format!("prefix_cache.compression: {error}"))
                            })
                            .transpose()?;
                }
                if serving.prefix_cache_disk.is_none() {
                    serving.prefix_cache_disk = nonempty(self.paths.prefix_cache.as_deref())
                        .map(|path| expand(home, Path::new(path)));
                }
                if serving.prefix_cache_pool.is_none() {
                    if let Some(pool) = self.prefix_cache_pool(home)? {
                        serving.prefix_cache_pool = Some(pool.address);
                        if serving.prefix_cache_pool_ca.is_none() {
                            serving.prefix_cache_pool_ca = pool.ca;
                        }
                    }
                }
                run.video_dir = Some(match run.video_dir.take() {
                    Some(dir) => expand(home, &dir),
                    None => self
                        .video_dir(home)
                        .unwrap_or_else(|| crate::cache_support::default_video_root(home)),
                });
                run.audio_voices_dir = Some(match run.audio_voices_dir.take() {
                    Some(dir) => expand(home, &dir),
                    None => self
                        .audio_voices_dir(home)
                        .unwrap_or_else(|| crate::cache_support::default_audio_voices_root(home)),
                });
                serving.roce = self.roce_selection();
                serving.hub.core_cache.get_or_insert(cache);
                serving.hub.hub_cache = Some(hub_cache.clone());
            }
            cli::Command::Download(args) => {
                args.hub.core_cache.get_or_insert(cache);
                args.hub.hub_cache = Some(hub_cache.clone());
            }
            cli::Command::Inspect(args) => {
                args.core_cache.get_or_insert(cache);
            }
            cli::Command::Models(args) => {
                let cache = args.core_cache.get_or_insert(cache).clone();
                match &mut args.command {
                    cli::CacheCommand::Inspect(inspect) => {
                        inspect.core_cache.get_or_insert(cache);
                    }
                    cli::CacheCommand::Download(download) => {
                        download.hub.core_cache.get_or_insert(cache);
                        download.hub.hub_cache = Some(hub_cache.clone());
                    }
                    _ => {}
                }
            }
            cli::Command::Agent(args) => match &mut args.command {
                None => {
                    args.core_cache.get_or_insert(cache);
                }
                Some(cli::AgentCommand::Install { core_cache, .. }) => {
                    if core_cache.is_none() {
                        *core_cache = args.core_cache.clone().or_else(|| self.core_cache(home));
                    }
                }
                _ => {}
            },
            cli::Command::Orbit(args) => match &mut args.command {
                cli::OrbitCommand::Run(run) => {
                    if run.serving.memory_limit.is_none() {
                        run.config_memory_limit = self.memory_limit()?;
                    }
                    run.serving.hub.core_cache.get_or_insert(cache);
                    run.serving.hub.hub_cache = Some(hub_cache.clone());
                }
                cli::OrbitCommand::Push(push) => {
                    push.serving.hub.core_cache.get_or_insert(cache);
                    push.serving.hub.hub_cache = Some(hub_cache.clone());
                }
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn apply_model(
        &self,
        serving: &mut cli::ServingOptions,
        served_model_name: Option<&mut Option<String>>,
        names: &[&str],
    ) -> Result<(), Failure> {
        if serving.max_concurrency.is_none() {
            let mut selected = None;
            for name in names {
                if let Some(value) = self
                    .models
                    .get(*name)
                    .and_then(|model| model.max_concurrency)
                {
                    if selected.is_some_and(|previous| previous != value) {
                        return Err(
                            "conflicting max_concurrency settings for the core's model ID and aliases"
                                .into(),
                        );
                    }
                    selected = Some(value);
                }
            }
            serving.max_concurrency = selected.or(self.defaults.max_concurrency);
        }
        if serving.embedding_table_storage.is_none() {
            let mut selected = None;
            for name in names {
                if let Some(value) = self.model_embedding_table_storage(name)? {
                    if selected.is_some_and(|previous| previous != value) {
                        return Err(
                            "conflicting embedding_table_storage settings for the core's model ID and aliases"
                                .into(),
                        );
                    }
                    selected = Some(value);
                }
            }
            let effective = selected.or(self.default_embedding_table_storage()?);
            serving.embedding_table_storage = effective.map(cli::EmbeddingStorageArg::from_storage);
        }
        if let Some(target_name) = served_model_name
            && target_name.is_none()
        {
            let mut selected: Option<&str> = None;
            for name in names {
                if let Some(value) = self.served_model_name(name) {
                    if selected.is_some_and(|previous| previous != value) {
                        return Err(
                            "conflicting served_model_name settings for the core's model ID and aliases"
                                .into(),
                        );
                    }
                    selected = Some(value);
                }
            }
            *target_name = selected.map(str::to_owned);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, FromArgMatches, Parser};
    use flare_helios::{
        execution::roce_fabric::Selection,
        runtime_core::{KvCacheLimit, MemoryLimit},
    };
    use std::{fs, num::NonZeroUsize};

    fn configured(text: &str, arguments: &[&str], names: &[&str]) -> (Configuration, cli::Run) {
        let config = Configuration::parse(text).unwrap();
        let matches = cli::Cli::command().try_get_matches_from(arguments).unwrap();
        let mut cli = cli::Cli::from_arg_matches(&matches).unwrap();
        config
            .apply(&mut cli, &matches, Path::new("/home/test"))
            .unwrap();
        let cli::Command::Run(mut run) = cli.command else {
            panic!()
        };
        config
            .apply_model(&mut run.serving, Some(&mut run.served_model_name), names)
            .unwrap();
        (config, *run)
    }

    #[test]
    fn sleep_on_idle_and_wake_on_request_configuration_and_flag_precedence() {
        let args = ["flare", "run", "model.safetensors"];
        let (_, defaults) = configured("", &args, &[]);
        assert_eq!(defaults.sleep_on_idle, None);
        assert_eq!(defaults.sleep_on_idle_level, None);
        assert!(!defaults.wake_on_request);

        let text = "[server]\nsleep_on_idle = '5m'\nsleep_on_idle_level = '2'\nwake_on_request = true\n";
        let (_, from_cfg) = configured(text, &args, &[]);
        assert_eq!(from_cfg.sleep_on_idle, Some(std::time::Duration::from_secs(300)));
        assert_eq!(
            from_cfg.sleep_on_idle_level,
            Some(flare_helios::execution::IdleSleepLevel::Level2)
        );
        assert!(from_cfg.wake_on_request);

        let override_args = [
            "flare",
            "run",
            "model.safetensors",
            "--sleep-on-idle",
            "off",
            "--sleep-on-idle-level",
            "1",
            "--no-wake-on-request",
        ];
        let (_, overridden) = configured(text, &override_args, &[]);
        assert_eq!(overridden.sleep_on_idle, Some(std::time::Duration::ZERO));
        assert_eq!(
            overridden.sleep_on_idle_level,
            Some(flare_helios::execution::IdleSleepLevel::Level1)
        );
        assert!(!overridden.wake_on_request);
        assert!(overridden.no_wake_on_request);

        let orbit_no_wake = <cli::Cli as clap::Parser>::try_parse_from([
            "flare",
            "orbit",
            "run",
            "model.safetensors",
            "--sleep-on-idle",
            "2m",
            "--no-wake-on-request",
        ])
        .unwrap();
        let cli::Command::Orbit(cli::OrbitArgs {
            command: cli::OrbitCommand::Run(orbit_run),
            ..
        }) = orbit_no_wake.command
        else {
            panic!("expected orbit run");
        };
        let rank_zero = orbit_run.rank_zero_options();
        assert!(rank_zero.windows(2).any(|w| w == ["--sleep-on-idle", "120s"]));
        assert!(rank_zero.iter().any(|arg| arg == "--no-wake-on-request"));

        assert!(Configuration::parse("[server]\nsleep_on_idle_level = '3'\n").is_err());
        for bad in ["0s", "500ms", "1.5s"] {
            let err = Configuration::parse(&format!("[server]\nsleep_on_idle = '{bad}'\n"))
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("sleep_on_idle"), "{bad}: {err}");
        }
        assert!(
            <cli::Cli as clap::Parser>::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--sleep-on-idle",
                "500ms",
            ])
            .is_err()
        );
    }

    #[test]
    fn checkpoint_extra_work_fraction_configuration_is_retained_without_cli_flag() {
        assert_eq!(
            Configuration::parse("")
                .unwrap()
                .server
                .scheduler_checkpoint_extra_work_fraction,
            None
        );
        for fraction in [0.0, 0.05, 1.0] {
            let text = format!("[server]\nscheduler_checkpoint_extra_work_fraction={fraction}");
            assert_eq!(
                Configuration::parse(&text)
                    .unwrap()
                    .server
                    .scheduler_checkpoint_extra_work_fraction,
                Some(fraction)
            );
        }
        for invalid in ["-0.01", "1.01", "nan", "inf", "'0.05'", "true"] {
            let text = format!("[server]\nscheduler_checkpoint_extra_work_fraction={invalid}");
            assert!(Configuration::parse(&text).is_err());
        }
    }

    #[test]
    fn advertisement_is_on_unless_the_configuration_or_the_flag_disables_it() {
        let args = ["flare", "run", "model.safetensors"];
        let flag = ["flare", "run", "model.safetensors", "--no-advertise"];
        assert!(!configured("", &args, &[]).1.no_advertise);
        assert!(!configured("[server]\nadvertise=true", &args, &[]).1.no_advertise);
        assert!(configured("[server]\nadvertise=false", &args, &[]).1.no_advertise);
        for text in ["", "[server]\nadvertise=true", "[server]\nadvertise=false"] {
            assert!(configured(text, &flag, &[]).1.no_advertise);
        }
        assert!(Configuration::parse("[server]\nadvertise='off'").is_err());
    }

    #[test]
    fn prefix_cache_drain_on_shutdown_defaults_and_flag_precedence() {
        let args = ["flare", "run", "model.safetensors"];
        let (_, run) = configured("", &args, &[]);
        assert_eq!(
            run.load_options().prefix_cache.drain_on_shutdown,
            std::time::Duration::ZERO
        );
        for value in ["on", "90s", "off", "0"] {
            let text = format!("[prefix_cache]\ndrain_on_shutdown='{value}'");
            let (_, run) = configured(&text, &args, &[]);
            assert_eq!(
                run.load_options().prefix_cache.drain_on_shutdown,
                parse_drain_on_shutdown(value).unwrap()
            );
            let (_, run) = configured(
                &text,
                &[
                    "flare",
                    "run",
                    "model.safetensors",
                    "--prefix-cache-drain-on-shutdown=0.5s",
                ],
                &[],
            );
            assert_eq!(
                run.load_options().prefix_cache.drain_on_shutdown,
                std::time::Duration::from_millis(500)
            );
        }
        let (_, run) = configured(
            "[prefix_cache]\ndrain_on_shutdown='off'",
            &[
                "flare",
                "run",
                "model.safetensors",
                "--prefix-cache-drain-on-shutdown",
            ],
            &[],
        );
        assert_eq!(
            run.load_options().prefix_cache.drain_on_shutdown,
            std::time::Duration::MAX
        );
        let (_, run) = configured(
            "[prefix_cache]\ndrain_on_shutdown='on'",
            &[
                "flare",
                "run",
                "model.safetensors",
                "--prefix-cache-drain-on-shutdown=off",
            ],
            &[],
        );
        assert_eq!(
            run.load_options().prefix_cache.drain_on_shutdown,
            std::time::Duration::ZERO
        );
        for value in ["on", "off", "1ms", "2h", "0.0001s"] {
            let run = cli::Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                &format!("--prefix-cache-drain-on-shutdown={value}"),
            ])
            .unwrap();
            let cli::Command::Run(run) = run.command else {
                panic!()
            };
            let forwarded = run.rank_options();
            let mut args = vec!["flare", "run", "model.safetensors"];
            args.extend(forwarded.iter().map(String::as_str));
            let peer = cli::Cli::try_parse_from(args).unwrap();
            let cli::Command::Run(peer) = peer.command else {
                panic!()
            };
            assert_eq!(
                run.load_options().prefix_cache.drain_on_shutdown,
                peer.load_options().prefix_cache.drain_on_shutdown
            );
        }
        for invalid in ["-1", "NaN", "inf", "1e30h", "later", "0s"] {
            assert!(
                Configuration::parse(&format!("[prefix_cache]\ndrain_on_shutdown='{invalid}'"))
                    .is_err()
            );
            assert!(
                cli::Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    &format!("--prefix-cache-drain-on-shutdown={invalid}")
                ])
                .is_err()
            );
        }
    }

    const SETTINGS: &str = r#"
[server]
host = "::1"
port = 9001
api_key = "configured-secret"
thinking_token_budget = 1536
[memory]
reserve = "2G"
[defaults]
max_concurrency = 8
model = "preparation-recipe"
image_concurrency = 2
speculative_token_capacity = 128
speculative_graph_budget = 64
[models."recipe"]
max_concurrency = 4
[prefix_cache]
memory = "1.5G"
disk_limit = "20GiB"
[paths]
core_cache = "~/cores"
prefix_cache = "~/prefix"
video_dir = "~/videos"
hub_cache = "/checkpoint-cache"
kernel_cache = "/kernels"
export_staging = "/staging"
cuda = "/opt/cuda"
[preparation]
compile_workers = 4
autotune_effort = "off"
[publishing]
namespace = "publisher"
"#;

    #[test]
    fn runtime_defaults_reach_bind_load_options_and_authentication() {
        let (config, run) = configured(
            SETTINGS,
            &["flare", "run", "model"],
            &["org/model", "recipe"],
        );
        assert_eq!(run.bind_address().to_string(), "[::1]:9001");
        assert_eq!(config.api_key(None).unwrap(), "configured-secret");
        assert_eq!(config.thinking_token_budget(), Some(1536));
        assert_eq!(run.memory_limit, None);
        assert_eq!(run.config_memory_limit, Some(MemoryLimit::Reserve(2 << 30)));
        assert_eq!(run.max_concurrency.unwrap().get(), 4);
        assert_eq!(run.prefix_cache_memory, Some(3 << 29));
        assert_eq!(run.prefix_cache_disk_limit, Some(20 << 30));
        assert_eq!(
            run.prefix_cache_disk.as_deref(),
            Some(Path::new("/home/test/prefix"))
        );
        assert_eq!(
            run.hub.core_cache.as_deref(),
            Some(Path::new("/home/test/cores"))
        );
        assert_eq!(
            run.video_dir.as_deref(),
            Some(Path::new("/home/test/videos"))
        );
        let (_, cli_override) = configured(
            SETTINGS,
            &["flare", "run", "model", "--video-dir", "~/custom-videos"],
            &["org/model", "recipe"],
        );
        assert_eq!(
            cli_override.video_dir.as_deref(),
            Some(Path::new("/home/test/custom-videos"))
        );
        let (_, default_run) = configured("", &["flare", "run", "model"], &["org/model"]);
        assert_eq!(
            default_run.video_dir.as_deref(),
            Some(Path::new("/home/test/.cache/flare/videos"))
        );
        let options = run.load_options();
        assert_eq!(options.max_concurrency, Some(4));
        assert_eq!(options.memory_limit, Some(MemoryLimit::Reserve(2 << 30)));
    }

    #[test]
    fn explicit_flags_win_even_when_equal_to_builtins_or_zero() {
        let (_, run) = configured(
            SETTINGS,
            &[
                "flare",
                "run",
                "model",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--memory-limit",
                "0.8",
                "--max-concurrency",
                "2",
                "--prefix-cache-memory",
                "0",
                "--prefix-cache-disk-limit",
                "0",
                "--prefix-cache-disk",
                "/explicit-prefix",
                "--core-cache",
                "/explicit-cache",
            ],
            &["recipe"],
        );
        assert_eq!(run.bind_address().to_string(), "127.0.0.1:8000");
        assert_eq!(run.memory_limit, Some(MemoryLimit::Fraction(0.8)));
        assert_eq!(run.max_concurrency.unwrap().get(), 2);
        assert_eq!(run.prefix_cache_memory, Some(0));
        assert_eq!(run.prefix_cache_disk_limit, Some(0));
        assert_eq!(
            run.prefix_cache_disk.as_deref(),
            Some(Path::new("/explicit-prefix"))
        );
        assert_eq!(
            run.hub.core_cache.as_deref(),
            Some(Path::new("/explicit-cache"))
        );
    }

    #[test]
    fn empty_configuration_preserves_core_defaults() {
        let (config, run) = configured("", &["flare", "run", "model"], &["recipe"]);
        assert!(run.memory_limit.is_none());
        assert!(run.max_concurrency.is_none());
        assert!(run.prefix_cache_disk.is_none());
        assert!(run.prefix_cache_memory.is_none());
        assert!(run.prefix_cache_disk_limit.is_none());
        assert_eq!(run.bind_address().to_string(), "127.0.0.1:8000");
        assert_eq!(config.api_key(None).unwrap(), "");
        assert_eq!(config.thinking_token_budget(), None);
    }

    #[test]
    fn model_overrides_use_signed_names_and_detect_conflicts() {
        let (_, run) = configured(SETTINGS, &["flare", "run", "recipe"], &["different-model"]);
        assert_eq!(
            run.max_concurrency.unwrap().get(),
            8,
            "filename must not select model settings"
        );
        let (_, run) = configured(
            SETTINGS,
            &[
                "flare",
                "run",
                "model",
                "--served-model-name",
                "different-model",
            ],
            &["recipe"],
        );
        assert_eq!(
            run.max_concurrency.unwrap().get(),
            4,
            "HTTP alias override must not select configuration"
        );
        let config =
            Configuration::parse("[models.a]\nmax_concurrency=2\n[models.b]\nmax_concurrency=3")
                .unwrap();
        let cli::Command::Run(mut run) = cli::Cli::parse_from(["flare", "run", "model"]).command
        else {
            panic!()
        };
        assert!(
            config
                .apply_model(&mut run.serving, Some(&mut run.served_model_name), &["a", "b"])
                .is_err()
        );
        run.serving.max_concurrency = NonZeroUsize::new(1);
        config
            .apply_model(&mut run.serving, Some(&mut run.served_model_name), &["a", "b"])
            .unwrap();
        assert_eq!(run.max_concurrency.unwrap().get(), 1);
    }

    #[test]
    fn api_key_file_overrides_configuration_including_empty_files() {
        let config = Configuration::parse(SETTINGS).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("key");
        fs::write(&path, " file-secret\n").unwrap();
        assert_eq!(config.api_key(Some(&path)).unwrap(), "file-secret");
        fs::write(&path, "").unwrap();
        assert_eq!(config.api_key(Some(&path)).unwrap(), "");
        fs::remove_file(&path).unwrap();
        assert!(config.api_key(Some(&path)).is_err());
    }

    #[test]
    fn missing_default_is_optional_but_explicit_and_malformed_files_fail() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        assert!(Configuration::load(&path, false).is_ok());
        assert!(Configuration::load(&path, true).is_err());
        fs::write(&path, "[server]\nport = 'bad'").unwrap();
        assert!(
            Configuration::load(&path, false)
                .err()
                .unwrap()
                .to_string()
                .contains("config.toml")
        );
    }

    #[test]
    fn invalid_runtime_settings_fail_before_loading_a_core() {
        for text in [
            "[server]\nhost='not-an-ip'",
            "[server]\nport=0",
            "[server]\nport=65536",
            "[server]\napi_key=7",
            "[server]\nthinking_token_budget=0",
            "[server]\nthinking_token_budget=-1",
            "[server]\nthinking_token_budget=4294967296",
            "[server]\nthinking_token_budget=true",
            "[server]\nthinking_token_budget=1.5",
            "[server]\nthinking_token_budget='1536'",
            "[defaults]\nmax_concurrency=0",
            "[models.recipe]\nmax_concurrency=-1",
            "[memory]\nreserve='-1G'",
            "[memory]\nreserve=''",
            "[prefix_cache]\nmemory='many'",
            "[prefix_cache]\ndisk_limit='-1'",
            "[prefix_cache]\ndisk_transport='invalid'",
            "[prefix_cache]\ndisk_transport='staged'",
            "[prefix_cache]\ndisk_transport='direct'",
            "[paths]\ncore_cache=12",
            "[paths]\nhub_cache=12",
        ] {
            assert!(Configuration::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn configured_rank_options_isolate_host_memory_config_and_forward_explicit_cli_limit() {
        for text in [
            SETTINGS.to_owned(),
            SETTINGS.replace("reserve = \"2G\"", "reserve = \"0\""),
        ] {
            let (_, root) = configured(&text, &["flare", "run", "model"], &["recipe"]);
            let mut argv = vec![
                "flare".to_owned(),
                "run".into(),
                "--rank".into(),
                "1".into(),
            ];
            argv.extend(root.rank_options());
            let cli::Command::Run(peer) = cli::Cli::try_parse_from(argv).unwrap().command else {
                panic!()
            };
            // Rank-zero host `[memory]` configuration applies locally without leaking to peers.
            assert_eq!(peer.memory_limit, None);
            assert!(root.load_options().memory_limit.is_some());
            assert_eq!(peer.max_concurrency, root.max_concurrency);
            assert_eq!(peer.prefix_cache_memory, root.prefix_cache_memory);
            assert_eq!(peer.prefix_cache_disk, root.prefix_cache_disk);
            assert_eq!(peer.prefix_cache_disk_limit, root.prefix_cache_disk_limit);
        }
        // Explicit CLI `--memory-limit` still forwards to peers.
        let (_, explicit) = configured(
            SETTINGS,
            &["flare", "run", "model", "--memory-limit=0.8"],
            &["recipe"],
        );
        let mut argv = vec![
            "flare".to_owned(),
            "run".into(),
            "--rank".into(),
            "1".into(),
        ];
        argv.extend(explicit.rank_options());
        let cli::Command::Run(peer) = cli::Cli::try_parse_from(argv).unwrap().command else {
            panic!()
        };
        assert_eq!(peer.memory_limit, Some(MemoryLimit::Fraction(0.8)));
    }

    #[test]
    fn parity_keys_apply_and_cli_overrides_win() {
        let text = r#"
[server]
scheduler_policy = "throughput"
sleep_on_idle = "2m"
wake_on_request = false

[defaults]
embedding_table_storage = "disk"

[memory]
limit = "48G"
kv_cache_limit = "concurrency"

[prefix_cache]
pool = "tls:127.0.0.1:9443"
pool_ca = "~/ca.pem"

[models."recipe"]
served_model_name = "my-recipe"
embedding_table_storage = "hybrid"
"#;
        let (_, run) = configured(text, &["flare", "run", "model"], &["recipe"]);
        assert_eq!(run.scheduler_policy, "throughput");
        assert!(run.sleep_on_idle_from_config);
        assert!(run.wake_on_request_from_config);
        assert!(run.no_wake_on_request);
        assert_eq!(run.load_options().memory_limit, Some(MemoryLimit::Bytes(48 << 30)));
        assert_eq!(run.load_options().kv_cache_limit, KvCacheLimit::Concurrency);
        assert_eq!(run.served_model_name.as_deref(), Some("my-recipe"));
        assert_eq!(
            run.load_options().embedding_table_storage,
            Some(flare_helios::engram::Storage::Hybrid)
        );
        assert_eq!(run.prefix_cache_pool.as_deref(), Some("tls:127.0.0.1:9443"));
        assert_eq!(
            run.prefix_cache_pool_ca.as_deref(),
            Some(Path::new("/home/test/ca.pem"))
        );

        let (_, other_model) = configured(text, &["flare", "run", "model"], &["other"]);
        assert_eq!(other_model.served_model_name, None);
        assert_eq!(
            other_model.load_options().embedding_table_storage,
            Some(flare_helios::engram::Storage::Disk)
        );

        let (_, overridden) = configured(
            text,
            &[
                "flare",
                "run",
                "model",
                "--scheduler-policy",
                "balanced",
                "--kv-cache-limit",
                "auto",
                "--embedding-table-storage",
                "auto",
                "--served-model-name",
                "cli-alias",
                "--wake-on-request",
            ],
            &["recipe"],
        );
        assert_eq!(overridden.scheduler_policy, "balanced");
        assert_eq!(overridden.load_options().kv_cache_limit, KvCacheLimit::Auto);
        assert_eq!(overridden.load_options().embedding_table_storage, None);
        assert_eq!(overridden.served_model_name.as_deref(), Some("cli-alias"));
        assert!(overridden.wake_on_request);
        assert!(!overridden.wake_on_request_from_config);
    }

    #[test]
    fn roce_devices_and_traffic_class_configure_this_host_only() {
        let args = ["flare", "run", "model"];
        let (_, run) = configured("", &args, &[]);
        assert_eq!(run.roce, Selection::default());
        let text = "[roce]\ndevices = ['rocep1s0f1', 'roceP2p1s0f1']\ntraffic_class = 106";
        let (_, root) = configured(text, &args, &[]);
        assert_eq!(
            root.roce,
            Selection {
                devices: vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()],
                traffic_class: 106,
            }
        );
        // Device names belong to each host, so peers started from rank zero's options keep their
        // own configuration's selection.
        let mut argv = vec!["flare".to_owned(), "run".into(), "--rank".into(), "1".into()];
        argv.extend(root.rank_options());
        let cli::Command::Run(peer) = cli::Cli::try_parse_from(argv).unwrap().command else {
            panic!()
        };
        assert_eq!(peer.roce, Selection::default());
        for invalid in [
            "[roce]\ntraffic_class = 256",
            "[roce]\ntraffic_class = -1",
            "[roce]\ntraffic_class = '106'",
            "[roce]\ndevices = 'rocep1s0f1'",
            "[roce]\ndevices = ['']",
            "[roce]\ndevices = [' rocep1s0f1']",
            "[roce]\ndevices = ['../rocep1s0f1']",
            "[roce]\ndevices = ['rocep1s0f1', 'rocep1s0f1']",
            "[roce]\ndevices = ['a', 'b', 'c', 'd', 'e']",
            "[roce]\ndevice = ['rocep1s0f1']",
        ] {
            assert!(Configuration::parse(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn cache_commands_and_download_use_configuration_and_explicit_overrides() {
        for arguments in [
            vec!["flare", "models", "list"],
            vec!["flare", "download", "org/model"],
            vec!["flare", "models", "download", "org/model"],
            vec!["flare", "inspect", "org/model@version"],
            vec!["flare", "models", "inspect", "org/model@version"],
        ] {
            for explicit in [false, true] {
                let mut arguments = arguments.clone();
                if explicit {
                    arguments.extend(["--core-cache", "/explicit"]);
                }
                let matches = cli::Cli::command().try_get_matches_from(arguments).unwrap();
                let mut cli = cli::Cli::from_arg_matches(&matches).unwrap();
                Configuration::parse(SETTINGS)
                    .unwrap()
                    .apply(&mut cli, &matches, Path::new("/home/test"))
                    .unwrap();
                let cache = match cli.command {
                    cli::Command::Models(args) => match args.command {
                        cli::CacheCommand::Inspect(inspect) => inspect.core_cache,
                        cli::CacheCommand::Download(download) => download.hub.core_cache,
                        _ => args.core_cache,
                    },
                    cli::Command::Inspect(args) => args.core_cache,
                    cli::Command::Download(args) => args.hub.core_cache,
                    _ => panic!(),
                };
                assert_eq!(
                    cache.unwrap(),
                    PathBuf::from(if explicit {
                        "/explicit"
                    } else {
                        "/home/test/cores"
                    })
                );
            }
        }
        let (_, run) = configured(
            SETTINGS,
            &["flare", "run", "model", "--core-cache", "/fallback"],
            &[],
        );
        assert_eq!(run.hub.core_cache.as_deref(), Some(Path::new("/fallback")));
    }

    #[test]
    fn hub_cache_is_configured_expanded_or_absent() {
        let home = Path::new("/home/test");
        let configured = Configuration::parse("[paths]\nhub_cache = '/checkpoint-cache'").unwrap();
        assert_eq!(
            configured.hub_cache(home),
            Some(PathBuf::from("/checkpoint-cache"))
        );
        let expanded = Configuration::parse("[paths]\nhub_cache = '~/hf'").unwrap();
        assert_eq!(expanded.hub_cache(home), Some(home.join("hf")));
        let blank = Configuration::parse("[paths]\nhub_cache = '  '").unwrap();
        assert_eq!(blank.hub_cache(home), None);
        let absent = Configuration::parse("").unwrap();
        assert_eq!(absent.hub_cache(home), None);
    }

    #[test]
    fn acquisition_hub_cache_comes_from_the_selected_configuration() {
        let home = Path::new("/home/test");
        let default = crate::cache_support::hub_cache_default(home);
        for (text, expected) in [
            (
                "[paths]\nhub_cache = '/checkpoint-cache'",
                PathBuf::from("/checkpoint-cache"),
            ),
            ("[paths]\nhub_cache = '~/hf'", home.join("hf")),
            ("", default.clone()),
        ] {
            let matches = cli::Cli::command()
                .try_get_matches_from(["flare", "download", "org/model"])
                .unwrap();
            let mut cli = cli::Cli::from_arg_matches(&matches).unwrap();
            Configuration::parse(text)
                .unwrap()
                .apply(&mut cli, &matches, home)
                .unwrap();
            match cli.command {
                cli::Command::Download(args) => {
                    assert_eq!(
                        args.hub.hub_cache.as_deref(),
                        Some(expected.as_path()),
                        "{text}"
                    );
                    // The hub cache is host-local; an Orbit request must not carry it.
                    let wire = serde_json::to_value(&args.hub).unwrap();
                    assert!(wire.get("hub_cache").is_none(), "{wire}");
                }
                _ => panic!("download command"),
            }

            let matches = cli::Cli::command()
                .try_get_matches_from(["flare", "run", "model"])
                .unwrap();
            let mut cli = cli::Cli::from_arg_matches(&matches).unwrap();
            Configuration::parse(text)
                .unwrap()
                .apply(&mut cli, &matches, home)
                .unwrap();
            match cli.command {
                cli::Command::Run(run) => {
                    assert_eq!(
                        run.serving.hub.hub_cache.as_deref(),
                        Some(expected.as_path()),
                        "{text}"
                    )
                }
                _ => panic!("run command"),
            }
        }
    }

    #[test]
    fn custom_config_flag_is_global_and_blank_prefix_values_remain_unspecified() {
        for args in [
            vec!["flare", "--config", "custom.toml", "run", "model"],
            vec!["flare", "run", "model", "--config", "custom.toml"],
        ] {
            assert_eq!(
                cli::Cli::try_parse_from(args).unwrap().config,
                Some(PathBuf::from("custom.toml"))
            );
        }
        let (_, run) = configured(
            "[prefix_cache]\nmemory=''\ndisk_limit=''\ncompression=''\n[paths]\nprefix_cache=''",
            &["flare", "run", "model"],
            &[],
        );
        assert!(run.prefix_cache_memory.is_none());
        assert!(run.prefix_cache_disk_limit.is_none());
        assert!(run.prefix_cache_disk.is_none());
        assert!(run.lossless_kv_compression.is_none());
    }

    #[test]
    fn prefix_cache_compression_config_and_flag_precedence() {
        let (_, run) = configured(
            "[prefix_cache]\ncompression='gpu'\nmemory='1G'\n",
            &["flare", "run", "model.safetensors"],
            &[],
        );
        assert_eq!(
            run.load_options().prefix_cache.compression,
            flare_helios::offload::KvCompression::Gpu
        );
        let (_, overridden) = configured(
            "[prefix_cache]\ncompression='gpu'\nmemory='1G'\n",
            &[
                "flare",
                "run",
                "model.safetensors",
                "--lossless-kv-compression",
                "cpu",
            ],
            &[],
        );
        assert_eq!(
            overridden.load_options().prefix_cache.compression,
            flare_helios::offload::KvCompression::Cpu
        );
        assert!(Configuration::parse("[prefix_cache]\ncompression='invalid'\n").is_err());
    }
    #[test]
    fn prefix_cache_age_reaches_flags_config_and_ranks() {
        let (_, run) = configured("", &["flare", "run", "model.safetensors"], &[]);
        assert_eq!(
            run.load_options().prefix_cache.max_age,
            std::time::Duration::ZERO
        );
        for value in ["off", "2h", "0.5s"] {
            let (_, run) = configured(
                &format!("[prefix_cache]\nmax_age='{value}'"),
                &["flare", "run", "model.safetensors"],
                &[],
            );
            assert_eq!(
                run.load_options().prefix_cache.max_age,
                parse_max_age(value).unwrap()
            );
            let mut args = vec![
                "flare".to_string(),
                "run".into(),
                "model.safetensors".into(),
            ];
            args.extend(run.rank_options());
            let cli::Command::Run(peer) = cli::Cli::try_parse_from(args).unwrap().command else {
                panic!()
            };
            assert_eq!(
                peer.load_options().prefix_cache.max_age,
                run.load_options().prefix_cache.max_age
            );
        }
        for invalid in ["on", "0", "-1s", "NaN", "2d"] {
            assert!(Configuration::parse(&format!("[prefix_cache]\nmax_age='{invalid}'")).is_err());
        }
    }

    #[test]
    fn agent_core_cache_uses_config_and_flag_override_and_orbit_omits_roce_from_serving() {
        let home = Path::new("/home/test-user");
        let config = Configuration::parse("[paths]\ncore_cache = '/data/flare-cores'\n").unwrap();

        let matches = cli::Cli::command()
            .try_get_matches_from(["flare", "agent"])
            .unwrap();
        let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap();
        config.apply(&mut parsed, &matches, home).unwrap();
        let cli::Command::Agent(agent) = parsed.command else {
            panic!("expected agent command");
        };
        assert_eq!(agent.core_cache.as_deref(), Some(Path::new("/data/flare-cores")));

        let matches = cli::Cli::command()
            .try_get_matches_from(["flare", "agent", "--core-cache", "/override/cores"])
            .unwrap();
        let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap();
        config.apply(&mut parsed, &matches, home).unwrap();
        let cli::Command::Agent(agent) = parsed.command else {
            panic!("expected agent command");
        };
        assert_eq!(agent.core_cache.as_deref(), Some(Path::new("/override/cores")));

        let matches = cli::Cli::command()
            .try_get_matches_from([
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--roce-ring",
                "--max-concurrency",
                "8",
            ])
            .unwrap();
        let parsed = cli::Cli::from_arg_matches(&matches).unwrap();
        let cli::Command::Orbit(orbit) = parsed.command else {
            panic!("expected orbit command");
        };
        let cli::OrbitCommand::Run(run) = orbit.command else {
            panic!("expected orbit run");
        };
        let run_matches = matches
            .subcommand_matches("orbit")
            .unwrap()
            .subcommand_matches("run")
            .unwrap();
        let options = run.rank_options(run_matches);
        assert!(run.roce_ring);
        assert!(!options.iter().any(|arg| arg == "--roce-ring" || arg == "--roce-chain"));
        assert!(options.iter().any(|arg| arg == "--max-concurrency"));
    }

    #[test]
    fn agent_install_propagates_config_and_top_level_core_cache_with_subcommand_precedence() {
        let home = Path::new("/home/test-user");
        let configured =
            Configuration::parse("[paths]\ncore_cache = '/data/flare-cores'\n").unwrap();
        let empty = Configuration::default();

        let parse_install = |args: &[&str], cfg: &Configuration| -> Option<PathBuf> {
            let matches = cli::Cli::command().try_get_matches_from(args).unwrap();
            let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap();
            cfg.apply(&mut parsed, &matches, home).unwrap();
            let cli::Command::Agent(agent) = parsed.command else {
                panic!("expected agent command");
            };
            let Some(cli::AgentCommand::Install { core_cache, .. }) = agent.command else {
                panic!("expected agent install");
            };
            core_cache
        };

        assert_eq!(parse_install(&["flare", "agent", "install"], &empty), None);
        assert_eq!(
            parse_install(&["flare", "agent", "install"], &configured).as_deref(),
            Some(Path::new("/data/flare-cores"))
        );
        assert_eq!(
            parse_install(
                &["flare", "agent", "--core-cache", "/top/cores", "install"],
                &configured
            )
            .as_deref(),
            Some(Path::new("/top/cores"))
        );
        assert_eq!(
            parse_install(
                &[
                    "flare",
                    "agent",
                    "--core-cache",
                    "/top/cores",
                    "install",
                    "--core-cache",
                    "/sub/cores"
                ],
                &configured
            )
            .as_deref(),
            Some(Path::new("/sub/cores"))
        );
    }

    #[test]
    fn pool_memory_configuration_and_flag_precedence() {
        let args = ["flare", "run", "model.safetensors"];
        let (_, empty) = configured("", &args, &[]);
        assert_eq!(empty.pool_vram, None);
        assert_eq!(empty.pool_ram, None);

        let text = "[memory]\npool_vram = '12G'\npool_ram = '-16G'\n";
        let (_, from_cfg) = configured(text, &args, &[]);
        assert_eq!(
            from_cfg.pool_vram,
            Some("12G".parse::<PoolMemoryLimit>().unwrap())
        );
        assert_eq!(
            from_cfg.pool_ram,
            Some("-16G".parse::<PoolMemoryLimit>().unwrap())
        );

        let (_, overridden) = configured(
            text,
            &[
                "flare",
                "run",
                "model.safetensors",
                "--pool-vram",
                "0",
                "--pool-ram",
                "0.5",
            ],
            &[],
        );
        assert_eq!(
            overridden.pool_vram,
            Some("0".parse::<PoolMemoryLimit>().unwrap())
        );
        assert_eq!(
            overridden.pool_ram,
            Some("0.5".parse::<PoolMemoryLimit>().unwrap())
        );

        let (_, blank) = configured("[memory]\npool_vram = ''\npool_ram = '  '\n", &args, &[]);
        assert_eq!(blank.pool_vram, None);
        assert_eq!(blank.pool_ram, None);

        for invalid in ["-0.5", "-0", "1.1", "30", "NaN", "inf", "1e-1", "2P"] {
            assert!(
                Configuration::parse(&format!("[memory]\npool_vram = '{invalid}'")).is_err(),
                "pool_vram={invalid}"
            );
            assert!(
                Configuration::parse(&format!("[memory]\npool_ram = '{invalid}'")).is_err(),
                "pool_ram={invalid}"
            );
        }
    }

    #[test]
    fn kv_cache_extend_configuration_and_flag_precedence() {
        let args = ["flare", "run", "model.safetensors"];
        let (_, empty) = configured("", &args, &[]);
        assert_eq!(empty.kv_cache_extend, None);

        let text = "[memory]\nkv_cache_extend = 'auto'\n";
        let (_, from_cfg) = configured(text, &args, &[]);
        assert_eq!(from_cfg.kv_cache_extend, Some(KvCacheExtend::Auto));

        let (_, overridden) = configured(
            text,
            &[
                "flare",
                "run",
                "model.safetensors",
                "--kv-cache-extend",
                "2M",
            ],
            &[],
        );
        assert_eq!(
            overridden.kv_cache_extend,
            Some("2M".parse::<KvCacheExtend>().unwrap())
        );

        let (_, blank) = configured("[memory]\nkv_cache_extend = '  '\n", &args, &[]);
        assert_eq!(blank.kv_cache_extend, None);

        for invalid in ["0", "0M", "-1M", "1.5M", "2G", "disk"] {
            assert!(
                Configuration::parse(&format!("[memory]\nkv_cache_extend = '{invalid}'")).is_err(),
                "kv_cache_extend={invalid}"
            );
        }
    }

    #[test]
    fn orbit_run_inherits_memory_reserve_unless_explicit_limit_is_set() {
        let home = Path::new("/home/test-user");
        let configured = Configuration::parse("[memory]\nreserve = '12 GiB'\n").unwrap();

        let parse_orbit_run =
            |args: &[&str], cfg: &Configuration| -> (cli::OrbitRun, Vec<String>) {
                let matches = cli::Cli::command().try_get_matches_from(args).unwrap();
                let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap();
                cfg.apply(&mut parsed, &matches, home).unwrap();
                let cli::Command::Orbit(orbit) = parsed.command else {
                    panic!("expected orbit command");
                };
                let cli::OrbitCommand::Run(run) = orbit.command else {
                    panic!("expected orbit run");
                };
                let run_matches = matches
                    .subcommand_matches("orbit")
                    .unwrap()
                    .subcommand_matches("run")
                    .unwrap();
                let options = run.rank_options(run_matches);
                (*run, options)
            };

        // Omitted --memory-limit inherits [memory] reserve into config_memory_limit, keeping it
        // out of rank_options so persistent groups never freeze the config default.
        let (inherited, options) =
            parse_orbit_run(&["flare", "orbit", "run", "model.safetensors"], &configured);
        assert_eq!(inherited.serving.memory_limit, None);
        assert_eq!(
            inherited.config_memory_limit,
            Some(MemoryLimit::Reserve(12 << 30))
        );
        assert!(
            !options.iter().any(|arg| arg.starts_with("--memory-limit")),
            "{options:?}"
        );

        // Explicit --memory-limit takes precedence over [memory] reserve and enters rank_options.
        let (explicit_fraction, options) = parse_orbit_run(
            &[
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--memory-limit=0.8",
            ],
            &configured,
        );
        assert_eq!(
            explicit_fraction.serving.memory_limit,
            Some(MemoryLimit::Fraction(0.8))
        );
        assert_eq!(explicit_fraction.config_memory_limit, None);
        assert!(
            options
                .iter()
                .any(|arg| arg == &format!("--memory-limit={}", MemoryLimit::Fraction(0.8))),
            "{options:?}"
        );

        let (explicit_reserve, options) = parse_orbit_run(
            &[
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--memory-limit=-4G",
            ],
            &configured,
        );
        assert_eq!(
            explicit_reserve.serving.memory_limit,
            Some(MemoryLimit::Reserve(4 << 30))
        );
        assert_eq!(explicit_reserve.config_memory_limit, None);
        assert!(
            options
                .iter()
                .any(|arg| arg == &format!("--memory-limit={}", MemoryLimit::Reserve(4 << 30))),
            "{options:?}"
        );

        // Unset config leaves both memory_limit and config_memory_limit None.
        let empty = Configuration::default();
        let (unset, options) =
            parse_orbit_run(&["flare", "orbit", "run", "model.safetensors"], &empty);
        assert_eq!(unset.serving.memory_limit, None);
        assert_eq!(unset.config_memory_limit, None);
        assert!(
            !options.iter().any(|arg| arg.starts_with("--memory-limit")),
            "{options:?}"
        );

        // Invalid [memory] reserve is rejected when loading configuration.
        let err = Configuration::parse("[memory]\nreserve = 'not-a-size'\n")
            .err()
            .expect("invalid memory.reserve should fail");
        assert!(err.to_string().contains("memory.reserve"), "{err}");
    }

    #[test]
    fn prefix_cache_background_batch_bytes_loads_from_config_and_cli_overrides() {
        let (_, run) = configured(
            "[prefix_cache]\nbackground_batch_bytes = \"16M\"\n",
            &["flare", "run", "model"],
            &["recipe"],
        );
        assert_eq!(run.prefix_cache_background_batch_bytes, Some(16 << 20));

        let (_, run_cli) = configured(
            "[prefix_cache]\nbackground_batch_bytes = \"16M\"\n",
            &[
                "flare",
                "run",
                "model",
                "--prefix-cache-background-batch-bytes",
                "8M",
            ],
            &["recipe"],
        );
        assert_eq!(run_cli.prefix_cache_background_batch_bytes, Some(8 << 20));
    }
}
