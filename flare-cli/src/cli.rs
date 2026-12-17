/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use flare_helios::execution::roce_fabric::{Selection, Shape};
use std::{
    net::{IpAddr, SocketAddr},
    num::NonZeroUsize,
    path::PathBuf,
};

use clap::{Args, Parser, Subcommand, builder::PossibleValuesParser, builder::TypedValueParser};
use flare_helios::{
    engram::Storage,
    offload::{
        KvCompression, PoolOptions, PrefixCacheOffload, parse_drain_on_shutdown, parse_max_age,
        parse_pool_address, parse_size,
    },
    runtime_core::{KvCacheExtend, KvCacheLimit, LoadOptions, MemoryLimit, PoolMemoryLimit},
};

/// The serving option that routes every peer over subnets every rank holds.
pub const ROCE_SWITCH_ONLY: &str = "--roce-switch-only";

#[derive(Debug, Parser)]
#[command(
    name = "flare",
    version,
    about = "Serve prepared models on NVIDIA GPUs"
)]
pub struct Cli {
    /// Configuration file [default: ~/.config/flare/config.toml].
    #[arg(long, value_name = "PATH", global = true)]
    pub config: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Serve a local core or download a prepared core from Hugging Face.
    Run(Box<Run>),
    /// Download a prepared core from the hardware's Hugging Face revision.
    Download(Download),
    /// Summarize a core's metadata, with optional memory, graph, and frontend details.
    Inspect(Inspect),
    /// Check Linux host readiness for PCIe and DGX Spark tensor-parallel serving.
    Doctor(Doctor),
    #[command(hide = true)]
    HardwareRevision {
        #[arg(value_parser = clap::value_parser!(i32).range(1..))]
        gpu_count: i32,
    },
    #[command(hide = true)]
    DeviceCapabilities {
        #[arg(value_parser = clap::value_parser!(i32).range(0..))]
        ordinals: Vec<i32>,
    },
    /// Run this host's agent, which pairs with controllers and supervises serving ranks.
    Agent(AgentArgs),
    /// Control an orbit of agents from this machine.
    Orbit(OrbitArgs),
    #[cfg(unix)]
    #[command(hide = true)]
    CheckpointTransport {
        #[arg(long)]
        socket: PathBuf,
    },
    /// Manage remembered publisher trust.
    Trust {
        #[command(subcommand)]
        command: TrustCommand,
    },
    /// List, inspect, and manage locally prepared models.
    Models(CacheArgs),
    /// Monitor live Parallax expert-movement and persistent-worker telemetry.
    #[command(alias = "worker")]
    Parallax(ParallaxArgs),
}

#[derive(Debug, Args)]
pub struct ParallaxArgs {
    /// Serving base URL to poll.
    #[arg(long, value_name = "URL", default_value = "http://127.0.0.1:8000")]
    pub url: String,

    /// Polling interval in milliseconds (100..=10000).
    #[arg(
        long,
        value_name = "MS",
        default_value_t = 500,
        value_parser = clap::value_parser!(u64).range(100..=10_000)
    )]
    pub interval_ms: u64,

    /// Print one JSON telemetry snapshot to stdout instead of opening the live dashboard.
    #[arg(long, conflicts_with = "plain")]
    pub json: bool,

    /// Print one plain-text telemetry summary instead of opening the live dashboard.
    #[arg(long)]
    pub plain: bool,
}

#[derive(Debug, Args)]
pub struct CacheArgs {
    #[command(subcommand)]
    pub command: CacheCommand,

    /// Model storage directory [default: paths.core_cache, else ~/.cache/flare/cores].
    #[arg(aliases = ["model-cache", "package-cache"],
        long,
        value_name = "PATH",
        global = true,
        help_heading = "Model storage"
    )]
    pub core_cache: Option<PathBuf>,

    /// Disable terminal styling.
    #[arg(long, global = true)]
    pub plain: bool,
}

#[derive(Debug, Subcommand)]
pub enum CacheCommand {
    /// List local models, versions, and storage usage.
    List(CacheList),
    /// Show details for a local model, version, or core.
    Inspect(Inspect),
    /// Download a prepared model from Hugging Face.
    Download(Download),
    /// Inspect Hugging Face download transport data.
    Downloads(CacheDownloads),
    /// Choose the default version of a model.
    Select(CacheSpec),
    /// Remove a local model version.
    Remove(CacheRemove),
    /// Free unused model storage.
    Gc(CacheGc),
}

#[derive(Debug, Args)]
pub struct CacheList {
    /// Model to list; all local models when omitted.
    #[arg(value_name = "MODEL")]
    pub model: Option<String>,

    /// Print the listing as JSON.
    #[arg(long)]
    pub json: bool,

    /// List the cache without checking Hugging Face for revision dates or updates.
    #[arg(long)]
    pub offline: bool,
}

#[derive(Debug, Args)]
pub struct CacheSpec {
    /// Model and version, as MODEL@VERSION.
    #[arg(value_name = "MODEL@VERSION")]
    pub spec: String,
}

#[derive(Debug, Args)]
pub struct CacheRemove {
    /// Model and version, as MODEL@VERSION.
    #[arg(value_name = "MODEL@VERSION")]
    pub spec: String,

    /// Allow removing the model's default version.
    #[arg(long)]
    pub clear_default: bool,
}

#[derive(Debug, Args)]
pub struct CacheDownloads {
    /// Download cache parent [default: the model storage directory].
    #[arg(long, value_name = "PATH", help_heading = "Download cache")]
    pub cache_dir: Option<PathBuf>,

    /// Print the inspection as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct CacheGc {
    /// Remove non-latest model versions per build before collecting unused storage.
    #[arg(long)]
    pub prune: bool,

    /// Print the cleanup results as JSON.
    #[arg(long)]
    pub json: bool,

    /// Reclaim unused Hugging Face download transport data.
    #[arg(long, help_heading = "Download cache")]
    pub downloads: bool,

    /// Download cache parent; requires --downloads [default: the model storage directory].
    #[arg(
        long,
        value_name = "PATH",
        requires = "downloads",
        help_heading = "Download cache"
    )]
    pub cache_dir: Option<PathBuf>,
}

#[derive(Debug, Args, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct HubOptions {
    /// Hub revision; uses the model origin when cached, otherwise detects the GPU's platform.
    #[arg(long, value_name = "REVISION", help_heading = "Download options")]
    pub revision: Option<String>,

    /// Core filename; required when the revision contains several .safetensors files.
    #[arg(long, value_name = "FILE", help_heading = "Download options")]
    pub filename: Option<String>,

    /// Parent directory for the shared Hugging Face download transport cache
    /// [default: the model storage directory]. Source checkpoint and
    /// publisher-profile caches are configured separately.
    #[arg(long, value_name = "PATH", help_heading = "Download options")]
    pub cache_dir: Option<PathBuf>,

    /// Hugging Face access token file [default: HF_TOKEN, else ~/.cache/huggingface/token].
    #[arg(long, value_name = "PATH", help_heading = "Download options")]
    pub token_file: Option<PathBuf>,

    /// Resolve prepared cores only from the Flare model cache, without contacting Hugging Face.
    #[arg(long, help_heading = "Download options")]
    pub offline: bool,

    /// Tensor-parallel sizes to prepare, as N[,N...]; defaults to the requested GPU count,
    /// or the core's sole deployment when neither is given.
    #[arg(
        long,
        value_name = "N[,N...]",
        value_delimiter = ',',
        help_heading = "Download options"
    )]
    pub tensor_parallel: Vec<u32>,

    /// Fetch only this rank's payload closure for a single --tensor-parallel deployment.
    /// Parsed by `Download` so flattening `HubOptions` into `Run` does not collide with
    /// `Run::rank`.
    #[arg(skip)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,

    /// Prepared-model cache root [default: paths.core_cache, else ~/.cache/flare/cores].
    #[arg(aliases = ["model-cache", "package-cache"], long, value_name = "PATH", help_heading = "Download options")]
    #[serde(alias = "model_cache", alias = "package_cache")]
    pub core_cache: Option<PathBuf>,

    /// Host-local Hugging Face cache that acquisition may reuse prepared-core
    /// files from. Resolved from this process's configuration; never a flag and
    /// never part of an Orbit request, because it is local to the acquiring host.
    #[arg(skip)]
    #[serde(skip)]
    pub hub_cache: Option<PathBuf>,
}

impl From<&HubOptions> for flare::options::HubOptions {
    fn from(options: &HubOptions) -> Self {
        Self {
            revision: options.revision.clone(),
            filename: options.filename.clone(),
            cache_dir: options.cache_dir.clone(),
            token_file: options.token_file.clone(),
            offline: options.offline.clone(),
            tensor_parallel: options.tensor_parallel.clone(),
            rank: options.rank,
            core_cache: options.core_cache.clone(),
            hub_cache: options.hub_cache.clone(),
        }
    }
}

#[derive(Debug, Args)]
pub struct Inspect {
    /// Local core path or MODEL[@VERSION]; omitting the version selects the model's default.
    #[arg(value_name = "CORE|MODEL[@VERSION]")]
    pub core: PathBuf,

    /// Model storage directory [default: paths.core_cache, else ~/.cache/flare/cores].
    #[arg(aliases = ["model-cache", "package-cache"], long, value_name = "PATH", help_heading = "Model storage")]
    pub core_cache: Option<PathBuf>,

    /// Print the selected sections as JSON.
    #[arg(long)]
    pub json: bool,

    /// Disable terminal styling.
    #[arg(long, conflicts_with = "json")]
    pub plain: bool,

    /// Include allocation addresses, reservations, and execution buffer views.
    #[arg(long)]
    pub memory_map: bool,

    /// Include graph capacities, timings, and node counts for every selected rank.
    #[arg(long)]
    pub graphs: bool,

    /// Include tokenizer, parser, vision, asset, and auxiliary table details.
    #[arg(long)]
    pub frontend: bool,

    /// Include every detail section and the complete serving contract.
    #[arg(long)]
    pub all: bool,

    /// Read only primary-file metadata without checking signatures or opening companions.
    #[arg(long, conflicts_with_all = ["publisher_keys", "trust_store"])]
    pub unverified: bool,

    /// Verify only this rank of a multi-host core whose copy holds that rank's bytes alone.
    #[arg(long, value_name = "N")]
    pub rank: Option<usize>,

    /// Select a deployment by tensor-parallel size for a multi-deployment payload core.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub tensor_parallel: Option<u32>,

    /// Select a specific deployment ID from a multi-deployment payload core.
    #[arg(long, value_name = "ID", value_parser = deployment_id)]
    pub deployment: Option<String>,

    /// Additional publisher verification profiles (JSON).
    /// Development cores default to ~/.config/flare/development-publisher.json.
    #[arg(long, value_name = "PATH", action = clap::ArgAction::Append)]
    pub publisher_keys: Vec<PathBuf>,

    /// Persistent trust file whose remembered keys also verify [default: ~/.config/flare/trust.toml].
    #[arg(long, value_name = "PATH")]
    pub trust_store: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct Doctor {
    /// GPUs to check, relative to CUDA_VISIBLE_DEVICES when set [default: all visible GPUs].
    #[arg(long, value_name = "N[,N...]", value_delimiter = ',', action = clap::ArgAction::Set,
        value_parser = clap::value_parser!(i32).range(0..))]
    pub gpus: Vec<i32>,

    /// Print the diagnostic report as JSON.
    #[arg(long)]
    pub json: bool,

    /// Disable terminal styling.
    #[arg(long, conflicts_with = "json")]
    pub plain: bool,
}

#[derive(Debug)]
pub struct Download {
    /// Hugging Face repository containing prepared Flare cores, optionally ORG/NAME@REVISION.
    pub repository: String,

    /// GPUs used to detect the hardware revision (first visible GPU when omitted) and default
    /// tensor-parallel size; unnecessary with --revision.
    pub gpus: Vec<i32>,

    /// Additional publisher verification profiles (JSON); repeatable.
    /// Interactive acquisition can review and import a profile from the repository.
    pub publisher_keys: Vec<PathBuf>,

    /// Persistent trust file whose remembered keys also verify.
    pub trust_store: Option<PathBuf>,

    pub hub: HubOptions,
}

#[derive(Debug, Args)]
#[command(args_override_self = true)]
struct DownloadCli {
    /// Hugging Face repository containing prepared Flare cores, optionally ORG/NAME@REVISION.
    #[arg(value_name = "REPOSITORY")]
    repository: String,

    /// GPUs used to detect the hardware revision (first visible GPU when omitted) and default
    /// tensor-parallel size; unnecessary with --revision.
    #[arg(long, value_name = "N[,N...]", value_delimiter = ',', action = clap::ArgAction::Set,
        value_parser = clap::value_parser!(i32).range(0..))]
    gpus: Vec<i32>,

    /// Additional publisher verification profiles (JSON); repeatable.
    /// Interactive acquisition can review and import a profile from the repository.
    #[arg(long, value_name = "PATH", action = clap::ArgAction::Append)]
    publisher_keys: Vec<PathBuf>,

    /// Persistent trust file whose remembered keys also verify.
    #[arg(long, value_name = "PATH")]
    trust_store: Option<PathBuf>,

    /// Fetch only this rank's payload closure for a single --tensor-parallel deployment.
    #[arg(long, value_name = "N", help_heading = "Download options")]
    rank: Option<u32>,

    #[command(flatten)]
    hub: HubOptions,
}

impl From<DownloadCli> for Download {
    fn from(mut parsed: DownloadCli) -> Self {
        parsed.hub.rank = parsed.rank;
        Self {
            repository: parsed.repository,
            gpus: parsed.gpus,
            publisher_keys: parsed.publisher_keys,
            trust_store: parsed.trust_store,
            hub: parsed.hub,
        }
    }
}

impl clap::FromArgMatches for Download {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        DownloadCli::from_arg_matches(matches).map(Self::from)
    }

    fn from_arg_matches_mut(matches: &mut clap::ArgMatches) -> Result<Self, clap::Error> {
        DownloadCli::from_arg_matches_mut(matches).map(Self::from)
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        let mut parsed = DownloadCli {
            repository: std::mem::take(&mut self.repository),
            gpus: std::mem::take(&mut self.gpus),
            publisher_keys: std::mem::take(&mut self.publisher_keys),
            trust_store: self.trust_store.take(),
            rank: self.hub.rank,
            hub: std::mem::take(&mut self.hub),
        };
        let result = parsed.update_from_arg_matches(matches);
        *self = Self::from(parsed);
        result
    }

    fn update_from_arg_matches_mut(
        &mut self,
        matches: &mut clap::ArgMatches,
    ) -> Result<(), clap::Error> {
        let mut parsed = DownloadCli {
            repository: std::mem::take(&mut self.repository),
            gpus: std::mem::take(&mut self.gpus),
            publisher_keys: std::mem::take(&mut self.publisher_keys),
            trust_store: self.trust_store.take(),
            rank: self.hub.rank,
            hub: std::mem::take(&mut self.hub),
        };
        let result = parsed.update_from_arg_matches_mut(matches);
        *self = Self::from(parsed);
        result
    }
}

impl clap::Args for Download {
    fn group_id() -> Option<clap::Id> {
        <DownloadCli as clap::Args>::group_id()
    }

    fn augment_args(cmd: clap::Command) -> clap::Command {
        <DownloadCli as clap::Args>::augment_args(cmd)
    }

    fn augment_args_for_update(cmd: clap::Command) -> clap::Command {
        <DownloadCli as clap::Args>::augment_args_for_update(cmd)
    }
}

#[derive(Debug, Args)]
pub struct AgentArgs {
    #[command(subcommand)]
    pub command: Option<AgentCommand>,

    /// Address and port to listen on.
    #[arg(long, value_name = "IP:PORT", default_value = "0.0.0.0:29900")]
    pub listen: String,

    /// Prepared-model cache root shared by staged and served cores.
    #[arg(long, alias = "model-cache", alias = "package-cache", value_name = "PATH")]
    pub core_cache: Option<PathBuf>,

    /// Do not advertise this agent over mDNS (`_flare-agent._tcp.local.`).
    #[arg(long)]
    pub no_mdns: bool,
}

#[derive(Debug, Subcommand)]
pub enum AgentCommand {
    /// Pair this machine with resident agents for --hosts or Orbit launches.
    Pair {
        #[arg(required = true, value_name = "HOST")]
        hosts: Vec<String>,
        #[arg(long, value_name = "CODE")]
        code: Option<String>,
        #[arg(long, value_name = "PATH")]
        agents_file: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        controller_key: Option<PathBuf>,
    },
    /// Install and restart this host's agent service, and prepare controller pairing.
    Install {
        /// One-time code a controller presents to pair.
        #[arg(long, value_name = "CODE")]
        join_code: Option<String>,
        /// Pair the first controller that connects, without a code.
        #[arg(long)]
        accept_first: bool,
        /// Address and port the installed agent listens on.
        #[arg(long, value_name = "IP:PORT", default_value = "0.0.0.0:29900")]
        listen: String,
        /// Prepared-model cache root passed to the installed agent service.
        #[arg(long, alias = "model-cache", alias = "package-cache", value_name = "PATH")]
        core_cache: Option<PathBuf>,
        /// Pass --no-mdns to the installed agent service.
        #[arg(long)]
        no_mdns: bool,
    },
    /// Remove this host's authorized controllers and pairing codes; keep its key and cache.
    Reset,
}

#[derive(Debug, Args)]
pub struct OrbitArgs {
    #[command(subcommand)]
    pub command: OrbitCommand,

    /// The orbit file listing clusters and nodes [default: ~/.config/flare/orbit.toml].
    #[arg(long, value_name = "PATH", global = true)]
    pub orbit_file: Option<PathBuf>,

    /// This controller's private key [default: ~/.config/flare/orbit/controller.key].
    #[arg(long, value_name = "PATH", global = true)]
    pub key_file: Option<PathBuf>,
}

/// Default browse duration (seconds) for `flare orbit discover` and mDNS-assisted `pair`.
pub const DEFAULT_DISCOVER_SECONDS: u64 = 3;
/// Default rendezvous TCP port used by `flare orbit prepare`.
pub const DEFAULT_PREPARE_RENDEZVOUS_PORT: u16 = 29600;

#[derive(Debug, Subcommand)]
pub enum OrbitCommand {
    /// Pair this controller with the agents on HOSTS.
    Pair {
        #[arg(required = true, value_name = "HOST")]
        hosts: Vec<String>,
        /// The join code shown when the agent was installed.
        #[arg(long, value_name = "CODE")]
        code: Option<String>,
    },
    /// Manage the controllers a paired agent trusts.
    Controllers {
        #[command(subcommand)]
        command: ControllersCommand,
    },
    /// Show each node's capacity, groups, and core cache.
    Status {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
    },
    /// Launch a core across nodes or start a saved group.
    Run(Box<OrbitRun>),
    /// Show the live metrics dashboard for every group and GPU on the cluster's nodes.
    Dashboard {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
    },
    /// List saved groups and retained runs on the cluster's nodes.
    Ls {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
    },
    /// Follow retained and live rank output; Ctrl-C detaches without stopping ranks.
    Attach {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// Only the group with this name or identifier.
        #[arg(value_name = "GROUP")]
        group: Option<String>,
    },
    /// Stop running groups.
    Stop {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// Only the group with this name or identifier.
        #[arg(value_name = "GROUP")]
        group: Option<String>,
    },
    /// Put running groups to sleep and release GPU physical memory without terminating processes.
    Sleep {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// Sleep level: 1 backs up weights to host RAM; 2 drops weights and reloads from core files on wake.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
        level: u8,
        /// Seconds to wait for in-flight requests to drain before aborting sleep.
        #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=3600))]
        timeout: u64,
        /// Only the group with this name or identifier.
        #[arg(value_name = "GROUP")]
        group: Option<String>,
    },
    /// Wake sleeping groups, remapping GPU physical memory and resuming admission.
    Wake {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// Only the group with this name or identifier.
        #[arg(value_name = "GROUP")]
        group: Option<String>,
    },
    /// Remove a stopped group's saved definition and retained run history.
    Rm {
        /// Group name or exact launch identifier; a launch identifier keeps its saved definition.
        group: String,
    },
    /// Remove a node from the orbit file.
    Forget {
        #[arg(value_name = "NODE")]
        node: String,
    },
    /// Stage core data on nodes without starting ranks.
    Push(Box<OrbitPush>),
    /// List what every node's core cache holds.
    #[command(alias = "packages")]
    Cores {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
    },
    /// Browse the local network for advertised Orbit agents (`_flare-agent._tcp.local.`).
    Discover {
        /// Browse duration in seconds [default: 3].
        #[arg(long, value_name = "SECONDS", default_value_t = DEFAULT_DISCOVER_SECONDS)]
        timeout: u64,
    },
    /// Plan and exercise RoCE rails across a cluster, optionally proposing a ring order.
    Check {
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// Plan a physical ring and propose a neighbor-linked node order.
        #[arg(long, group = "check_topology", conflicts_with = "roce_chain")]
        roce_ring: bool,
        /// Plan a physical chain in listed cluster order.
        #[arg(long, group = "check_topology", conflicts_with = "roce_ring")]
        roce_chain: bool,
        /// Check CPU proxy routes instead of the default hardware hairpin routes.
        #[arg(long, requires = "check_topology")]
        roce_proxy: bool,
        /// Restrict planned rails to subnets every rank holds (switch-only).
        #[arg(long)]
        roce_switch_only: bool,
        /// Store the proposed `--roce-ring` node order back into the cluster definition.
        #[arg(long, requires = "roce_ring")]
        write: bool,
    },
    /// Run `ignition export` on rank zero and `ignition join` on peer nodes through agents.
    Prepare {
        /// Recipe alias, repository id, or checkpoint directory passed to `ignition export`.
        #[arg(value_name = "RECIPE")]
        recipe: String,
        #[arg(long, value_name = "NAME")]
        cluster: Option<String>,
        /// GPU index used on each preparation host (passed as `--gpus` on rank 0, `--gpu` on peers).
        #[arg(long, value_name = "INDEX")]
        gpu: Option<u32>,
        /// Rendezvous TCP port bound on rank zero for multi-node preparation [default: 29600].
        #[arg(long, value_name = "PORT", default_value_t = DEFAULT_PREPARE_RENDEZVOUS_PORT)]
        rendezvous_port: u16,
        /// Additional options forwarded verbatim to `ignition export` on rank zero.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, value_name = "EXPORT_OPTION")]
        export_options: Vec<String>,
    },
    /// Reconcile saved `[[group]]` definitions in the orbit file against running agent groups.
    Apply {
        /// Print the stop/start/placement plan without modifying any running groups.
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Debug, Args)]
pub struct OrbitPush {
    /// A local core path or NODE:/absolute/path on a node.
    #[arg(value_name = "CORE")]
    pub core: String,

    /// Target nodes: one per rank in rank order, or any number to receive the complete core.
    #[arg(
        long,
        value_name = "NODE[,NODE...]",
        value_delimiter = ',',
        required = true
    )]
    pub to: Vec<String>,

    /// Stage only this rank's payload slice on each target node (rank 0 stages the complete core).
    #[arg(long, value_name = "RANK", conflicts_with_all = ["roce_ring", "roce_chain"])]
    pub rank: Option<usize>,

    /// Stream core data through fabric interfaces in the target nodes' ring order.
    #[arg(long, group = "roce_topology")]
    pub roce_ring: bool,

    /// Stream core data through fabric interfaces along the target nodes' chain order.
    #[arg(long, group = "roce_topology", conflicts_with = "roce_ring")]
    pub roce_chain: bool,

    /// Use host CPU proxy relaying instead of NIC hardware hairpin (requires --roce-ring or --roce-chain).
    #[arg(long, requires = "roce_topology")]
    pub roce_proxy: bool,

    /// Parallel TCP streams per destination file over the fabric [default: 8].
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=64))]
    pub transfer_streams: Option<u8>,

    #[command(flatten)]
    pub serving: ServingOptions,
}

impl OrbitPush {
    /// What core verification and publisher acceptance need, as `flare run` takes them.
    pub fn run_args(&self) -> Run {
        Run {
            core: Some(PathBuf::from(&self.core)),
            host: "127.0.0.1".parse().unwrap(),
            port: 8000,
            served_model_name: None,
            no_advertise: false,
            roce_ring: self.roce_ring,
            roce_chain: self.roce_chain,
            roce_proxy: self.roce_proxy,
            roce_hairpin: false,
            rendezvous: None,
            rank: None,
            hosts: Vec::new(),
            agents_file: None,
            controller_key: None,
            transfer_streams: self.transfer_streams,
            stage_only: false,
            plan_memory: false,
            plan_free_memory: Vec::new(),
            prestaged: false,
            api_key_file: None,
            video_dir: None,
            audio_voices_dir: None,
            scheduler_policy: "balanced".into(),
            scheduler_terminal_value: None,
            scheduler_terminal_age_price: None,
            scheduler_checkpoint_extra_work_fraction: None,
            sleep_on_idle: None,
            sleep_on_idle_level: None,
            wake_on_request: false,
            no_wake_on_request: false,
            bypass_performance_check: false,
            scheduler: SchedulerOptions::default(),
            serving: self.serving.clone(),
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum ControllersCommand {
    /// Authorize another controller on every paired node.
    Add {
        name: String,
        /// The controller's public key, in hex.
        key: String,
    },
    /// Revoke a controller on every paired node.
    Remove {
        /// The controller's public key, in hex.
        key: String,
    },
}

#[derive(Debug, Args)]
#[command(args_override_self = true)]
pub struct OrbitRun {
    /// A Hugging Face repository, local core path, or NODE:/absolute/path; omitted when --name names a
    /// [[group]] of the orbit file, which supplies it.
    #[arg(value_name = "CORE")]
    pub core: Option<String>,

    /// Cluster whose nodes serve the ranks in order; without it placement chooses from every
    /// node of the orbit.
    #[arg(long, value_name = "NAME")]
    pub cluster: Option<String>,

    /// The group's name, used by attach, stop and ls [default: the cluster's name, or the
    /// core's file name].
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,

    /// Save this named group's launch configuration for reuse after stopping or rebooting.
    #[arg(long, requires = "name")]
    pub persistent: bool,

    /// Candidate nodes in rank order, instead of a cluster or the whole orbit.
    #[arg(long, value_name = "NODE[,NODE...]", value_delimiter = ',')]
    pub nodes: Vec<String>,

    /// Verify core metadata and print placement without starting ranks or saving a group.
    #[arg(long)]
    pub dry_run: bool,

    /// Return once rank processes start; the HTTP server may still be loading the model.
    #[arg(long)]
    pub detach: bool,

    /// Upload this Flare executable [default: saved override or each node's installed Flare].
    #[arg(long, value_name = "PATH")]
    pub executable: Option<PathBuf>,

    /// Experimental hardware-hairpin ring in rank order: hosts cabled in a ring with ConnectX-7
    /// NIC-level hardware hairpin (`skip_sw` `in_hw`); all ranks open direct RoCE QPs without CPU
    /// proxy relaying. Combine with --roce-proxy for host CPU proxy relaying instead.
    #[arg(long, help_heading = "Multi-host options")]
    pub roce_ring: bool,

    /// Parallel TCP streams per destination file over the fabric [default: saved group or 8].
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=64), help_heading = "Multi-host options")]
    pub transfer_streams: Option<u8>,

    /// Experimental hardware-hairpin chain in rank order: hosts cabled as an open chain with no
    /// link between the first and last rank; intermediate ConnectX-7 NICs hairpin non-neighbor
    /// RoCEv2 packets in hardware. Combine with --roce-proxy for host CPU proxy relaying instead.
    #[arg(
        long,
        conflicts_with = "roce_ring",
        help_heading = "Multi-host options"
    )]
    pub roce_chain: bool,

    /// Use host CPU proxy relaying for --roce-ring or --roce-chain instead of ConnectX-7 NIC
    /// hardware hairpin (connects neighbor RoCE QPs only; also emulates a ring/chain on a switch).
    #[arg(long, help_heading = "Multi-host options")]
    pub roce_proxy: bool,

    /// Select hardware hairpinning for the explicit or saved ring or chain.
    #[arg(long, conflicts_with = "roce_proxy", help_heading = "Multi-host options")]
    pub roce_hairpin: bool,

    /// IP address for rank zero's HTTP server [default: saved group or 127.0.0.1].
    #[arg(long, value_name = "ADDR", help_heading = "Serving options")]
    pub host: Option<IpAddr>,

    /// Port for rank zero's HTTP server [default: saved group or 8000].
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    pub port: Option<u16>,

    /// Replace the core's serving alias; the canonical model ID remains accepted.
    #[arg(long, value_name = "ALIAS", value_parser = served_model_name, help_heading = "Serving options")]
    pub served_model_name: Option<String>,

    /// Do not advertise rank zero's HTTP server over mDNS; a non-loopback --host is
    /// advertised unless rank zero's server.advertise is false.
    #[arg(long, help_heading = "Serving options")]
    pub no_advertise: bool,

    /// Favor throughput or output cadence, or bound first-token waits [default: saved group or balanced].
    #[arg(long, value_name = "MODE",
        value_parser = ["balanced", "throughput", "interactive"], help_heading = "Serving options")]
    pub scheduler_policy: Option<String>,

    /// Value per terminal retirement in prompt-token units [default: 256].
    #[arg(long, value_name = "VALUE", value_parser = scheduler_coefficient, help_heading = "Serving options")]
    pub scheduler_terminal_value: Option<f64>,

    /// Terminal waiting cost in value/ms², independent of output cadence [default: 1].
    #[arg(long, value_name = "PRICE", value_parser = scheduler_coefficient, help_heading = "Serving options")]
    pub scheduler_terminal_age_price: Option<f64>,

    /// Extra checkpoint work as a fraction of prefill work [default: 0.05; 0 disables extras].
    /// Terminal checkpoints also earn allowance from completed decode work.
    #[arg(long, value_name = "FRACTION", value_parser = checkpoint_extra_work_fraction, help_heading = "Serving options")]
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,

    /// Put the server to sleep automatically after this whole-second idle duration (e.g. 5m, 300s, off) [default: server.sleep_on_idle, else off].
    #[arg(long, value_name = "DURATION|off", value_parser = flare_helios::execution::parse_sleep_on_idle, help_heading = "Serving options")]
    pub sleep_on_idle: Option<std::time::Duration>,

    /// Sleep level used by --sleep-on-idle: 1, 2, or auto [default: server.sleep_on_idle_level, else auto].
    #[arg(long, value_name = "1|2|auto", help_heading = "Serving options")]
    pub sleep_on_idle_level: Option<flare_helios::execution::IdleSleepLevel>,

    /// Automatically wake a sleeping server when an inference request arrives [default: server.wake_on_request, else false].
    #[arg(long, overrides_with = "no_wake_on_request", help_heading = "Serving options")]
    pub wake_on_request: bool,

    /// Disable automatic wake-on-request, overriding [server] wake_on_request = true.
    #[arg(long, overrides_with = "wake_on_request", help_heading = "Serving options")]
    pub no_wake_on_request: bool,

    /// File on rank zero's node containing the serving API key; overrides its [server].api_key.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    pub api_key_file: Option<PathBuf>,

    #[command(flatten)]
    pub scheduler: SchedulerOptions,

    #[command(flatten)]
    pub serving: ServingOptions,

    /// `[memory] reserve` inherited from host configuration; kept separate from
    /// `serving.memory_limit` so it is never persisted into a group's saved options and
    /// applies at launch only when neither a saved group nor the CLI specifies `--memory-limit`.
    #[arg(skip)]
    pub config_memory_limit: Option<MemoryLimit>,
}

impl OrbitRun {
    /// Serving options every rank loads with. RoCE shape travels in Grant's dedicated fields.
    pub fn rank_options(&self, matches: &clap::ArgMatches) -> Vec<String> {
        let mut options = self.serving.rank_options(Shape::Mesh);
        // Explicit defaults must override saved values, while omitted defaults must not.
        if self.serving.kv_cache_limit == KvCacheLimit::Memory
            && matches.value_source("kv_cache_limit")
                == Some(clap::parser::ValueSource::CommandLine)
        {
            options.extend(["--kv-cache-limit".into(), "memory".into()]);
        }
        options
    }

    /// Options only rank zero's HTTP server takes.
    pub fn rank_zero_options(&self) -> Vec<String> {
        let mut options = Vec::new();
        if let Some(host) = self.host {
            options.extend(["--host".into(), host.to_string()]);
        }
        if let Some(port) = self.port {
            options.extend(["--port".into(), port.to_string()]);
        }
        if let Some(name) = &self.served_model_name {
            options.extend(["--served-model-name".into(), name.clone()]);
        }
        if self.no_advertise {
            options.push("--no-advertise".into());
        }
        if let Some(policy) = &self.scheduler_policy {
            options.extend(["--scheduler-policy".into(), policy.clone()]);
        }
        if let Some(value) = self.scheduler_terminal_value {
            options.extend(["--scheduler-terminal-value".into(), value.to_string()]);
        }
        if let Some(price) = self.scheduler_terminal_age_price {
            options.extend(["--scheduler-terminal-age-price".into(), price.to_string()]);
        }
        if let Some(fraction) = self.scheduler_checkpoint_extra_work_fraction {
            options.extend(["--scheduler-checkpoint-extra-work-fraction".into(), fraction.to_string()]);
        }
        if let Some(path) = &self.api_key_file {
            options.extend(["--api-key-file".into(), path.display().to_string()]);
        }
        if let Some(idle) = self.sleep_on_idle {
            let value = if idle.is_zero() {
                "off".to_owned()
            } else {
                format!("{}s", idle.as_secs())
            };
            options.extend(["--sleep-on-idle".into(), value]);
        }
        if let Some(level) = self.sleep_on_idle_level {
            options.extend(["--sleep-on-idle-level".into(), level.to_string()]);
        }
        if self.wake_on_request {
            options.push("--wake-on-request".into());
        } else if self.no_wake_on_request {
            options.push("--no-wake-on-request".into());
        }
        options.extend(self.scheduler.options());
        options
    }

    /// The equivalent single-host arguments, for publisher trust resolution of the core.
    pub fn run_args(&self) -> Run {
        Run {
            core: Some(PathBuf::from(self.core.as_deref().unwrap_or_default())),
            host: self.host.unwrap_or_else(|| "127.0.0.1".parse().unwrap()),
            port: self.port.unwrap_or(8000),
            served_model_name: self.served_model_name.clone(),
            no_advertise: self.no_advertise,
            roce_ring: self.roce_ring,
            roce_chain: self.roce_chain,
            roce_proxy: self.roce_proxy,
            roce_hairpin: self.roce_hairpin,
            rendezvous: None,
            rank: None,
            hosts: Vec::new(),
            agents_file: None,
            controller_key: None,
            transfer_streams: self.transfer_streams,
            stage_only: false,
            plan_memory: false,
            plan_free_memory: Vec::new(),
            prestaged: false,
            api_key_file: self.api_key_file.clone(),
            video_dir: None,
            audio_voices_dir: None,
            scheduler_policy: self
                .scheduler_policy
                .clone()
                .unwrap_or_else(|| "balanced".into()),
            scheduler_terminal_value: self.scheduler_terminal_value,
            scheduler_terminal_age_price: self.scheduler_terminal_age_price,
            scheduler_checkpoint_extra_work_fraction: self.scheduler_checkpoint_extra_work_fraction,
            sleep_on_idle: self.sleep_on_idle,
            sleep_on_idle_level: self.sleep_on_idle_level,
            wake_on_request: self.wake_on_request,
            no_wake_on_request: self.no_wake_on_request,
            bypass_performance_check: false,
            scheduler: self.scheduler.clone(),
            serving: self.serving.clone(),
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum TrustCommand {
    /// Remove all remembered publisher identities for a signing key.
    Revoke {
        fingerprint: String,
        #[arg(long, value_name = "PATH")]
        trust_store: Option<PathBuf>,
    },
}

#[derive(Clone, Debug, Args)]
#[command(
    args_override_self = true,
    after_help = "Examples:\n  flare run model.safetensors --gpus 0 --host 127.0.0.1 --port 8000\n  flare run model.safetensors --embedding-table-storage ram --mtp-draft-tokens 3\n\nConcurrency and draft limits must fit the core's prepared capacities.\nOmitted options use host configuration, then core defaults."
)]
pub struct Run {
    /// Local core, MODEL[@VERSION], or Hugging Face repository; local models resolve first.
    #[arg(value_name = "CORE", required_unless_present = "rank")]
    pub core: Option<PathBuf>,

    /// IP address for the HTTP server [default: server.host, else 127.0.0.1].
    #[arg(
        long,
        value_name = "ADDR",
        default_value = "127.0.0.1",
        hide_default_value = true,
        help_heading = "Serving options"
    )]
    pub host: IpAddr,

    /// Port for the HTTP server [default: server.port, else 8000].
    #[arg(
        long,
        value_name = "N",
        default_value = "8000",
        hide_default_value = true,
        help_heading = "Serving options"
    )]
    pub port: u16,

    /// Replace the core's serving alias; the canonical model ID remains accepted.
    #[arg(long, value_name = "ALIAS", value_parser = served_model_name, help_heading = "Serving options")]
    pub served_model_name: Option<String>,

    /// Do not advertise the HTTP server over mDNS; a non-loopback --host is advertised
    /// unless server.advertise is false.
    #[arg(long, help_heading = "Serving options")]
    pub no_advertise: bool,

    /// Experimental hardware-hairpin ring in rank order: hosts cabled in a ring with ConnectX-7
    /// NIC-level hardware hairpin (`skip_sw` `in_hw`); all ranks open direct RoCE QPs without CPU
    /// proxy relaying. Combine with --roce-proxy for host CPU proxy relaying instead.
    #[arg(long, group = "roce_topology", help_heading = "Multi-host options")]
    pub roce_ring: bool,

    /// Experimental hardware-hairpin chain in rank order: hosts cabled as an open chain with no
    /// link between the first and last rank; intermediate ConnectX-7 NICs hairpin non-neighbor
    /// RoCEv2 packets in hardware. Combine with --roce-proxy for host CPU proxy relaying instead.
    #[arg(
        long,
        group = "roce_topology",
        conflicts_with = "roce_ring",
        help_heading = "Multi-host options"
    )]
    pub roce_chain: bool,

    /// Use host CPU proxy relaying for --roce-ring or --roce-chain instead of ConnectX-7 NIC
    /// hardware hairpin (connects neighbor RoCE QPs only; also emulates a ring/chain on a switch).
    #[arg(
        long,
        requires = "roce_topology",
        conflicts_with = "roce_hairpin",
        help_heading = "Multi-host options"
    )]
    pub roce_proxy: bool,

    /// Explicitly select ConnectX-7 NIC hardware hairpin for --roce-ring or --roce-chain (the
    /// default when --roce-proxy is omitted; passed by Orbit agents so pre-hairpin executables
    /// reject hardware-hairpin grants rather than silently running CPU relay).
    #[arg(
        long,
        requires = "roce_topology",
        conflicts_with = "roce_proxy",
        help_heading = "Multi-host options"
    )]
    pub roce_hairpin: bool,

    /// Rank zero's rendezvous address: where rank zero listens, or on a peer, where it joins rank zero.
    #[arg(long, value_name = "HOST:PORT", help_heading = "Multi-host options")]
    pub rendezvous: Option<String>,

    /// This host's rank of a multi-host core.
    #[arg(long, value_name = "N", help_heading = "Multi-host options")]
    pub rank: Option<usize>,

    /// Start peer ranks through paired agents, in rank order; rank zero runs locally.
    #[arg(
        long,
        value_name = "HOST[,HOST...]",
        value_delimiter = ',',
        help_heading = "Multi-host options"
    )]
    pub hosts: Vec<String>,

    /// Paired agent registry [default: ~/.config/flare/orbit.toml].
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    pub agents_file: Option<PathBuf>,

    /// Paired controller key [default: ~/.config/flare/orbit/controller.key].
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    pub controller_key: Option<PathBuf>,

    /// Parallel CX7 TCP streams per peer for core distribution [default: 8].
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=64), help_heading = "Multi-host options")]
    pub transfer_streams: Option<u8>,

    /// Distribute and verify rank cores, then exit before GPU initialization.
    #[arg(long, help_heading = "Multi-host options")]
    pub stage_only: bool,

    /// Print the memory plan and KV capacity this configuration would get on the selected GPUs,
    /// then exit without creating a CUDA context, allocating GPU memory, or reading weights.
    #[arg(
        long,
        conflicts_with_all = ["hosts", "rank", "rendezvous", "stage_only"],
        help_heading = "Planning options"
    )]
    pub plan_memory: bool,

    /// Free GPU memory `--plan-memory` assumes before loading: one size for every GPU or one per
    /// selected GPU [default: each GPU's CUDA driver total minus 606 MiB].
    #[arg(
        long,
        value_name = "SIZE[,SIZE...]",
        value_delimiter = ',',
        value_parser = parse_size,
        requires = "plan_memory",
        help_heading = "Planning options"
    )]
    pub plan_free_memory: Vec<u64>,

    /// Use independently acquired, rank-local cores without distributing other ranks' files.
    #[arg(
        long,
        requires_all = ["core", "rank", "rendezvous"],
        conflicts_with = "hosts",
        help_heading = "Multi-host options"
    )]
    pub prestaged: bool,

    /// File containing the serving API key; overrides [server].api_key, including with an empty file.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    pub api_key_file: Option<PathBuf>,

    /// Directory for /v1/videos jobs and completed MP4 files [default: paths.video_dir, else ~/.cache/flare/videos].
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    pub video_dir: Option<PathBuf>,

    /// Directory for /v1/audio/voices uploaded reference audio [default: paths.audio_voices_dir, else ~/.cache/flare/voices].
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    pub audio_voices_dir: Option<PathBuf>,

    /// Favor token throughput or balance it with output cadence; all retain token-service fairness.
    /// Interactive is balanced with a 50 ms first-token target.
    #[arg(long, value_name = "MODE", default_value = "balanced",
        value_parser = ["balanced", "throughput", "interactive"], help_heading = "Serving options")]
    pub scheduler_policy: String,

    /// Value per terminal retirement in prompt-token units [default: 256].
    #[arg(long, value_name = "VALUE", value_parser = scheduler_coefficient, help_heading = "Serving options")]
    pub scheduler_terminal_value: Option<f64>,

    /// Terminal waiting cost in value/ms², independent of output cadence [default: 1].
    #[arg(long, value_name = "PRICE", value_parser = scheduler_coefficient, help_heading = "Serving options")]
    pub scheduler_terminal_age_price: Option<f64>,

    /// Extra checkpoint work as a fraction of prefill work [default: 0.05; 0 disables extras].
    /// Terminal checkpoints also earn allowance from completed decode work.
    #[arg(long, value_name = "FRACTION", value_parser = checkpoint_extra_work_fraction, help_heading = "Serving options")]
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,

    /// Put the server to sleep automatically after this whole-second idle duration (e.g. 5m, 300s, off) [default: server.sleep_on_idle, else off].
    #[arg(long, value_name = "DURATION|off", value_parser = flare_helios::execution::parse_sleep_on_idle, help_heading = "Serving options")]
    pub sleep_on_idle: Option<std::time::Duration>,

    /// Sleep level used by --sleep-on-idle: 1, 2, or auto [default: server.sleep_on_idle_level, else auto].
    #[arg(long, value_name = "1|2|auto", help_heading = "Serving options")]
    pub sleep_on_idle_level: Option<flare_helios::execution::IdleSleepLevel>,

    /// Automatically wake a sleeping server when an inference request arrives [default: server.wake_on_request, else false].
    #[arg(long, overrides_with = "no_wake_on_request", help_heading = "Serving options")]
    pub wake_on_request: bool,

    /// Disable automatic wake-on-request, overriding [server] wake_on_request = true.
    #[arg(long, overrides_with = "wake_on_request", help_heading = "Serving options")]
    pub no_wake_on_request: bool,

    /// Skip Linux PCIe TP>1 host performance checks (NVIDIA driver params and IOMMU) after GPU init.
    #[arg(long, help_heading = "Serving options")]
    pub bypass_performance_check: bool,

    #[command(flatten)]
    pub scheduler: SchedulerOptions,

    #[command(flatten)]
    pub serving: ServingOptions,
}

/// Scheduler utility coefficients and the first-token guard; omitted values keep the policy's.
#[derive(Debug, Args, Clone, Default, PartialEq, serde::Serialize)]
pub struct SchedulerOptions {
    /// Value of one output token in prompt-token units [default: 64].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "VALUE", value_parser = scheduler_positive, help_heading = "Scheduler options")]
    pub scheduler_output_token_value: Option<f64>,

    /// Price of unserved token throughput relative to other requests [default: 16].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "VALUE", value_parser = scheduler_coefficient, help_heading = "Scheduler options")]
    pub scheduler_token_fairness: Option<f64>,

    /// Price of unserved output deliveries [default: 4; throughput: 0].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "VALUE", value_parser = scheduler_coefficient, help_heading = "Scheduler options")]
    pub scheduler_delivery_fairness: Option<f64>,

    /// Waiting cost of a decoding request per ms of output age [default: 0.1; throughput: 0].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "PRICE", value_parser = scheduler_coefficient, help_heading = "Scheduler options")]
    pub scheduler_decode_age_price: Option<f64>,

    /// Time constant of the served-rate estimates in ms [default: 100].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "MS", value_parser = scheduler_positive, help_heading = "Scheduler options")]
    pub scheduler_adaptation_ms: Option<f64>,

    /// Force the next round for a prompt still without output this long after arrival; 0 disables
    /// [default: 0; interactive: 50].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "MS", value_parser = scheduler_coefficient, help_heading = "Scheduler options")]
    pub scheduler_ttft_target_ms: Option<f64>,

    /// Largest prefill chunk a forced round may use; 0 allows the largest prepared [default: 0].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "TOKENS", help_heading = "Scheduler options")]
    pub scheduler_ttft_max_chunk: Option<usize>,

    /// Other rounds allowed between two forced rounds of one prompt [default: 1].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "N", help_heading = "Scheduler options")]
    pub scheduler_ttft_decode_interleave: Option<u32>,

    /// Which overdue prompt forced rounds serve: oldest (arrival order), or shortest (fewest
    /// remaining prefill chunks first; after each forced chunk of another prompt the next forced
    /// round goes to the oldest, so long prompts keep at least every second one) [default: oldest].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "ORDER", value_parser = ["oldest", "shortest"], help_heading = "Scheduler options")]
    pub scheduler_ttft_order: Option<String>,

    /// Absorb a final message segment of at most chunk/16 tokens (64-512) into the preceding
    /// prefill chunk instead of running it as its own prefill graph when the frontend does not
    /// require preserving the interior message anchor (`!preserve_message_anchor`; the prompt-end
    /// checkpoint is still captured) [default: false].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "BOOL", help_heading = "Scheduler options")]
    pub scheduler_prefill_tail_merge: Option<bool>,

    /// Rebalance a penultimate single-request prefill chunk when remaining tokens would leave a
    /// short trailing partial chunk (< min(4096, chunk_size / 4) tokens), splitting across two
    /// balanced page-aligned catalog chunks [default: false].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "BOOL", help_heading = "Scheduler options")]
    pub scheduler_prefill_tail_balance: Option<bool>,

    /// Disable reading and writing the persistent Linux graph duration cache
    /// (`~/.cache/flare/scheduler-costs`), for example during profiling runs.
    #[serde(skip)]
    #[arg(long, help_heading = "Scheduler options")]
    pub no_scheduler_cost_cache: bool,

    /// Run a prefill piece shorter than ROWS tokens together with the pieces after it instead of
    /// as its own prefill graph, when the chunk starts at the request's own checkpoint (an agent
    /// turn's one-token answer end joins its next message). Skipped message checkpoints are never
    /// a linear next turn's resume point; the last message stays whenever the tail merge does not
    /// apply. 0 = off [default: 0].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(long, value_name = "ROWS", help_heading = "Scheduler options")]
    pub scheduler_prefill_merge_min_rows: Option<usize>,
}

impl SchedulerOptions {
    fn entries(&self) -> serde_json::Map<String, serde_json::Value> {
        match serde_json::to_value(self).expect("SchedulerOptions serializes to a JSON object") {
            serde_json::Value::Object(map) => map,
            _ => unreachable!("SchedulerOptions always serializes as a JSON object"),
        }
    }

    /// The equivalent command-line flags, for forwarding to rank zero.
    pub fn options(&self) -> Vec<String> {
        let mut flags = Vec::new();
        for (name, value) in self.entries() {
            flags.push(format!("--{}", name.replace('_', "-")));
            flags.push(
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned),
            );
        }
        if self.no_scheduler_cost_cache {
            flags.push("--no-scheduler-cost-cache".into());
        }
        flags
    }

    /// Writes the given values as `scheduler_*` server configuration keys.
    pub fn configure(&self, config: &mut serde_json::Value) {
        for (name, value) in self.entries() {
            config[name] = value;
        }
    }
}

/// Options that select a core's trust, loading, speculation and caching; every rank of a
/// multi-host core loads with the same values.
#[derive(Debug, Args, Clone)]
pub struct ServingOptions {
    /// Additional publisher verification profiles (JSON); does not grant execution trust.
    /// Development cores default to ~/.config/flare/development-publisher.json.
    /// Interactive acquisition can review and import a profile from the repository.
    #[arg(long, value_name = "PATH", action = clap::ArgAction::Append)]
    pub publisher_keys: Vec<PathBuf>,
    /// Verify stored allocation and table ranges before loading model GPU resources.
    #[arg(long)]
    pub verify_weights: bool,
    /// Permanently accept this exact signing key together with --dangerously-accept-publisher.
    #[arg(
        long,
        requires = "dangerously_accept_publisher",
        value_name = "FINGERPRINT"
    )]
    pub dangerously_approve_key: Option<String>,
    /// Exact Hugging Face publisher namespace acknowledged for unattended first use.
    #[arg(long, requires = "dangerously_approve_key", value_name = "NAMESPACE")]
    pub dangerously_accept_publisher: Option<String>,
    /// Persistent trust file [default: ~/.config/flare/trust.toml].
    #[arg(long, value_name = "PATH")]
    pub trust_store: Option<PathBuf>,

    #[command(flatten)]
    pub hub: HubOptions,

    /// Select one authenticated deployment ID from a multi-deployment payload core.
    #[arg(
        long,
        value_name = "ID",
        value_parser = deployment_id,
        help_heading = "Serving options"
    )]
    pub deployment: Option<String>,

    /// GPUs in rank order, relative to CUDA_VISIBLE_DEVICES when set.
    /// Omitted: the first N visible GPUs, where N is the core's local rank count.
    #[arg(long, value_name = "N[,N...]", value_delimiter = ',', action = clap::ArgAction::Set,
        value_parser = clap::value_parser!(i32).range(0..),
        help_heading = "Serving options")]
    pub gpus: Vec<i32>,

    /// Shared KV capacity: memory, context, concurrency, or a positive token count (e.g. 262144).
    #[arg(
        long,
        default_value = "memory",
        value_name = "MODE|TOKENS",
        help_heading = "Serving options"
    )]
    pub kv_cache_limit: KvCacheLimit,

    /// Online KV cache extension beyond device VRAM via host-backed CUDA VMM: off, auto, ram,
    /// or a target total token capacity (512k, 2M).
    #[arg(long, value_name = "MODE", help_heading = "Serving options")]
    pub kv_cache_extend: Option<KvCacheExtend>,

    /// Per-GPU serving memory: occupied size (30G), free reserve (-30G), or total fraction (0.8).
    /// Omitted: memory.reserve from configuration, then the core serving reserve.
    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "LIMIT",
        help_heading = "Serving options"
    )]
    pub memory_limit: Option<MemoryLimit>,

    /// Per-GPU byte pool budget for runtime-sized device pools: size (12G), zero (0),
    /// free reserve (-8G), or fraction of GPU memory (0.2).
    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "LIMIT",
        help_heading = "Serving options"
    )]
    pub pool_vram: Option<PoolMemoryLimit>,

    /// Per-host pinned RAM pool budget for async extent transfers: size (32G), zero (0),
    /// free reserve (-16G), or fraction of system RAM (0.5).
    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "LIMIT",
        help_heading = "Serving options"
    )]
    pub pool_ram: Option<PoolMemoryLimit>,

    /// Route RoCE rails and fabric transfers only over subnets every rank holds, as on a switch
    /// alone, leaving direct cables between ranks unused.
    #[arg(long, help_heading = "Multi-host options")]
    pub roce_switch_only: bool,

    /// This host's RoCE devices and queue-pair traffic class from `[roce]` in this process's
    /// configuration. Never a flag and never forwarded to peer ranks: device names belong to each
    /// host, and ranks exchange the resulting endpoints instead.
    #[arg(skip)]
    pub roce: Selection,

    /// Maximum simultaneous requests [default: model/default configuration, then core setting].
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    pub max_concurrency: Option<NonZeroUsize>,

    /// Storage for auxiliary embedding tables (PLE/Engram) [default: disk].
    /// `hybrid` retains complete tables in RAM in ascending layer order within
    /// `--embedding-table-cache-size` and serves remaining tables from disk.
    #[arg(long, value_name = "MODE", help_heading = "Serving options",
        value_parser = PossibleValuesParser::new(["disk", "ram", "hybrid"])
            .map(|value| match value.as_str() {
                "disk" => Storage::Disk,
                "ram" => Storage::Ram,
                _ => Storage::Hybrid,
            }))]
    pub embedding_table_storage: Option<Storage>,

    /// Per-host RAM budget for disk-backed embedding rows (and promoted resident tables under
    /// `--embedding-table-storage hybrid`), including index, counters and miss workspace; 0
    /// disables [default: 4GiB on discrete GPUs, 1GiB on unified-memory GPUs].
    #[arg(long, value_name = "SIZE", value_parser = parse_size, help_heading = "Serving options")]
    pub embedding_table_cache_size: Option<u64>,

    /// Retain embedding scales in host RAM while weights remain on disk; adds to the row-cache budget.
    /// Enabled by default on discrete GPUs; disabled on unified-memory GPUs.
    #[arg(
        long,
        overrides_with = "no_embedding_table_resident_scales",
        help_heading = "Serving options"
    )]
    pub embedding_table_resident_scales: bool,

    /// Read embedding scales from disk instead of retaining them in host RAM.
    #[arg(
        long,
        overrides_with = "embedding_table_resident_scales",
        help_heading = "Serving options"
    )]
    pub no_embedding_table_resident_scales: bool,

    /// Disable advisory host row-cache warming from graph-published lookahead mailboxes
    /// [default: enabled for disk tables with a row cache when the core declares prefetch mailboxes].
    #[arg(long, help_heading = "Serving options")]
    pub no_embedding_table_prefetch: bool,

    /// Disk workers per embedding table; shares a fixed I/O budget [default: 4 on Windows, 1 elsewhere].
    #[arg(long, value_name = "N", help_heading = "Advanced serving options",
        value_parser = PossibleValuesParser::new(["1", "2", "4", "8"]).map(|value| value.parse::<usize>().unwrap()))]
    pub embedding_table_workers: Option<usize>,

    /// Maximum drafts per round; 0 disables speculation [default: core setting].
    #[arg(long, value_name = "N", help_heading = "Speculation options")]
    pub mtp_draft_tokens: Option<usize>,

    /// Advanced: fix the total verification-row budget, including pending inputs, using
    /// one exact captured packed graph per batch [default: adaptive within captured capacities].
    /// Requires adaptive prefix selection at the captured draft depth.
    #[arg(long, value_name = "N", help_heading = "Advanced speculation options")]
    pub mtp_verification_token_budget: Option<NonZeroUsize>,

    /// Advanced: retain all captured packed verification capacities up to N total rows,
    /// including pending inputs [default: all captured capacities]. Requires adaptive
    /// prefix selection at the captured draft depth.
    #[arg(
        long,
        value_name = "N",
        conflicts_with = "mtp_verification_token_budget",
        help_heading = "Advanced speculation options"
    )]
    pub mtp_max_verification_token_budget: Option<NonZeroUsize>,

    /// Adapt verification width to acceptance estimates and execution cost [default: core setting].
    #[arg(
        long,
        overrides_with = "no_mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    pub mtp_adaptive_verification: bool,

    /// Use the maximum width where captured, otherwise width one [default: core setting].
    #[arg(
        long,
        overrides_with = "mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    pub no_mtp_adaptive_verification: bool,

    /// Exponent on completed prefix-survival scores, or a comma-separated `max_batch:alpha`
    /// schedule with ascending batch limits (e.g. `8:0.8,16:0.55`); below 1 favors longer
    /// prefixes [default: 1.0].
    #[arg(long, value_name = "ALPHA", value_parser = verification_alpha,
        help_heading = "Advanced speculation options")]
    pub mtp_adaptive_verification_alpha: Option<AdaptiveVerificationAlpha>,

    /// Compress prefix checkpoints at the VRAM <-> DRAM boundary on CPU (`ZKV1`) or GPU (`GKV1`) [default: prefix_cache.compression, else off].
    #[arg(
        long,
        value_name = "cpu|gpu|off",
        help_heading = "Prefix cache options"
    )]
    pub lossless_kv_compression: Option<KvCompression>,

    /// Warm host memory for prefix checkpoints and prepared inputs, e.g. 16G; 0 disables warm retention.
    /// Automatic intake is additional when memory or disk is enabled [default: prefix_cache.memory, else 0].
    #[arg(long, value_name = "SIZE", value_parser = parse_size, help_heading = "Prefix cache options")]
    pub prefix_cache_memory: Option<u64>,

    /// Gated background D2H Copy Engine batch quantum, 1M..=16M [default: prefix_cache.background_batch_bytes, else 4M].
    #[arg(long, value_name = "SIZE", value_parser = parse_background_batch_bytes, help_heading = "Prefix cache options")]
    pub prefix_cache_background_batch_bytes: Option<usize>,

    /// Directory for prefix checkpoints and prepared inputs on disk [default: paths.prefix_cache, else disabled].
    #[arg(long, value_name = "DIR", help_heading = "Prefix cache options")]
    pub prefix_cache_disk: Option<PathBuf>,

    /// Disk retention limit, e.g. 100G; 0 disables [default: prefix_cache.disk_limit, else 10% of free space].
    #[arg(long, value_name = "SIZE", value_parser = parse_size, help_heading = "Prefix cache options")]
    pub prefix_cache_disk_limit: Option<u64>,

    /// Drain DRAM to local disk or the pool at shutdown. Use 90s or 2m to limit the drain, or off to disable it [default: prefix_cache.drain_on_shutdown, else off].
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "on",
        value_name = "DURATION|on|off", value_parser = parse_drain_on_shutdown, help_heading = "Prefix cache options")]
    pub prefix_cache_drain_on_shutdown: Option<std::time::Duration>,

    /// Expire host records since last use; off disables [default: prefix_cache.max_age, else off].
    #[arg(long, value_name = "DURATION|off", value_parser = parse_max_age, help_heading = "Prefix cache options")]
    pub prefix_cache_max_age: Option<std::time::Duration>,

    /// Share prefix checkpoints at `unix:PATH`, plain TCP `HOST:PORT`, or TLS `tls:HOST:PORT`.
    /// Without a local tier, ranks in one process send records through a capture buffer.
    /// Across rank processes, a pool without a local tier only restores [default: not shared].
    #[arg(long, value_name = "ADDRESS", value_parser = parse_pool_address,
        help_heading = "Prefix cache options")]
    pub prefix_cache_pool: Option<String>,

    /// CA certificate that the `tls:` pool manager's certificate must chain to [default: host trust store].
    #[arg(
        long,
        value_name = "FILE",
        requires = "prefix_cache_pool",
        help_heading = "Prefix cache options"
    )]
    pub prefix_cache_pool_ca: Option<PathBuf>,
}

fn served_model_name(value: &str) -> Result<String, String> {
    if value.trim().is_empty() {
        Err("served model name must not be empty".into())
    } else {
        Ok(value.to_owned())
    }
}

fn deployment_id(value: &str) -> Result<String, String> {
    if value.trim().is_empty() {
        Err("deployment ID must not be empty".into())
    } else {
        Ok(value.to_owned())
    }
}

fn scheduler_coefficient(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| "scheduler coefficient must be finite and nonnegative".into())
}

fn checkpoint_extra_work_fraction(value: &str) -> Result<f64, String> {
    value.parse::<f64>().ok()
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .ok_or_else(|| "checkpoint extra work fraction must be finite and between zero and one".into())
}

fn scheduler_positive(value: &str) -> Result<f64, String> {
    value.parse::<f64>().ok()
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| "scheduler coefficient must be finite and positive".into())
}

#[derive(Clone, Debug, PartialEq)]
pub enum AdaptiveVerificationAlpha {
    Scalar(f64),
    Schedule(Vec<(usize, f64)>),
}

impl AdaptiveVerificationAlpha {
    pub fn to_json_value(&self) -> serde_json::Value {
        match self {
            Self::Scalar(alpha) => serde_json::Value::from(*alpha),
            Self::Schedule(_) => serde_json::Value::String(self.to_string()),
        }
    }
}

impl std::fmt::Display for AdaptiveVerificationAlpha {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(alpha) => write!(f, "{alpha}"),
            Self::Schedule(entries) => {
                for (index, (max_batch, alpha)) in entries.iter().enumerate() {
                    if index > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{max_batch}:{alpha}")?;
                }
                Ok(())
            }
        }
    }
}

fn verification_alpha(value: &str) -> Result<AdaptiveVerificationAlpha, String> {
    let (alpha, schedule) =
        flare_helios::scheduler::PolicyConfig::parse_adaptive_verification_alpha(value)?;
    if schedule.is_empty() {
        Ok(AdaptiveVerificationAlpha::Scalar(alpha))
    } else {
        Ok(AdaptiveVerificationAlpha::Schedule(schedule))
    }
}

impl std::ops::Deref for Run {
    type Target = ServingOptions;

    fn deref(&self) -> &ServingOptions {
        &self.serving
    }
}

impl Run {
    /// Default `Run` arguments used by `flare orbit apply` when resolving saved group cores.
    pub fn orbit_defaults() -> Self {
        Self {
            core: None,
            host: IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 8000,
            served_model_name: None,
            no_advertise: false,
            roce_ring: false,
            roce_chain: false,
            roce_proxy: false,
            roce_hairpin: false,
            rendezvous: None,
            rank: None,
            hosts: Vec::new(),
            agents_file: None,
            controller_key: None,
            transfer_streams: None,
            stage_only: false,
            plan_memory: false,
            plan_free_memory: Vec::new(),
            prestaged: false,
            api_key_file: None,
            video_dir: None,
            audio_voices_dir: None,
            scheduler_policy: "balanced".to_owned(),
            scheduler_terminal_value: None,
            scheduler_terminal_age_price: None,
            scheduler_checkpoint_extra_work_fraction: None,
            scheduler: SchedulerOptions::default(),
            bypass_performance_check: false,
            wake_on_request: false,
            no_wake_on_request: false,
            sleep_on_idle: None,
            sleep_on_idle_level: None,
            serving: ServingOptions {
                deployment: None,
                publisher_keys: Vec::new(),
                verify_weights: false,
                dangerously_approve_key: None,
                dangerously_accept_publisher: None,
                trust_store: None,
                hub: HubOptions {
                    revision: None,
                    filename: None,
                    cache_dir: None,
                    token_file: None,
                    offline: false,
                    tensor_parallel: Vec::new(),
                    rank: None,
                    core_cache: None,
                    hub_cache: None,
                },
                gpus: Vec::new(),
                kv_cache_limit: KvCacheLimit::Memory,
                kv_cache_extend: None,
                memory_limit: None,
                pool_vram: None,
                pool_ram: None,
                roce_switch_only: false,
                roce: Selection::default(),
                max_concurrency: None,
                embedding_table_storage: None,
                embedding_table_cache_size: None,
                embedding_table_resident_scales: false,
                no_embedding_table_resident_scales: false,
                no_embedding_table_prefetch: false,
                embedding_table_workers: None,
                mtp_draft_tokens: None,
                mtp_verification_token_budget: None,
                mtp_max_verification_token_budget: None,
                mtp_adaptive_verification: false,
                no_mtp_adaptive_verification: false,
                mtp_adaptive_verification_alpha: None,
                lossless_kv_compression: None,
                prefix_cache_memory: None,
                prefix_cache_background_batch_bytes: None,
                prefix_cache_disk: None,
                prefix_cache_disk_limit: None,
                prefix_cache_drain_on_shutdown: None,
                prefix_cache_max_age: None,
                prefix_cache_pool: None,
                prefix_cache_pool_ca: None,
            },
        }
    }

    pub fn bind_address(&self) -> SocketAddr {
        SocketAddr::new(self.host, self.port)
    }

    /// Serving options every rank of a multi-host core must load with: they select the same
    /// graphs and capacities on every host.
    #[cfg(test)]
    pub fn rank_options(&self) -> Vec<String> {
        self.serving.rank_options(Shape::from_flags(
            self.roce_ring,
            self.roce_chain,
            self.roce_proxy,
        ))
    }

    pub fn load_options(&self) -> LoadOptions {
        self.serving.load_options(self.rank)
    }
}

impl ServingOptions {
    pub fn select_gpus(&mut self, local_ranks: usize) {
        if self.gpus.is_empty() {
            self.gpus = (0..local_ranks as i32).collect();
        }
    }

    /// Serving options every rank of a multi-host core must load with.
    pub fn rank_options(&self, shape: Shape) -> Vec<String> {
        let mut options = Vec::new();
        if self.kv_cache_limit != KvCacheLimit::Memory {
            options.extend(["--kv-cache-limit".into(), self.kv_cache_limit.to_string()]);
        }
        if let Some(extend) = self.kv_cache_extend {
            options.extend(["--kv-cache-extend".into(), extend.to_string()]);
        }
        if let Some(limit) = self.memory_limit {
            options.push(format!("--memory-limit={limit}"));
        }
        if let Some(limit) = self.pool_vram {
            options.push(format!("--pool-vram={limit}"));
        }
        if let Some(limit) = self.pool_ram {
            options.push(format!("--pool-ram={limit}"));
        }
        options.extend(shape.flags().iter().map(|&flag| flag.into()));
        if self.roce_switch_only {
            options.push(ROCE_SWITCH_ONLY.into());
        }
        if let Some(mode) = self.lossless_kv_compression {
            options.extend(["--lossless-kv-compression".into(), mode.to_string()]);
        }
        if self.verify_weights {
            options.push("--verify-weights".into());
        }
        if !self.hub.tensor_parallel.is_empty() {
            options.extend([
                "--tensor-parallel".into(),
                self.hub
                    .tensor_parallel
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ]);
        }
        if let Some(id) = &self.deployment {
            options.extend(["--deployment".into(), id.clone()]);
        }
        if let Some(n) = self.max_concurrency {
            options.extend(["--max-concurrency".into(), n.to_string()]);
        }
        if let Some(n) = self.mtp_draft_tokens {
            options.extend(["--mtp-draft-tokens".into(), n.to_string()]);
        }
        if let Some(n) = self.mtp_verification_token_budget {
            options.extend(["--mtp-verification-token-budget".into(), n.to_string()]);
        }
        if let Some(n) = self.mtp_max_verification_token_budget {
            options.extend(["--mtp-max-verification-token-budget".into(), n.to_string()]);
        }
        if self.mtp_adaptive_verification {
            options.push("--mtp-adaptive-verification".into());
        }
        if self.no_mtp_adaptive_verification {
            options.push("--no-mtp-adaptive-verification".into());
        }
        if let Some(alpha) = &self.mtp_adaptive_verification_alpha {
            options.extend([
                "--mtp-adaptive-verification-alpha".into(),
                alpha.to_string(),
            ]);
        }
        if let Some(storage) = self.embedding_table_storage {
            options.extend([
                "--embedding-table-storage".into(),
                match storage {
                    Storage::Disk => "disk",
                    Storage::Ram => "ram",
                    Storage::Hybrid => "hybrid",
                }
                .into(),
            ]);
        }
        if let Some(workers) = self.embedding_table_workers {
            options.extend(["--embedding-table-workers".into(), workers.to_string()]);
        }
        if let Some(bytes) = self.embedding_table_cache_size {
            options.extend(["--embedding-table-cache-size".into(), bytes.to_string()]);
        }
        if self.embedding_table_resident_scales {
            options.push("--embedding-table-resident-scales".into());
        }
        if self.no_embedding_table_resident_scales {
            options.push("--no-embedding-table-resident-scales".into());
        }
        if self.no_embedding_table_prefetch {
            options.push("--no-embedding-table-prefetch".into());
        }
        // Every rank keeps its own records under its host's directory; rank zero's store drives
        // all of them, so every rank needs the same settings.
        if let Some(bytes) = self.prefix_cache_memory {
            options.extend(["--prefix-cache-memory".into(), bytes.to_string()]);
        }
        if let Some(bytes) = self.prefix_cache_background_batch_bytes {
            options.extend([
                "--prefix-cache-background-batch-bytes".into(),
                bytes.to_string(),
            ]);
        }
        if let Some(directory) = &self.prefix_cache_disk {
            options.extend([
                "--prefix-cache-disk".into(),
                directory.display().to_string(),
            ]);
        }
        if let Some(bytes) = self.prefix_cache_disk_limit {
            options.extend(["--prefix-cache-disk-limit".into(), bytes.to_string()]);
        }
        if let Some(timeout) = self.prefix_cache_drain_on_shutdown {
            let value = match timeout {
                std::time::Duration::MAX => "on".into(),
                _ => timeout.as_secs_f64().to_string(),
            };
            options.push(format!("--prefix-cache-drain-on-shutdown={value}"));
        }
        if let Some(age) = self.prefix_cache_max_age {
            let value = if age.is_zero() {
                "off".into()
            } else {
                age.as_secs_f64().to_string()
            };
            options.push(format!("--prefix-cache-max-age={value}"));
        }
        if let Some(address) = &self.prefix_cache_pool {
            options.extend(["--prefix-cache-pool".into(), address.clone()]);
        }
        if let Some(ca) = &self.prefix_cache_pool_ca {
            options.extend(["--prefix-cache-pool-ca".into(), ca.display().to_string()]);
        }
        options
    }

    pub fn load_options(&self, cluster_rank: Option<usize>) -> LoadOptions {
        LoadOptions {
            kv_cache_limit: self.kv_cache_limit,
            kv_cache_extend: self.kv_cache_extend.unwrap_or_default(),
            memory_limit: self.memory_limit,
            pool_vram_limit: self.pool_vram,
            pool_ram_limit: self.pool_ram,
            embedding_table_storage: self.embedding_table_storage,
            embedding_table_cache_bytes: self.embedding_table_cache_size,
            embedding_table_resident_scales: if self.embedding_table_resident_scales {
                Some(true)
            } else if self.no_embedding_table_resident_scales {
                Some(false)
            } else {
                None
            },
            no_embedding_table_prefetch: self.no_embedding_table_prefetch,
            embedding_table_workers: self.embedding_table_workers,
            max_concurrency: self.max_concurrency.map(NonZeroUsize::get),
            mtp_draft_tokens: self.mtp_draft_tokens,
            mtp_verification_token_budget: self
                .mtp_verification_token_budget
                .map(NonZeroUsize::get),
            mtp_max_verification_token_budget: self
                .mtp_max_verification_token_budget
                .map(NonZeroUsize::get),
            adaptive_verification: if self.mtp_adaptive_verification {
                Some(true)
            } else if self.no_mtp_adaptive_verification {
                Some(false)
            } else {
                None
            },
            device_labels: (!self.gpus.is_empty()).then(|| self.gpus.clone()),
            prefix_cache: PrefixCacheOffload {
                compression: self.lossless_kv_compression.unwrap_or_default(),
                memory_bytes: self.prefix_cache_memory,
                disk: self.prefix_cache_disk.clone(),
                disk_limit: self.prefix_cache_disk_limit,
                drain_on_shutdown: self.prefix_cache_drain_on_shutdown.unwrap_or_default(),
                max_age: self.prefix_cache_max_age.unwrap_or_default(),
                pool: self.prefix_cache_pool.clone().map(|address| PoolOptions {
                    address,
                    ca: self.prefix_cache_pool_ca.clone(),
                }),
            },
            prefix_cache_background_batch_bytes: self.prefix_cache_background_batch_bytes,
            cluster_rank,
        }
    }
}

pub(crate) fn parse_background_batch_bytes(value: &str) -> Result<usize, String> {
    let bytes = parse_size(value).map_err(|e| e.to_string())?;
    flare_helios::offload::validate_background_batch_bytes(bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn prestaged_requires_manual_rank_core_and_rendezvous() {
        let base = [
            "flare",
            "run",
            "model.safetensors",
            "--rank",
            "0",
            "--rendezvous",
            "head:29800",
            "--prestaged",
        ];
        let parsed = run(&base);
        assert!(parsed.prestaged);
        assert!(!parsed.stage_only);
        let mut checked = base.to_vec();
        checked.push("--stage-only");
        assert!(run(&checked).stage_only);
        for omitted in [2..3, 3..5, 5..7] {
            let args = base
                .iter()
                .enumerate()
                .filter(|(i, _)| !omitted.contains(i))
                .map(|(_, arg)| *arg);
            assert!(Cli::try_parse_from(args).is_err());
        }
        assert!(Cli::try_parse_from(base.into_iter().chain(["--hosts", "peer"])).is_err());
    }

    #[test]
    fn doctor_parses_gpus_json_and_plain_conflicts() {
        let cli = Cli::try_parse_from(["flare", "doctor"]).unwrap();
        let Command::Doctor(doctor) = cli.command else {
            panic!("expected doctor");
        };
        assert!(doctor.gpus.is_empty());
        assert!(!doctor.json);
        assert!(!doctor.plain);

        let cli = Cli::try_parse_from(["flare", "doctor", "--gpus", "0,2,3", "--json"]).unwrap();
        let Command::Doctor(doctor) = cli.command else {
            panic!("expected doctor");
        };
        assert_eq!(doctor.gpus, vec![0, 2, 3]);
        assert!(doctor.json);
        assert!(!doctor.plain);

        assert!(Cli::try_parse_from(["flare", "doctor", "--json", "--plain"]).is_err());
        assert!(Cli::try_parse_from(["flare", "doctor", "--gpus", "-1"]).is_err());

        let default_run = run(&["flare", "run", "model.safetensors"]);
        assert!(!default_run.bypass_performance_check);
        let bypassed = run(&["flare", "run", "model.safetensors", "--bypass-performance-check"]);
        assert!(bypassed.bypass_performance_check);
    }

    #[test]
    fn canonical_core_cache_flag_accepts_hidden_legacy_aliases() {
        use clap::CommandFactory;
        for flag in ["--core-cache", "--model-cache", "--package-cache"] {
            let cli = Cli::try_parse_from(["flare", "run", "core.safetensors", flag, "/storage"])
                .unwrap();
            let Command::Run(run) = cli.command else {
                panic!("expected run")
            };
            assert_eq!(run.hub.core_cache.as_deref(), Some(Path::new("/storage")));
            let cli = Cli::try_parse_from(["flare", "models", "list", flag, "/storage"]).unwrap();
            let Command::Models(models) = cli.command else {
                panic!("expected models")
            };
            assert_eq!(models.core_cache.as_deref(), Some(Path::new("/storage")));
        }
        let mut command = Cli::command();
        let help = command
            .find_subcommand_mut("run")
            .unwrap()
            .render_long_help()
            .to_string();
        assert!(help.contains("--core-cache"));
        assert!(!help.contains("--package-cache"));
        assert!(!help.contains("--model-cache"));
    }

    #[test]
    fn checkpoint_extra_work_fraction_rejects_invalid_ranges() {
        for value in ["-1", "1.01", "NaN", "inf", "-inf"] {
            assert!(Cli::try_parse_from(["flare", "run", "model", "--scheduler-checkpoint-extra-work-fraction", value]).is_err());
            assert!(Cli::try_parse_from(["flare", "orbit", "run", "model", "--scheduler-checkpoint-extra-work-fraction", value]).is_err());
        }
        for value in ["0", "0.05", "1"] {
            assert!(Cli::try_parse_from(["flare", "run", "model", "--scheduler-checkpoint-extra-work-fraction", value]).is_ok());
        }
    }

    #[test]
    fn scheduler_tail_merge_and_cost_cache_flags_validate_and_drop_dead_knobs() {
        use clap::CommandFactory;
        let default_run = run(&["flare", "run", "model.safetensors"]);
        assert!(!default_run.scheduler.no_scheduler_cost_cache);
        assert_eq!(default_run.scheduler.scheduler_prefill_tail_merge, None);

        let enabled = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--scheduler-prefill-tail-merge",
            "true",
            "--no-scheduler-cost-cache",
        ]);
        assert!(enabled.scheduler.no_scheduler_cost_cache);
        assert_eq!(enabled.scheduler.scheduler_prefill_tail_merge, Some(true));

        let Command::Orbit(orbit) = Cli::try_parse_from([
            "flare",
            "orbit",
            "run",
            "model.safetensors",
            "--no-scheduler-cost-cache",
        ])
        .unwrap()
        .command
        else {
            panic!("expected orbit command");
        };
        let OrbitCommand::Run(orbit) = orbit.command else {
            panic!("expected orbit run");
        };
        assert!(orbit.scheduler.no_scheduler_cost_cache);
        assert!(
            orbit
                .rank_zero_options()
                .contains(&"--no-scheduler-cost-cache".to_string())
        );

        let mut cmd = Cli::command();
        let run_help = cmd
            .find_subcommand_mut("run")
            .unwrap()
            .render_long_help()
            .to_string();
        assert!(
            run_help.contains("--bypass-performance-check\n          Skip Linux PCIe TP>1 host performance checks"),
            "bypass-performance-check docstring must remain attached to its flag:\n{run_help}"
        );
        assert!(
            run_help.contains("--no-scheduler-cost-cache\n          Disable reading and writing the persistent Linux graph duration cache"),
            "no-scheduler-cost-cache docstring must describe only the cost cache:\n{run_help}"
        );

        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--scheduler-prefill-tail-merge",
                "tools-only",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--scheduler-eager-message-offers",
                "false",
            ])
            .is_err()
        );
    }

    #[test]
    fn persistent_orbit_options_preserve_saved_values_and_allow_explicit_defaults() {
        use clap::{CommandFactory, FromArgMatches};
        assert!(Cli::try_parse_from(["flare", "orbit", "run", "model", "--persistent"]).is_err());
        for explicit in [false, true] {
            let mut arguments = vec!["flare", "orbit", "run", "--name", "service", "--persistent"];
            if explicit {
                arguments.extend([
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                    "--scheduler-policy",
                    "balanced",
                    "--scheduler-terminal-value",
                    "256",
                    "--scheduler-terminal-age-price",
                    "0",
                    "--scheduler-checkpoint-extra-work-fraction",
                    "0",
                    "--mtp-adaptive-verification-alpha",
                    "1.0",
                    "--kv-cache-limit",
                    "memory",
                    "--embedding-table-cache-size",
                    "0",
                    "--gpus",
                    "0",
                ]);
            }
            let matches = Cli::command().try_get_matches_from(arguments).unwrap();
            let Command::Orbit(orbit) = Cli::from_arg_matches(&matches).unwrap().command else {
                panic!()
            };
            let OrbitCommand::Run(orbit) = orbit.command else {
                panic!()
            };
            assert!(orbit.persistent);
            let run_matches = matches
                .subcommand_matches("orbit")
                .unwrap()
                .subcommand_matches("run")
                .unwrap();
            let mut saved = vec![
                "flare".to_string(),
                "run".into(),
                "model".into(),
                "--host".into(),
                "0.0.0.0".into(),
                "--port".into(),
                "8001".into(),
                "--scheduler-policy".into(),
                "throughput".into(),
                "--scheduler-terminal-value".into(),
                "512".into(),
                "--scheduler-terminal-age-price".into(),
                "2".into(),
                "--scheduler-checkpoint-extra-work-fraction".into(),
                "0.25".into(),
                "--mtp-adaptive-verification-alpha".into(),
                "0.5".into(),
                "--kv-cache-limit".into(),
                "context".into(),
                "--embedding-table-cache-size".into(),
                "1G".into(),
            ];
            saved.extend(orbit.rank_options(run_matches));
            saved.extend(orbit.rank_zero_options());
            let Command::Run(effective) = Cli::try_parse_from(saved).unwrap().command else {
                panic!()
            };
            assert_eq!(effective.port, if explicit { 8000 } else { 8001 });
            assert_eq!(effective.scheduler_checkpoint_extra_work_fraction, Some(if explicit { 0.0 } else { 0.25 }));
            assert_eq!(orbit.run_args().scheduler_checkpoint_extra_work_fraction, orbit.scheduler_checkpoint_extra_work_fraction);
            assert_eq!(
                effective.scheduler_terminal_value,
                Some(if explicit { 256.0 } else { 512.0 })
            );
            assert_eq!(
                effective.scheduler_terminal_age_price,
                Some(if explicit { 0.0 } else { 2.0 })
            );
            assert_eq!(
                orbit.run_args().scheduler_terminal_value,
                orbit.scheduler_terminal_value
            );
            assert_eq!(
                orbit.run_args().scheduler_terminal_age_price,
                orbit.scheduler_terminal_age_price
            );
            assert_eq!(
                effective.mtp_adaptive_verification_alpha,
                Some(AdaptiveVerificationAlpha::Scalar(if explicit { 1.0 } else { 0.5 }))
            );
            assert_eq!(
                effective.host.to_string(),
                if explicit { "127.0.0.1" } else { "0.0.0.0" }
            );
            assert_eq!(
                effective.scheduler_policy,
                if explicit { "balanced" } else { "throughput" }
            );
            assert_eq!(
                effective.serving.kv_cache_limit,
                if explicit {
                    KvCacheLimit::Memory
                } else {
                    KvCacheLimit::Context
                }
            );
            assert_eq!(
                effective.serving.embedding_table_cache_size,
                Some(if explicit { 0 } else { 1 << 30 })
            );
            assert_eq!(
                run_matches.value_source("gpus") == Some(clap::parser::ValueSource::CommandLine),
                explicit
            );
        }
    }

    #[test]
    fn terminal_preferences_parse_independently_and_reject_invalid_numbers() {
        let defaults = run(&["flare", "run", "model"]);
        assert_eq!(defaults.scheduler_terminal_value, None);
        assert_eq!(defaults.scheduler_terminal_age_price, None);
        for flag in [
            "--scheduler-terminal-value",
            "--scheduler-terminal-age-price",
        ] {
            for value in ["0", "0.5", "256", "1024"] {
                assert!(Cli::try_parse_from(["flare", "run", "model", flag, value]).is_ok());
            }
            for value in ["-1", "NaN", "inf", "garbage"] {
                assert!(
                    Cli::try_parse_from(["flare", "run", "model", &format!("{flag}={value}")])
                        .is_err()
                );
            }
        }
    }

    fn run(arguments: &[&str]) -> Run {
        let Command::Run(args) = Cli::try_parse_from(arguments).unwrap().command else {
            panic!("expected run")
        };
        *args
    }

    #[test]
    fn omitted_gpus_follow_core_ranks_and_explicit_selection_wins() {
        for ranks in [1, 2, 4, 8, 16] {
            let mut args = run(&["flare", "run", "model.safetensors"]);
            assert!(args.gpus.is_empty());
            args.serving.select_gpus(ranks);
            let expected: Vec<_> = (0..ranks as i32).collect();
            assert_eq!(args.gpus, expected);
            assert_eq!(args.load_options().device_labels, Some(expected));
        }
        for (flag, expected) in [("0", vec![0]), ("3,1", vec![3, 1])] {
            let mut args = run(&["flare", "run", "model.safetensors", "--gpus", flag]);
            args.serving.select_gpus(4);
            assert_eq!(args.gpus, expected);
        }
        let mut args = run(&["flare", "run", "model.safetensors"]);
        args.serving.select_gpus(2);
        assert_eq!(
            crate::environment::visibility(&args.gpus, Some("4,7,5")).unwrap(),
            "4,7"
        );
        assert!(crate::environment::visibility(&args.gpus, Some("4")).is_err());

        let Command::Download(download) =
            Cli::try_parse_from(["flare", "download", "org/model"]).unwrap().command
        else {
            panic!("expected download")
        };
        assert!(download.gpus.is_empty());
        let Command::Download(download) =
            Cli::try_parse_from(["flare", "download", "org/model", "--gpus", "0,1"])
                .unwrap()
                .command
        else {
            panic!("expected download")
        };
        assert_eq!(download.gpus, vec![0, 1]);
    }

    #[test]
    fn embedding_workers_reach_loader_and_remote_arguments() {
        assert_eq!(
            run(&["flare", "run", "model.safetensors"])
                .load_options()
                .embedding_table_workers,
            None
        );
        for workers in ["1", "2", "4", "8"] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--embedding-table-workers",
                workers,
            ]);
            assert_eq!(
                args.load_options().embedding_table_workers,
                Some(workers.parse().unwrap())
            );
            assert_eq!(
                args.load_options().embedding_workers(),
                workers.parse::<usize>().unwrap()
            );
            assert!(
                args.rank_options()
                    .windows(2)
                    .any(|pair| pair == ["--embedding-table-workers", workers])
            );
        }
        for workers in ["0", "3", "5"] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--embedding-table-workers",
                    workers
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn omitted_limits_preserve_core_defaults() {
        let args = run(&["flare", "run", "model.safetensors"]);
        assert_eq!(args.bind_address().to_string(), "127.0.0.1:8000");
        assert_eq!(args.served_model_name, None);
        assert_eq!(args.scheduler_policy, "balanced");
        assert_eq!(args.mtp_adaptive_verification_alpha, None);
        let options = args.load_options();
        assert_eq!(options.device_labels, None);
        assert_eq!(options.embedding_table_storage, None);
        assert_eq!(options.embedding_table_cache_bytes, None);
        assert!(
            !args
                .rank_options()
                .contains(&"--embedding-table-cache-size".to_owned())
        );
        assert_eq!(options.max_concurrency, None);
        assert_eq!(options.kv_cache_limit, KvCacheLimit::Memory);
        assert_eq!(options.memory_limit, None);
        assert_eq!(options.mtp_draft_tokens, None);
        assert_eq!(options.mtp_verification_token_budget, None);
        assert_eq!(options.mtp_max_verification_token_budget, None);
        assert_eq!(options.adaptive_verification, None);
        assert_eq!(options.prefix_cache, PrefixCacheOffload::default());
    }

    #[test]
    fn scheduling_preference_is_explicit_and_validated() {
        assert_eq!(
            run(&[
                "flare",
                "run",
                "model.safetensors",
                "--scheduler-policy",
                "throughput"
            ])
            .scheduler_policy,
            "throughput"
        );
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--scheduler-policy",
                "unknown"
            ])
            .is_err()
        );
    }

    #[test]
    fn manual_peers_and_agent_launches_parse_without_orbit_configuration() {
        let peer = run(&["flare", "run", "--rank", "2", "--rendezvous", "head:29800"]);
        assert!(peer.core.is_none());
        assert_eq!(peer.rank, Some(2));
        let head = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--hosts",
            "peer1,peer2,peer3",
            "--transfer-streams",
            "16",
            "--stage-only",
        ]);
        assert_eq!(head.hosts, ["peer1", "peer2", "peer3"]);
        assert_eq!(head.transfer_streams, Some(16));
        assert!(head.stage_only);
        assert!(Cli::try_parse_from(["flare", "run"]).is_err());
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--transfer-streams",
                "0"
            ])
            .is_err()
        );
        assert!(matches!(
            Cli::parse_from(["flare", "agent", "pair", "peer1", "--code", "join-code"]).command,
            Command::Agent(AgentArgs {
                command: Some(AgentCommand::Pair { .. }),
                ..
            })
        ));
    }

    #[test]
    fn explicit_options_reach_the_loader() {
        let args = run(&[
            "flare",
            "run",
            "--gpus=1",
            "--gpus=2,0",
            "--host",
            "::1",
            "--port",
            "8001",
            "model.safetensors",
            "--api-key-file",
            "key.txt",
            "--max-concurrency",
            "3",
            "--mtp-draft-tokens=0",
            "--embedding-table-storage",
            "ram",
            "--prefix-cache-memory",
            "1.5GiB",
            "--prefix-cache-disk",
            "prefixes",
            "--prefix-cache-disk-limit",
            "0",
        ]);
        assert_eq!(args.core, Some(PathBuf::from("model.safetensors")));
        assert_eq!(args.bind_address().to_string(), "[::1]:8001");
        assert_eq!(args.api_key_file, Some(PathBuf::from("key.txt")));
        let options = args.load_options();
        assert_eq!(options.device_labels, Some(vec![2, 0]));
        assert_eq!(options.embedding_table_storage, Some(Storage::Ram));
        assert_eq!(options.max_concurrency, Some(3));
        assert_eq!(options.mtp_draft_tokens, Some(0));

        let hybrid = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--embedding-table-storage",
            "hybrid",
            "--embedding-table-cache-size",
            "23GiB",
        ]);
        let hybrid_opts = hybrid.load_options();
        assert_eq!(hybrid_opts.embedding_table_storage, Some(Storage::Hybrid));
        assert_eq!(hybrid_opts.embedding_table_cache_bytes, Some(23 << 30));
        let forwarded = hybrid.serving.rank_options(Shape::Mesh);
        assert!(
            forwarded
                .windows(2)
                .any(|w| w[0] == "--embedding-table-storage" && w[1] == "hybrid"),
            "forwarded args missing hybrid storage: {forwarded:?}"
        );
        assert_eq!(
            options.prefix_cache,
            PrefixCacheOffload {
                compression: Default::default(),
                memory_bytes: Some(3 << 29),
                disk: Some(PathBuf::from("prefixes")),
                disk_limit: Some(0),
                drain_on_shutdown: std::time::Duration::ZERO,
                max_age: std::time::Duration::ZERO,
                pool: None,
            }
        );
    }

    #[test]
    fn ring_prestaging_keeps_target_order_and_selects_fabric_distribution() {
        let parsed = Cli::try_parse_from([
            "flare",
            "orbit",
            "push",
            "model.safetensors",
            "--to",
            "zero,one,two,three",
            "--roce-ring",
            "--transfer-streams",
            "8",
        ])
        .unwrap();
        let Command::Orbit(OrbitArgs {
            command: OrbitCommand::Push(push),
            ..
        }) = parsed.command
        else {
            panic!("expected prestaging command");
        };
        assert_eq!(push.to, ["zero", "one", "two", "three"]);
        assert_eq!(push.transfer_streams, Some(8));
        assert!(push.run_args().roce_ring);
        let arguments = [
            "flare",
            "orbit",
            "push",
            "model.safetensors",
            "--to",
            "zero,one,two",
        ];
        let parsed = Cli::try_parse_from([&arguments[..], &["--roce-chain"]].concat()).unwrap();
        let Command::Orbit(OrbitArgs {
            command: OrbitCommand::Push(push),
            ..
        }) = parsed.command
        else {
            panic!("expected prestaging command");
        };
        let run = push.run_args();
        assert!(run.roce_chain && !run.roce_ring);
        assert!(
            Cli::try_parse_from([&arguments[..], &["--roce-chain", "--roce-ring"]].concat())
                .is_err()
        );
        let parsed_rank = Cli::try_parse_from([
            "flare",
            "orbit",
            "push",
            "model.safetensors",
            "--to",
            "one",
            "--rank",
            "1",
        ])
        .unwrap();
        let Command::Orbit(OrbitArgs {
            command: OrbitCommand::Push(push),
            ..
        }) = parsed_rank.command
        else {
            panic!("expected prestaging command");
        };
        assert_eq!(push.rank, Some(1));
        assert!(
            Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                "model.safetensors",
                "--to",
                "one",
                "--rank",
                "1",
                "--roce-ring",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                "model.safetensors",
                "--to",
                "one",
                "--rank",
                "1",
                "--roce-chain",
            ])
            .is_err()
        );
    }

    #[test]
    fn transfer_stream_counts_are_bounded_and_stay_out_of_rank_arguments() {
        for count in ["1", "4", "8", "16", "32", "64"] {
            let parsed = Cli::try_parse_from([
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--roce-ring",
                "--transfer-streams",
                count,
            ])
            .unwrap();
            let Command::Orbit(OrbitArgs {
                command: OrbitCommand::Run(run),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit run");
            };
            assert_eq!(run.transfer_streams, Some(count.parse().unwrap()));
            assert!(
                !run.run_args()
                    .rank_options()
                    .iter()
                    .any(|s| s.contains("transfer-streams"))
            );
        }
        for command in ["run", "push"] {
            for count in ["0", "65", "256"] {
                let mut args = vec![
                    "flare",
                    "orbit",
                    command,
                    "m.safetensors",
                    "--roce-ring",
                    "--transfer-streams",
                    count,
                ];
                if command == "push" {
                    args.extend(["--to", "zero,one"]);
                }
                assert!(Cli::try_parse_from(args).is_err());
            }
        }
        assert!(
            Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                "m.safetensors",
                "--to",
                "zero,one",
                "--transfer-streams",
                "4"
            ])
            .is_ok()
        );
    }

    #[test]
    fn ring_flag_is_forwarded_to_every_agent_started_rank() {
        let args = run(&["flare", "run", "model.safetensors", "--roce-ring"]);
        assert!(args.roce_ring);
        assert_eq!(args.rank_options(), vec!["--roce-ring"]);
    }

    #[test]
    fn proxy_flag_requires_ring_or_chain_and_forwards_both_flags() {
        let ring_proxy = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--roce-ring",
            "--roce-proxy",
        ]);
        assert!(ring_proxy.roce_ring && ring_proxy.roce_proxy && !ring_proxy.roce_chain);
        assert_eq!(ring_proxy.rank_options(), vec!["--roce-ring", "--roce-proxy"]);
        let chain_proxy = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--roce-chain",
            "--roce-proxy",
        ]);
        assert!(chain_proxy.roce_chain && chain_proxy.roce_proxy && !chain_proxy.roce_ring);
        assert_eq!(
            chain_proxy.rank_options(),
            vec!["--roce-chain", "--roce-proxy"]
        );
        assert!(Cli::try_parse_from(["flare", "run", "m.safetensors", "--roce-proxy"]).is_err());
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "m.safetensors",
                "--roce-ring",
                "--roce-chain",
                "--roce-proxy",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flare",
                "orbit",
                "run",
                "m.safetensors",
                "--roce-chain",
                "--roce-ring",
            ])
            .is_err()
        );
        let ring_hairpin = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--roce-ring",
            "--roce-hairpin",
        ]);
        assert!(ring_hairpin.roce_ring && ring_hairpin.roce_hairpin && !ring_hairpin.roce_proxy);
        assert_eq!(ring_hairpin.rank_options(), vec!["--roce-ring"]);
        let chain_hairpin = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--roce-chain",
            "--roce-hairpin",
        ]);
        assert!(chain_hairpin.roce_chain && chain_hairpin.roce_hairpin && !chain_hairpin.roce_proxy);
        assert_eq!(chain_hairpin.rank_options(), vec!["--roce-chain"]);
        assert!(Cli::try_parse_from(["flare", "run", "m.safetensors", "--roce-hairpin"]).is_err());
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "m.safetensors",
                "--roce-ring",
                "--roce-hairpin",
                "--roce-proxy",
            ])
            .is_err()
        );
    }

    #[test]
    fn switch_only_flag_is_forwarded_to_every_agent_started_rank() {
        let args = run(&["flare", "run", "model.safetensors", "--roce-switch-only"]);
        assert!(args.serving.roce_switch_only);
        assert_eq!(args.rank_options(), vec![ROCE_SWITCH_ONLY]);
        let args = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--roce-chain",
            "--roce-switch-only",
        ]);
        assert_eq!(args.rank_options(), vec!["--roce-chain", ROCE_SWITCH_ONLY]);
    }

    #[test]
    fn verification_token_budget_reaches_loader_and_peer_ranks() {
        for budget in ["24", "32"] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--mtp-verification-token-budget",
                budget,
            ]);
            assert_eq!(
                args.load_options().mtp_verification_token_budget,
                Some(budget.parse().unwrap())
            );
            assert_eq!(
                args.rank_options(),
                vec!["--mtp-verification-token-budget", budget]
            );
        }
        for invalid in ["0", "-1", "unbounded"] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--mtp-verification-token-budget",
                    invalid
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn maximum_verification_token_budget_reaches_loader_and_peer_ranks() {
        for budget in ["24", "32"] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--mtp-max-verification-token-budget",
                budget,
            ]);
            assert_eq!(
                args.load_options().mtp_max_verification_token_budget,
                Some(budget.parse().unwrap())
            );
            assert_eq!(
                args.rank_options(),
                vec!["--mtp-max-verification-token-budget", budget]
            );
        }
        for invalid in ["0", "-1", "unbounded"] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--mtp-max-verification-token-budget",
                    invalid
                ])
                .is_err()
            );
        }
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--mtp-verification-token-budget",
                "24",
                "--mtp-max-verification-token-budget",
                "24"
            ])
            .is_err()
        );
    }

    #[test]
    fn adaptive_verification_alpha_is_validated_and_forwarded() {
        for (value, expected) in [
            ("0.5", AdaptiveVerificationAlpha::Scalar(0.5)),
            ("1.0", AdaptiveVerificationAlpha::Scalar(1.0)),
            ("2.0", AdaptiveVerificationAlpha::Scalar(2.0)),
            (
                "8:0.8,16:0.55",
                AdaptiveVerificationAlpha::Schedule(vec![(8, 0.8), (16, 0.55)]),
            ),
        ] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--mtp-adaptive-verification-alpha",
                value,
            ]);
            assert_eq!(args.mtp_adaptive_verification_alpha, Some(expected));
            let mut forwarded = vec!["flare".to_owned(), "run".into(), "model.safetensors".into()];
            forwarded.extend(args.rank_options());
            let Command::Run(peer) = Cli::try_parse_from(forwarded).unwrap().command else {
                panic!()
            };
            assert_eq!(
                peer.mtp_adaptive_verification_alpha,
                args.mtp_adaptive_verification_alpha
            );
        }
        for value in [
            "0", "-0.5", "NaN", "inf", "-inf", "invalid", "8:0.8,8:0.6", "0:0.5",
        ] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    &format!("--mtp-adaptive-verification-alpha={value}")
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn last_verification_flag_wins() {
        let enable = "--mtp-adaptive-verification";
        let disable = "--no-mtp-adaptive-verification";
        for (flags, expected) in [
            (vec![enable], true),
            (vec![disable], false),
            (vec![enable, disable], false),
            (vec![disable, enable], true),
        ] {
            let mut arguments = vec!["flare", "run", "model.safetensors"];
            arguments.extend(flags);
            assert_eq!(
                run(&arguments).load_options().adaptive_verification,
                Some(expected)
            );
        }
    }

    #[test]
    fn listener_flags_support_independent_overrides_and_ipv6() {
        for (flags, expected) in [
            (vec!["--host", "0.0.0.0"], "0.0.0.0:8000"),
            (vec!["--port", "8001"], "127.0.0.1:8001"),
            (vec!["--host", "::1", "--port", "8002"], "[::1]:8002"),
        ] {
            let mut arguments = vec!["flare", "run", "model.safetensors"];
            arguments.extend(flags);
            assert_eq!(run(&arguments).bind_address().to_string(), expected);
        }
    }

    #[test]
    fn no_advertise_reaches_rank_zero_alone_and_survives_a_saved_repeat() {
        use clap::{CommandFactory, FromArgMatches};
        assert!(!run(&["flare", "run", "model.safetensors"]).no_advertise);
        assert!(run(&["flare", "run", "model.safetensors", "--no-advertise"]).no_advertise);
        for disabled in [false, true] {
            let mut arguments = vec!["flare", "orbit", "run", "model.safetensors"];
            if disabled {
                arguments.push("--no-advertise");
            }
            let matches = Cli::command().try_get_matches_from(arguments).unwrap();
            let Command::Orbit(OrbitArgs {
                command: OrbitCommand::Run(orbit),
                ..
            }) = Cli::from_arg_matches(&matches).unwrap().command
            else {
                panic!("expected orbit run");
            };
            let run_matches = matches
                .subcommand_matches("orbit")
                .unwrap()
                .subcommand_matches("run")
                .unwrap();
            let rank_zero = orbit.rank_zero_options();
            assert_eq!(rank_zero.contains(&"--no-advertise".to_owned()), disabled);
            assert!(!orbit.rank_options(run_matches).contains(&"--no-advertise".to_owned()));
            assert_eq!(orbit.run_args().no_advertise, disabled);
            // A saved group's rank-zero options precede the ones a later launch repeats.
            let mut rank = vec!["flare".to_owned(), "run".into(), "model.safetensors".into()];
            rank.extend(rank_zero.iter().cloned());
            rank.extend(rank_zero);
            let rank: Vec<_> = rank.iter().map(String::as_str).collect();
            assert_eq!(run(&rank).no_advertise, disabled);
        }
    }

    #[test]
    fn served_model_name_accepts_aliases_and_rejects_blank_values() {
        for name in ["my-model", "organization/model", "local model"] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--served-model-name",
                name,
            ]);
            assert_eq!(args.served_model_name.as_deref(), Some(name));
        }
        for name in ["", " ", "\t"] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--served-model-name",
                    name
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn embedding_row_cache_accepts_a_binary_memory_budget() {
        for (size, bytes) in [("0", 0), ("1G", 1 << 30), ("4GiB", 4 << 30)] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--embedding-table-cache-size",
                size,
            ]);
            let options = args.load_options();
            assert_eq!(options.embedding_table_cache_bytes, Some(bytes));
            assert_eq!(options.embedding_table_storage, None);
            assert_eq!(
                args.rank_options(),
                ["--embedding-table-cache-size".to_owned(), bytes.to_string()]
            );
            let mut forwarded = vec!["flare".to_owned(), "run".into(), "model.safetensors".into()];
            forwarded.extend(args.rank_options());
            let Command::Run(peer) = Cli::try_parse_from(forwarded).unwrap().command else {
                panic!()
            };
            assert_eq!(peer.load_options().embedding_table_cache_bytes, Some(bytes));
        }
    }

    #[test]
    fn pool_addresses_are_validated_and_forwarded_to_every_rank() {
        let rejected = |arguments: &[&str]| {
            let mut all = vec!["flare", "run", "model.safetensors"];
            all.extend(arguments);
            Cli::try_parse_from(all).is_err()
        };
        assert!(rejected(&["--prefix-cache-pool-tenant", "acme"]));
        let single = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-pool",
            "unix:/run/selene.sock",
        ]);
        assert_eq!(
            single.load_options().prefix_cache.pool,
            Some(PoolOptions {
                address: "unix:/run/selene.sock".into(),
                ca: None
            })
        );
        assert_eq!(
            single.rank_options(),
            ["--prefix-cache-pool", "unix:/run/selene.sock"]
        );
        for bad in [
            "",
            "unix:",
            "host",
            "host:0",
            "host:70000",
            ":9000",
            "a b:9000",
            "tls:",
            "tls:host",
            "tls::9000",
            "tls:host:0",
            "tls:host:70000",
            "tls:host:+9000",
            "tls:unix:/run/selene.sock",
            "tls:tls:host:9000",
            "plain:host:9000",
            "http://host:9000",
            "host:extra:9000",
            "[invalid]:9000",
            "tls:[::1:9000",
            "host/path:9000",
        ] {
            assert!(rejected(&["--prefix-cache-pool", bad]), "{bad}");
        }
        for address in [
            "unix:/run/selene.sock",
            "10.0.0.5:7000",
            "selene.local:7000",
            "tls:selene.local:7000",
            "[::1]:7000",
            "tls:[::1]:7000",
        ] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--prefix-cache-pool",
                address,
            ]);
            assert_eq!(
                args.load_options().prefix_cache.pool,
                Some(PoolOptions {
                    address: address.into(),
                    ca: None
                })
            );
            // Every rank receives the same pool settings.
            assert_eq!(args.rank_options(), ["--prefix-cache-pool", address]);
        }
        let unset = run(&["flare", "run", "model.safetensors"]);
        assert!(unset.load_options().prefix_cache.pool.is_none());
        assert!(!unset.load_options().prefix_cache.enabled());
    }

    #[test]
    fn the_pool_ca_needs_a_pool_and_reaches_every_rank() {
        let rejected = |arguments: &[&str]| {
            let mut all = vec!["flare", "run", "model.safetensors"];
            all.extend(arguments);
            Cli::try_parse_from(all).is_err()
        };
        assert!(rejected(&["--prefix-cache-pool-ca", "/etc/selene/ca.pem"]));
        let args = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-pool",
            "tls:selene.local:7000",
            "--prefix-cache-pool-ca",
            "/etc/selene/ca.pem",
        ]);
        assert_eq!(
            args.load_options().prefix_cache.pool,
            Some(PoolOptions {
                address: "tls:selene.local:7000".into(),
                ca: Some("/etc/selene/ca.pem".into())
            })
        );
        assert_eq!(
            args.rank_options(),
            [
                "--prefix-cache-pool",
                "tls:selene.local:7000",
                "--prefix-cache-pool-ca",
                "/etc/selene/ca.pem"
            ]
        );
        let mut forwarded = vec!["flare".to_owned(), "run".into(), "model.safetensors".into()];
        forwarded.extend(args.rank_options());
        let Command::Run(peer) = Cli::try_parse_from(forwarded).unwrap().command else {
            panic!()
        };
        assert_eq!(
            peer.load_options().prefix_cache.pool,
            args.load_options().prefix_cache.pool
        );
    }

    #[test]
    fn codec_placement_reaches_each_rank_and_defaults_to_off() {
        let base = ["flare", "run", "model.safetensors"];
        assert_eq!(
            run(&base).load_options().prefix_cache.compression,
            KvCompression::Off
        );
        for name in ["cpu", "gpu", "off"] {
            let mut argv = base.to_vec();
            argv.extend(["--lossless-kv-compression", name]);
            let without_tier = run(&argv).load_options().prefix_cache;
            if name != "off" {
                assert!(without_tier.validate_compression().is_err());
            } else {
                assert!(without_tier.validate_compression().is_ok());
            }
            argv.extend(["--prefix-cache-pool", "unix:/run/selene.sock"]);
            let args = run(&argv);
            assert!(args.load_options().prefix_cache.validate_compression().is_ok());
            assert_eq!(args.rank_options(), [
                "--lossless-kv-compression", name, "--prefix-cache-pool", "unix:/run/selene.sock",
            ]);
            assert_eq!(
                args.load_options().prefix_cache.compression.to_string(),
                name
            );
        }
    }

    #[test]
    fn prefix_cache_settings_reach_every_rank() {
        let args = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-memory",
            "0",
            "--prefix-cache-disk",
            "/var/cache/flare",
            "--prefix-cache-disk-limit",
            "100G",
            "--prefix-cache-drain-on-shutdown=1.5m",
        ]);
        assert_eq!(
            args.load_options().prefix_cache.drain_on_shutdown,
            std::time::Duration::from_secs(90)
        );
        let options = args.rank_options();
        assert_eq!(
            options,
            [
                "--prefix-cache-memory",
                "0",
                "--prefix-cache-disk",
                "/var/cache/flare",
                "--prefix-cache-disk-limit",
                "107374182400",
                "--prefix-cache-drain-on-shutdown=90",
            ]
        );
        let mut forwarded = vec!["flare", "run", "model.safetensors"];
        forwarded.extend(options.iter().map(String::as_str));
        assert_eq!(
            run(&forwarded).load_options().prefix_cache,
            args.load_options().prefix_cache
        );
        assert!(
            run(&["flare", "run", "model.safetensors"])
                .rank_options()
                .is_empty()
        );
    }

    #[test]
    fn resident_embedding_scales_are_forwarded_to_every_rank() {
        let args = run(&[
            "flare",
            "run",
            "model.safetensors",
            "--embedding-table-resident-scales",
            "--embedding-table-cache-size",
            "1G",
        ]);
        assert_eq!(
            args.load_options().embedding_table_resident_scales,
            Some(true)
        );
        assert_eq!(
            args.load_options().embedding_table_cache_bytes,
            Some(1 << 30)
        );
        assert!(
            args.rank_options()
                .contains(&"--embedding-table-resident-scales".to_owned())
        );
        assert_eq!(
            run(&["flare", "run", "model.safetensors"])
                .load_options()
                .embedding_table_resident_scales,
            None
        );
    }

    #[test]
    fn resident_embedding_scale_overrides_reach_every_rank() {
        let enable = "--embedding-table-resident-scales";
        let disable = "--no-embedding-table-resident-scales";
        for (flags, expected) in [
            (vec![disable], false),
            (vec![enable, disable], false),
            (vec![disable, enable], true),
        ] {
            let mut argv = vec!["flare", "run", "model.safetensors"];
            argv.extend(flags);
            let args = run(&argv);
            assert_eq!(
                args.load_options().embedding_table_resident_scales,
                Some(expected)
            );
            let forwarded = args.rank_options();
            let mut peer_argv = vec!["flare", "run", "model.safetensors"];
            peer_argv.extend(forwarded.iter().map(String::as_str));
            assert_eq!(
                run(&peer_argv)
                    .load_options()
                    .embedding_table_resident_scales,
                Some(expected)
            );
        }
    }

    #[test]
    fn memory_limits_accept_signed_values_and_reach_every_rank() {
        for value in ["30g", "-30g", "0.8", "-0G"] {
            for flags in [
                vec!["--memory-limit".to_owned(), value.to_owned()],
                vec![format!("--memory-limit={value}")],
            ] {
                let mut arguments = vec![
                    "flare",
                    "run",
                    "model.safetensors",
                    "--kv-cache-limit",
                    "context",
                ];
                arguments.extend(flags.iter().map(String::as_str));
                let args = run(&arguments);
                assert_eq!(args.load_options().kv_cache_limit, KvCacheLimit::Context);
                assert_eq!(
                    args.load_options().memory_limit,
                    Some(value.parse().unwrap())
                );
                let forwarded = args.rank_options();
                let mut peer = vec!["flare", "run", "model.safetensors"];
                peer.extend(forwarded.iter().map(String::as_str));
                let peer = run(&peer).load_options();
                assert_eq!(peer.memory_limit, args.load_options().memory_limit);
                assert_eq!(peer.kv_cache_limit, KvCacheLimit::Context);
            }
        }
        for value in ["0", "-0.8", "2", "NaN", "1e-1"] {
            assert!(
                Cli::try_parse_from(["flare", "run", "model.safetensors", "--memory-limit", value])
                    .is_err()
            );
        }
        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--kv-cache-limit",
                "unknown"
            ])
            .is_err()
        );
    }

    #[test]
    fn numeric_kv_limit_reaches_local_and_peer_load_options() {
        let args = run(&["flare", "run", "core", "--kv-cache-limit", "262144"]);
        let forwarded = args.rank_options();
        let mut peer = vec!["flare", "run", "core"];
        peer.extend(forwarded.iter().map(String::as_str));
        for options in [args.load_options(), run(&peer).load_options()] {
            assert_eq!(options.kv_cache_limit.to_string(), "262144");
        }
        for bad in ["0", "-1", "0.5", "18446744073709551616"] {
            assert!(
                Cli::try_parse_from(["flare", "run", "core", "--kv-cache-limit", bad]).is_err()
            );
        }
    }

    #[test]
    fn pool_memory_limits_accept_zero_sizes_reserves_fractions_and_reach_every_rank() {
        for (vram, ram) in [
            ("12G", "0"),
            ("0", "32G"),
            ("-8G", "0.5"),
            ("0.25", "-16G"),
            ("0G", "0G"),
        ] {
            let args = run(&[
                "flare",
                "run",
                "model.safetensors",
                "--pool-vram",
                vram,
                "--pool-ram",
                ram,
            ]);
            assert_eq!(
                args.load_options().pool_vram_limit,
                Some(vram.parse().unwrap())
            );
            assert_eq!(
                args.load_options().pool_ram_limit,
                Some(ram.parse().unwrap())
            );
            let forwarded = args.rank_options();
            let mut peer = vec!["flare", "run", "model.safetensors"];
            peer.extend(forwarded.iter().map(String::as_str));
            let peer = run(&peer).load_options();
            assert_eq!(peer.pool_vram_limit, args.load_options().pool_vram_limit);
            assert_eq!(peer.pool_ram_limit, args.load_options().pool_ram_limit);
        }
        for bad in ["-0.5", "1.5", "NaN", "1e-1"] {
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--pool-vram",
                    bad
                ])
                .is_err()
            );
            assert!(
                Cli::try_parse_from([
                    "flare",
                    "run",
                    "model.safetensors",
                    "--pool-ram",
                    bad
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn debian_man_page_documents_every_visible_subcommand() {
        use clap::CommandFactory;
        use std::path::Path;

        let man_page_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../packaging/debian/flare.1");
        let man_page = std::fs::read_to_string(&man_page_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", man_page_path.display()));

        let mut in_commands = false;
        let mut documented = Vec::new();
        for line in man_page.lines() {
            if line == ".SH COMMANDS" {
                in_commands = true;
                continue;
            }
            if in_commands && line.starts_with(".SH ") {
                break;
            }
            if in_commands && let Some(command) = line.strip_prefix(".B ") {
                documented.push(command.trim().to_string());
            }
        }

        let visible: Vec<String> = Cli::command()
            .get_subcommands()
            .filter(|sub| !sub.is_hide_set() && sub.get_name() != "help")
            .map(|sub| sub.get_name().to_string())
            .collect();

        assert_eq!(
            documented, visible,
            "packaging/debian/flare.1 .SH COMMANDS must match visible flare subcommands"
        );
    }
}

#[cfg(all(test, unix))]
mod cache_cli_tests {
    use super::*;

    fn parse(arguments: &[&str]) -> CacheArgs {
        let parsed = Cli::try_parse_from(arguments).unwrap();
        match parsed.command {
            Command::Models(args) => args,
            other => panic!("expected cache command, got {other:?}"),
        }
    }

    #[test]
    fn cache_commands_parse_with_the_shared_core_cache_flag() {
        let list = parse(&[
            "flare",
            "models",
            "--core-cache",
            "/cache",
            "list",
            "--json",
            "--offline",
        ]);
        assert_eq!(
            list.core_cache.as_deref(),
            Some(std::path::Path::new("/cache"))
        );
        match list.command {
            CacheCommand::List(CacheList {
                model: None,
                json: true,
                offline: true,
            }) => {}
            other => panic!("unexpected list command: {other:?}"),
        }
        let inspect = parse(&[
            "flare",
            "models",
            "inspect",
            "model@v1",
            "--json",
            "--unverified",
        ]);
        match inspect.command {
            CacheCommand::Inspect(Inspect {
                core,
                json: true,
                unverified: true,
                ..
            }) => {
                assert_eq!(core, PathBuf::from("model@v1"));
            }
            other => panic!("unexpected inspect command: {other:?}"),
        }
        let remove = parse(&["flare", "models", "remove", "model@v1", "--clear-default"]);
        match remove.command {
            CacheCommand::Remove(CacheRemove {
                spec,
                clear_default: true,
            }) => {
                assert_eq!(spec, "model@v1");
            }
            other => panic!("unexpected remove command: {other:?}"),
        }
        assert!(matches!(
            parse(&["flare", "models", "select", "model@v1"]).command,
            CacheCommand::Select(CacheSpec { spec }) if spec == "model@v1"
        ));
        let downloads = parse(&[
            "flare",
            "models",
            "downloads",
            "--cache-dir",
            "/downloads",
            "--json",
        ]);
        match downloads.command {
            CacheCommand::Downloads(CacheDownloads {
                cache_dir: Some(cache_dir),
                json: true,
            }) => assert_eq!(cache_dir, PathBuf::from("/downloads")),
            other => panic!("unexpected downloads command: {other:?}"),
        }
        let gc = parse(&[
            "flare",
            "models",
            "gc",
            "--prune",
            "--json",
            "--downloads",
            "--cache-dir",
            "/downloads",
        ]);
        match gc.command {
            CacheCommand::Gc(CacheGc {
                prune: true,
                json: true,
                downloads: true,
                cache_dir: Some(cache_dir),
            }) => assert_eq!(cache_dir, PathBuf::from("/downloads")),
            other => panic!("unexpected gc command: {other:?}"),
        }
        assert!(matches!(
            parse(&["flare", "models", "gc"]).command,
            CacheCommand::Gc(CacheGc {
                prune: false,
                json: false,
                downloads: false,
                cache_dir: None,
            })
        ));
        assert!(
            Cli::try_parse_from(["flare", "models", "gc", "--cache-dir", "/downloads"]).is_err(),
            "download cache selection requires --downloads"
        );
    }

    #[test]
    fn parallax_command_parses_flags_and_worker_alias() {
        let default_cmd = Cli::try_parse_from(["flare", "parallax"]).unwrap();
        match default_cmd.command {
            Command::Parallax(args) => {
                assert_eq!(args.url, "http://127.0.0.1:8000");
                assert_eq!(args.interval_ms, 500);
                assert!(!args.json);
                assert!(!args.plain);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let explicit = Cli::try_parse_from([
            "flare",
            "parallax",
            "--url",
            "http://127.0.0.1:9001",
            "--interval-ms",
            "250",
            "--json",
        ])
        .unwrap();
        match explicit.command {
            Command::Parallax(args) => {
                assert_eq!(args.url, "http://127.0.0.1:9001");
                assert_eq!(args.interval_ms, 250);
                assert!(args.json);
                assert!(!args.plain);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let alias = Cli::try_parse_from([
            "flare",
            "worker",
            "--url",
            "http://10.0.0.2:8000",
            "--plain",
        ])
        .unwrap();
        match alias.command {
            Command::Parallax(args) => {
                assert_eq!(args.url, "http://10.0.0.2:8000");
                assert!(args.plain);
                assert!(!args.json);
            }
            other => panic!("unexpected alias command: {other:?}"),
        }

        assert!(
            Cli::try_parse_from(["flare", "parallax", "--interval-ms", "50"]).is_err(),
            "interval below 100ms must be rejected"
        );
        assert!(
            Cli::try_parse_from(["flare", "parallax", "--json", "--plain"]).is_err(),
            "--json and --plain must conflict"
        );
    }

    #[test]
    fn rank_options_forward_tensor_parallel() {
        use clap::{CommandFactory, FromArgMatches};
        let cli = Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--tensor-parallel",
            "2",
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(run.rank_options(), vec!["--tensor-parallel", "2"]);

        let matches = Cli::command()
            .try_get_matches_from([
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--tensor-parallel",
                "4",
            ])
            .unwrap();
        let cli = Cli::from_arg_matches(&matches).unwrap();
        let Command::Orbit(orbit) = cli.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Run(run) = orbit.command else {
            panic!("expected orbit run");
        };
        let run_matches = matches
            .subcommand_matches("orbit")
            .unwrap()
            .subcommand_matches("run")
            .unwrap();
        assert_eq!(
            run.rank_options(run_matches),
            vec!["--tensor-parallel", "4"]
        );
    }

    #[test]
    fn download_rank_flag_populates_hub_options_without_colliding_with_run_rank() {
        use clap::CommandFactory;
        Cli::command().debug_assert();

        let cli = Cli::try_parse_from([
            "flare",
            "download",
            "owner/model",
            "--tensor-parallel",
            "4",
            "--rank",
            "1",
        ])
        .unwrap();
        let Command::Download(download) = cli.command else {
            panic!("expected download");
        };
        assert_eq!(download.hub.tensor_parallel, vec![4]);
        assert_eq!(download.hub.rank, Some(1));
        let forwarded: flare::options::HubOptions = (&download.hub).into();
        assert_eq!(forwarded.rank, Some(1));

        let cli = Cli::try_parse_from([
            "flare",
            "models",
            "download",
            "owner/model",
            "--tensor-parallel",
            "4",
            "--rank",
            "2",
        ])
        .unwrap();
        let Command::Models(models) = cli.command else {
            panic!("expected models");
        };
        let CacheCommand::Download(download) = models.command else {
            panic!("expected models download");
        };
        assert_eq!(download.hub.rank, Some(2));

        let cli = Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--rank",
            "0",
            "--rendezvous",
            "head:29800",
            "--prestaged",
        ])
        .unwrap();
        let Command::Run(parsed) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(parsed.rank, Some(0));
        assert_eq!(parsed.hub.rank, None);
    }

    #[test]
    fn deployment_flag_parses_and_forwards_in_rank_options() {
        use clap::{CommandFactory, FromArgMatches};
        Cli::command().debug_assert();

        let cli = Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--deployment",
            "gb202-tp1-pooled",
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(run.deployment.as_deref(), Some("gb202-tp1-pooled"));
        assert_eq!(
            run.rank_options(),
            vec!["--deployment", "gb202-tp1-pooled"]
        );

        let matches = Cli::command()
            .try_get_matches_from([
                "flare",
                "orbit",
                "run",
                "model.safetensors",
                "--deployment",
                "gb10-tp2-fixed",
            ])
            .unwrap();
        let cli = Cli::from_arg_matches(&matches).unwrap();
        let Command::Orbit(orbit) = cli.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Run(run) = orbit.command else {
            panic!("expected orbit run");
        };
        let run_matches = matches
            .subcommand_matches("orbit")
            .unwrap()
            .subcommand_matches("run")
            .unwrap();
        assert_eq!(run.serving.deployment.as_deref(), Some("gb10-tp2-fixed"));
        assert_eq!(
            run.rank_options(run_matches),
            vec!["--deployment", "gb10-tp2-fixed"]
        );
        assert_eq!(run.run_args().deployment.as_deref(), Some("gb10-tp2-fixed"));

        let push_cli = Cli::try_parse_from([
            "flare",
            "orbit",
            "push",
            "model.safetensors",
            "--to",
            "node0",
            "--deployment",
            "gb10-tp1-pooled",
        ])
        .unwrap();
        let Command::Orbit(orbit) = push_cli.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Push(push) = orbit.command else {
            panic!("expected orbit push");
        };
        assert_eq!(push.run_args().deployment.as_deref(), Some("gb10-tp1-pooled"));

        assert!(
            Cli::try_parse_from(["flare", "run", "model.safetensors", "--deployment", ""]).is_err(),
            "empty --deployment ID must be rejected on run"
        );
        assert!(
            Cli::try_parse_from(["flare", "inspect", "model.safetensors", "--deployment", ""])
                .is_err(),
            "empty --deployment ID must be rejected on inspect"
        );
        assert!(
            Cli::try_parse_from([
                "flare",
                "inspect",
                "model.safetensors",
                "--deployment",
                "   ",
            ])
            .is_err(),
            "blank --deployment ID must be rejected on inspect"
        );
    }

    #[test]
    fn orbit_sleep_and_wake_parse_defaults_and_validate_ranges() {
        let sleep_default = Cli::try_parse_from(["flare", "orbit", "sleep"]).unwrap();
        let Command::Orbit(orbit) = sleep_default.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Sleep {
            cluster,
            level,
            timeout,
            group,
        } = orbit.command
        else {
            panic!("expected orbit sleep");
        };
        assert_eq!(cluster, None);
        assert_eq!(level, 1);
        assert_eq!(timeout, 30);
        assert_eq!(group, None);

        let sleep_custom = Cli::try_parse_from([
            "flare",
            "orbit",
            "sleep",
            "--cluster",
            "prod",
            "--level",
            "2",
            "--timeout",
            "90",
            "qwen-tp4",
        ])
        .unwrap();
        let Command::Orbit(orbit) = sleep_custom.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Sleep {
            cluster,
            level,
            timeout,
            group,
        } = orbit.command
        else {
            panic!("expected orbit sleep");
        };
        assert_eq!(cluster.as_deref(), Some("prod"));
        assert_eq!(level, 2);
        assert_eq!(timeout, 90);
        assert_eq!(group.as_deref(), Some("qwen-tp4"));

        assert!(Cli::try_parse_from(["flare", "orbit", "sleep", "--level", "0"]).is_err());
        assert!(Cli::try_parse_from(["flare", "orbit", "sleep", "--level", "3"]).is_err());
        assert!(Cli::try_parse_from(["flare", "orbit", "sleep", "--timeout", "0"]).is_err());

        let wake = Cli::try_parse_from([
            "flare",
            "orbit",
            "wake",
            "--cluster",
            "prod",
            "qwen-tp4",
        ])
        .unwrap();
        let Command::Orbit(orbit) = wake.command else {
            panic!("expected orbit");
        };
        let OrbitCommand::Wake { cluster, group } = orbit.command else {
            panic!("expected orbit wake");
        };
        assert_eq!(cluster.as_deref(), Some("prod"));
        assert_eq!(group.as_deref(), Some("qwen-tp4"));
    }

    #[test]
    fn orbit_phase2_commands_and_agent_no_mdns_parse_cleanly() {
        assert!(matches!(
            Cli::parse_from(["flare", "agent", "--no-mdns"]).command,
            Command::Agent(AgentArgs { no_mdns: true, .. })
        ));
        assert!(matches!(
            Cli::parse_from(["flare", "agent", "install", "--no-mdns"]).command,
            Command::Agent(AgentArgs {
                command: Some(AgentCommand::Install { no_mdns: true, .. }),
                ..
            })
        ));
        assert!(matches!(
            Cli::parse_from(["flare", "orbit", "discover", "--timeout", "5"]).command,
            Command::Orbit(OrbitArgs {
                command: OrbitCommand::Discover { timeout: 5 },
                ..
            })
        ));
        assert!(matches!(
            Cli::parse_from([
                "flare",
                "orbit",
                "check",
                "--cluster",
                "sparks",
                "--roce-ring",
                "--write",
            ])
            .command,
            Command::Orbit(OrbitArgs {
                command: OrbitCommand::Check {
                    cluster: Some(ref c),
                    roce_ring: true,
                    write: true,
                    ..
                },
                ..
            }) if c == "sparks"
        ));
        assert!(Cli::try_parse_from(["flare", "orbit", "check", "--roce-proxy"]).is_err());
        for topology in ["--roce-ring", "--roce-chain"] {
            let parsed = Cli::parse_from(["flare", "orbit", "check", topology, "--roce-proxy"]);
            assert!(matches!(parsed.command, Command::Orbit(OrbitArgs {
                command: OrbitCommand::Check { roce_proxy: true, .. }, ..
            })));
        }
        // --write requires --roce-ring.
        assert!(Cli::try_parse_from(["flare", "orbit", "check", "--write"]).is_err());
        // --roce-ring and --roce-chain conflict.
        assert!(
            Cli::try_parse_from([
                "flare",
                "orbit",
                "check",
                "--roce-ring",
                "--roce-chain",
            ])
            .is_err()
        );
        assert!(matches!(
            Cli::parse_from([
                "flare",
                "orbit",
                "prepare",
                "qwen3.8-27b",
                "--cluster",
                "sparks",
                "--gpu",
                "0",
                "--",
                "--autotune-effort",
                "off",
            ])
            .command,
            Command::Orbit(OrbitArgs {
                command: OrbitCommand::Prepare {
                    ref recipe,
                    cluster: Some(ref c),
                    gpu: Some(0),
                    ref export_options,
                    ..
                },
                ..
            }) if recipe == "qwen3.8-27b"
                && c == "sparks"
                && export_options == &["--autotune-effort", "off"]
        ));
        assert!(matches!(
            Cli::parse_from(["flare", "orbit", "apply", "--dry-run"]).command,
            Command::Orbit(OrbitArgs {
                command: OrbitCommand::Apply { dry_run: true },
                ..
            })
        ));
    }

    #[test]
    fn run_orbit_defaults_matches_clap_parsed_defaults() {
        let mut parsed = match Cli::parse_from(["flare", "run", "placeholder"]).command {
            Command::Run(run) => *run,
            other => panic!("unexpected command: {other:?}"),
        };
        parsed.core = None;
        assert_eq!(format!("{:?}", Run::orbit_defaults()), format!("{parsed:?}"));
    }

    #[test]
    fn prefix_cache_background_batch_bytes_parses_forwards_and_validates() {
        let cli = Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-background-batch-bytes",
            "16M",
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(
            run.serving.prefix_cache_background_batch_bytes,
            Some(16 << 20)
        );
        let opts = run.serving.load_options(None);
        assert_eq!(opts.prefix_cache_background_batch_bytes, Some(16 << 20));
        let forwarded = run.rank_options();
        assert!(forwarded
            .windows(2)
            .any(|w| w == ["--prefix-cache-background-batch-bytes", &(16 << 20).to_string()]));

        // Reject values outside 1M..=16M.
        assert!(Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-background-batch-bytes",
            "512K",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--prefix-cache-background-batch-bytes",
            "32M",
        ])
        .is_err());
    }

    #[test]
    fn scheduler_prefill_tail_balance_flags_override_forward_and_configure() {
        let parse_run = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Command::Run(run) => *run,
            other => panic!("expected Run command, got {other:?}"),
        };

        let default_args = parse_run(&["flare", "run", "model.safetensors"]);
        assert_eq!(default_args.scheduler.scheduler_prefill_tail_balance, None);
        assert!(default_args.scheduler.options().is_empty());
        let mut default_cfg = serde_json::json!({});
        default_args.scheduler.configure(&mut default_cfg);
        assert!(default_cfg.get("scheduler_prefill_tail_balance").is_none());

        let disabled = parse_run(&[
            "flare",
            "run",
            "model.safetensors",
            "--scheduler-prefill-tail-balance",
            "false",
        ]);
        assert_eq!(
            disabled.scheduler.options(),
            vec!["--scheduler-prefill-tail-balance", "false"]
        );
        let mut disabled_cfg = serde_json::json!({});
        disabled.scheduler.configure(&mut disabled_cfg);
        assert_eq!(
            disabled_cfg["scheduler_prefill_tail_balance"],
            serde_json::Value::Bool(false)
        );
        // Forwarded flag round-trips back through clap cleanly.
        let mut forwarded = vec!["flare".into(), "run".into(), "model.safetensors".into()];
        forwarded.extend(disabled.scheduler.options());
        let reparsed = parse_run(&forwarded.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(reparsed.scheduler, disabled.scheduler);

        let enabled = parse_run(&[
            "flare",
            "run",
            "model.safetensors",
            "--scheduler-prefill-tail-balance",
            "true",
        ]);
        assert_eq!(
            enabled.scheduler.options(),
            vec!["--scheduler-prefill-tail-balance", "true"]
        );
        let mut enabled_cfg = serde_json::json!({});
        enabled.scheduler.configure(&mut enabled_cfg);
        assert_eq!(
            enabled_cfg["scheduler_prefill_tail_balance"],
            serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn plan_memory_flags_parse_and_do_not_collide_with_orbit_dry_run() {
        let Command::Run(run) = Cli::try_parse_from([
            "flare",
            "run",
            "model.safetensors",
            "--plan-memory",
            "--plan-free-memory",
            "95G,95G",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Run command");
        };
        assert!(run.plan_memory);
        assert_eq!(run.plan_free_memory, vec![95 << 30, 95 << 30]);

        assert!(
            Cli::try_parse_from([
                "flare",
                "run",
                "model.safetensors",
                "--plan-free-memory",
                "95G",
            ])
            .is_err(),
            "--plan-free-memory must require --plan-memory"
        );
        assert!(
            Cli::try_parse_from(["flare", "run", "model.safetensors", "--dry-run"]).is_err(),
            "flare run must not collide with flare orbit run --dry-run"
        );
        let Command::Orbit(orbit) =
            Cli::try_parse_from(["flare", "orbit", "run", "model.safetensors", "--dry-run"])
                .unwrap()
                .command
        else {
            panic!("expected Orbit command");
        };
        let OrbitCommand::Run(orbit_run) = orbit.command else {
            panic!("expected Orbit run command");
        };
        assert!(orbit_run.dry_run);
        assert!(!orbit_run.run_args().plan_memory);
    }
}
