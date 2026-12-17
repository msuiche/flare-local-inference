/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Serve a prepared model core without a Python interpreter.

#[cfg(unix)]
mod agent_client;
mod cache_commands;
use flare::cache_support;
mod cli;
mod cluster;
mod config;
use flare::download_cache;
#[cfg(unix)]
mod core_cache;
#[cfg(unix)]
mod distribution;
mod doctor;
mod environment;
#[cfg(unix)]
mod fabric;
#[cfg(unix)]
mod fabric_transport;
mod hardware;
mod hub;
mod inspect;
#[cfg(unix)]
mod launch;
#[cfg(unix)]
mod orbit;
mod parallax;
mod plan_memory;
mod trust;
#[cfg(windows)]
use flare::windows;

use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use clap::{CommandFactory, FromArgMatches};
use flare_helios::{
    runtime_core::NativeModel,
    server::{Bootstrap, Server},
    startup::StartupProgress,
};

static STOP: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

#[cfg(all(feature = "roce", not(target_os = "linux")))]
compile_error!("the roce feature requires Linux");

fn main() -> std::process::ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("Error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Target soft `RLIMIT_NOFILE` raised at CLI startup when the hard limit allows it.
/// Large TP directory cores and active serving connections exceed the common Unix 1024 default.
const STARTUP_OPEN_FILE_LIMIT: u64 = 65_536;

fn run() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    flare_helios::raise_open_file_limit(STARTUP_OPEN_FILE_LIMIT);
    let matches = cli::Cli::command().get_matches();
    let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if let cli::Command::DeviceCapabilities { ordinals } = &parsed.command {
        let probed = hardware::probe_capabilities(ordinals);
        println!("{}", serde_json::to_string(&probed)?);
        return Ok(std::process::ExitCode::SUCCESS);
    }
    let home = environment::home_directory()?;
    let config_path = parsed
        .config
        .as_deref()
        .map(|path| config::expand(&home, path))
        .unwrap_or_else(|| home.join(".config/flare/config.toml"));
    let configuration = config::Configuration::load(&config_path, parsed.config.is_some())
        .map_err(|error| error.to_string())?;
    configuration
        .apply(&mut parsed, &matches, &home)
        .map_err(|error| error.to_string())?;
    let mut args = match parsed.command {
        cli::Command::Run(args) => *args,
        cli::Command::Download(args) => {
            hub::run_download(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Inspect(args) => {
            inspect::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Doctor(args) => {
            return Ok(if doctor::run(args, &configuration.roce_selection())? {
                std::process::ExitCode::SUCCESS
            } else {
                std::process::ExitCode::FAILURE
            });
        }
        cli::Command::Models(args) => {
            cache_commands::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Parallax(args) => {
            parallax::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::HardwareRevision { gpu_count } => {
            let devices: Vec<_> = (0..gpu_count).collect();
            environment::configure(&devices)?;
            println!("{}", hardware::detect(gpu_count as usize)?);
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::DeviceCapabilities { .. } => {
            return Err("device-capabilities must be dispatched before config load".into());
        }
        #[cfg(unix)]
        cli::Command::CheckpointTransport { socket } => {
            fabric_transport::run(&socket).map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        #[cfg(windows)]
        cli::Command::Agent(_) => {
            return Err("multi-host serving is not supported on Windows".into());
        }
        #[cfg(windows)]
        cli::Command::Orbit(_) => {
            return Err("orbit is not supported on Windows".into());
        }
        #[cfg(unix)]
        cli::Command::Agent(agent_args) => {
            match agent_args.command {
                None => orbit::agent::serve(
                    &agent_args.listen,
                    orbit::store::AgentDir::new(orbit::store::AgentDir::default_root()),
                    orbit::cache::default_root(),
                    agent_args
                        .core_cache
                        .unwrap_or_else(|| cache_support::default_core_root(&home)),
                    configuration
                        .hub_cache(&home)
                        .unwrap_or_else(|| cache_support::hub_cache_default(&home)),
                    configuration.roce_selection(),
                    configuration.preparation_checkout(&home),
                    !agent_args.no_mdns,
                ),
                Some(cli::AgentCommand::Install {
                    join_code,
                    accept_first,
                    listen,
                    core_cache,
                    no_mdns,
                }) => orbit::agent::install(
                    &listen,
                    join_code.as_deref(),
                    accept_first,
                    core_cache.as_deref(),
                    no_mdns,
                ),
                Some(cli::AgentCommand::Pair {
                    hosts,
                    code,
                    agents_file,
                    controller_key,
                }) => agent_client::Client::open(agents_file.as_deref(), controller_key.as_deref())
                    .and_then(|mut client| client.pair(&hosts, code.as_deref())),
                Some(cli::AgentCommand::Reset) => orbit::agent::reset(),
            }
            .map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        #[cfg(unix)]
        cli::Command::Orbit(orbit_args) => {
            orbit_command(orbit_args, matches.subcommand_matches("orbit").unwrap())
                .map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Trust {
            command:
                cli::TrustCommand::Revoke {
                    fingerprint,
                    trust_store,
                },
        } => {
            trust::revoke(&fingerprint, trust_store.as_deref())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
    };
    #[cfg(windows)]
    if args.rank.is_some()
        || args.rendezvous.is_some()
        || !args.hosts.is_empty()
        || args.roce_ring
        || args.roce_chain
        || args.prestaged
    {
        return Err("multi-host serving is not supported on Windows".into());
    }
    #[cfg(unix)]
    if let (true, Some(path)) = (args.prestaged, args.core.as_ref()) {
        let primary = launch::primary_path(path);
        if !primary.is_file() {
            return Err("--prestaged requires an existing local core on every rank".into());
        }
        args.core = Some(primary);
    }
    let bind = args.bind_address();
    let advertise = !args.no_advertise;
    let cost_cache = !args.scheduler.no_scheduler_cost_cache;
    if args.rank.is_some_and(|rank| rank != 0) {
        args.serving.select_gpus(1);
    }
    let skip_env_for_offline_plan = args.plan_memory
        && !args.plan_free_memory.is_empty()
        && std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.is_empty());
    if !args.gpus.is_empty() && !skip_env_for_offline_plan {
        environment::configure(&args.gpus)?;
    }
    let key = configuration
        .api_key(args.api_key_file.as_deref())
        .map_err(|error| error.to_string())?;
    let mut progress = StartupProgress::stderr();
    #[cfg(unix)]
    let mut launched = None;
    #[cfg(unix)]
    let _lease: Option<flare_helios::core::cache::Entry>;
    #[cfg(unix)]
    let (authorized, mut membership) = if args.rank.is_some_and(|rank| rank != 0) {
        if !args.hosts.is_empty() {
            return Err("--hosts applies only to rank zero".into());
        }
        let received = distribution::peer(&mut args, &mut progress).map_err(|e| e.to_string())?;
        configuration
            .apply_model(&mut args.serving, &received.authorized.model_names()?)
            .map_err(|error| error.to_string())?;
        _lease = received.lease;
        (received.authorized, Some(received.membership))
    } else {
        let (root, authorized, publisher, lease, rank0_capability) =
            load_core_with_config(&mut args, &configuration, &mut progress)?;
        configuration
            .apply_model(&mut args.serving, &authorized.model_names()?)
            .map_err(|error| error.to_string())?;
        if args.plan_memory {
            select_plan_memory_devices(
                &mut args,
                &authorized,
                &mut progress,
                skip_env_for_offline_plan,
            )?;
            progress.finish_animation();
            plan_memory::run(&args, authorized)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        configure_core_devices(&mut args, &authorized, &mut progress)?;
        _lease = lease;
        if let Some((world, _)) = flare_helios::runtime_core::core_cluster(&authorized)
            && !args.stage_only
        {
            cluster::require_transport()?;
            let shape = cluster::Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy);
            shape
                .validate_serving_world(world)
                .map_err(|e| e.to_string())?;
            shape
                .validate_serving_collectives(
                    flare_helios::runtime_core::core_requires_closed_ring_proxy(&authorized),
                )
                .map_err(|e| e.to_string())?;
        }
        if !args.hosts.is_empty() {
            launched = Some(
                launch::Peers::start(&mut args, &authorized, &publisher, &root)
                    .map_err(|e| e.to_string())?,
            );
        }
        let (authorized, membership) = match (
            flare_helios::runtime_core::core_cluster(&authorized),
            args.rendezvous.as_ref(),
        ) {
            (Some(_), Some(_)) => {
                args.rank = Some(0);
                let (authorized, membership) = distribution::root(
                    authorized,
                    &publisher,
                    &root,
                    &args,
                    &progress,
                    rank0_capability,
                )
                .map_err(|e| e.to_string())?;
                (authorized, Some(membership))
            }
            (Some(_), None) => {
                return Err("a multi-host core requires --rendezvous HOST:PORT or --hosts".into());
            }
            (None, Some(_)) => {
                return Err("--rendezvous applies only to a multi-host core".into());
            }
            (None, None) => {
                if args.roce_ring || args.roce_chain {
                    return Err(
                        "--roce-ring and --roce-chain require a multi-host core".into(),
                    );
                }
                (authorized, None)
            }
        };
        (authorized, membership)
    };
    #[cfg(windows)]
    let (authorized, _lease): (
        flare_helios::runtime_core::AuthorizedCore,
        Option<flare_helios::core::cache::Entry>,
    ) = {
        let (_, authorized, _, lease, _) =
            load_core_with_config(&mut args, &configuration, &mut progress)?;
        configuration
            .apply_model(&mut args.serving, &authorized.model_names()?)
            .map_err(|error| error.to_string())?;
        if args.plan_memory {
            select_plan_memory_devices(
                &mut args,
                &authorized,
                &mut progress,
                skip_env_for_offline_plan,
            )?;
            progress.finish_animation();
            plan_memory::run(&args, authorized)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        configure_core_devices(&mut args, &authorized, &mut progress)?;
        (authorized, lease)
    };
    #[cfg(windows)]
    let mut membership: Option<cluster::Membership> = None;
    if args.stage_only {
        #[cfg(unix)]
        if let Some(peers) = launched {
            peers.finish().map_err(|e| e.to_string())?;
        }
        return Ok(std::process::ExitCode::SUCCESS);
    }
    if membership.is_some() {
        cluster::require_transport()?;
    }
    let options = args.load_options();
    let local_devices: Vec<i32> = (0..args.gpus.len() as i32).collect();
    let bypass_performance_check = args.bypass_performance_check;
    let routing = cluster::Routing {
        shape: cluster::Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy),
        links: cluster::Links::from_switch_only(args.serving.roce_switch_only),
        roce: args.serving.roce.clone(),
    };
    let rendezvous = args.rendezvous;
    // SAFETY: The trusted core owners remain live until every rank drains.
    let owner = unsafe {
        struct LocalAgreement {
            bypass_performance_check: bool,
        }
        impl flare_helios::runtime_core::CacheAgreement for LocalAgreement {
            fn caches(&mut self, local: (u64, u64)) -> flare_helios::Result<(u64, u64)> {
                Ok(local)
            }

            fn after_gpu_init(&mut self, pci_bus_ids: &[String]) -> flare_helios::Result<()> {
                if !self.bypass_performance_check && pci_bus_ids.len() > 1 {
                    doctor::check_pcie_tp_after_gpu_init(pci_bus_ids)
                        .map_err(flare_helios::Error::from)?;
                }
                Ok(())
            }
        }
        let mut local = LocalAgreement {
            bypass_performance_check,
        };
        let agreement: &mut dyn flare_helios::runtime_core::CacheAgreement =
            match membership.as_mut() {
                Some(membership) => membership,
                None => &mut local,
            };
        NativeModel::load_agreeing(authorized, &local_devices, &options, &progress, agreement)?
    };
    let cluster = match (owner.cluster().cloned(), membership, rendezvous) {
        (Some(cluster), Some(membership), Some(address)) => Some((cluster, membership, address)),
        (None, None, None) => None,
        _ => return Err("the core's cluster differs from the rank that joined".into()),
    };
    let cluster = match cluster {
        Some((cluster, cluster::Membership::Peer(stream), address)) => {
            serve_peer(owner, &cluster, stream, &address, progress, routing)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        Some((cluster, cluster::Membership::Zero(streams), _)) => Some((cluster, streams)),
        None => None,
    };
    let phase = progress.phase("Read model configuration", None);
    let mut config = owner.server_config().clone();
    config["bind"] = bind.to_string().into();
    if let Some(alpha) = &args.serving.mtp_adaptive_verification_alpha {
        config["mtp_adaptive_verification_alpha"] = alpha.to_json_value();
    }
    config["scheduler_policy"] = args.scheduler_policy.into();
    if let Some(value) = args.scheduler_terminal_value {
        config["scheduler_terminal_value"] = value.into();
    }
    if let Some(price) = args.scheduler_terminal_age_price {
        config["scheduler_terminal_age_price"] = price.into();
    }
    if let Some(fraction) = args.scheduler_checkpoint_extra_work_fraction {
        config["scheduler_checkpoint_extra_work_fraction"] = fraction.into();
    }
    if let Some(idle) = args.sleep_on_idle.filter(|d| !d.is_zero()) {
        config["sleep_on_idle_seconds"] = idle.as_secs().into();
    }
    if let Some(level) = args.sleep_on_idle_level {
        config["sleep_on_idle_level"] = level.to_string().into();
    }
    if args.wake_on_request {
        config["wake_on_request"] = true.into();
    }
    args.scheduler.configure(&mut config);
    if let Some(name) = args.served_model_name {
        config["served_names"] = serde_json::json!([name]);
    }
    config["api_key"] = key.into();
    config["thinking_token_budget"] = serde_json::json!(configuration.thinking_token_budget());
    if let Some(dir) = &args.video_dir {
        config["video_dir"] = dir.to_string_lossy().into_owned().into();
    }
    if let Some(dir) = &args.audio_voices_dir {
        config["audio_voices_dir"] = dir.to_string_lossy().into_owned().into();
    }
    phase.finish(config["model_id"].as_str().unwrap_or_default());
    serve(owner, config, progress, cluster, routing, advertise, cost_cache)?;
    #[cfg(unix)]
    if let Some(peers) = launched {
        peers.finish().map_err(|e| e.to_string())?;
    }
    Ok(std::process::ExitCode::SUCCESS)
}

fn select_plan_memory_devices(
    args: &mut cli::Run,
    core: &flare_helios::runtime_core::AuthorizedCore,
    progress: &mut StartupProgress,
    skip_env: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if args.gpus.is_empty() {
        let local_ranks = if flare_helios::runtime_core::core_cluster(core).is_some() {
            1
        } else {
            flare_helios::runtime_core::rank_needs(core).len()
        };
        args.serving.select_gpus(local_ranks);
        if !skip_env {
            progress.with_animation_paused(|| environment::configure(&args.gpus))?;
        }
    }
    Ok(())
}

fn configure_core_devices(
    args: &mut cli::Run,
    core: &flare_helios::runtime_core::AuthorizedCore,
    progress: &mut StartupProgress,
) -> Result<(), Box<dyn std::error::Error>> {
    if args.gpus.is_empty() {
        let local_ranks = if flare_helios::runtime_core::core_cluster(core).is_some() {
            1
        } else {
            flare_helios::runtime_core::rank_needs(core).len()
        };
        args.serving.select_gpus(local_ranks);
        progress.with_animation_paused(|| environment::configure(&args.gpus))?;
    }
    Ok(())
}

fn local_core_lease(
    path: &std::path::Path,
    core_cache: Option<&std::path::Path>,
) -> Result<Option<flare_helios::core::cache::Entry>, String> {
    use flare_helios::core::cache::Root;

    let cache_root =
        crate::cache_support::model_root(core_cache).map_err(|error| error.to_string())?;
    let canonical_root = cache_root
        .canonicalize()
        .unwrap_or_else(|_| cache_root.clone());
    let canonical_path = path.canonicalize().map_err(|error| error.to_string())?;
    // Do not create or open the cache for unmanaged local paths.
    if !canonical_path.starts_with(&canonical_root) {
        return Ok(None);
    }
    Root::open(&cache_root)
        .map_err(|error| error.to_string())?
        .entry_for_path(&canonical_path)
        .map_err(|error| error.to_string())
}

fn resolve_core_path(
    args: &cli::Run,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        Option<String>,
        Option<flare_helios::core::cache::Entry>,
    ),
    Box<dyn std::error::Error>,
> {
    let core = args.core.as_ref().ok_or("rank zero requires a core")?;
    let mut origin = None;
    let mut lease = None;
    let local =
        if crate::cache_support::explicit_core_path(core).map_err(|error| error.to_string())? {
            None
        } else {
            let cache_root = crate::cache_support::model_root(args.hub.core_cache.as_deref())
                .map_err(|error| error.to_string())?;
            let store = flare_helios::core::cache::Root::open(cache_root)?;
            crate::cache_support::local_model(&store, core)
                .map_err(|error| error.to_string())?
                .map(|(entry, pinned)| hub::refresh_model(&store, entry, pinned, args))
                .transpose()?
        };
    let path = if let Some((entry, repository)) = local {
        origin = repository;
        let directory = entry.directory().to_owned();
        lease = Some(entry);
        directory
    } else if hub::is_repository(core) {
        let text = core.to_str().ok_or("repository must be UTF-8")?;
        origin = Some(hub::repository(text)?.0.to_owned());
        let hub_options = args.hub.clone();
        let entry = hub::download(
            text,
            &hub_options,
            if !args.hosts.is_empty() {
                args.hosts.len() + 1
            } else {
                args.gpus.len()
            },
            &args.publisher_keys,
            args.trust_store.as_deref(),
            &[],
            progress,
        )?;
        let directory = entry.directory().to_path_buf();
        lease = Some(entry);
        directory
    } else {
        if args.hub.revision.is_some()
            || args.hub.filename.is_some()
            || args.hub.cache_dir.is_some()
        {
            return Err(
                "download options apply to Hugging Face origins, not local core paths".into(),
            );
        }
        core.clone()
    };
    let root = path
        .canonicalize()
        .map_err(|e| format!("cannot access core {}: {e}", path.display()))?;
    if lease.is_none() {
        lease = local_core_lease(&root, args.hub.core_cache.as_deref())
            .map_err(|error| error.to_string())?;
    }
    Ok((root, origin, lease))
}

fn load_core_with_config(
    args: &mut cli::Run,
    configuration: &config::Configuration,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        flare_helios::runtime_core::AuthorizedCore,
        flare_helios::runtime_core::Publisher,
        Option<flare_helios::core::cache::Entry>,
        flare_helios::runtime_core::RankCapability,
    ),
    Box<dyn std::error::Error>,
> {
    let (root, origin, lease) = resolve_core_path(args, progress)?;
    let review_options = flare::trust::ReviewOptions {
        publisher_keys: args.publisher_keys.clone(),
        profiles: Vec::new(),
        hub: (&args.hub).into(),
        trust_store: args.trust_store.clone(),
        rank: args.rank.filter(|&rank| rank != 0 || args.prestaged),
        tensor_parallel: None,
        deployment_id: args.deployment.clone(),
        capability_selection: None,
    };
    if let Ok(names) = flare::trust::catalog_model_names(&root, &review_options) {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let had_gpus = !args.gpus.is_empty();
        configuration
            .apply_model(&mut args.serving, &refs)
            .map_err(|error| error.to_string())?;
        if !had_gpus && !args.gpus.is_empty() {
            progress.with_animation_paused(|| environment::configure(&args.gpus))?;
        }
    }
    let (authorized, publisher, rank0_capability) =
        trust::load_for_run(&root, args, progress, origin.as_deref())?;
    Ok((root, authorized, publisher, lease, rank0_capability))
}

#[cfg_attr(not(test), allow(dead_code))]
fn load_core(
    args: &cli::Run,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        flare_helios::runtime_core::AuthorizedCore,
        flare_helios::runtime_core::Publisher,
        Option<flare_helios::core::cache::Entry>,
    ),
    Box<dyn std::error::Error>,
> {
    let (root, origin, lease) = resolve_core_path(args, progress)?;
    let (authorized, publisher, _) =
        trust::load_for_run(&root, args, progress, origin.as_deref())?;
    Ok((root, authorized, publisher, lease))
}

/// Run one `flare orbit` command as the controller on this machine.
#[cfg(unix)]
fn orbit_command(args: cli::OrbitArgs, matches: &clap::ArgMatches) -> Result<(), orbit::Failure> {
    let mut controller =
        orbit::controller::Controller::open(args.orbit_file.as_deref(), args.key_file.as_deref())?;
    match args.command {
        cli::OrbitCommand::Pair { hosts, code } => controller.pair(&hosts, code.as_deref()),
        cli::OrbitCommand::Controllers {
            command: cli::ControllersCommand::Add { name, key },
        } => controller.controllers_add(&name, &key),
        cli::OrbitCommand::Controllers {
            command: cli::ControllersCommand::Remove { key },
        } => controller.controllers_remove(&key),
        cli::OrbitCommand::Status { cluster } => controller.status(cluster.as_deref()),
        cli::OrbitCommand::Ls { cluster } => controller.ls(cluster.as_deref()),
        cli::OrbitCommand::Dashboard { cluster } => {
            orbit::dashboard::run(&controller, cluster.as_deref())
        }
        cli::OrbitCommand::Attach { cluster, group } => {
            controller.attach(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Stop { cluster, group } => {
            controller.stop(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Sleep {
            cluster,
            level,
            timeout,
            group,
        } => controller.sleep(cluster.as_deref(), group.as_deref(), level, timeout),
        cli::OrbitCommand::Wake { cluster, group } => {
            controller.wake(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Rm { group } => controller.remove(&group),
        cli::OrbitCommand::Forget { node } => controller.forget(&node),
        cli::OrbitCommand::Push(push) => controller.push(
            &push.core,
            &push.to,
            push.rank,
            &mut push.run_args(),
            push.transfer_streams,
        ),
        cli::OrbitCommand::Cores { cluster } => controller.cores(cluster.as_deref()),
        cli::OrbitCommand::Discover { timeout } => orbit::controller::Controller::discover(timeout),
        cli::OrbitCommand::Check {
            cluster,
            roce_ring,
            roce_chain,
            roce_proxy,
            roce_switch_only,
            write,
        } => controller
            .check(
                cluster.as_deref(),
                cluster::Shape::from_flags(roce_ring, roce_chain, roce_proxy),
                roce_switch_only,
                write,
            )
            .map(|_| ()),
        cli::OrbitCommand::Prepare {
            recipe,
            cluster,
            gpu,
            rendezvous_port,
            export_options,
        } => controller.prepare(
            &recipe,
            cluster.as_deref(),
            gpu,
            rendezvous_port,
            &export_options,
        ),
        cli::OrbitCommand::Apply { dry_run } => {
            let defaults = cli::Run::orbit_defaults();
            controller.apply(dry_run, &defaults).map(|_| ())
        }
        cli::OrbitCommand::Run(run) => {
            let run_matches = matches.subcommand_matches("run").unwrap();
            controller.run(
                run.core.as_deref(),
                run.cluster.as_deref(),
                orbit::controller::RunOptions {
                    name: run.name.clone(),
                    persistent: run.persistent,
                    nodes: run.nodes.clone(),
                    dry_run: run.dry_run,
                    gpus: if run_matches.value_source("gpus")
                        != Some(clap::parser::ValueSource::CommandLine)
                    {
                        Vec::new()
                    } else {
                        run.serving.gpus.iter().map(|&g| g as u32).collect()
                    },
                    serving: run.rank_options(run_matches),
                    config_memory_limit: run.config_memory_limit,
                    rank_zero: run.rank_zero_options(),
                    roce_ring: run.roce_ring,
                    transfer_streams: run.transfer_streams,
                    roce_chain: run.roce_chain,
                    roce_proxy: run.roce_proxy,
                    executable: run.executable.clone(),
                    detach: run.detach,
                    verify_weights: run.serving.verify_weights,
                    run_args: run.run_args(),
                    spec_digest_override: None,
                },
            )
        }
    }
}

/// Run a peer rank of a multi-host core: join rank zero and replay its coordinated steps until
/// rank zero drains every rank.
fn serve_peer(
    owner: NativeModel,
    cluster: &flare_helios::runtime_core::ClusterRank,
    stream: flare_helios::execution::RankStream,
    address: &str,
    mut progress: StartupProgress,
    routing: cluster::Routing,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut manifest = owner.manifests()?.remove(0);
    let mut joined = cluster::peer(&owner, cluster, stream, &progress, routing)?;
    let records = joined.records.take();
    manifest.collectives = Some(cluster::collectives(&joined.transport));
    progress.complete();
    progress.finish_animation();
    eprintln!(
        "Serving rank {} of {} for rank zero at {address}",
        cluster.rank, cluster.world
    );
    let sleep_controller = owner.sleep_controller();
    // SAFETY: The core owner and the transport stay live until rank zero confirms drain, and
    // are intentionally retained when it does not.
    let shutdown = unsafe {
        flare_helios::execution::serve_rank_with_sleep(
            manifest,
            joined.streams,
            cluster.rank,
            cluster.world,
            Some(sleep_controller),
        )
    };
    if !shutdown.drained {
        std::mem::forget(records);
        std::mem::forget(joined.transport);
        std::mem::forget(owner);
        return Err(match shutdown.error {
            Some(error) => format!("native replay did not drain: {error}"),
            None => "native replay did not drain".into(),
        }
        .into());
    }
    // Rank zero closes its store after every rank drained; the service's transfers use this
    // rank's context and registered staging, which the core owner releases.
    if let Some(records) = records
        && let Err(error) = records.join()
    {
        // The service could not confirm its drain, so its transfers may still
        // use this rank's context and registered staging.
        std::mem::forget(joined.transport);
        std::mem::forget(owner);
        return Err(format!("host prefix record service did not drain: {error}").into());
    }
    // The proxy stops before the core releases the region it posts from.
    drop(joined.transport);
    drop(owner);
    match shutdown.error {
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}

fn serve(
    owner: NativeModel,
    config: serde_json::Value,
    mut progress: StartupProgress,
    cluster: Option<(
        flare_helios::runtime_core::ClusterRank,
        Vec<flare_helios::execution::RankStream>,
    )>,
    routing: cluster::Routing,
    advertise: bool,
    cost_cache: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if cluster.is_none() {
        return serve_local(owner, config, progress, advertise, cost_cache);
    }
    // SAFETY: This executable loads a trusted core and retains its resources
    // until the native server confirms every replay stream has drained.
    let phase = progress.phase("Load tokenizer", None);
    let mut manifests = owner.manifests()?;
    let mut manifest = manifests.remove(0);
    let mut transport = None;
    let peers = match cluster {
        Some((_, streams)) => {
            let joined = cluster::rank_zero(&owner, streams, &progress, routing)?;
            manifest.collectives = Some(cluster::collectives(&joined.transport));
            transport = Some(joined.transport);
            Some(flare_helios::execution::RankPeers::Processes(
                joined.streams,
            ))
        }
        None => (!manifests.is_empty())
            .then_some(flare_helios::execution::RankPeers::Threads(manifests)),
    };
    let bootstrap = Bootstrap::load(&config.to_string(), &manifest)?;
    let vocab = if bootstrap.model.contract.vocabulary > 0 {
        bootstrap.model.contract.vocabulary
    } else {
        bootstrap.model.contract.input_vocabulary
    };
    phase.finish(format!("{vocab} token vocabulary"));
    let phase = progress.phase("Start server", None);
    let context_tokens = bootstrap.model.limits.max_sequence_tokens;
    let server = match unsafe {
        Server::start(
            manifest,
            bootstrap.model,
            bootstrap.frontend,
            bootstrap.images,
            bootstrap.server,
            peers,
        )
    } {
        Ok(server) => {
            server.attach_async_transfers(owner.async_transfer_handles());
            server.attach_sleep_controller(owner.sleep_controller());
            server
        }
        Err(error) => {
            if !error.drained {
                std::mem::forget(transport);
                std::mem::forget(owner);
            }
            return Err(error.message.into());
        }
    };
    phase.finish(format!(
        "http://{} · {context_tokens} tokens/request",
        server.address()
    ));
    progress.complete();
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
    }
    progress.finish_animation();
    let advertisement = advertised(&server, advertise);
    if let Err(error) = server.start_dashboard() {
        eprintln!("Could not start dashboard: {error}");
    }
    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}
    // Clients stop discovering the endpoint before its listener closes.
    drop(advertisement);
    server.stop_dashboard();
    // Allow the terminal multiplexer to finish restoring the main screen.
    std::thread::sleep(Duration::from_millis(50));
    let phase = progress.phase("Shut down server", None);
    let shutdown = server.close();
    if !shutdown.drained {
        std::mem::forget(transport);
        std::mem::forget(owner);
        return Err(match shutdown.error {
            Some(error) => format!("native replay did not drain: {error}"),
            None => "native replay did not drain".into(),
        }
        .into());
    }
    if let Some(error) = shutdown.error {
        return Err(error.into());
    }
    if !STOP.load(Ordering::Relaxed) {
        return Err("native server stopped unexpectedly".into());
    }
    drop(server);
    // The proxy stops before the core releases the region it posts from.
    drop(transport);
    drop(owner);
    phase.finish("");
    Ok(())
}

/// Advertises a started server's HTTP endpoint over mDNS unless `enabled` is false or its
/// listener is bound to a loopback address. A failure is reported and leaves serving unchanged.
fn advertised(server: &Server, enabled: bool) -> Option<flare::mdns::Advertisement> {
    if !enabled {
        return None;
    }
    flare::mdns::Advertisement::start(server).unwrap_or_else(|error| {
        eprintln!("Could not advertise over mDNS: {error}");
        None
    })
}

/// Terminal lifecycle around the same owning server session used by native applications.
fn serve_local(
    owner: NativeModel,
    config: serde_json::Value,
    mut progress: StartupProgress,
    advertise: bool,
    cost_cache: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let phase = progress.phase("Load tokenizer", None);
    let mut loaded = flare_helios::server::LoadedSession::new(owner, config)?;
    #[cfg(target_os = "linux")]
    if cost_cache && let Ok(home) = environment::home_directory() {
        loaded.set_graph_cost_cache_root(home.join(".cache/flare/scheduler-costs"));
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cost_cache;
    loaded.server_config_mut().log_to_stderr = true;
    phase.finish("tokenizer ready");
    let phase = progress.phase("Start server", None);
    let session = loaded.start().map_err(|failure| failure.message)?;
    let server = session.server();
    phase.finish(format!("http://{}", server.address()));
    progress.complete();
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
    }
    #[cfg(windows)]
    unsafe {
        // Loading keeps the default Ctrl-C termination; nothing reads STOP before serving.
        if windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(stop_console), 1) == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    progress.finish_animation();
    let advertisement = advertised(server, advertise);
    if let Err(error) = server.start_dashboard() {
        eprintln!("Could not start dashboard: {error}");
    }
    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}
    // Clients stop discovering the endpoint before its listener closes.
    drop(advertisement);
    server.stop_dashboard();
    std::thread::sleep(Duration::from_millis(50));
    let phase = progress.phase("Shut down server", None);
    let shutdown = session.close();
    if !shutdown.drained {
        return Err(shutdown
            .error
            .unwrap_or_else(|| "native replay did not drain".into())
            .into());
    }
    if let Some(error) = shutdown.error {
        return Err(error.into());
    }
    if !STOP.load(Ordering::Relaxed) {
        return Err("native server stopped unexpectedly".into());
    }
    drop(session);
    phase.finish("");
    Ok(())
}

#[cfg(windows)]
unsafe extern "system" fn stop_console(event: u32) -> i32 {
    use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT};
    if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
        STOP.store(true, Ordering::Relaxed);
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser as _;
    use flare_helios::core::cache::{CoreSource, Root, model_key};
    use flare_helios::core::reader;

    fn run_args(
        core: &Path,
        profile: &Path,
        model_root: &Path,
        trust_store: &Path,
        approved: Option<&flare_helios::runtime_core::Publisher>,
    ) -> crate::cli::Run {
        let mut arguments = vec![
            "flare".to_owned(),
            "run".to_owned(),
            core.to_str().unwrap().to_owned(),
            "--publisher-keys".to_owned(),
            profile.to_str().unwrap().to_owned(),
            "--core-cache".to_owned(),
            model_root.to_str().unwrap().to_owned(),
            "--trust-store".to_owned(),
            trust_store.to_str().unwrap().to_owned(),
            "--offline".to_owned(),
        ];
        if let Some(publisher) = approved {
            arguments.extend([
                "--dangerously-approve-key".to_owned(),
                publisher.fingerprint(),
                "--dangerously-accept-publisher".to_owned(),
                publisher.namespace.clone(),
            ]);
        }
        let cli = crate::cli::Cli::try_parse_from(arguments).unwrap();
        match cli.command {
            crate::cli::Command::Run(run) => *run,
            _ => panic!("expected run command"),
        }
    }

    fn install_fixture(
        core: &Path,
        publisher: &flare_helios::runtime_core::Publisher,
        model_root: &Path,
        entry: &str,
    ) -> (Root, String) {
        let store = Root::open(model_root).unwrap();
        let metadata = reader::Metadata::open(core).unwrap();
        let selections = crate::cache_support::select_deployments(
            &metadata,
            std::slice::from_ref(publisher),
            &[1],
        )
        .unwrap();
        let source = CoreSource::open(core, std::slice::from_ref(publisher), selections[0])
            .unwrap()
            .union(std::slice::from_ref(publisher), &selections)
            .unwrap();
        let installed = store
            .install_core(source, &model_key("owner/offline").unwrap(), entry)
            .unwrap();
        let entry_id = installed.id().to_owned();
        drop(installed);
        (store, entry_id)
    }

    #[test]
    fn actual_load_core_resolves_local_defaults_and_pinned_versions_before_hub() {
        let temp = tempfile::tempdir().unwrap();
        let (core, profile, publisher, _) = crate::hub::tests::signed_payload_fixture(temp.path());
        let model_root = temp.path().join("models");
        let (store, first) = install_fixture(&core, &publisher, &model_root, "first");
        let (_, second) = install_fixture(&core, &publisher, &model_root, "second");
        let model = model_key("owner/offline").unwrap();
        store
            .publish_entry(&store.entry(&model, &second).unwrap())
            .unwrap();
        for (input, expected) in [
            ("owner/offline".to_owned(), second.clone()),
            (format!("owner/offline@{first}"), first),
        ] {
            let mut args = run_args(
                Path::new(&input),
                &profile,
                &model_root,
                &temp.path().join("trust.toml"),
                Some(&publisher),
            );
            args.serving.hub.offline = false;
            args.serving.hub.token_file = Some(temp.path().join("missing-token"));
            let mut progress = flare_helios::startup::StartupProgress::silent();
            let (path, _, _, lease) = super::load_core(&args, &mut progress).unwrap();
            assert_eq!(lease.as_ref().unwrap().id(), expected);
            assert_eq!(
                path,
                lease.as_ref().unwrap().directory().canonicalize().unwrap()
            );
            assert!(store.evict(&model, &expected).is_err());
            assert_eq!(store.resolve(&model).unwrap().unwrap().id(), second);
        }
        let args = run_args(
            Path::new("owner/offline@absent"),
            &profile,
            &model_root,
            &temp.path().join("trust.toml"),
            Some(&publisher),
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        assert!(
            super::load_core(&args, &mut progress)
                .err()
                .unwrap()
                .to_string()
                .contains("absent")
        );
        store.clear_default(&model).unwrap();
        let args = run_args(
            Path::new("owner/offline"),
            &profile,
            &model_root,
            &temp.path().join("trust.toml"),
            Some(&publisher),
        );
        assert!(
            super::load_core(&args, &mut progress)
                .err()
                .unwrap()
                .to_string()
                .contains("no selected default")
        );
    }

    #[test]
    fn actual_load_core_leases_managed_local_entries_and_releases_on_failure() {
        let temp = tempfile::tempdir().unwrap();
        let (core, profile, publisher, _commit) =
            crate::hub::tests::signed_payload_fixture(temp.path());
        let model_root = temp.path().join("flare");
        let trust_store = temp.path().join("trust.toml");
        let key = model_key("owner/offline").unwrap();

        let (store, entry_id) = install_fixture(&core, &publisher, &model_root, "loaded-entry");
        let cached_primary = {
            let entry = store.entry(&key, &entry_id).unwrap();
            let path = entry.directory().join("model.safetensors");
            drop(entry);
            path
        };
        let run = run_args(
            &cached_primary,
            &profile,
            &model_root,
            &trust_store,
            Some(&publisher),
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        let (_, authorized, signing, lease) = super::load_core(&run, &mut progress).unwrap();
        assert!(lease.is_some(), "load_core returned no managed-entry lease");
        assert!(store.evict(&key, &entry_id).is_err());
        drop(lease);
        drop(authorized);
        drop(signing);
        store.evict(&key, &entry_id).unwrap();

        let (store, entry_id) = install_fixture(&core, &publisher, &model_root, "failed-entry");
        let cached_primary = {
            let entry = store.entry(&key, &entry_id).unwrap();
            let path = entry.directory().join("model.safetensors");
            drop(entry);
            path
        };
        let empty_profile = temp.path().join("empty-publisher.json");
        std::fs::write(&empty_profile, b"[]").unwrap();
        let failed_trust_store = temp.path().join("failed-trust.toml");
        let run = run_args(
            &cached_primary,
            &empty_profile,
            &model_root,
            &failed_trust_store,
            None,
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        assert!(
            super::load_core(&run, &mut progress).is_err(),
            "load_core should fail without an accepted signer"
        );
        // The failed load dropped its entry lease, so eviction is possible.
        store.evict(&key, &entry_id).unwrap();
    }
}
