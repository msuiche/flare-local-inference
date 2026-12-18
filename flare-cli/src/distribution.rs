/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Serving bootstrap: exchange rank metadata, distribute verified sparse cores over CX7,
//! then hand the management sockets to the native collective rendezvous.

use crate::{
    cli::Run,
    cluster::Membership,
    core_cache as cache,
    fabric::{self, Failure, Topology},
    fabric_transport::{Endpoint, Relay},
    trust,
};
use flare_helios::core::cache::{self as core_cache, Entry, Root};
use flare_helios::{
    execution::roce_fabric::Selection,
    runtime_core::{self, AuthorizedCore, CoreFormat, NativeResources, Publisher},
    startup::{Phase, StartupProgress},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

// Version 4 adds the prefix pool offer and approval to the rendezvous.
const VERSION: u32 = 4;
const TIMEOUT: Duration = Duration::from_secs(1800);
const IO_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_FRAME: usize = 16 << 20;

#[derive(Serialize, Deserialize)]
struct Join {
    version: u32,
    rank: usize,
    endpoint: Endpoint,
    /// Pre-context GPU and host-RAM capabilities probed on this rank's host; absent on older
    /// version-4 peers.
    #[serde(flatten)]
    capability: runtime_core::RankCapability,
}
#[derive(Clone, Serialize, Deserialize)]
struct FileSpec {
    name: String,
    size: u64,
    ranges: Vec<(u64, u64)>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Plan {
    version: u32,
    rank: usize,
    export: String,
    primary: String,
    directory: String,
    files: Vec<FileSpec>,
    /// Verified identity of rank zero's selected deployment (model/deployment, not a hash).
    #[serde(default)]
    model: String,
    /// Physical device platform name from hardware detection (gb202/gb10).
    #[serde(default)]
    platform: String,
    #[serde(default)]
    tensor_parallel: u32,
    /// Authenticated deployment ID selected by rank zero for payload cores.
    #[serde(default)]
    deployment_id: String,
    /// SHA-256 of rank zero's exact authenticated signed envelope.
    expected_envelope: [u8; 32],
    publisher: Publisher,
    topology: Topology,
    streams: usize,
    stage_only: bool,
    #[serde(default)]
    prestaged: bool,
}
#[derive(Serialize, Deserialize)]
struct Request {
    file: usize,
    ranges: Vec<(u64, u64)>,
}

fn write<T: Serialize>(socket: &mut TcpStream, value: &T) -> Result<(), Failure> {
    let bytes = serde_json::to_vec(value)?;
    if bytes.len() > MAX_FRAME {
        return Err("serving bootstrap frame exceeds 16 MiB".into());
    }
    socket.write_all(&(bytes.len() as u32).to_le_bytes())?;
    socket.write_all(&bytes)?;
    Ok(())
}
fn read<T: DeserializeOwned>(socket: &mut TcpStream) -> Result<T, Failure> {
    let mut length = [0; 4];
    socket.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length) as usize;
    if length > MAX_FRAME {
        return Err("serving bootstrap frame exceeds 16 MiB".into());
    }
    let mut bytes = vec![0; length];
    socket.read_exact(&mut bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}
fn configure(socket: &TcpStream, timeout: Duration) -> Result<(), Failure> {
    socket.set_nodelay(true)?;
    socket.set_read_timeout(Some(timeout))?;
    socket.set_write_timeout(Some(timeout))?;
    Ok(())
}
fn membership(socket: TcpStream) -> Result<flare_helios::execution::RankStream, Failure> {
    socket.set_read_timeout(None)?;
    socket.set_write_timeout(None)?;
    Ok(socket.into())
}
fn endpoint(roce: &Selection) -> Result<(TcpListener, Endpoint), Failure> {
    let listener = TcpListener::bind("0.0.0.0:0")?;
    let endpoint = Endpoint {
        record: fabric::discover(roce)?,
        port: listener.local_addr()?.port(),
    };
    Ok((listener, endpoint))
}

/// Held through serving so agent eviction cannot remove an active rank's core.
pub struct Received {
    pub authorized: AuthorizedCore,
    pub membership: Membership,
    pub lease: Option<Entry>,
}

fn probe_local_rank_capability() -> runtime_core::RankCapability {
    match crate::hardware::probe_capabilities_isolated(&[0]) {
        Ok(probed) => {
            if let Some(err) = probed.probe_error.as_deref() {
                eprintln!("warning: pre-context device capability probe failed: {err}");
            }
            runtime_core::RankCapability {
                device: probed.devices.into_iter().next(),
                host_ram: probed.host_ram.or_else(runtime_core::host_ram_bytes),
            }
        }
        Err(err) => {
            eprintln!("warning: pre-context device capability probe failed: {err}");
            runtime_core::RankCapability {
                device: None,
                host_ram: runtime_core::host_ram_bytes(),
            }
        }
    }
}

/// Negotiate one deployment across all participating ranks' reported capabilities for
/// multi-deployment payload cores, reopening rank zero's authorized core when cluster-wide
/// constraints select a different deployment than rank zero's local-only initial choice.
fn negotiate_cluster_deployment(
    core: AuthorizedCore,
    publisher: &Publisher,
    primary: &Path,
    args: &Run,
    progress: &StartupProgress,
    world: usize,
    rank_capabilities: &[runtime_core::RankCapability],
) -> Result<(AuthorizedCore, Option<runtime_core::SelectedDeployment>), Failure> {
    if args.deployment.is_some()
        || !matches!(
            NativeResources::core_format(primary),
            Ok(CoreFormat::Payload)
        )
    {
        return Ok((core, None));
    }
    let candidates = runtime_core::VerifiedCore::deployment_capabilities(
        primary,
        std::slice::from_ref(publisher),
        None,
    )
    .map_err(|e| e.to_string())?;
    let signed_tp = core
        .identity()
        .ok()
        .map(|id| id.tensor_parallel)
        .filter(|&tp| tp > 0)
        .or_else(|| args.hub.tensor_parallel.first().copied())
        .unwrap_or(world as u32);
    let matching_count = candidates
        .iter()
        .filter(|c| c.cluster_world == Some(world as u32))
        .filter(|c| c.tensor_parallel == signed_tp)
        .count();
    if matching_count <= 1 {
        return Ok((core, None));
    }
    let chosen = runtime_core::select_cluster_deployment(
        &candidates,
        Some(signed_tp),
        rank_capabilities,
        &args.load_options(),
    )
    .map_err(|e| e.to_string())?;
    if core.deployment_id() == Some(chosen.deployment_id.as_str()) {
        return Ok((core, Some(chosen)));
    }
    let expected_envelope = core.envelope_digest();
    let verified = runtime_core::VerifiedCore::open_deployment_id(
        primary,
        std::slice::from_ref(publisher),
        &chosen.deployment_id,
        args.prestaged.then_some(0),
    )
    .map_err(|e| e.to_string())?;
    if verified.envelope_digest() != expected_envelope {
        return Err("core signed envelope changed during cluster deployment negotiation".into());
    }
    let reopened = verified
        .authorize_with_progress(
            &publisher.namespace,
            args.verify_weights,
            true,
            Some(progress),
        )
        .map_err(|e| e.to_string())?;
    Ok((reopened, Some(chosen)))
}

fn effective_initial_shape(args: &Run, core: &AuthorizedCore) -> crate::cluster::Shape {
    let explicit = args.roce_ring || args.roce_chain || args.roce_proxy || args.roce_hairpin;
    if !explicit && runtime_core::core_requires_closed_ring_proxy(core) {
        crate::cluster::Shape::Ring
    } else {
        crate::cluster::Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy)
    }
}

fn validate_serving_roce(args: &Run, core: &AuthorizedCore, world: usize) -> Result<(), Failure> {
    if !args.stage_only {
        let shape = effective_initial_shape(args, core);
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        shape
            .validate_serving_collectives(runtime_core::core_requires_closed_ring_proxy(core))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Join serving ranks using a complete source or independently staged local cores.
/// Returns the negotiated core, cluster membership, and effective RoCE shape (explicit or inferred
/// from rendezvous RDMA endpoints).
pub fn root(
    core: AuthorizedCore,
    publisher: &Publisher,
    primary: &Path,
    args: &Run,
    progress: &StartupProgress,
    local_capability: runtime_core::RankCapability,
) -> Result<(AuthorizedCore, Membership, crate::cluster::Shape), Failure> {
    let (world, _) =
        runtime_core::core_cluster(&core).ok_or("distribution requires a multi-host core")?;
    if !(2..=16).contains(&world) {
        return Err("distribution requires 2..16 ranks".into());
    }
    validate_serving_roce(args, &core, world)?;
    let address = args
        .rendezvous
        .as_deref()
        .ok_or("multi-host serving requires --rendezvous HOST:PORT")?;
    let listener = TcpListener::bind(address)?;
    root_on_with_shape(
        core,
        publisher,
        primary,
        args,
        progress,
        listener,
        endpoint(&args.serving.roce)?,
        local_capability,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn root_on(
    core: AuthorizedCore,
    publisher: &Publisher,
    primary: &Path,
    args: &Run,
    progress: &StartupProgress,
    listener: TcpListener,
    network: (TcpListener, Endpoint),
    local_capability: runtime_core::RankCapability,
) -> Result<(AuthorizedCore, Membership), Failure> {
    let (core, membership, _) = root_on_with_shape(
        core,
        publisher,
        primary,
        args,
        progress,
        listener,
        network,
        local_capability,
    )?;
    Ok((core, membership))
}

fn resolve_distribution_shape(
    records: &[Vec<u8>],
    args: &Run,
    requires_closed_ring_proxy: bool,
    fallback_shape: crate::cluster::Shape,
) -> Result<crate::cluster::Shape, Failure> {
    let explicit_shape =
        args.roce_ring || args.roce_chain || args.roce_proxy || args.roce_hairpin;
    if explicit_shape || args.stage_only {
        return Ok(fallback_shape);
    }
    let links = crate::cluster::Links::from_switch_only(args.serving.roce_switch_only);
    let decoded: Result<Vec<_>, _> = records
        .iter()
        .map(|record| flare_helios::execution::roce_fabric::decode(record))
        .collect();
    match decoded {
        Ok(all_eps) if all_eps.iter().all(|eps| !eps.is_empty()) => {
            flare_helios::execution::roce_fabric::infer_shape(
                &all_eps,
                links,
                requires_closed_ring_proxy,
                None,
            )
            .map_err(|e| e.to_string().into())
        }
        _ => Ok(fallback_shape),
    }
}

#[allow(clippy::too_many_arguments)]
fn root_on_with_shape(
    core: AuthorizedCore,
    publisher: &Publisher,
    primary: &Path,
    args: &Run,
    progress: &StartupProgress,
    listener: TcpListener,
    network: (TcpListener, Endpoint),
    local_capability: runtime_core::RankCapability,
) -> Result<(AuthorizedCore, Membership, crate::cluster::Shape), Failure> {
    let (world, _) =
        runtime_core::core_cluster(&core).ok_or("distribution requires a multi-host core")?;
    if !(2..=16).contains(&world) {
        return Err("distribution requires 2..16 ranks".into());
    }
    validate_serving_roce(args, &core, world)?;
    listener.set_nonblocking(true)?;
    let (network, local) = network;
    let primary_name = primary
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("core filename must be UTF-8")?
        .to_owned();
    let streams = args.transfer_streams.unwrap_or(8) as usize;
    let phase = progress.phase("Wait for tensor-parallel hosts", None);
    let mut peers: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();
    let mut endpoints = vec![local; world];
    let mut rank_capabilities = vec![runtime_core::RankCapability::default(); world];
    rank_capabilities[0] = local_capability;
    let deadline = Instant::now() + TIMEOUT;
    let mut joined = 1;
    while joined < world {
        if crate::STOP.load(Ordering::Acquire) {
            return Err("serving launch cancelled".into());
        }
        if Instant::now() >= deadline {
            return Err("timed out waiting for serving ranks".into());
        }
        match listener.accept() {
            Ok((mut socket, peer_addr)) => {
                if let Err(error) = configure(&socket, IO_TIMEOUT) {
                    eprintln!("ignoring rendezvous probe from {peer_addr}: {error}");
                    continue;
                }
                let join: Join = match read(&mut socket) {
                    Ok(join) => join,
                    Err(error) => {
                        eprintln!("ignoring stray rendezvous connection from {peer_addr}: {error}");
                        continue;
                    }
                };
                if join.version != VERSION
                    || join.rank == 0
                    || join.rank >= world
                    || peers[join.rank].is_some()
                {
                    return Err(
                        "serving rank has an incompatible protocol, duplicate rank, or invalid rank"
                            .into(),
                    );
                }
                endpoints[join.rank] = join.endpoint;
                rank_capabilities[join.rank] = join.capability;
                configure(&socket, TIMEOUT)?;
                peers[join.rank] = Some(socket);
                joined += 1;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20))
            }
            Err(e) => return Err(e.into()),
        }
    }
    let (core, negotiated) = negotiate_cluster_deployment(
        core,
        publisher,
        primary,
        args,
        progress,
        world,
        &rank_capabilities,
    )?;
    let (negotiated_world, export) =
        runtime_core::core_cluster(&core).ok_or("negotiated deployment is not multi-host")?;
    if negotiated_world != world {
        return Err("negotiated deployment cluster size differs from connected ranks".into());
    }
    let mut wait_summary = format!("{} peer ranks", world - 1);
    if let Some(selected) = negotiated {
        wait_summary.push_str(&format!(" · {}", selected.summary));
    }
    phase.finish(wait_summary);
    let signed = core.identity().map_err(|e| e.to_string())?;
    let expected_envelope = core.envelope_digest();
    let platform = if flare_helios::core::naming::PLATFORMS.contains(&signed.hardware.as_str()) {
        signed.hardware.clone()
    } else {
        String::new()
    };
    let (source, specifications) = if args.prestaged {
        (None, Vec::new())
    } else {
        let mut files = Vec::new();
        let mut specifications = Vec::new();
        for rank in 0..world {
            let ranges = runtime_core::rank_ranges(&core, rank).map_err(|e| e.to_string())?;
            let mut specs = Vec::new();
            let mut handles = Vec::new();
            for file in ranges {
                specs.push(FileSpec {
                    name: if file.filename.is_empty() {
                        primary_name.clone()
                    } else {
                        file.filename
                    },
                    size: file.file.metadata()?.len(),
                    ranges: file.ranges,
                });
                handles.push(file.file);
            }
            specifications.push(specs);
            files.push(handles);
        }
        let source = Source::start(files, specifications.clone(), streams)?;
        (Some(source), specifications)
    };
    let endpoint_records: Vec<Vec<u8>> = endpoints.iter().map(|e| e.record.clone()).collect();
    let resolved_shape = resolve_distribution_shape(
        &endpoint_records,
        args,
        runtime_core::core_requires_closed_ring_proxy(&core),
        effective_initial_shape(args, &core),
    )?;
    let (plan_ring, plan_chain, _, plan_hairpin) = resolved_shape.to_flags();
    let topology = Topology::plan_shape(
        &endpoint_records,
        &endpoints.iter().map(|e| e.port).collect::<Vec<_>>(),
        plan_ring,
        plan_chain,
        plan_hairpin,
        args.serving.roce_switch_only,
    )?;
    let relay = source
        .as_ref()
        .map(|source| Relay::start(0, streams, topology.clone(), network, source.port))
        .transpose()?;
    for rank in 1..world {
        let (directory, files) = if args.prestaged {
            (String::new(), Vec::new())
        } else {
            (
                format!("{export}-{}-rank{rank}", specifications[rank][0].size),
                specifications[rank].clone(),
            )
        };
        write(
            peers[rank].as_mut().unwrap(),
            &Plan {
                version: VERSION,
                rank,
                export: export.clone(),
                model: signed.model.clone(),
                platform: platform.clone(),
                tensor_parallel: signed.tensor_parallel,
                deployment_id: core.deployment_id().unwrap_or_default().to_owned(),
                expected_envelope,
                primary: primary_name.clone(),
                directory,
                files,
                publisher: publisher.clone(),
                topology: topology.clone(),
                streams,
                stage_only: args.stage_only,
                prestaged: args.prestaged,
            },
        )?;
    }
    // Every listener exists before any receiver connects; all relays stay alive through this barrier.
    for socket in peers.iter_mut().skip(1).flatten() {
        expect(socket, "ready")?;
    }
    for socket in peers.iter_mut().skip(1).flatten() {
        write(socket, &"transfer")?;
    }
    let phase = progress.phase(
        if args.prestaged {
            "Verify prestaged rank cores"
        } else {
            "Distribute rank cores over CX7"
        },
        None,
    );
    let cancellation = Channels::default();
    for socket in peers.iter().skip(1).flatten() {
        cancellation.add(socket)?;
    }
    thread::scope(|scope| -> Result<(), Failure> {
        let workers = peers
            .iter_mut()
            .skip(1)
            .flatten()
            .map(|s| {
                let cancellation = &cancellation;
                scope.spawn(move || {
                    let result = expect(s, "verified");
                    if result.is_err() {
                        cancellation.stop();
                    }
                    result
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().map_err(|_| "rank receiver panicked")??;
        }
        Ok(())
    })?;
    // Receivers closed their data sockets before acknowledging verification.
    if let Some(source) = source {
        source.finish()?;
    }
    if let Some(relay) = relay {
        relay.finish()?;
    }
    for socket in peers.iter_mut().skip(1).flatten() {
        write(socket, &"serve")?;
    }
    phase.finish("all rank cores verified");
    cancellation.state.lock().unwrap().1.clear();
    Ok((
        core,
        Membership::Zero(
            peers
                .into_iter()
                .skip(1)
                .flatten()
                .map(membership)
                .collect::<Result<_, _>>()?,
        ),
        resolved_shape,
    ))
}
fn expect(socket: &mut TcpStream, expected: &str) -> Result<(), Failure> {
    let message: String = read(socket)?;
    if message != expected {
        return Err(format!("serving bootstrap expected {expected}, received {message}").into());
    }
    Ok(())
}

/// A manually launched peer needs only its rank, rendezvous address, and publisher acceptance.
fn core_cache_root(args: &Run) -> Option<&std::path::Path> {
    args.hub.core_cache.as_deref()
}

/// Fill the peer's selection from the received distribution plan when the user omitted it.
/// An explicit conflicting selection is rejected rather than overwritten.
fn select_plan_tensor_parallel(args: &mut Run, tensor_parallel: u32) -> Result<(), Failure> {
    if tensor_parallel == 0 {
        return Err("serving distribution plan has no tensor-parallel size".into());
    }
    match args.serving.hub.tensor_parallel.as_slice() {
        [] => {
            args.serving.hub.tensor_parallel.push(tensor_parallel);
            Ok(())
        }
        [selected] if *selected == tensor_parallel => Ok(()),
        _ => Err(format!(
            "requested tensor-parallel size {:?} differs from rank zero's plan {tensor_parallel}",
            args.serving.hub.tensor_parallel
        )
        .into()),
    }
}

/// Validate an explicit peer `--deployment` against rank zero's distribution plan.
fn select_plan_deployment(args: &Run, plan_deployment_id: &str) -> Result<(), Failure> {
    let Some(requested) = args.serving.deployment.as_deref() else {
        return Ok(());
    };
    if plan_deployment_id.is_empty() {
        return Err("--deployment applies only to payload-format cores".into());
    }
    if requested != plan_deployment_id {
        return Err(format!(
            "requested deployment {requested:?} differs from rank zero's plan {plan_deployment_id:?}"
        )
        .into());
    }
    Ok(())
}

pub fn peer(args: &mut Run, progress: &mut StartupProgress) -> Result<Received, Failure> {
    let local_capability = probe_local_rank_capability();
    let network = endpoint(&args.serving.roce)?;
    peer_on(args, progress, network, local_capability)
}

fn lease_peer_files(path: &Path, args: &Run) -> Result<Option<Entry>, Failure> {
    let cache_root = cache::model_root(core_cache_root(args))?;
    // A path inside the managed model cache is leased before it is read, so collection and
    // eviction cannot reclaim the entry while this rank serves from it. Caller-owned cores
    // outside the cache remain their own responsibility.
    Root::open(&cache_root)
        .map_err(|e| e.to_string())?
        .entry_for_path(path)
        .map_err(|e| e.to_string().into())
}

fn peer_on(
    args: &mut Run,
    progress: &mut StartupProgress,
    network: (TcpListener, Endpoint),
    local_capability: runtime_core::RankCapability,
) -> Result<Received, Failure> {
    let rank = args.rank.ok_or("a peer requires --rank")?;
    if rank == 0 {
        return Err("rank zero requires a core".into());
    }
    let address = args
        .rendezvous
        .as_deref()
        .ok_or("a peer requires --rendezvous HOST:PORT")?;
    let addresses = address.to_socket_addrs()?.collect::<Vec<_>>();
    let (network, endpoint) = network;
    let deadline = Instant::now() + TIMEOUT;
    // Explicit deployment, TP and publisher approval let a peer verify its own
    // files while rank zero verifies its slice. Retain the lease through serving.
    // Deliver errors at the normal barrier so rank zero sees a failed participant.
    let local = if args.prestaged
        && args.verify_weights
        && args.hub.tensor_parallel.len() == 1
        && args.dangerously_approve_key.is_some()
        && args.dangerously_accept_publisher.is_some()
        && let Some(deployment) = args.deployment.as_deref()
    {
        args.core
            .as_deref()
            .filter(|path| path.is_file())
            .map(|path| {
                let lease = lease_peer_files(path, args)?;
                let (authorized, pending) =
                    trust::preload_deployment(path, args, progress, deployment)
                        .map_err(|e| e.to_string())?;
                Ok::<_, Failure>((authorized, lease, pending))
            })
    } else {
        None
    };
    let mut control = loop {
        if Instant::now() >= deadline {
            let action = if local.is_some() {
                "verifying local files and joining"
            } else {
                "joining"
            };
            let timeout = format!("timed out {action} rank zero at {address}");
            if let Some(Err(error)) = local {
                return Err(format!("{timeout}: {error}").into());
            }
            return Err(timeout.into());
        }
        let socket = addresses
            .iter()
            .find_map(|a| TcpStream::connect_timeout(a, Duration::from_secs(2)).ok());
        if let Some(socket) = socket {
            break socket;
        }
        thread::sleep(Duration::from_millis(100));
    };
    configure(&control, TIMEOUT)?;
    write(
        &mut control,
        &Join {
            version: VERSION,
            rank,
            endpoint,
            capability: local_capability,
        },
    )?;
    let plan: Plan = read(&mut control)?;
    plan.topology.validate()?;
    plan.publisher.validate().map_err(|e| e.to_string())?;
    if plan.version != VERSION
        || plan.rank != rank
        || rank >= plan.topology.links.len()
        || !(1..=64).contains(&plan.streams)
        || (!plan.prestaged && (plan.files.is_empty() || plan.primary != plan.files[0].name))
    {
        return Err("invalid serving distribution plan".into());
    }
    if plan.prestaged != args.prestaged {
        return Err("rank zero and peers must agree on --prestaged".into());
    }
    if args.roce_ring && !plan.topology.ring {
        return Err("rank zero did not select --roce-ring".into());
    }
    if args.roce_chain && !plan.topology.chain {
        return Err("rank zero did not select --roce-chain".into());
    }
    let plan_proxy = crate::cluster::Shape::from_persisted(
        plan.topology.ring,
        plan.topology.chain,
        plan.topology.hairpin,
    )?
    .relays();
    if args.roce_proxy && !plan_proxy {
        return Err("rank zero did not select --roce-proxy".into());
    }
    if args.roce_hairpin && !plan.topology.hairpin {
        return Err("rank zero did not select --roce-hairpin".into());
    }
    if args.serving.roce_switch_only && !plan.topology.switch_only {
        return Err("rank zero did not select --roce-switch-only".into());
    }
    if args.stage_only && !plan.stage_only {
        return Err("rank zero did not select --stage-only".into());
    }
    args.roce_ring = plan.topology.ring;
    args.roce_chain = plan.topology.chain;
    args.roce_proxy = plan_proxy;
    args.roce_hairpin = plan.topology.hairpin;
    args.serving.roce_switch_only = plan.topology.switch_only;
    args.stage_only = plan.stage_only;
    select_plan_tensor_parallel(args, plan.tensor_parallel)?;
    select_plan_deployment(args, &plan.deployment_id)?;
    let relay = if plan.prestaged {
        None
    } else {
        Some(Relay::start(
            rank,
            plan.streams,
            plan.topology.clone(),
            network,
            0,
        )?)
    };
    write(&mut control, &"ready")?;
    expect(&mut control, "transfer")?;
    if let Some(path) = args.core.as_ref().filter(|path| path.is_file()) {
        let (authorized, lease, pending) = match local {
            Some(result) => {
                let (authorized, lease, pending) = result?;
                (authorized, lease, Some(pending))
            }
            None => {
                let lease = lease_peer_files(path, args)?;
                let dep_id =
                    (!plan.deployment_id.is_empty()).then_some(plan.deployment_id.as_str());
                let (authorized, _) = trust::load_deployment(path, args, progress, None, dep_id)
                    .map_err(|e| e.to_string())?;
                (authorized, lease, None)
            }
        };
        verify_local_core(&authorized, &plan)?;
        if let Some(pending) = pending {
            pending.persist().map_err(|e| e.to_string())?;
        }
        write(&mut control, &"verified")?;
        expect(&mut control, "serve")?;
        if let Some(relay) = relay {
            relay.finish()?;
        }
        return Ok(Received {
            authorized,
            membership: Membership::Peer(membership(control)?),
            lease,
        });
    }
    let Some(relay) = relay else {
        return Err("prestaged rank requires its independently verified local core".into());
    };
    let model_root = cache::model_root(core_cache_root(args))?;
    let entry = receive_rank(&model_root, &plan, &relay, progress, rank)?;
    let path = entry.directory().join("model.safetensors");
    let profiles = model_root.join("publishers");
    fs::create_dir_all(&profiles)?;
    let profile = profiles.join(format!("{}.json", plan.publisher.fingerprint()));
    fs::write(&profile, serde_json::to_vec(&vec![&plan.publisher])?)?;
    args.serving.publisher_keys.push(profile);
    let dep_id = (!plan.deployment_id.is_empty()).then_some(plan.deployment_id.as_str());
    let (authorized, _) =
        trust::load_deployment(&path, args, progress, None, dep_id).map_err(|e| e.to_string())?;
    if runtime_core::core_cluster(&authorized) != Some((plan.topology.links.len(), plan.export)) {
        return Err("received core differs from rank zero's export".into());
    }
    if let Some(expected) = &args.core {
        if expected.file_name() != path.file_name() {
            return Err("received core differs from the requested filename".into());
        }
    }
    write(&mut control, &"verified")?;
    expect(&mut control, "serve")?;
    relay.finish()?;
    Ok(Received {
        authorized,
        membership: Membership::Peer(membership(control)?),
        lease: Some(entry),
    })
}

/// Compare a locally supplied authorized core with rank zero's plan.
fn verify_local_core(core: &AuthorizedCore, plan: &Plan) -> Result<(), Failure> {
    if core.envelope_digest() != plan.expected_envelope {
        return Err("local core signed envelope differs from rank zero's core".into());
    }
    let identity = core.identity().map_err(|error| error.to_string())?;
    let cluster_ok = identity.cluster.as_ref().is_some_and(|cluster| {
        cluster.world as usize == plan.topology.links.len() && cluster.export == plan.export
    });
    if identity.model != plan.model
        || identity.tensor_parallel != plan.tensor_parallel
        || !cluster_ok
    {
        return Err("local core differs from the planned verified identity".into());
    }
    Ok(())
}

/// Verify one received rank against the plan using signed metadata only, then hash its stored
/// bytes. Returns the verified core for the caller to retain or discard.
fn verify_plan_metadata(
    path: &Path,
    plan: &Plan,
    rank: usize,
) -> Result<runtime_core::VerifiedCore, Failure> {
    // Open exactly the deployment the sender selected. Payload cores can hold several
    // deployments, so they are opened by topology; legacy cores are one prepared size and use
    // the compatibility constructor. Both keep their normal signature/rank verification.
    let rank_id = u32::try_from(rank).map_err(|_| "rank id exceeds the core rank domain")?;
    let core = match NativeResources::core_format(path).map_err(|e| e.to_string())? {
        CoreFormat::Payload if !plan.deployment_id.is_empty() => {
            runtime_core::VerifiedCore::open_deployment_id(
                path,
                std::slice::from_ref(&plan.publisher),
                &plan.deployment_id,
                Some(rank_id),
            )
        }
        CoreFormat::Payload => runtime_core::VerifiedCore::open_tensor_parallel(
            path,
            std::slice::from_ref(&plan.publisher),
            plan.tensor_parallel,
            Some(rank_id),
        ),
        CoreFormat::Legacy => runtime_core::VerifiedCore::open(
            path,
            std::slice::from_ref(&plan.publisher),
            Some(rank),
        ),
    }
    .map_err(|e| e.to_string())?;
    if core.envelope_digest() != plan.expected_envelope {
        return Err("received rank signed envelope differs from rank zero's core".into());
    }
    let identity = core.identity().map_err(|e| e.to_string())?;
    // Distribution carries one rank of a multi-host core. The signed cluster identity must
    // match the planned world and export exactly; an absent cluster identity is rejected.
    let cluster_ok = identity.cluster.as_ref().is_some_and(|cluster| {
        cluster.world as usize == plan.topology.links.len() && cluster.export == plan.export
    });
    if identity.model != plan.model
        || identity.tensor_parallel != plan.tensor_parallel
        || !cluster_ok
    {
        return Err("received rank differs from the planned verified identity".into());
    }
    Ok(core)
}

/// Re-validate a freshly received rank, including its stored payload bytes.
fn verify_plan_with_evidence(
    path: &Path,
    plan: &Plan,
    rank: usize,
    phase: Option<&Phase>,
    preverified: &core_cache::VerifiedStagedPayloads,
) -> Result<
    (
        runtime_core::VerifiedCore,
        core_cache::VerifiedStagedPayloads,
    ),
    Failure,
> {
    let core = verify_plan_metadata(path, plan, rank)?;
    let evidence = core
        .verify_stored_data_with_preverified(phase, preverified)
        .map_err(|e| e.to_string())?;
    Ok((core, evidence))
}

/// Bytes a full verification reads for this rank, for progress reporting.
fn plan_bytes(plan: &Plan) -> u64 {
    plan.files
        .iter()
        .map(|file| file.size)
        .fold(0u64, u64::saturating_add)
}

const VERIFIED_MARKER: &str = ".flare-verified.json";

/// What a completed full verification covered, so a warm launch can check that the immutable
/// entry has not deviated instead of hashing every payload again.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifiedMarker {
    pub version: u32,
    pub envelope: String,
    pub export: String,
    pub rank: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_parallel: Option<u32>,
    #[serde(default)]
    pub complete: bool,
    pub primary_sha256: String,
    pub files: Vec<VerifiedFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifiedFile {
    pub name: String,
    pub size: u64,
    pub modified_ns: u128,
    pub changed_ns: u128,
    pub inode: u64,
    pub device: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranges: Option<Vec<(u64, u64)>>,
}

/// Sort and coalesce non-empty `(offset, len)` byte ranges into sorted, strictly disjoint
/// `(start, end)` half-open intervals. Returns `None` on endpoint overflow.
pub(crate) fn coalesce_intervals(ranges: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    let mut merged: Vec<(u64, u64)> = ranges.iter().copied().filter(|(_, n)| *n > 0).collect();
    merged.sort_unstable_by_key(|&(start, _)| start);
    let mut coalesced: Vec<(u64, u64)> = Vec::with_capacity(merged.len());
    for (start, len) in merged {
        let end = start.checked_add(len)?;
        if let Some((_, last_end)) = coalesced.last_mut()
            && start <= *last_end
        {
            *last_end = (*last_end).max(end);
        } else {
            coalesced.push((start, end));
        }
    }
    Some(coalesced)
}

/// Coalesce overlapping or adjacent `(offset, len)` byte ranges into sorted disjoint `(offset, len)`
/// pairs, returning `None` on endpoint overflow.
pub(crate) fn coalesce_ranges(ranges: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    let intervals = coalesce_intervals(ranges)?;
    Some(
        intervals
            .into_iter()
            .map(|(start, end)| (start, end - start))
            .collect(),
    )
}

/// Return `true` when every requested byte range `(offset, nbytes)` is fully covered by the
/// byte ranges recorded during verification.
pub(crate) fn ranges_cover(covered: &[(u64, u64)], needed: &[(u64, u64)]) -> bool {
    let Some(coalesced) = coalesce_intervals(covered) else {
        return false;
    };
    intervals_cover(&coalesced, needed)
}

/// Return `true` when pre-coalesced, sorted, disjoint `(cov_start, cov_end)` intervals cover every
/// requested `(offset, nbytes)` range in `O(R log C)` time with checked endpoint arithmetic.
pub(crate) fn intervals_cover(coalesced: &[(u64, u64)], needed: &[(u64, u64)]) -> bool {
    needed.iter().all(|&(offset, nbytes)| {
        if nbytes == 0 {
            return true;
        }
        let Some(need_end) = offset.checked_add(nbytes) else {
            return false;
        };
        let idx = coalesced.partition_point(|&(cov_start, _)| cov_start <= offset);
        idx > 0 && need_end <= coalesced[idx - 1].1
    })
}

fn hex_bytes(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn modified_ns(metadata: &fs::Metadata) -> u128 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_nanos())
}

/// Status-change time. Unlike mtime it cannot be reset by ordinary tools, so a rewritten file
/// that copied its timestamps still fails the marker check.
#[cfg(unix)]
fn changed_ns(metadata: &fs::Metadata) -> u128 {
    use std::os::unix::fs::MetadataExt;
    let seconds = metadata.ctime();
    let nanos = metadata.ctime_nsec();
    if seconds < 0 {
        return 0;
    }
    seconds as u128 * 1_000_000_000 + nanos.max(0) as u128
}

#[cfg(not(unix))]
fn changed_ns(_: &fs::Metadata) -> u128 {
    0
}

#[cfg(unix)]
fn inode_device(metadata: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.ino(), metadata.dev())
}

#[cfg(not(unix))]
fn inode_device(_: &fs::Metadata) -> (u64, u64) {
    (0, 0)
}

/// Hash one file in bounded chunks; the primary of a monolithic core can be tens of GiB.
fn sha256_file(path: &Path) -> Result<[u8; 32], Failure> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut context = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buffer = vec![0u8; 4 << 20];
    let result = (|| -> Result<(), Failure> {
        loop {
            let read = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if read == 0 {
                break;
            }
            context.update(&buffer[..read]);
        }
        Ok(())
    })();
    flare_helios::release_page_cache(&file);
    result?;
    Ok(context
        .finish()
        .as_ref()
        .try_into()
        .expect("SHA-256 digest is 32 bytes"))
}

/// The entry root names the primary `model.safetensors`; every other file keeps its signed name.
fn entry_file_name(plan: &Plan, file: &FileSpec) -> String {
    if file.name == plan.primary {
        "model.safetensors".to_owned()
    } else {
        file.name.clone()
    }
}

/// Bounded maximum serialized size of a verification marker, enforced symmetrically by both the
/// writer and reader. Exceeds `MAX_FRAME` (16 MiB) with margin so every supported serving `Plan`
/// round-trips cleanly after range coalescing without silently missing on reload.
pub(crate) const MAX_VERIFIED_MARKER_BYTES: u64 = 24 * 1024 * 1024;
pub(crate) const RANK_SLICE_MARKER: &str = ".flare-rank-slice";

/// Return a unique metadata-only temporary filename inside `dir` bearing `METADATA_TEMP_PREFIX`
/// so concurrent `Root::collect()` tolerates its atomic rename without sacrificing blob reachability.
pub(crate) fn metadata_temp_path(dir: &Path, tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(
        "{}{tag}.{}.{seq}.tmp",
        core_cache::METADATA_TEMP_PREFIX,
        std::process::id()
    ))
}

/// Atomically write a small read-only metadata file inside `dir` using a `METADATA_TEMP_PREFIX`
/// temporary file so concurrent `Root::collect()` never aborts on the rename.
pub(crate) fn write_metadata_file_atomic(
    dir: &Path,
    file_name: &str,
    contents: &[u8],
) -> std::io::Result<()> {
    let tmp = metadata_temp_path(dir, file_name);
    if let Err(err) = fs::write(&tmp, contents) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(unix)]
    {
        let seal = fs::metadata(&tmp).and_then(|meta| {
            let mut perms = meta.permissions();
            perms.set_readonly(true);
            fs::set_permissions(&tmp, perms)
        });
        if let Err(err) = seal {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    }
    if let Err(err) = fs::rename(&tmp, dir.join(file_name)) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

/// Filename for an independent per-rank peer verification marker stored beside a complete
/// installation. Isolating peer verification evidence per `(rank, deployment_id)` keeps entry
/// completeness intact, avoids read-modify-write races between concurrent peers, and allows
/// fresh `ctime` updates after sibling hardlinks without relaxing other ranks' verification.
pub(crate) fn peer_rank_marker_name(rank: usize, deployment_id: Option<&str>) -> String {
    match deployment_id.filter(|id| !id.is_empty()) {
        Some(dep) => {
            let digest = ring::digest::digest(&ring::digest::SHA256, dep.as_bytes());
            let prefix = hex_bytes(&digest.as_ref()[..8]);
            format!(".flare-verified-rank-{rank}-{prefix}.json")
        }
        None => format!(".flare-verified-rank-{rank}.json"),
    }
}

/// Atomically write the pre-commit rank-slice sentinel inside an exclusively-leased staging
/// directory (single-writer) before `Staging::commit()` fsyncs, seals, and renames the tree into
/// `models/`.
pub(crate) fn write_rank_slice_marker(dir: &Path, rank: usize) -> std::io::Result<()> {
    write_metadata_file_atomic(dir, RANK_SLICE_MARKER, format!("rank={rank}\n").as_bytes())
}

pub(crate) type VerifiedFileRanges = (String, Option<Vec<(u64, u64)>>);

/// Read a bounded regular file without following symlinks or blocking on non-regular files (such
/// as FIFOs). Fails closed if the path is not a regular file or exceeds `max_bytes`.
pub(crate) fn read_regular_file_bounded(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let sym = fs::symlink_metadata(path)?;
    if !sym.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "verified marker is not a regular file",
        ));
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "verified marker is not a regular file",
        ));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "verified marker exceeds size limit",
        ));
    }
    Ok(bytes)
}

/// Record the state a successful full verification covered into `.flare-verified.json`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_verified_marker_for(
    root: &Path,
    envelope: [u8; 32],
    export: &str,
    rank: usize,
    deployment_id: Option<&str>,
    tensor_parallel: Option<u32>,
    complete: bool,
    file_ranges: &[VerifiedFileRanges],
) -> Result<(), Failure> {
    write_verified_marker_at(
        root,
        VERIFIED_MARKER,
        envelope,
        export,
        rank,
        deployment_id,
        tensor_parallel,
        complete,
        file_ranges,
    )
}

/// Record the state a successful full verification covered into `file_name` inside `root`.
/// Coalesces per-file byte ranges and enforces `MAX_VERIFIED_MARKER_BYTES` before writing so the
/// writer never publishes a marker that readers reject.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_verified_marker_at(
    root: &Path,
    file_name: &str,
    envelope: [u8; 32],
    export: &str,
    rank: usize,
    deployment_id: Option<&str>,
    tensor_parallel: Option<u32>,
    complete: bool,
    file_ranges: &[VerifiedFileRanges],
) -> Result<(), Failure> {
    let primary_sha256 = hex_bytes(&sha256_file(&root.join("model.safetensors"))?);
    let mut files = Vec::with_capacity(file_ranges.len());
    for (name, ranges) in file_ranges {
        let metadata = fs::metadata(root.join(name)).map_err(|e| e.to_string())?;
        let (inode, device) = inode_device(&metadata);
        let coalesced = match ranges {
            Some(raw) => Some(
                coalesce_ranges(raw)
                    .ok_or_else(|| Failure::from("verified marker range overflows u64"))?,
            ),
            None => None,
        };
        files.push(VerifiedFile {
            name: name.clone(),
            size: metadata.len(),
            modified_ns: modified_ns(&metadata),
            changed_ns: changed_ns(&metadata),
            inode,
            device,
            ranges: coalesced,
        });
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    let marker = VerifiedMarker {
        version: 2,
        envelope: hex_bytes(&envelope),
        export: export.to_owned(),
        rank,
        deployment_id: deployment_id.map(str::to_owned),
        tensor_parallel,
        complete,
        primary_sha256,
        files,
    };
    persist_verified_marker_at(root, file_name, &marker)
}

fn persist_verified_marker_at(
    root: &Path,
    file_name: &str,
    marker: &VerifiedMarker,
) -> Result<(), Failure> {
    let payload = serde_json::to_vec(marker).map_err(|e| e.to_string())?;
    if payload.len() as u64 > MAX_VERIFIED_MARKER_BYTES {
        return Err(format!(
            "verified marker {file_name} ({} bytes) exceeds maximum size ({MAX_VERIFIED_MARKER_BYTES} bytes)",
            payload.len()
        )
        .into());
    }
    write_metadata_file_atomic(root, file_name, &payload).map_err(|e| e.to_string().into())
}

fn write_verified_marker(
    root: &Path,
    plan: &Plan,
    rank: usize,
    deployment_id: Option<&str>,
) -> Result<(), Failure> {
    let file_ranges: Vec<VerifiedFileRanges> = plan
        .files
        .iter()
        .map(|file| (entry_file_name(plan, file), Some(file.ranges.clone())))
        .collect();
    let effective_deployment = deployment_id
        .filter(|id| !id.is_empty())
        .or_else(|| (!plan.deployment_id.is_empty()).then_some(plan.deployment_id.as_str()));
    let complete = plan_is_complete(plan, rank);
    // When verifying a peer rank against a complete installation (no `.flare-rank-slice` sentinel,
    // whether installed via `install_core` without `.flare-verified.json` or published complete by
    // Orbit), persist an independent per-rank verification record instead of writing or mutating
    // the entry-wide `.flare-verified.json`. This preserves canonical discoverability for rank 0,
    // eliminates concurrent peer read-modify-write races, and records fresh `ctime` evidence for
    // the files/ranges actually reverified after sibling hardlinks.
    if !complete && !root.join(RANK_SLICE_MARKER).is_file() {
        let marker_name = peer_rank_marker_name(rank, effective_deployment);
        return write_verified_marker_at(
            root,
            &marker_name,
            plan.expected_envelope,
            &plan.export,
            rank,
            effective_deployment,
            (plan.tensor_parallel > 0).then_some(plan.tensor_parallel),
            false,
            &file_ranges,
        );
    }
    write_verified_marker_at(
        root,
        VERIFIED_MARKER,
        plan.expected_envelope,
        &plan.export,
        rank,
        effective_deployment,
        (plan.tensor_parallel > 0).then_some(plan.tensor_parallel),
        complete,
        &file_ranges,
    )
}

/// True when `receive_rank` verified the entire deployment (TP == 1, rank 0, and every planned
/// file transferred whole). Shared between pre-commit `.flare-rank-slice` stamping and
/// `.flare-verified.json` marker creation.
fn plan_is_complete(plan: &Plan, rank: usize) -> bool {
    rank == 0
        && plan.tensor_parallel == 1
        && !plan.files.is_empty()
        && plan
            .files
            .iter()
            .all(|file| ranges_cover(&file.ranges, &[(0, file.size)]))
}

/// Confirm every file recorded in `marker` still matches its on-disk size, inode, device,
/// modification time, and sealed read-only mode. Intentionally ignores `ctime` (`changed_ns`)
/// because linking or unlinking sibling cache entries sharing a deduplicated `blobs/` inode bumps
/// `ctime` without altering file bytes.
pub(crate) fn verified_marker_files_match_disk(root: &Path, marker: &VerifiedMarker) -> bool {
    if marker.files.is_empty() {
        return false;
    }
    for expected in &marker.files {
        let Ok(metadata) = fs::symlink_metadata(root.join(&expected.name)) else {
            return false;
        };
        if !metadata.file_type().is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (metadata.permissions().mode() & 0o222) != 0 {
                return false;
            }
        }
        let (inode, device) = inode_device(&metadata);
        if metadata.len() != expected.size
            || modified_ns(&metadata) != expected.modified_ns
            || inode != expected.inode
            || device != expected.device
        {
            return false;
        }
    }
    true
}

/// True when the entry still matches the exact deployment, rank, file identities, and byte
/// ranges its last full verification covered (either via the entry-wide `.flare-verified.json` or,
/// for peer ranks on a complete installation, via the independent per-rank verification record).
fn verified_marker_matches(
    root: &Path,
    plan: &Plan,
    rank: usize,
    verified_deployment_id: Option<&str>,
) -> bool {
    if verified_marker_file_matches(root, VERIFIED_MARKER, plan, rank, verified_deployment_id) {
        return true;
    }
    if rank > 0 {
        let expected_deployment = verified_deployment_id
            .filter(|id| !id.is_empty())
            .or_else(|| (!plan.deployment_id.is_empty()).then_some(plan.deployment_id.as_str()));
        let peer_marker = peer_rank_marker_name(rank, expected_deployment);
        if verified_marker_file_matches(root, &peer_marker, plan, rank, verified_deployment_id) {
            return true;
        }
    }
    false
}

fn verified_marker_file_matches(
    root: &Path,
    marker_file: &str,
    plan: &Plan,
    rank: usize,
    verified_deployment_id: Option<&str>,
) -> bool {
    let Ok(bytes) = read_regular_file_bounded(&root.join(marker_file), MAX_VERIFIED_MARKER_BYTES)
    else {
        return false;
    };
    let Ok(marker) = serde_json::from_slice::<VerifiedMarker>(&bytes) else {
        return false;
    };
    if marker.version != 2
        || marker.envelope != hex_bytes(&plan.expected_envelope)
        || marker.export != plan.export
        || (!marker.complete && marker.rank != rank)
        || marker.files.len() < plan.files.len()
    {
        return false;
    }
    let expected_deployment = verified_deployment_id
        .filter(|id| !id.is_empty())
        .or_else(|| (!plan.deployment_id.is_empty()).then_some(plan.deployment_id.as_str()));
    if let Some(dep) = expected_deployment {
        if marker.deployment_id.as_deref() != Some(dep) {
            return false;
        }
    } else if plan.tensor_parallel > 0 {
        if marker.tensor_parallel != Some(plan.tensor_parallel) {
            return false;
        }
        let primary_path = root.join("model.safetensors");
        if flare_helios::core::reader::declared_format(&primary_path)
            .ok()
            .flatten()
            .as_deref()
            == Some(flare_helios::core::container::PAYLOAD_FORMAT)
        {
            let Ok(doc) = flare_helios::runtime_core::unverified_metadata(
                &primary_path,
                flare_helios::runtime_core::InspectionOptions::default(),
                None,
            ) else {
                return false;
            };
            let Some(deployments) = doc["deployments"].as_array() else {
                return false;
            };
            let matching_tp = deployments
                .iter()
                .filter(|d| d["tensor_parallel"].as_u64() == Some(plan.tensor_parallel as u64))
                .count();
            if matching_tp > 1 {
                return false;
            }
        }
    }
    if plan.tensor_parallel > 0
        && marker
            .tensor_parallel
            .is_some_and(|tp| tp != plan.tensor_parallel)
    {
        return false;
    }
    // Cheap identity checks first: a file that was replaced, truncated, or rewritten fails
    // without reading its contents. Match by filename so marker generation order cannot cause
    // false misses on multi-file cores.
    let by_name: std::collections::BTreeMap<&str, &VerifiedFile> = marker
        .files
        .iter()
        .map(|file| (file.name.as_str(), file))
        .collect();
    if by_name.len() != marker.files.len() {
        return false;
    }
    for file in &plan.files {
        let name = entry_file_name(plan, file);
        let Some(expected) = by_name.get(name.as_str()) else {
            return false;
        };
        let Some(recorded_ranges) = expected.ranges.as_deref() else {
            return false;
        };
        if !ranges_cover(recorded_ranges, &file.ranges) {
            return false;
        }
        let Ok(metadata) = fs::symlink_metadata(root.join(&expected.name)) else {
            return false;
        };
        if !metadata.file_type().is_file() {
            return false;
        }
        let (inode, device) = inode_device(&metadata);
        if metadata.len() != expected.size
            || modified_ns(&metadata) != expected.modified_ns
            || changed_ns(&metadata) != expected.changed_ns
            || inode != expected.inode
            || device != expected.device
        {
            return false;
        }
    }
    // The entry primary anchors the core: hash it even when metadata is unchanged.
    match sha256_file(&root.join("model.safetensors")) {
        Ok(primary) => marker.primary_sha256 == hex_bytes(&primary),
        Err(_) => false,
    }
}

fn receiver_candidate(platform: &str, tensor_parallel: u32) -> Result<String, Failure> {
    use flare_helios::core::naming;
    let now = std::time::SystemTime::now();
    if naming::PLATFORMS.contains(&platform) {
        return naming::candidate(platform, tensor_parallel, now).ok_or(
            "receiver naming requires a supported platform and tensor-parallel size".into(),
        );
    }
    naming::unknown_device_candidate(&[tensor_parallel], now)
        .ok_or("receiver naming requires a tensor-parallel size".into())
}

/// True when `entry` holds every regular file requested by `plan` at its exact logical length.
fn entry_has_all_plan_files(entry: &Entry, plan: &Plan) -> bool {
    let dir = entry.directory();
    !plan.files.is_empty()
        && plan.files.iter().all(|file| {
            let relative = entry_file_name(plan, file);
            flare_helios::core::container::validate_relative_path(&relative).is_ok()
                && fs::symlink_metadata(dir.join(relative))
                    .is_ok_and(|meta| meta.file_type().is_file() && meta.len() == file.size)
        })
}

/// True when `dir` is either an unmarked complete installation or a sparse rank slice stamped
/// specifically for `rank`. Foreign `.flare-rank-slice` entries and corrupt/non-regular sentinels
/// are rejected in O(1) before metadata or stored-data verification.
fn entry_rank_slice_allows(dir: &Path, rank: usize) -> bool {
    let sentinel = dir.join(RANK_SLICE_MARKER);
    match fs::symlink_metadata(&sentinel) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
        Ok(meta) if meta.file_type().is_file() => {
            let Ok(bytes) = read_regular_file_bounded(&sentinel, 64) else {
                return false;
            };
            std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.trim().strip_prefix("rank="))
                .and_then(|r| r.parse::<usize>().ok())
                == Some(rank)
        }
        _ => false,
    }
}

/// Resolve and verify an already-published entry in `root` for `rank`.
///
/// Checks rank-scoped source refs (`<export>-rank<rank>`, `orbit:<dir>`), complete-core refs
/// staged by `flare orbit push` (`<export>-complete`), and canonical envelope-matching entries
/// under `models/<model-key>/` in priority order. Every candidate retains a shared cache lease
/// while inspected and re-authenticates signed metadata plus either a matching verification
/// marker or full stored-data verification.
fn resolve_warm_rank_entry(
    root: &Root,
    plan: &Plan,
    rank: usize,
    progress: &StartupProgress,
) -> Result<Option<(Entry, bool)>, Failure> {
    let mut seen = std::collections::HashSet::new();
    let mut verified = |entry: &Entry| {
        if !seen.insert((entry.model().to_owned(), entry.id().to_owned()))
            || !entry_rank_slice_allows(entry.directory(), rank)
            || !entry_has_all_plan_files(entry, plan)
        {
            return false;
        }
        let dir = entry.directory();
        let Ok(core) = verify_plan_metadata(&dir.join("model.safetensors"), plan, rank) else {
            return false;
        };
        let deployment = core.deployment_id();
        if verified_marker_matches(dir, plan, rank, deployment) {
            return true;
        }
        let phase = progress.phase("Verify cached rank core", Some(plan_bytes(plan)));
        if core.verify_stored_data_with_progress(Some(&phase)).is_err() {
            phase.finish("mismatch");
            return false;
        }
        // A read-only cache can still serve verified bytes without a fast-path marker.
        let _ = write_verified_marker(dir, plan, rank, deployment);
        phase.finish(format!("rank {rank}"));
        true
    };

    // Resolve one lease at a time. A valid rank ref must not depend on unrelated versions.
    let selectors = [
        Some(format!("{}-rank{rank}", plan.export)),
        (!plan.directory.is_empty()).then(|| format!("orbit:{}", plan.directory)),
        Some(format!("{}-complete", plan.export)),
    ];
    for (index, selector) in selectors.into_iter().flatten().enumerate() {
        if let Some((record, entry)) = root
            .resolve_source_ref_record(&selector)
            .map_err(|e| e.to_string())?
            && (plan.expected_envelope == [0; 32]
                || record.expected_envelope().is_none_or(|env| env == plan.expected_envelope))
            && verified(&entry)
        {
            return Ok(Some((entry, index != 0)));
        }
    }
    if plan.expected_envelope != [0; 32]
        && let Ok(model_key) = core_cache::model_key(&plan.model)
    {
        for entry in root
            .entries_matching_envelope(&model_key, plan.expected_envelope)
            .map_err(|e| e.to_string())?
        {
            if verified(&entry) {
                // A bare rank ref would make an unmarked complete installation look sparse.
                let safe_to_tag = entry.directory().join(VERIFIED_MARKER).is_file()
                    || entry.directory().join(RANK_SLICE_MARKER).is_file()
                    || root.source_refs().ok().is_some_and(|refs| {
                        refs.iter().any(|r| {
                            r.model() == entry.model()
                                && r.entry() == entry.id()
                                && r.selector().ends_with("-complete")
                        })
                    });
                return Ok(Some((entry, safe_to_tag)));
            }
        }
    }
    Ok(None)
}

/// Receive, verify, and publish one sparse rank core inside the model cache transaction.
///
/// Warm reuse resolves rank-scoped refs (`<export>-rank<rank>`, `orbit:<dir>`), complete Orbit
/// pre-staged entries (`<export>-complete`), and canonical envelope-matching entries under
/// `models/<model-key>/`, re-validating signed metadata and verification markers before use.
/// A miss stages directly inside a [`core_cache::Staging`] tree: it fetches the primary file
/// first, authenticates signed metadata, pre-stages verified companions by hardlink from the
/// shared `helios::core::cache` `blobs/` store, fetches only the remaining uncached companions
/// over CX7, verifies stored data, deduplicates newly fetched companions into `blobs/`, commits
/// the entry, records the source reference, and selects the entry only after publication. The
/// returned `Entry` lease must be retained through serving.
fn receive_rank(
    model_root: &Path,
    plan: &Plan,
    relay: &Relay,
    progress: &StartupProgress,
    rank: usize,
) -> Result<Entry, Failure> {
    let root = Root::open(model_root).map_err(|e| e.to_string())?;
    let selector = format!("{}-rank{rank}", plan.export);
    if let Some((entry, publish_rank_ref)) = resolve_warm_rank_entry(&root, plan, rank, progress)? {
        if publish_rank_ref {
            let _ = root.publish_source_ref(&selector, &plan.export, &entry, plan.expected_envelope);
        }
        // Warm reuse is a successful acquisition: it moves the selected default like a fresh
        // download, under the same atomic last-writer-wins ref semantics.
        root.publish_entry(&entry).map_err(|e| e.to_string())?;
        return Ok(entry);
    }
    {
        for file in &plan.files {
            cache::validate_ranges(file.size, &file.ranges)?;
        }
        if plan.model.is_empty() || plan.tensor_parallel == 0 {
            return Err("rank plan lacks verified model/deployment identity".into());
        }
        if plan.files.is_empty() || plan.files[0].name != plan.primary {
            return Err("rank plan lacks a primary file".into());
        }
        let model = core_cache::model_key(&plan.model).map_err(|e| e.to_string())?;
        let candidate = receiver_candidate(&plan.platform, plan.tensor_parallel)?;
        let staging = root
            .stage_named(&model, &candidate)
            .map_err(|e| e.to_string())?;
        let (verified_payloads, verified_deployment) = {
            let phase = progress.phase("Receive rank core over CX7", None);
            let received = receive_rank_into_staging(&root, &staging, plan, relay, rank).and_then(
                |prestaged_verified| {
                    let path = staging.directory().join("model.safetensors");
                    let verify = progress.phase("Verify rank core", Some(plan_bytes(plan)));
                    let (core, evidence) = verify_plan_with_evidence(
                        &path,
                        plan,
                        rank,
                        Some(&verify),
                        &prestaged_verified,
                    )?;
                    let verified_deployment = core.deployment_id().map(str::to_owned);
                    verify.finish(format!("rank {rank} verified"));
                    Ok((evidence, verified_deployment))
                },
            );
            let result = match received {
                Ok(result) => result,
                Err(error) => {
                    staging.abort();
                    return Err(error);
                }
            };
            phase.finish(format!("rank {rank} verified"));
            result
        };
        if let Err(error) = root.deduplicate_staged_payloads_verified(&staging, &verified_payloads)
        {
            staging.abort();
            return Err(error.to_string().into());
        }
        if !plan_is_complete(plan, rank)
            && let Err(error) = write_rank_slice_marker(staging.directory(), rank)
        {
            staging.abort();
            return Err(error.to_string().into());
        }
        let entry = staging.commit().map_err(|e| e.to_string())?;
        // Publication seals every file read-only, which changes its status time, so the marker
        // is recorded against the committed entry. It only enables the next launch's fast path;
        // never fail a verified rank because its cache cannot record one.
        let _ = write_verified_marker(
            entry.directory(),
            plan,
            rank,
            verified_deployment.as_deref(),
        );
        if let Err(error) =
            root.publish_source_ref(&selector, &plan.export, &entry, plan.expected_envelope)
        {
            // The entry is not yet selected; report the original failure and any cleanup conflict.
            let (model_key, entry_id) = (entry.model().to_owned(), entry.id().to_owned());
            drop(entry);
            return match root.remove(&model_key, &entry_id, false) {
                Ok(()) => Err(error.to_string().into()),
                Err(cleanup) => Err(format!(
                    "{error}; unselected cache entry {model_key}/{entry_id} could not be removed: {cleanup}"
                )
                .into()),
            };
        }
        // A verified rank core is complete for this host; select it only after publication.
        root.publish_entry(&entry).map_err(|e| e.to_string())?;
        Ok(entry)
    }
}

fn fetch_file_into_staging(
    staging: &core_cache::Staging,
    sockets: &[Mutex<TcpStream>],
    channels: &Channels,
    streams: usize,
    file_index: usize,
    relative: &str,
    file: &FileSpec,
) -> Result<(), Failure> {
    let write_result = staging.write_atomic(relative, |temp| {
        cache::write_ranges_parallel(
            temp,
            &file.name,
            file.size,
            &file.ranges,
            None,
            streams,
            |stream, ranges| {
                let result = (|| -> Result<Payload<'_>, Failure> {
                    let mut socket = sockets[stream].lock().unwrap();
                    write(
                        &mut socket,
                        &Request {
                            file: file_index,
                            ranges: ranges.to_vec(),
                        },
                    )?;
                    let mut bytes = [0; 8];
                    socket.read_exact(&mut bytes)?;
                    let remaining = u64::from_le_bytes(bytes);
                    if remaining != cache::range_bytes(ranges) {
                        return Err("core range length differs".into());
                    }
                    Ok(Payload {
                        socket: socket.try_clone()?,
                        remaining,
                        channels,
                    })
                })();
                if result.is_err() {
                    channels.stop();
                }
                result
            },
        )
        .map_err(|err| flare_helios::Error::from(err.to_string()))
    });
    write_result
        .map(|_| ())
        .map_err(|err| Failure::from(err.to_string()))
}

/// Authenticate `primary_path` against `plan` without opening companion files, so mismatched
/// envelopes, publishers, deployments, or cluster identities fail fast before transferring
/// companion payloads or touching `blobs/`.
fn authenticate_staged_primary(primary_path: &Path, plan: &Plan, rank: usize) -> Result<(), Failure> {
    let format = flare_helios::core::reader::declared_format(primary_path)
        .map_err(|e| Failure::from(e.to_string()))?;
    match format.as_deref() {
        Some(flare_helios::core::container::PAYLOAD_FORMAT) => {
            let metadata = flare_helios::core::reader::Metadata::open(primary_path)
                .map_err(|e| Failure::from(e.to_string()))?;
            if flare_helios::core::protection::sha256(&metadata.envelope) != plan.expected_envelope
            {
                return Err("received rank signed envelope differs from rank zero's core".into());
            }
            let catalog = flare_helios::core::protection::verify_metadata(
                &metadata,
                std::slice::from_ref(&plan.publisher),
                flare_helios::core::protection::Selection::Catalog,
            )
            .map_err(|e| Failure::from(e.to_string()))?;
            if catalog.core().model_identity != plan.model {
                return Err("received rank differs from the planned verified identity".into());
            }
            let rank_id =
                u32::try_from(rank).map_err(|_| "rank id exceeds the core rank domain")?;
            let mut matched = false;
            for index in 0..catalog.deployment_count() {
                let Ok(verified_dep) = catalog.verify_deployment(index, Some(rank_id)) else {
                    continue;
                };
                let Some(dep) = verified_dep.deployment() else {
                    continue;
                };
                if !plan.deployment_id.is_empty() && dep.deployment_id != plan.deployment_id {
                    continue;
                }
                let cluster_ok = dep.cluster.as_ref().is_some_and(|cluster| {
                    cluster.world as usize == plan.topology.links.len()
                        && cluster.export_id == plan.export
                });
                if dep.tensor_parallel == plan.tensor_parallel && cluster_ok {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return Err("received rank differs from the planned verified identity".into());
            }
            Ok(())
        }
        Some("flare" | "flare-snapshot") => flare_helios::runtime_core::authenticate_legacy_envelope(
            primary_path,
            Some(plan.expected_envelope),
            &plan.publisher,
        )
        .map(|_| ())
        .map_err(|e| match e {
            flare_helios::runtime_core::LegacyEnvelopeAuthError::StaleOrCorrupt(reason)
            | flare_helios::runtime_core::LegacyEnvelopeAuthError::PublisherMismatch(reason) => {
                Failure::from(reason)
            }
        }),
        _ => Err("received rank primary is not a recognized signed core format".into()),
    }
}

/// Receive one rank's files directly into `staging` using a single channel session:
///
/// 1. Fetch `plan.files[0]` (`model.safetensors`) atomically into `staging`.
/// 2. Authenticate signed metadata immediately so tampered or mismatched plans fail fast before
///    transferring companion weights.
/// 3. Pre-stage verified whole-file companions directly from `root`'s `blobs/` store by hardlink.
/// 4. Fetch only the remaining uncached companions over the already-open channels.
fn receive_rank_into_staging(
    root: &Root,
    staging: &core_cache::Staging,
    plan: &Plan,
    relay: &Relay,
    rank: usize,
) -> Result<core_cache::VerifiedStagedPayloads, Failure> {
    let (channels, sockets) = open_rank_channels(plan, relay)?;
    let result = (|| -> Result<core_cache::VerifiedStagedPayloads, Failure> {
        // 1. Primary first: tiny for directory payload cores and carries signed metadata.
        fetch_file_into_staging(
            staging,
            &sockets,
            &channels,
            plan.streams,
            0,
            "model.safetensors",
            &plan.files[0],
        )?;
        // 2. Fail fast on signed envelope, publisher, model, TP, deployment, or cluster mismatch.
        let primary_path = staging.directory().join("model.safetensors");
        authenticate_staged_primary(&primary_path, plan, rank)?;

        // 3. Pre-stage verified whole-file companions directly from helios::core::cache `blobs/`.
        let eligible_companions: std::collections::BTreeMap<String, u64> = plan
            .files
            .iter()
            .skip(1)
            .filter(|file| cache::is_whole_file(file.size, &file.ranges))
            .map(|file| (file.name.clone(), file.size))
            .collect();
        let prestaged = root
            .prestage_cached_companions(staging, &eligible_companions)
            .map_err(|e| Failure::from(e.to_string()))?;

        // 4. Transfer only companions not satisfied by the verified blob store.
        for (index, file) in plan.files.iter().enumerate().skip(1) {
            if prestaged.files.contains(&file.name) {
                continue;
            }
            fetch_file_into_staging(
                staging,
                &sockets,
                &channels,
                plan.streams,
                index,
                &file.name,
                file,
            )?;
        }
        Ok(prestaged.verified)
    })();
    channels.stop();
    result
}

fn open_rank_channels(
    plan: &Plan,
    relay: &Relay,
) -> Result<(Channels, Vec<Mutex<TcpStream>>), Failure> {
    let channels = Channels::default();
    let sockets = (0..plan.streams)
        .map(|i| {
            let socket = relay.connect(i)?;
            configure(&socket, IO_TIMEOUT)?;
            channels.add(&socket)?;
            Ok(Mutex::new(socket))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok((channels, sockets))
}

#[derive(Default)]
struct Channels {
    state: Mutex<(bool, Vec<TcpStream>)>,
}
impl Channels {
    fn add(&self, socket: &TcpStream) -> Result<(), Failure> {
        let mut state = self.state.lock().unwrap();
        if state.0 {
            let _ = socket.shutdown(Shutdown::Both);
            return Err("core transfer stopped".into());
        }
        state.1.push(socket.try_clone()?);
        Ok(())
    }
    fn stop(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        for socket in &state.1 {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }
}
impl Drop for Channels {
    fn drop(&mut self) {
        self.stop();
    }
}
struct Payload<'a> {
    socket: TcpStream,
    remaining: u64,
    channels: &'a Channels,
}
impl Read for Payload<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let want = self.remaining.min(bytes.len() as u64) as usize;
        match self.socket.read(&mut bytes[..want]) {
            Ok(0) => {
                self.channels.stop();
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "core channel ended inside a range",
                ))
            }
            Ok(n) => {
                self.remaining -= n as u64;
                Ok(n)
            }
            Err(e) => {
                self.channels.stop();
                Err(e)
            }
        }
    }
}
impl Drop for Payload<'_> {
    fn drop(&mut self) {
        if self.remaining != 0 {
            self.channels.stop();
        }
    }
}

struct Source {
    port: u16,
    stopping: Arc<AtomicBool>,
    channels: Arc<Channels>,
    worker: Option<thread::JoinHandle<Result<(), Failure>>>,
}
impl Source {
    fn start(
        files: Vec<Vec<Arc<File>>>,
        specifications: Vec<Vec<FileSpec>>,
        streams: usize,
    ) -> Result<Self, Failure> {
        Self::start_with_timeouts(files, specifications, streams, IO_TIMEOUT, TIMEOUT)
    }
    fn start_with_timeouts(
        files: Vec<Vec<Arc<File>>>,
        specifications: Vec<Vec<FileSpec>>,
        streams: usize,
        io_timeout: Duration,
        idle_timeout: Duration,
    ) -> Result<Self, Failure> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let stopping = Arc::new(AtomicBool::new(false));
        let channels = Arc::new(Channels::default());
        let (stop, held) = (stopping.clone(), channels.clone());
        let worker = thread::spawn(move || {
            let slots = Mutex::new(std::collections::HashSet::new());
            let capacity = (files.len() - 1) * streams;
            let mut listener = Some(listener);
            thread::scope(|scope| -> Result<(), Failure> {
                let mut workers = Vec::new();
                let (sender, receiver) = std::sync::mpsc::channel();
                let mut error = None;
                while !stop.load(Ordering::Acquire) {
                    if let Ok(Err(e)) = receiver.try_recv() {
                        error = Some(e);
                        break;
                    }
                    let Some(active_listener) = listener.as_ref() else {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    };
                    match active_listener.accept() {
                        Ok((socket, _)) => {
                            // Stop listening once every expected (rank, stream) channel is
                            // accepted so stray loopback probes cannot disrupt live transfers.
                            if workers.len() + 1 >= capacity {
                                listener = None;
                            }
                            held.add(&socket)?;
                            let (files, specs, slots, sender) =
                                (&files, &specifications, &slots, sender.clone());
                            workers.push(scope.spawn(move || {
                                let _ = sender.send(serve_source(
                                    socket,
                                    files,
                                    specs,
                                    streams,
                                    slots,
                                    io_timeout,
                                    idle_timeout,
                                ));
                            }));
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(10))
                        }
                        Err(e) => {
                            error = Some(e.into());
                            break;
                        }
                    }
                }
                listener = None;
                held.stop();
                for worker in workers {
                    worker.join().map_err(|_| "core source panicked")?;
                }
                // Peer shard files are not opened by rank zero's model loader, so release their
                // Linux page cache here before CUDA initialization and KV cache sizing.
                let mut seen = std::collections::HashSet::new();
                for rank_files in &files {
                    for file in rank_files {
                        if seen.insert(Arc::as_ptr(file) as usize) {
                            flare_helios::release_page_cache(file);
                        }
                    }
                }
                for result in receiver.try_iter() {
                    if let Err(e) = result {
                        error.get_or_insert(e);
                    }
                }
                error.map_or(Ok(()), Err)
            })
        });
        Ok(Self {
            port,
            stopping,
            channels,
            worker: Some(worker),
        })
    }
    fn finish(mut self) -> Result<(), Failure> {
        self.stopping.store(true, Ordering::Release);
        self.worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| "core source panicked")?
    }
}
impl Drop for Source {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        self.channels.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
fn serve_source(
    mut socket: TcpStream,
    files: &[Vec<Arc<File>>],
    specs: &[Vec<FileSpec>],
    streams: usize,
    slots: &Mutex<std::collections::HashSet<(usize, usize)>>,
    io_timeout: Duration,
    idle_timeout: Duration,
) -> Result<(), Failure> {
    configure(&socket, io_timeout)?;
    let mut bytes = [0; 8];
    socket.read_exact(&mut bytes)?;
    let rank = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    let stream = u32::from_le_bytes(bytes[4..].try_into().unwrap()) as usize;
    if rank == 0
        || rank >= files.len()
        || stream >= streams
        || !slots.lock().unwrap().insert((rank, stream))
    {
        return Err("invalid or duplicate core source channel".into());
    }
    // Receivers hash and publish each file before reusing channels for the next request.
    socket.set_read_timeout(Some(idle_timeout))?;
    loop {
        // EOF between requests is normal: a receiver closes its channels before the final barrier.
        if socket.peek(&mut [0])? == 0 {
            return Ok(());
        }
        let request: Request = read(&mut socket)?;
        let spec = specs[rank]
            .get(request.file)
            .ok_or("core file index is out of bounds")?;
        cache::validate_ranges(spec.size, &request.ranges)?;
        if request.ranges.iter().any(|&(offset, size)| {
            !spec
                .ranges
                .iter()
                .any(|&(start, count)| offset >= start && offset + size <= start + count)
        }) {
            return Err("requested bytes are outside the rank's core ranges".into());
        }
        socket.write_all(&cache::range_bytes(&request.ranges).to_le_bytes())?;
        let file = &files[rank][request.file];
        copy_source_ranges(file, &request.ranges, &mut socket)?;
    }
}

#[cfg(unix)]
const DIRECT_BLOCK: usize = 4096;
#[cfg(unix)]
const DIRECT_CHUNK: usize = 4 << 20;

#[cfg(unix)]
struct AlignedBuffer {
    address: usize,
    bytes: usize,
}

#[cfg(unix)]
impl AlignedBuffer {
    fn new(bytes: usize) -> io::Result<Self> {
        let address = flare_helios::allocate_aligned(bytes)?;
        // SAFETY: `address` points to `bytes` allocated writable bytes; zeroing initializes them
        // before exposing `&mut [u8]`.
        unsafe { std::ptr::write_bytes(address as *mut u8, 0, bytes) };
        Ok(Self { address, bytes })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `address` owns `bytes` initialized writable bytes until `Drop`.
        unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, self.bytes) }
    }
}

#[cfg(unix)]
impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `address` and `bytes` came from `allocate_aligned`.
        unsafe { flare_helios::free_aligned(self.address, self.bytes) };
    }
}

fn copy_ranges_buffered(
    file: &File,
    ranges: &[(u64, u64)],
    writer: &mut impl Write,
) -> io::Result<u64> {
    io::copy(&mut cache::RangeReader::new(file, ranges), writer)
}

#[cfg(unix)]
fn copy_ranges_direct<R: flare_helios::FileReadAt>(
    buffered: &File,
    direct: &R,
    ranges: &[(u64, u64)],
    writer: &mut impl Write,
    chunk_bytes: usize,
) -> io::Result<u64> {
    debug_assert!(chunk_bytes >= DIRECT_BLOCK && chunk_bytes.is_multiple_of(DIRECT_BLOCK));
    let mut buffer = AlignedBuffer::new(chunk_bytes)?;
    let slice = buffer.as_mut_slice();
    let mut total = 0u64;

    for (index, &(offset, size)) in ranges.iter().enumerate() {
        let mut position = offset;
        let mut remaining = size;
        while remaining > 0 {
            let skip = (position % DIRECT_BLOCK as u64) as usize;
            let aligned_offset = position - skip as u64;
            let take = remaining.min((chunk_bytes - skip) as u64) as usize;
            let read_len = (skip + take).next_multiple_of(DIRECT_BLOCK);
            let read = loop {
                match direct.read_at(&mut slice[..read_len], aligned_offset) {
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    result => break result,
                }
            };
            match read {
                Ok(count) => {
                    if count <= skip {
                        return Err(io::Error::other("file ended inside a requested range"));
                    }
                    let available = (count - skip).min(take);
                    writer.write_all(&slice[skip..skip + available])?;
                    position += available as u64;
                    remaining -= available as u64;
                    total += available as u64;
                }
                Err(error) if error.kind() == io::ErrorKind::InvalidInput => {
                    let mut rest = Vec::with_capacity(ranges.len() - index);
                    rest.push((position, remaining));
                    rest.extend_from_slice(&ranges[index + 1..]);
                    let copied = copy_ranges_buffered(buffered, &rest, writer)?;
                    return Ok(total + copied);
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok(total)
}

fn copy_source_ranges(
    file: &File,
    ranges: &[(u64, u64)],
    writer: &mut impl Write,
) -> io::Result<u64> {
    if ranges.is_empty() || ranges.iter().all(|&(_, size)| size == 0) {
        return Ok(0);
    }
    #[cfg(unix)]
    let result = match flare_helios::direct_reopen(file) {
        Ok(direct) => copy_ranges_direct(file, &direct, ranges, writer, DIRECT_CHUNK),
        Err(_) => copy_ranges_buffered(file, ranges, writer),
    };
    #[cfg(not(unix))]
    let result = copy_ranges_buffered(file, ranges, writer);
    for &(offset, size) in ranges {
        flare_helios::release_page_cache_range(file, offset, size);
    }
    result
}

#[cfg(test)]
pub(crate) fn test_write_peer_bootstrap_marker(
    entry_dir: &Path,
    envelope: [u8; 32],
    export: &str,
    primary_name: &str,
    rank: usize,
    tensor_parallel: u32,
    deployment_id: Option<&str>,
    files: &[(String, u64, Vec<(u64, u64)>)],
) -> Result<(), Failure> {
    let plan = Plan {
        version: VERSION,
        rank,
        export: export.to_owned(),
        primary: primary_name.to_owned(),
        directory: format!("{export}-rank{rank}"),
        files: files
            .iter()
            .map(|(name, size, ranges)| FileSpec {
                name: name.clone(),
                size: *size,
                ranges: ranges.clone(),
            })
            .collect(),
        model: "owner/orbit-test".to_owned(),
        platform: "sm120".to_owned(),
        tensor_parallel,
        deployment_id: deployment_id.unwrap_or_default().to_owned(),
        expected_envelope: envelope,
        publisher: Publisher {
            name: "Fixture".into(),
            namespace: "local-development".into(),
            development: true,
            public_key: [0; 32],
        },
        topology: Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); 2], &[1, 2], false).unwrap(),
        streams: 1,
        stage_only: false,
        prestaged: false,
    };
    write_verified_marker(entry_dir, &plan, rank, deployment_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_cache_root_accepts_canonical_and_legacy_aliases() {
        use clap::Parser as _;
        let run = |arguments: &[&str]| {
            let cli = crate::cli::Cli::try_parse_from(arguments).unwrap();
            match cli.command {
                crate::cli::Command::Run(run) => *run,
                _ => panic!("expected run command"),
            }
        };
        let both = run(&[
            "flare",
            "run",
            "/tmp/core.safetensors",
            "--package-cache",
            "/tmp/core-cache",
            "--core-cache",
            "/tmp/model-cache",
        ]);
        assert_eq!(
            core_cache_root(&both),
            Some(std::path::Path::new("/tmp/model-cache"))
        );
        let core_only = run(&[
            "flare",
            "run",
            "/tmp/core.safetensors",
            "--core-cache",
            "/tmp/core-cache",
        ]);
        assert_eq!(
            core_cache_root(&core_only),
            Some(std::path::Path::new("/tmp/core-cache"))
        );
        let neither = run(&["flare", "run", "/tmp/core.safetensors"]);
        assert_eq!(core_cache_root(&neither), None);
    }

    #[test]
    fn plan_tensor_parallel_fills_missing_and_rejects_conflicts() {
        use clap::Parser as _;
        let run = |tensor_parallel: Option<&str>| {
            let mut arguments = vec![
                "flare".to_owned(),
                "run".to_owned(),
                "/tmp/core.safetensors".to_owned(),
            ];
            if let Some(value) = tensor_parallel {
                arguments.extend(["--tensor-parallel".to_owned(), value.to_owned()]);
            }
            let cli = crate::cli::Cli::try_parse_from(arguments).unwrap();
            match cli.command {
                crate::cli::Command::Run(run) => *run,
                _ => panic!("expected run command"),
            }
        };

        let mut omitted = run(None);
        select_plan_tensor_parallel(&mut omitted, 2).unwrap();
        assert_eq!(omitted.serving.hub.tensor_parallel, vec![2]);

        let mut matching = run(Some("2"));
        select_plan_tensor_parallel(&mut matching, 2).unwrap();
        assert_eq!(matching.serving.hub.tensor_parallel, vec![2]);

        let mut conflict = run(Some("4"));
        let error = select_plan_tensor_parallel(&mut conflict, 2)
            .unwrap_err()
            .to_string();
        assert!(error.contains("differs from rank zero's plan"), "{error}");
        assert_eq!(conflict.serving.hub.tensor_parallel, vec![4]);
    }

    #[test]
    fn selected_plan_tp_verifies_existing_multi_deployment_core() {
        use clap::Parser as _;
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = cache_tests::fixture(temp.path(), "selected-plan-tp");
        let core = files
            .iter()
            .find(|path| path.ends_with("model.safetensors"))
            .unwrap()
            .parent()
            .unwrap();
        let arguments = vec![
            "flare".to_owned(),
            "run".to_owned(),
            core.join("model.safetensors").display().to_string(),
        ];
        let cli = crate::cli::Cli::try_parse_from(&arguments).unwrap();
        let mut args = match cli.command {
            crate::cli::Command::Run(run) => *run,
            _ => panic!("expected run command"),
        };
        select_plan_tensor_parallel(&mut args, plan.tensor_parallel).unwrap();
        let selected = args.serving.hub.tensor_parallel[0];
        let verified = runtime_core::VerifiedCore::open_tensor_parallel(
            core,
            std::slice::from_ref(&plan.publisher),
            selected,
            Some(1),
        )
        .unwrap();
        let identity = verified.identity().unwrap();
        assert_eq!(identity.tensor_parallel, plan.tensor_parallel);
    }

    #[test]
    #[ignore = "requires FLARE_LEGACY_FIXTURE with a signed multi-host legacy core and publisher.json"]
    fn receive_rank_accepts_old_metadata_with_empty_platform() {
        use flare_helios::runtime_core::{VerifiedCore, rank_ranges};
        let fixture = PathBuf::from(
            std::env::var_os("FLARE_LEGACY_FIXTURE")
                .expect("FLARE_LEGACY_FIXTURE must name the legacy fixture"),
        );
        let primary = fixture.join("model.safetensors");
        let profile = fixture.join("publisher.json");
        let publishers: Vec<runtime_core::Publisher> =
            serde_json::from_slice(&std::fs::read(profile).unwrap()).unwrap();
        let verified =
            VerifiedCore::open(&primary, std::slice::from_ref(&publishers[0]), None).unwrap();
        let authorized = verified.authorize(&publishers[0].namespace, false).unwrap();
        let identity = authorized.identity().unwrap();
        let cluster = identity
            .cluster
            .clone()
            .expect("fixture must be multi-host");
        let rank = 1usize;
        let ranges = rank_ranges(&authorized, rank).unwrap();
        let primary_name = primary.file_name().unwrap().to_string_lossy().into_owned();
        let mut handles = Vec::new();
        let mut specs = Vec::new();
        for range in ranges {
            let name = if range.filename.is_empty() {
                primary_name.clone()
            } else {
                range.filename
            };
            specs.push(FileSpec {
                name,
                size: range.file.metadata().unwrap().len(),
                ranges: range.ranges,
            });
            handles.push(range.file);
        }
        let source = Source::start(
            vec![Vec::new(), handles],
            vec![Vec::new(), specs.clone()],
            1,
        )
        .unwrap();
        let network0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let network1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let ports = vec![
            network0.local_addr().unwrap().port(),
            network1.local_addr().unwrap().port(),
        ];
        let topology = Topology::plan(
            &vec![
                b"a 127.0.0.1/8
"
                .to_vec();
                2
            ],
            &ports,
            false,
        )
        .unwrap();
        let _relay0 = Relay::start(0, 1, topology.clone(), network0, source.port).unwrap();
        let relay1 = Relay::start(1, 1, topology.clone(), network1, 0).unwrap();
        let plan = Plan {
            version: VERSION,
            rank,
            export: cluster.export,
            primary: primary_name,
            directory: format!("legacy-export-rank{rank}"),
            files: specs.clone(),
            model: identity.model,
            platform: String::new(),
            tensor_parallel: identity.tensor_parallel,
            deployment_id: String::new(),
            expected_envelope: authorized.envelope_digest(),
            publisher: publishers[0].clone(),
            topology,
            streams: 1,
            stage_only: true,
            prestaged: false,
        };
        let model_root = tempfile::tempdir().unwrap();
        let entry = receive_rank(
            model_root.path(),
            &plan,
            &relay1,
            &StartupProgress::silent(),
            rank,
        )
        .unwrap();
        assert!(
            entry.id().starts_with("unknown-device-tp2-"),
            "empty platform did not produce an explicit unknown-device name: {}",
            entry.id()
        );
    }

    #[test]
    fn receiver_name_uses_core_platform_or_explicit_unknown_label() {
        let gb202 = receiver_candidate("gb202", 2).unwrap();
        assert!(gb202.starts_with("gb202-tp2-"), "{gb202}");
        let unknown = receiver_candidate("", 2).unwrap();
        assert!(unknown.starts_with("unknown-device-tp2-"), "{unknown}");
        let sm = receiver_candidate("sm120", 2).unwrap();
        assert!(sm.starts_with("unknown-device-tp2-"), "{sm}");
        assert!(!sm.contains("sm120"), "{sm}");
    }

    #[test]
    fn source_waits_for_receiver_file_verification() {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"payload").unwrap();
        let files = vec![vec![Arc::new(file)]; 2];
        let specs = vec![
            vec![FileSpec {
                name: "file".into(),
                size: 7,
                ranges: vec![(0, 7)],
            }];
            2
        ];
        let io_timeout = Duration::from_millis(200);
        let idle_timeout = Duration::from_secs(5);
        let source = Source::start_with_timeouts(
            files.clone(),
            specs.clone(),
            1,
            io_timeout,
            idle_timeout,
        )
        .unwrap();
        let mut socket = TcpStream::connect(("127.0.0.1", source.port)).unwrap();
        configure(&socket, idle_timeout).unwrap();
        socket.write_all(&[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        for request in 0..2 {
            if request == 1 {
                // Once all expected channels connect, Source closes its listener so stray
                // loopback probes are refused instead of aborting active transfers.
                assert!(
                    TcpStream::connect(("127.0.0.1", source.port)).is_err(),
                    "listener must close once all expected channels are connected"
                );
                // Exceed io_timeout between file requests to verify serve_source switched to
                // idle_timeout after the channel handshake.
                thread::sleep(io_timeout + Duration::from_millis(250));
            }
            write(
                &mut socket,
                &Request {
                    file: 0,
                    ranges: vec![(0, 7)],
                },
            )
            .unwrap();
            let mut bytes = [0; 15];
            socket.read_exact(&mut bytes).unwrap();
            assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 7);
            assert_eq!(&bytes[8..], b"payload");
        }
        socket.shutdown(Shutdown::Both).unwrap();
        source.finish().unwrap();

        // Confirm io_timeout still bounds an idle channel that never sends its handshake.
        let handshake_source =
            Source::start_with_timeouts(files, specs, 1, io_timeout, idle_timeout).unwrap();
        let _stalled = TcpStream::connect(("127.0.0.1", handshake_source.port)).unwrap();
        thread::sleep(io_timeout + Duration::from_millis(150));
        assert!(
            handshake_source.finish().is_err(),
            "channel stalling before handshake must fail at io_timeout"
        );
    }

    #[test]
    fn sparse_rank_distribution_reuses_channels_across_files() {
        for (world, ring) in [(2, false), (4, false), (4, true)] {
            let temporary = tempfile::tempdir().unwrap();
            let bytes = (0..3)
                .map(|file| {
                    (0..(2 << 20))
                        .map(|i| ((i + file * 23) % 251) as u8)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut files = Vec::new();
            for (index, bytes) in bytes.iter().enumerate() {
                let path = temporary.path().join(format!("source{index}"));
                fs::write(&path, bytes).unwrap();
                files.push(Arc::new(File::open(path).unwrap()));
            }
            let specs = (0..world)
                .map(|rank| {
                    (0..3)
                        .map(|file| FileSpec {
                            name: format!("file{file}.safetensors"),
                            size: bytes[file].len() as u64,
                            ranges: vec![(0, 255), (4096 + rank as u64 * 1024, 1024 * 1024)],
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let source = Source::start(vec![files; world], specs.clone(), 8).unwrap();
            let network = (0..world)
                .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
                .collect::<Vec<_>>();
            let ports = network
                .iter()
                .map(|s| s.local_addr().unwrap().port())
                .collect::<Vec<_>>();
            let topology =
                Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); world], &ports, ring).unwrap();
            let relays = network
                .into_iter()
                .enumerate()
                .map(|(rank, socket)| {
                    Relay::start(
                        rank,
                        8,
                        topology.clone(),
                        socket,
                        if rank == 0 { source.port } else { 0 },
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            thread::scope(|scope| {
                for rank in 1..world {
                    let (relays, specs, topology, temporary, bytes) =
                        (&relays, &specs, &topology, &temporary, &bytes);
                    scope.spawn(move || {
                        let plan = Plan {
                            version: VERSION,
                            rank,
                            export: "export".into(),
                            primary: specs[rank][0].name.clone(),
                            directory: format!("export-rank{rank}"),
                            files: specs[rank].clone(),
                            model: "fixture".into(),
                            platform: "gb202".into(),
                            tensor_parallel: world as u32,
                            deployment_id: String::new(),
                            expected_envelope: [0; 32],
                            publisher: Publisher {
                                name: "Fixture".into(),
                                namespace: "local-development".into(),
                                development: true,
                                public_key: [0; 32],
                            },
                            topology: topology.clone(),
                            streams: 8,
                            stage_only: true,
                            prestaged: false,
                        };
                        let root = Root::open(temporary.path().join("cache")).unwrap();
                        let staging = root
                            .stage_named("fixture", &format!("rank{rank}"))
                            .unwrap();
                        let (channels, sockets) = open_rank_channels(&plan, &relays[rank]).unwrap();
                        for (index, file) in plan.files.iter().enumerate() {
                            let relative = entry_file_name(&plan, file);
                            fetch_file_into_staging(
                                &staging, &sockets, &channels, plan.streams, index, &relative, file,
                            ).unwrap();
                            let stored = fs::read(staging.directory().join(&relative)).unwrap();
                            for &(offset, length) in &file.ranges {
                                let range = offset as usize..(offset + length) as usize;
                                assert_eq!(stored[range.clone()], bytes[index][range]);
                            }
                            assert!(stored[255..4096].iter().all(|&b| b == 0));
                        }
                        staging.abort();
                    });
                }
            });
            source.finish().unwrap();
            for relay in relays {
                relay.finish().unwrap();
            }
        }
    }

    #[test]
    fn source_rejects_ranges_outside_the_destination_rank() {
        let temporary = tempfile::tempfile().unwrap();
        temporary.set_len(1024).unwrap();
        let files = vec![vec![Arc::new(temporary)]; 2];
        let specs = vec![
            vec![FileSpec {
                name: "file".into(),
                size: 1024,
                ranges: vec![(0, 64)]
            }];
            2
        ];
        let source = Source::start(files, specs, 1).unwrap();
        let mut socket = TcpStream::connect(("127.0.0.1", source.port)).unwrap();
        configure(&socket, Duration::from_secs(2)).unwrap();
        socket.write_all(&[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        write(
            &mut socket,
            &Request {
                file: 0,
                ranges: vec![(64, 1)],
            },
        )
        .unwrap();
        assert!(socket.read_exact(&mut [0; 8]).is_err());
        assert!(source.finish().is_err());
    }

    #[test]
    fn verified_marker_matches_independent_of_file_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("weights")).unwrap();
        fs::write(root.join("model.safetensors"), b"primary-bytes").unwrap();
        fs::write(root.join("weights/b.safetensors"), b"companion-b").unwrap();
        fs::write(root.join("weights/a.safetensors"), b"companion-a").unwrap();

        let envelope = [0x42u8; 32];
        // Write marker with unsorted order (as raw read_dir could produce).
        write_verified_marker_for(
            root,
            envelope,
            "exp-order",
            1,
            Some("sm120-tp2-a"),
            Some(2),
            false,
            &[
                ("weights/b.safetensors".into(), Some(vec![(0, 11)])),
                ("model.safetensors".into(), Some(vec![(0, 13)])),
                ("weights/a.safetensors".into(), Some(vec![(0, 11)])),
            ],
        )
        .unwrap();

        let plan = Plan {
            version: VERSION,
            rank: 1,
            export: "exp-order".into(),
            primary: "orig-primary.safetensors".into(),
            directory: "exp-order-rank1".into(),
            files: vec![
                FileSpec {
                    name: "orig-primary.safetensors".into(),
                    size: 13,
                    ranges: vec![(0, 13)],
                },
                FileSpec {
                    name: "weights/b.safetensors".into(),
                    size: 11,
                    ranges: vec![(0, 11)],
                },
                FileSpec {
                    name: "weights/a.safetensors".into(),
                    size: 11,
                    ranges: vec![(0, 11)],
                },
            ],
            model: "fixture".into(),
            platform: "gb10".into(),
            tensor_parallel: 2,
            deployment_id: String::new(),
            expected_envelope: envelope,
            publisher: Publisher {
                name: "Fixture".into(),
                namespace: "local-development".into(),
                development: true,
                public_key: [0; 32],
            },
            topology: Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); 2], &[1, 2], false)
                .unwrap(),
            streams: 1,
            stage_only: false,
            prestaged: false,
        };
        assert!(verified_marker_matches(root, &plan, 1, Some("sm120-tp2-a")));

        // A marker verified for deployment A must not satisfy deployment B, even
        // with identical export, envelope, rank, file identities, and primary SHA-256.
        assert!(!verified_marker_matches(
            root,
            &plan,
            1,
            Some("sm120-tp2-b")
        ));

        // A marker covering only partial primary ranges must not satisfy a plan
        // requesting uncovered byte ranges, and an older marker missing deployment/ranges must
        // miss so receive_rank re-verifies stored data.
        write_verified_marker_for(
            root,
            envelope,
            "exp-order",
            1,
            Some("sm120-tp2-a"),
            Some(2),
            false,
            &[
                ("model.safetensors".into(), Some(vec![(0, 6)])),
                ("weights/a.safetensors".into(), Some(vec![(0, 11)])),
                ("weights/b.safetensors".into(), Some(vec![(0, 11)])),
            ],
        )
        .unwrap();
        assert!(!verified_marker_matches(
            root,
            &plan,
            1,
            Some("sm120-tp2-a")
        ));
        let mut legacy_doc: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join(VERIFIED_MARKER)).unwrap()).unwrap();
        legacy_doc.as_object_mut().unwrap().remove("deployment_id");
        for f in legacy_doc["files"].as_array_mut().unwrap() {
            f.as_object_mut().unwrap().remove("ranges");
        }
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(root.join(VERIFIED_MARKER))
                .unwrap()
                .permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            fs::set_permissions(root.join(VERIFIED_MARKER), perms).unwrap();
        }
        fs::write(
            root.join(VERIFIED_MARKER),
            serde_json::to_vec(&legacy_doc).unwrap(),
        )
        .unwrap();
        assert!(!verified_marker_matches(
            root,
            &plan,
            1,
            Some("sm120-tp2-a")
        ));

        // Restore full marker, then confirm mutating one companion invalidates the marker.
        write_verified_marker_for(
            root,
            envelope,
            "exp-order",
            1,
            Some("sm120-tp2-a"),
            Some(2),
            false,
            &[
                ("weights/b.safetensors".into(), Some(vec![(0, 11)])),
                ("model.safetensors".into(), Some(vec![(0, 13)])),
                ("weights/a.safetensors".into(), Some(vec![(0, 11)])),
            ],
        )
        .unwrap();
        // Seal entry files read-only as published cache entries are. Peer verification for
        // deployment B writes an independent rank-1 marker while preserving complete marker A;
        // unverified B rank 0 must still NOT match.
        #[cfg(unix)]
        for rel in [
            "model.safetensors",
            "weights/a.safetensors",
            "weights/b.safetensors",
        ] {
            let path = root.join(rel);
            let mut perms = fs::metadata(&path).unwrap().permissions();
            perms.set_readonly(true);
            fs::set_permissions(&path, perms).unwrap();
        }
        write_verified_marker_for(
            root,
            envelope,
            "exp-order",
            0,
            Some("sm120-tp2-a"),
            Some(2),
            true,
            &[
                ("model.safetensors".into(), Some(vec![(0, 13)])),
                ("weights/a.safetensors".into(), Some(vec![(0, 11)])),
                ("weights/b.safetensors".into(), Some(vec![(0, 11)])),
            ],
        )
        .unwrap();
        write_verified_marker(root, &plan, 1, Some("sm120-tp2-b")).unwrap();
        let preserved: VerifiedMarker =
            serde_json::from_slice(&fs::read(root.join(VERIFIED_MARKER)).unwrap()).unwrap();
        assert!(preserved.complete);
        assert_eq!(preserved.rank, 0);
        assert_eq!(preserved.deployment_id.as_deref(), Some("sm120-tp2-a"));
        let peer_b: VerifiedMarker = serde_json::from_slice(
            &fs::read(root.join(peer_rank_marker_name(1, Some("sm120-tp2-b")))).unwrap(),
        )
        .unwrap();
        assert!(!peer_b.complete);
        assert_eq!(peer_b.rank, 1);
        assert_eq!(peer_b.deployment_id.as_deref(), Some("sm120-tp2-b"));
        assert!(verified_marker_matches(root, &plan, 1, Some("sm120-tp2-a")));
        assert!(verified_marker_matches(root, &plan, 1, Some("sm120-tp2-b")));
        assert!(!verified_marker_matches(
            root,
            &plan,
            0,
            Some("sm120-tp2-b")
        ));

        #[cfg(unix)]
        {
            let path = root.join("weights/a.safetensors");
            let mut perms = fs::metadata(&path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            fs::set_permissions(&path, perms).unwrap();
        }
        fs::write(root.join("weights/a.safetensors"), b"companion-a-mutated").unwrap();
        assert!(!verified_marker_matches(
            root,
            &plan,
            1,
            Some("sm120-tp2-a")
        ));
        assert!(!verified_marker_matches(
            root,
            &plan,
            1,
            Some("sm120-tp2-b")
        ));
    }

    #[test]
    fn copy_source_ranges_matches_range_reader_across_unaligned_and_multi_range_inputs() {
        let len: usize = (5 << 20) + 123;
        let payload: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let ranges: &[(u64, u64)] = &[
            (0, 1),
            (13, 4095),
            (4095, 2),
            (4096, 8192),
            (12_345, (4 << 20) + 777),
            (len as u64 - 5000, 5000),
        ];

        // Default tempdir exercises `copy_source_ranges` end-to-end (buffered fallback is covered separately below).
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("payload.bin");
        fs::write(&path, &payload).unwrap();
        let file = File::open(&path).unwrap();

        let mut expected = Vec::new();
        let expected_len =
            io::copy(&mut cache::RangeReader::new(&file, ranges), &mut expected).unwrap();

        let mut actual = Vec::new();
        let actual_len = copy_source_ranges(&file, ranges, &mut actual).unwrap();
        assert_eq!(actual_len, expected_len);
        assert_eq!(actual, expected);

        // Empty and zero-length requests copy zero bytes.
        let mut empty = Vec::new();
        assert_eq!(copy_source_ranges(&file, &[], &mut empty).unwrap(), 0);
        assert_eq!(
            copy_source_ranges(&file, &[(17, 0), (4096, 0)], &mut empty).unwrap(),
            0
        );
        assert!(empty.is_empty());

        // Real O_DIRECT path when backed by a filesystem that supports O_DIRECT (e.g. /var/tmp).
        #[cfg(unix)]
        if let Ok(disk_dir) = tempfile::tempdir_in("/var/tmp") {
            let disk_path = disk_dir.path().join("direct-payload.bin");
            fs::write(&disk_path, &payload).unwrap();
            let disk_file = File::open(&disk_path).unwrap();
            if let Ok(direct) = flare_helios::direct_reopen(&disk_file) {
                let mut direct_out = Vec::new();
                let direct_len =
                    copy_ranges_direct(&disk_file, &direct, ranges, &mut direct_out, DIRECT_CHUNK)
                        .unwrap();
                assert_eq!(direct_len, expected_len);
                assert_eq!(direct_out, expected);

                // Also test small aligned chunk size (8 KiB) to stress multi-chunk unaligned loops.
                let mut small_chunk_out = Vec::new();
                let small_len =
                    copy_ranges_direct(&disk_file, &direct, ranges, &mut small_chunk_out, 8192)
                        .unwrap();
                assert_eq!(small_len, expected_len);
                assert_eq!(small_chunk_out, expected);

                // Range past EOF fails cleanly just like RangeReader.
                let mut err_out = Vec::new();
                let err = copy_ranges_direct(
                    &disk_file,
                    &direct,
                    &[(len as u64 - 16, 32)],
                    &mut err_out,
                    8192,
                )
                .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("file ended inside a requested range"),
                    "{err}"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn copy_ranges_direct_falls_back_cleanly_on_invalid_input() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FailAfter {
            file: File,
            fail_on_call: usize,
            calls: AtomicUsize,
        }

        impl flare_helios::FileReadAt for FailAfter {
            fn read_at(&self, bytes: &mut [u8], offset: u64) -> io::Result<usize> {
                if self.calls.fetch_add(1, Ordering::Relaxed) >= self.fail_on_call {
                    return Err(io::Error::from_raw_os_error(libc::EINVAL));
                }
                self.file.read_at(bytes, offset)
            }
        }

        let payload: Vec<u8> = (0..40_000).map(|i| ((i * 19 + 7) & 0xff) as u8).collect();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("fallback.bin");
        fs::write(&path, &payload).unwrap();
        let buffered = File::open(&path).unwrap();
        let ranges: &[(u64, u64)] = &[(3, 12_000), (15_001, 17_777), (39_900, 100)];

        let mut expected = Vec::new();
        let expected_len = io::copy(
            &mut cache::RangeReader::new(&buffered, ranges),
            &mut expected,
        )
        .unwrap();

        // Fail immediately (call 0) and mid-stream (call 2): both must be byte-exact.
        for fail_on_call in [0, 1, 2, 3] {
            let reader = FailAfter {
                file: File::open(&path).unwrap(),
                fail_on_call,
                calls: AtomicUsize::new(0),
            };
            let mut out = Vec::new();
            let copied = copy_ranges_direct(&buffered, &reader, ranges, &mut out, 8192).unwrap();
            assert_eq!(copied, expected_len, "fail_on_call={fail_on_call}");
            assert_eq!(out, expected, "fail_on_call={fail_on_call}");
        }
    }

    #[test]
    fn manual_rendezvous_rejects_oversized_hairpin_before_waiting_for_peers() {
        use clap::Parser as _;
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = cache_tests::fixture_tps(temp.path(), "ring6-rendezvous", &[2, 6]);
        let core_dir = files
            .iter()
            .find(|path| path.ends_with("model.safetensors"))
            .unwrap()
            .parent()
            .unwrap();
        let primary = core_dir.join("model.safetensors");
        let open_authorized = || {
            runtime_core::VerifiedCore::open_tensor_parallel(
                core_dir,
                std::slice::from_ref(&plan.publisher),
                6,
                Some(1),
            )
            .unwrap()
            .authorize(&plan.publisher.namespace, true)
            .unwrap()
        };
        let parse_run = |extra: &[&str]| {
            let mut argv = vec![
                "flare",
                "run",
                "model.safetensors",
                "--rank",
                "0",
                "--rendezvous",
                "127.0.0.1:0",
            ];
            argv.extend_from_slice(extra);
            match crate::cli::Cli::try_parse_from(argv).unwrap().command {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            }
        };
        let progress = StartupProgress::silent();

        // Hardware-hairpin ring and chain on 6 ranks must fail immediately before binding or
        // waiting for peers.
        for flag in ["--roce-ring", "--roce-chain"] {
            let args = parse_run(&[flag]);
            let err = root(
                open_authorized(),
                &plan.publisher,
                &primary,
                &args,
                &progress,
                runtime_core::RankCapability::default(),
            )
            .err()
            .expect("6-rank manual rendezvous hairpin must fail before waiting")
            .to_string();
            assert!(err.contains("at most 4 ranks"), "{flag}: {err}");
        }

        // Retain the CPU-proxy range (2..=16) and TCP-only staging exemption on 6 ranks.
        let authorized = open_authorized();
        for extra in [
            &["--roce-ring", "--roce-proxy"][..],
            &["--roce-chain", "--roce-proxy"][..],
            &["--roce-ring", "--stage-only"][..],
            &["--roce-chain", "--stage-only"][..],
        ] {
            let args = parse_run(extra);
            assert!(
                validate_serving_roce(&args, &authorized, 6).is_ok(),
                "expected {extra:?} to be admitted on 6 ranks"
            );
        }
    }

    #[test]
    fn explicit_deployment_skips_cluster_renegotiation_and_validates_peer_plan() {
        use clap::Parser as _;
        let parse_run = |extra: &[&str]| {
            let mut argv = vec![
                "flare",
                "run",
                "model.safetensors",
                "--rank",
                "1",
                "--rendezvous",
                "127.0.0.1:29800",
            ];
            argv.extend_from_slice(extra);
            match crate::cli::Cli::try_parse_from(argv).unwrap().command {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            }
        };

        // Omitted --deployment accepts any plan deployment ID.
        assert!(select_plan_deployment(&parse_run(&[]), "sm120-tp2-pooled").is_ok());
        assert!(select_plan_deployment(&parse_run(&[]), "").is_ok());

        // Matching --deployment succeeds; mismatched or legacy empty plan rejects cleanly.
        let pinned = parse_run(&["--deployment", "sm120-tp2-pooled"]);
        assert!(select_plan_deployment(&pinned, "sm120-tp2-pooled").is_ok());
        let mismatch = select_plan_deployment(&pinned, "sm120-tp2-fixed")
            .unwrap_err()
            .to_string();
        assert!(mismatch.contains("differs from rank zero's plan"), "{mismatch}");
        let legacy = select_plan_deployment(&pinned, "")
            .unwrap_err()
            .to_string();
        assert!(legacy.contains("payload-format cores"), "{legacy}");

        // On rank zero, explicit `--deployment` skips `negotiate_cluster_deployment` rather than
        // reopening a different deployment.
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = cache_tests::fixture_tps(temp.path(), "pin-dep", &[2]);
        let core_dir = files
            .iter()
            .find(|path| path.ends_with("model.safetensors"))
            .unwrap()
            .parent()
            .unwrap();
        let primary = core_dir.join("model.safetensors");
        let authorized = runtime_core::VerifiedCore::open_tensor_parallel(
            core_dir,
            std::slice::from_ref(&plan.publisher),
            2,
            None,
        )
        .unwrap()
        .authorize(&plan.publisher.namespace, true)
        .unwrap();
        let dep_id = authorized.deployment_id().unwrap().to_owned();
        let args = parse_run(&["--deployment", &dep_id]);
        let progress = StartupProgress::silent();
        let (kept, selected) = negotiate_cluster_deployment(
            authorized,
            &plan.publisher,
            &primary,
            &args,
            &progress,
            2,
            &[
                runtime_core::RankCapability::default(),
                runtime_core::RankCapability::default(),
            ],
        )
        .unwrap();
        assert_eq!(kept.deployment_id(), Some(dep_id.as_str()));
        assert!(selected.is_none());
    }

    #[test]
    fn ranges_cover_handles_large_disjoint_sets_and_overflow() {
        let count: u64 = 20_000;
        let covered: Vec<(u64, u64)> = (0..count).map(|i| (i * 100, 50)).collect();
        let needed_ordered: Vec<(u64, u64)> = (0..count).map(|i| (i * 100 + 5, 40)).collect();
        let needed_reversed: Vec<(u64, u64)> = needed_ordered.iter().copied().rev().collect();
        assert!(ranges_cover(&covered, &needed_ordered));
        assert!(ranges_cover(&covered, &needed_reversed));
        // Crossing any gap must fail.
        assert!(!ranges_cover(&covered, &[(500 * 100 + 40, 20)]));
        // Overflow in covered or needed endpoint arithmetic must fail closed.
        assert!(!ranges_cover(&[(u64::MAX - 5, 10)], &[(u64::MAX - 5, 1)]));
        assert!(!ranges_cover(&[(0, u64::MAX)], &[(u64::MAX - 5, 10)]));
    }

    #[test]
    fn marker_and_sentinel_renames_never_abort_concurrent_collect() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let root = Root::open(dir.path()).unwrap();
        let model = core_cache::model_key("owner/gc-marker-race").unwrap();
        let staging_pub = root.stage_named(&model, "v1").unwrap();
        fs::write(staging_pub.directory().join("model.safetensors"), b"primary-bytes").unwrap();
        fs::write(staging_pub.directory().join("weights.safetensors"), b"weight-bytes").unwrap();
        let published = staging_pub.commit().unwrap();

        let staging_live = root.stage_named(&model, "v2-staging").unwrap();
        fs::write(staging_live.directory().join("model.safetensors"), b"staging-bytes").unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let root_bg = root.clone();
        let collector = thread::spawn(move || {
            let mut runs = 0usize;
            while !stop_bg.load(Ordering::Relaxed) || runs < 10 {
                let report = root_bg.collect().expect("concurrent collect must never fail on marker renames");
                assert_eq!(report.objects, 0);
                runs += 1;
            }
            runs
        });

        let envelope = [0x42u8; 32];
        let files = vec![
            ("model.safetensors".to_owned(), Some(vec![(0, 13)])),
            ("weights.safetensors".to_owned(), Some(vec![(0, 12)])),
        ];
        for i in 0..80usize {
            write_rank_slice_marker(staging_live.directory(), (i % 4) + 1).unwrap();
            write_verified_marker_for(
                published.directory(),
                envelope,
                "exp-gc",
                0,
                Some("sm120-tp2"),
                Some(2),
                true,
                &files,
            )
            .unwrap();
            let peer_name = peer_rank_marker_name((i % 2) + 1, Some("sm120-tp2"));
            write_verified_marker_at(
                published.directory(),
                &peer_name,
                envelope,
                "exp-gc",
                (i % 2) + 1,
                Some("sm120-tp2"),
                Some(2),
                false,
                &files,
            )
            .unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        let runs = collector.join().unwrap();
        assert!(runs >= 10);
        drop(staging_live);
        drop(published);
    }

    #[test]
    fn complete_marker_sibling_hardlink_ctime_refreshes_peer_marker_and_hits_on_second_launch() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("weights")).unwrap();
        fs::write(root.join("model.safetensors"), b"primary-bytes").unwrap();
        fs::write(root.join("weights/rank-1.safetensors"), b"rank1-bytes").unwrap();
        fs::write(root.join("weights/rank-2.safetensors"), b"rank2-bytes").unwrap();
        #[cfg(unix)]
        for rel in [
            "model.safetensors",
            "weights/rank-1.safetensors",
            "weights/rank-2.safetensors",
        ] {
            let mut perms = fs::metadata(root.join(rel)).unwrap().permissions();
            perms.set_readonly(true);
            fs::set_permissions(root.join(rel), perms).unwrap();
        }
        let envelope = [0x51u8; 32];
        write_verified_marker_for(
            root,
            envelope,
            "exp-ctime-complete",
            0,
            Some("sm120-tp4"),
            Some(4),
            true,
            &[
                ("model.safetensors".into(), Some(vec![(0, 13)])),
                ("weights/rank-1.safetensors".into(), Some(vec![(0, 11)])),
                ("weights/rank-2.safetensors".into(), Some(vec![(0, 11)])),
            ],
        )
        .unwrap();

        let make_plan = |rank: usize, weight: &str| Plan {
            version: VERSION,
            rank,
            export: "exp-ctime-complete".into(),
            primary: "model.safetensors".into(),
            directory: format!("exp-ctime-complete-rank{rank}"),
            files: vec![
                FileSpec {
                    name: "model.safetensors".into(),
                    size: 13,
                    ranges: vec![(0, 13)],
                },
                FileSpec {
                    name: weight.into(),
                    size: 11,
                    ranges: vec![(0, 11)],
                },
            ],
            model: "owner/ctime".into(),
            platform: "sm120".into(),
            tensor_parallel: 4,
            deployment_id: "sm120-tp4".into(),
            expected_envelope: envelope,
            publisher: Publisher {
                name: "Fixture".into(),
                namespace: "local-development".into(),
                development: true,
                public_key: [0; 32],
            },
            topology: Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); 2], &[1, 2], false)
                .unwrap(),
            streams: 1,
            stage_only: false,
            prestaged: false,
        };
        let plan_r1 = make_plan(1, "weights/rank-1.safetensors");
        let plan_r2 = make_plan(2, "weights/rank-2.safetensors");
        assert!(verified_marker_matches(root, &plan_r1, 1, Some("sm120-tp4")));
        assert!(verified_marker_matches(root, &plan_r2, 2, Some("sm120-tp4")));

        // Simulate sibling hardlinks bumping ctime on both companions (as deduplication does).
        std::thread::sleep(std::time::Duration::from_millis(15));
        let sibling_dir = tempfile::tempdir().unwrap();
        fs::hard_link(
            root.join("weights/rank-1.safetensors"),
            sibling_dir.path().join("sib-1"),
        )
        .unwrap();
        fs::hard_link(
            root.join("weights/rank-2.safetensors"),
            sibling_dir.path().join("sib-2"),
        )
        .unwrap();

        // First launch after ctime bump misses for both ranks.
        assert!(!verified_marker_matches(root, &plan_r1, 1, Some("sm120-tp4")));
        assert!(!verified_marker_matches(root, &plan_r2, 2, Some("sm120-tp4")));

        // Re-verifying rank 1 writes fresh ctime evidence for rank 1 only, keeping rank 2 strict
        // and preserving the complete `.flare-verified.json` intact.
        write_verified_marker(root, &plan_r1, 1, Some("sm120-tp4")).unwrap();
        assert!(
            verified_marker_matches(root, &plan_r1, 1, Some("sm120-tp4")),
            "second peer launch for rank 1 must hit after fresh peer marker write"
        );
        assert!(
            !verified_marker_matches(root, &plan_r2, 2, Some("sm120-tp4")),
            "unverified rank 2 must still miss until rank 2 itself is reverified"
        );
    }

    #[test]
    fn verified_marker_round_trips_above_four_mib_and_writer_enforces_limit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("model.safetensors"), b"primary-bytes").unwrap();
        File::create(root.join("weights.safetensors")).unwrap().set_len(2 * 1024 * 1024).unwrap();
        let envelope = [0x63u8; 32];

        // Build ~320,000 disjoint 1-byte ranges (~5+ MiB serialized JSON, well above the old 4 MiB cap
        // and within MAX_VERIFIED_MARKER_BYTES).
        let many_ranges: Vec<(u64, u64)> = (0..450_000u64).map(|i| (i * 4, 1)).collect();
        write_verified_marker_at(
            root,
            VERIFIED_MARKER,
            envelope,
            "exp-large-marker",
            1,
            Some("sm120-tp2"),
            Some(2),
            false,
            &[
                ("model.safetensors".into(), Some(vec![(0, 13)])),
                ("weights.safetensors".into(), Some(many_ranges.clone())),
            ],
        )
        .unwrap();
        let raw_len = fs::metadata(root.join(VERIFIED_MARKER)).unwrap().len();
        assert!(
            raw_len > 4 * 1024 * 1024,
            "marker must exceed old 4 MiB cap (got {raw_len} bytes)"
        );
        let read_back =
            read_regular_file_bounded(&root.join(VERIFIED_MARKER), MAX_VERIFIED_MARKER_BYTES)
                .expect("reader must accept bounded >4 MiB marker written by writer");
        let parsed: VerifiedMarker = serde_json::from_slice(&read_back).unwrap();
        let wfile = parsed
            .files
            .iter()
            .find(|f| f.name == "weights.safetensors")
            .unwrap();
        assert!(ranges_cover(
            wfile.ranges.as_deref().unwrap(),
            &[(0, 1), (449_999 * 4, 1)]
        ));

        // Writer must reject a marker whose serialized payload exceeds MAX_VERIFIED_MARKER_BYTES
        // without publishing an unreadable file.
        let oversized = VerifiedMarker {
            version: 2,
            envelope: hex_bytes(&envelope),
            export: "x".repeat((MAX_VERIFIED_MARKER_BYTES as usize) + 1024),
            rank: 1,
            deployment_id: None,
            tensor_parallel: Some(2),
            complete: false,
            primary_sha256: hex_bytes(&[0u8; 32]),
            files: Vec::new(),
        };
        let err = persist_verified_marker_at(root, ".flare-oversized.json", &oversized)
            .expect_err("writer must fail closed above MAX_VERIFIED_MARKER_BYTES");
        assert!(err.to_string().contains("exceeds maximum size"), "{err}");
        assert!(!root.join(".flare-oversized.json").exists());
    }

    #[test]
    fn concurrent_peer_verifications_preserve_all_recorded_ranks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        fs::write(root.join("model.safetensors"), b"primary-bytes").unwrap();
        fs::write(root.join("weights.safetensors"), b"weights-bytes").unwrap();
        let envelope = [0x77u8; 32];
        let make_plan = |rank: usize, dep: &str| Plan {
            version: VERSION,
            rank,
            export: "exp-concurrent-ranks".into(),
            primary: "model.safetensors".into(),
            directory: format!("exp-concurrent-ranks-rank{rank}"),
            files: vec![
                FileSpec {
                    name: "model.safetensors".into(),
                    size: 13,
                    ranges: vec![(0, 13)],
                },
                FileSpec {
                    name: "weights.safetensors".into(),
                    size: 13,
                    ranges: vec![(0, 13)],
                },
            ],
            model: "owner/concurrent".into(),
            platform: "sm120".into(),
            tensor_parallel: 2,
            deployment_id: dep.into(),
            expected_envelope: envelope,
            publisher: Publisher {
                name: "Fixture".into(),
                namespace: "local-development".into(),
                development: true,
                public_key: [0; 32],
            },
            topology: Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); 2], &[1, 2], false)
                .unwrap(),
            streams: 1,
            stage_only: false,
            prestaged: false,
        };

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        let pairs = [
            (1usize, "sm120-tp2-a"),
            (1usize, "sm120-tp2-b"),
            (2usize, "sm120-tp2-a"),
        ];
        let handles: Vec<_> = pairs
            .iter()
            .map(|&(rank, dep)| {
                let root = root.clone();
                let b = std::sync::Arc::clone(&barrier);
                let plan = make_plan(rank, dep);
                let dep = dep.to_owned();
                thread::spawn(move || {
                    b.wait();
                    for _ in 0..20 {
                        write_verified_marker(&root, &plan, rank, Some(&dep)).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        // No entry-wide incomplete `.flare-verified.json` was written, and ALL 3 peer markers survive.
        assert!(!root.join(VERIFIED_MARKER).exists());
        for &(rank, dep) in &pairs {
            let plan = make_plan(rank, dep);
            assert!(
                verified_marker_matches(&root, &plan, rank, Some(dep)),
                "concurrent peer verification ({dep}, rank {rank}) must survive"
            );
        }
    }

    fn run_receive_rank_with_handles(
        handles: Vec<Arc<File>>,
        specs: &[FileSpec],
        mut plan: Plan,
        model_root: &Path,
    ) -> Result<Entry, Failure> {
        let source = Source::start(vec![Vec::new(), handles], vec![Vec::new(), specs.to_vec()], 1)?;
        let network: Vec<TcpListener> = (0..2)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let ports: Vec<u16> = network
            .iter()
            .map(|l| l.local_addr().unwrap().port())
            .collect();
        let topology =
            Topology::plan(&vec![b"a 127.0.0.1/8 -\n".to_vec(); 2], &ports, false)?;
        let relays: Vec<Relay> = network
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                Relay::start(
                    rank,
                    1,
                    topology.clone(),
                    listener,
                    if rank == 0 { source.port } else { 0 },
                )
                .unwrap()
            })
            .collect();
        plan.topology = topology;
        let rank = plan.rank;
        let result = receive_rank(
            model_root,
            &plan,
            &relays[1],
            &StartupProgress::silent(),
            rank,
        );
        let mut finish = Ok(());
        for relay in relays {
            finish = finish.and_then(|()| relay.finish());
        }
        let source_finish = source.finish();
        let entry = result?;
        finish?;
        source_finish?;
        Ok(entry)
    }

    fn rank_closure_files(
        core_dir: &Path,
        publisher: &Publisher,
        tp: u32,
        rank: usize,
    ) -> (Vec<PathBuf>, Vec<FileSpec>, [u8; 32], String) {
        let verified = runtime_core::VerifiedCore::open_tensor_parallel(
            core_dir,
            std::slice::from_ref(publisher),
            tp,
            None,
        )
        .unwrap();
        let authorized = verified.authorize(&publisher.namespace, false).unwrap();
        let envelope = authorized.envelope_digest();
        let dep_id = authorized.deployment_id().unwrap_or_default().to_owned();
        let ranges = runtime_core::rank_ranges(&authorized, rank).unwrap();
        let mut paths = Vec::new();
        let mut specs = Vec::new();
        for range in ranges {
            let name = if range.filename.is_empty() {
                "model.safetensors".to_owned()
            } else {
                range.filename
            };
            let path = core_dir.join(&name);
            let size = range.file.metadata().unwrap().len();
            paths.push(path);
            specs.push(FileSpec {
                name,
                size,
                ranges: range.ranges,
            });
        }
        (paths, specs, envelope, dep_id)
    }

    #[cfg(unix)]
    #[test]
    fn orbit_push_complete_core_is_reused_by_peer_serving_with_zero_transfer_and_no_copy() {
        use std::os::unix::fs::MetadataExt;

        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) = cache_tests::fixture_tps(temp.path(), "orbit-complete", &[2]);
        let core_dir = files[0].parent().unwrap();

        // Simulate `flare orbit push CORE --to node1` (single-node complete push):
        // publishes complete entry into helios::core::cache::Root with `<export>-complete` ref
        // and complete `.flare-verified.json` marker (no `<export>-rank1` ref yet).
        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&base_plan.model).unwrap();
        let staging = root.stage_named(&model_key, "orbit-complete-v1").unwrap();
        let mut marker_files = Vec::new();
        for path in &files {
            let rel = path.strip_prefix(core_dir).unwrap();
            let rel_str = rel.to_string_lossy().into_owned();
            let dst = staging.directory().join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::copy(path, &dst).unwrap();
            let len = fs::metadata(&dst).unwrap().len();
            marker_files.push((rel_str, Some(vec![(0, len)])));
        }
        let verified_complete = runtime_core::VerifiedCore::open_tensor_parallel(
            &staging.directory().join("model.safetensors"),
            std::slice::from_ref(&base_plan.publisher),
            2,
            None,
        )
        .unwrap();
        let evidence = verified_complete
            .verify_stored_data_with_evidence(None)
            .unwrap();
        let complete_dep = verified_complete.deployment_id().map(str::to_owned);
        root.deduplicate_staged_payloads_verified(&staging, &evidence)
            .unwrap();
        let pushed_entry = staging.commit().unwrap();
        write_verified_marker_for(
            pushed_entry.directory(),
            base_plan.expected_envelope,
            &base_plan.export,
            0,
            complete_dep.as_deref(),
            Some(2),
            true,
            &marker_files,
        )
        .unwrap();
        root.publish_source_ref(
            &format!("{}-complete", base_plan.export),
            &base_plan.export,
            &pushed_entry,
            base_plan.expected_envelope,
        )
        .unwrap();
        let pushed_id = pushed_entry.id().to_owned();
        let pushed_weight_meta =
            fs::metadata(pushed_entry.directory().join("weights/tp2/rank1.safetensors")).unwrap();

        // Build rank-1 serving plan with intentionally empty (0-byte) source handles so ANY
        // attempt to transfer bytes over CX7 would fail immediately.
        let (_, rank1_specs, envelope, dep_id) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);
        let empty_handles: Vec<Arc<File>> = (0..rank1_specs.len())
            .map(|_| Arc::new(tempfile::tempfile().unwrap()))
            .collect();
        let mut peer_plan = base_plan.clone();
        peer_plan.rank = 1;
        peer_plan.deployment_id = dep_id;
        peer_plan.expected_envelope = envelope;
        peer_plan.files = rank1_specs.clone();

        // Peer serving must reuse the complete Orbit-staged entry directly with zero transfer,
        // zero duplicate version directories, and identical blob inode.
        let served = run_receive_rank_with_handles(
            empty_handles,
            &rank1_specs,
            peer_plan.clone(),
            &model_root,
        )
        .unwrap();
        assert_eq!(served.id(), pushed_id);
        assert_eq!(root.versions(&model_key).unwrap(), vec![pushed_id.clone()]);
        let served_meta =
            fs::metadata(served.directory().join("weights/tp2/rank1.safetensors")).unwrap();
        assert_eq!(
            (served_meta.dev(), served_meta.ino()),
            (pushed_weight_meta.dev(), pushed_weight_meta.ino())
        );
        // Complete marker remains intact while the node also holds a valid lease.
        let complete_marker: VerifiedMarker = serde_json::from_slice(
            &fs::read(served.directory().join(VERIFIED_MARKER)).unwrap(),
        )
        .unwrap();
        assert!(complete_marker.complete);
        assert!(root.evict(&model_key, &pushed_id).is_err());

        // A valid direct ref must not scan unrelated, malformed sibling versions.
        let sibling = served.directory().parent().unwrap().join("bad version");
        fs::create_dir(&sibling).unwrap();
        assert!(root.versions(&model_key).is_err());
        let empty_handles_2: Vec<Arc<File>> = (0..rank1_specs.len())
            .map(|_| Arc::new(tempfile::tempfile().unwrap()))
            .collect();
        let served_2 = run_receive_rank_with_handles(
            empty_handles_2,
            &rank1_specs,
            peer_plan,
            &model_root,
        )
        .unwrap();
        assert_eq!(served_2.id(), pushed_id);
        fs::remove_dir(sibling).unwrap();
        drop(served_2);
        drop(served);
        drop(pushed_entry);
    }

    #[cfg(unix)]
    #[test]
    fn canonical_installed_core_is_reused_by_peer_serving_without_breaking_canonical_markers() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) = cache_tests::fixture_tps(temp.path(), "canon-peer", &[2]);
        let core_dir = files[0].parent().unwrap();

        // Install via helios::core::cache::Root::install_core (no Orbit refs, no .flare-verified.json).
        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&base_plan.model).unwrap();
        let metadata = flare_helios::core::reader::Metadata::open(core_dir).unwrap();
        let selection = flare_helios::core::protection::Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let verified = flare_helios::core::protection::verify_metadata(
            &metadata,
            std::slice::from_ref(&base_plan.publisher),
            selection,
        )
        .unwrap();
        let source = core_cache::CoreSource::new(metadata, verified).unwrap();
        let installed = root
            .install_core(source, &model_key, "gb202-tp2-canonical")
            .unwrap();
        let installed_id = installed.id().to_owned();

        // Peer serving with 0-byte source handles proves zero CX7 bytes transferred.
        let (_, rank1_specs, envelope, dep_id) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);
        let mut peer_plan = base_plan.clone();
        peer_plan.rank = 1;
        peer_plan.deployment_id = dep_id.clone();
        peer_plan.expected_envelope = envelope;
        peer_plan.files = rank1_specs.clone();

        let empty_handles: Vec<Arc<File>> = (0..rank1_specs.len())
            .map(|_| Arc::new(tempfile::tempfile().unwrap()))
            .collect();
        let served = run_receive_rank_with_handles(
            empty_handles,
            &rank1_specs,
            peer_plan.clone(),
            &model_root,
        )
        .unwrap();
        assert_eq!(served.id(), installed_id);
        assert_eq!(root.versions(&model_key).unwrap(), vec![installed_id.clone()]);
        // Must NOT write an incomplete entry-wide `.flare-verified.json` or bare rank ref onto
        // an unmarked canonical installation; writes independent per-rank marker instead.
        assert!(!served.directory().join(VERIFIED_MARKER).exists());
        assert!(
            served
                .directory()
                .join(peer_rank_marker_name(1, Some(&dep_id)))
                .is_file()
        );
        assert!(
            root.read_source_ref(&format!("{}-rank1", peer_plan.export))
                .unwrap()
                .is_none()
        );
        assert!(verified_marker_matches(
            served.directory(),
            &peer_plan,
            1,
            Some(&dep_id)
        ));

        // Second launch hits the per-rank marker with zero transfer.
        let empty_handles_2: Vec<Arc<File>> = (0..rank1_specs.len())
            .map(|_| Arc::new(tempfile::tempfile().unwrap()))
            .collect();
        let served_2 = run_receive_rank_with_handles(
            empty_handles_2,
            &rank1_specs,
            peer_plan,
            &model_root,
        )
        .unwrap();
        assert_eq!(served_2.id(), installed_id);
        drop(served_2);
        drop(served);
        drop(installed);
    }

    #[cfg(unix)]
    #[test]
    fn peer_serving_prestages_shared_blobs_across_envelopes_with_zero_weight_transfer() {
        use std::os::unix::fs::MetadataExt;

        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let a_dir = temp.path().join("build-a");
        let b_dir = temp.path().join("build-b");
        let (files_a, _, plan_a) = cache_tests::fixture_tps(&a_dir, "export-prestage-a", &[2]);
        let (files_b, _, plan_b) = cache_tests::fixture_tps(&b_dir, "export-prestage-b", &[2]);
        assert_ne!(plan_a.expected_envelope, plan_b.expected_envelope);

        // Seed blobs/ by receiving build A's rank 1 into model_root.
        let core_a = files_a[0].parent().unwrap();
        let (paths_a, specs_a, env_a, dep_a) =
            rank_closure_files(core_a, &plan_a.publisher, 2, 1);
        let handles_a: Vec<Arc<File>> = paths_a
            .iter()
            .map(|p| Arc::new(File::open(p).unwrap()))
            .collect();
        let mut receive_a = plan_a.clone();
        receive_a.rank = 1;
        receive_a.expected_envelope = env_a;
        receive_a.deployment_id = dep_a;
        receive_a.files = specs_a.clone();
        let entry_a =
            run_receive_rank_with_handles(handles_a, &specs_a, receive_a, &model_root).unwrap();
        let weight_a_meta =
            fs::metadata(entry_a.directory().join("weights/tp2/rank1.safetensors")).unwrap();
        let shared_a_meta =
            fs::metadata(entry_a.directory().join("weights/tp2/shared-rank0.safetensors")).unwrap();

        // Build B has a different signed envelope, so warm entry lookup misses.
        // Replace build B's weight companion handles on the sender with 0-byte tempfiles while
        // keeping only primary + graph handles real. Any CX7 read of either weight companion
        // immediately fails the transfer!
        let core_b = files_b[0].parent().unwrap();
        let (paths_b, specs_b, env_b, dep_b) =
            rank_closure_files(core_b, &plan_b.publisher, 2, 1);
        let handles_b: Vec<Arc<File>> = paths_b
            .iter()
            .zip(&specs_b)
            .map(|(path, spec)| {
                if spec.name.starts_with("weights/") {
                    Arc::new(tempfile::tempfile().unwrap())
                } else {
                    Arc::new(File::open(path).unwrap())
                }
            })
            .collect();
        let mut receive_b = plan_b.clone();
        receive_b.rank = 1;
        receive_b.expected_envelope = env_b;
        receive_b.deployment_id = dep_b;
        receive_b.files = specs_b.clone();

        let entry_b =
            run_receive_rank_with_handles(handles_b, &specs_b, receive_b, &model_root).unwrap();
        assert_ne!(entry_b.id(), entry_a.id());
        let weight_b_meta =
            fs::metadata(entry_b.directory().join("weights/tp2/rank1.safetensors")).unwrap();
        let shared_b_meta =
            fs::metadata(entry_b.directory().join("weights/tp2/shared-rank0.safetensors")).unwrap();
        assert_eq!(
            (weight_b_meta.dev(), weight_b_meta.ino()),
            (weight_a_meta.dev(), weight_a_meta.ino()),
            "rank1 weights must be hardlinked from shared blobs/ with zero duplicate copy"
        );
        assert_eq!(
            (shared_b_meta.dev(), shared_b_meta.ino()),
            (shared_a_meta.dev(), shared_a_meta.ino()),
            "shared weights must be hardlinked from shared blobs/ with zero duplicate copy"
        );
        assert!(weight_b_meta.nlink() >= 3);
        assert!(shared_b_meta.nlink() >= 3);
        // No core_cache.rs `cores/` staging residue inside the committed entry.
        assert!(!entry_b.directory().join("cores").exists());
        assert!(!entry_b.directory().join("blobs").exists());
        drop(entry_b);
        drop(entry_a);
    }

    #[cfg(unix)]
    #[test]
    fn peer_serving_survives_corrupt_and_partial_blobs_and_concurrent_collect_and_readers() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        use std::sync::atomic::AtomicBool;

        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let a_dir = temp.path().join("seed");
        let b_dir = temp.path().join("recover");
        let (files_a, _, plan_a) = cache_tests::fixture_tps(&a_dir, "export-edge-a", &[2]);
        let (files_b, _, plan_b) = cache_tests::fixture_tps(&b_dir, "export-edge-b", &[2]);

        let core_a = files_a[0].parent().unwrap();
        let (paths_a, specs_a, env_a, dep_a) =
            rank_closure_files(core_a, &plan_a.publisher, 2, 1);
        let handles_a: Vec<Arc<File>> = paths_a
            .iter()
            .map(|p| Arc::new(File::open(p).unwrap()))
            .collect();
        let mut receive_a = plan_a.clone();
        receive_a.rank = 1;
        receive_a.expected_envelope = env_a;
        receive_a.deployment_id = dep_a;
        receive_a.files = specs_a.clone();
        let entry_a =
            run_receive_rank_with_handles(handles_a, &specs_a, receive_a, &model_root).unwrap();

        // Corrupt rank1 blob (bit flip) and truncate shared blob (partial write) inside blobs/.
        let meta_a = flare_helios::core::reader::Metadata::open(
            &entry_a.directory().join("model.safetensors"),
        )
        .unwrap();
        let find_blob = |rel: &str| -> PathBuf {
            let loc = meta_a
                .locations
                .locations
                .iter()
                .find(|l| l.file == rel)
                .unwrap();
            let id = flare_helios::core::PayloadId::from_bytes(
                loc.payload_id.as_slice().try_into().unwrap(),
            );
            model_root.join("blobs").join(id.file_name())
        };
        let rank1_blob = find_blob("weights/tp2/rank1.safetensors");
        let shared_blob = find_blob("weights/tp2/shared-rank0.safetensors");

        // Replace rank1_blob with bit-flipped copy (unlinked first so entry_a's reader stays intact).
        let mut flipped = fs::read(&rank1_blob).unwrap();
        let last = flipped.len() - 1;
        flipped[last] ^= 0xff;
        fs::remove_file(&rank1_blob).unwrap();
        fs::write(&rank1_blob, &flipped).unwrap();
        fs::set_permissions(&rank1_blob, fs::Permissions::from_mode(0o444)).unwrap();
        let corrupt_rank1_ino = fs::metadata(&rank1_blob).unwrap().ino();

        // Replace shared_blob with truncated partial bytes.
        let partial = fs::read(&shared_blob).unwrap();
        fs::remove_file(&shared_blob).unwrap();
        fs::write(&shared_blob, &partial[..partial.len() / 2]).unwrap();
        let partial_shared_ino = fs::metadata(&shared_blob).unwrap().ino();

        // Keep concurrent Root::collect() AND a live reader on entry_a running while build B
        // recovers cleanly over CX7 from both damaged blobs.
        let stop = Arc::new(AtomicBool::new(false));
        let gc_stop = Arc::clone(&stop);
        let gc_root_path = model_root.clone();
        let gc = thread::spawn(move || {
            let root = Root::open(&gc_root_path).unwrap();
            let mut runs = 0usize;
            while !gc_stop.load(Ordering::Acquire) {
                root.collect()
                    .expect("concurrent collect must never fail during peer recovery");
                runs += 1;
            }
            runs
        });

        let core_b = files_b[0].parent().unwrap();
        let (paths_b, specs_b, env_b, dep_b) =
            rank_closure_files(core_b, &plan_b.publisher, 2, 1);
        let handles_b: Vec<Arc<File>> = paths_b
            .iter()
            .map(|p| Arc::new(File::open(p).unwrap()))
            .collect();
        let mut receive_b = plan_b.clone();
        receive_b.rank = 1;
        receive_b.expected_envelope = env_b;
        receive_b.deployment_id = dep_b;
        receive_b.files = specs_b.clone();

        let entry_b =
            run_receive_rank_with_handles(handles_b, &specs_b, receive_b, &model_root).unwrap();
        stop.store(true, Ordering::Release);
        assert!(gc.join().unwrap() > 0);

        // Recovered files match clean source bytes and NEVER share inodes with damaged blobs.
        let b_rank1 = entry_b.directory().join("weights/tp2/rank1.safetensors");
        let b_shared = entry_b.directory().join("weights/tp2/shared-rank0.safetensors");
        assert_eq!(
            fs::read(&b_rank1).unwrap(),
            fs::read(core_b.join("weights/tp2/rank1.safetensors")).unwrap()
        );
        assert_eq!(
            fs::read(&b_shared).unwrap(),
            fs::read(core_b.join("weights/tp2/shared-rank0.safetensors")).unwrap()
        );
        assert_ne!(fs::metadata(&b_rank1).unwrap().ino(), corrupt_rank1_ino);
        assert_ne!(fs::metadata(&b_shared).unwrap().ino(), partial_shared_ino);
        // No staging trees leaked.
        assert_eq!(
            fs::read_dir(model_root.join("staging/trees")).unwrap().count(),
            0
        );
        drop(entry_b);
        drop(entry_a);
    }

    #[cfg(unix)]
    #[test]
    fn peer_serving_fails_fast_on_mismatched_primary_without_transferring_companions() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) = cache_tests::fixture_tps(temp.path(), "fail-fast-prim", &[2]);
        let core_dir = files[0].parent().unwrap();
        let (paths, specs, _, dep_id) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);

        // Provide real primary handle and 0-byte companion handles; if primary verification fails
        // fast as required, companion handles are never read and error mentions signed envelope.
        let handles: Vec<Arc<File>> = paths
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                if idx == 0 {
                    Arc::new(File::open(p).unwrap())
                } else {
                    Arc::new(tempfile::tempfile().unwrap())
                }
            })
            .collect();
        let mut wrong_plan = base_plan.clone();
        wrong_plan.rank = 1;
        wrong_plan.deployment_id = dep_id;
        wrong_plan.expected_envelope = [0x99u8; 32];
        wrong_plan.files = specs.clone();

        let err = run_receive_rank_with_handles(handles, &specs, wrong_plan, &model_root)
            .err()
            .expect("mismatched primary envelope must fail fast")
            .to_string();
        assert!(err.contains("signed envelope"), "unexpected error: {err}");
        assert_eq!(
            fs::read_dir(model_root.join("staging/trees")).unwrap().count(),
            0,
            "failed staging tree must be removed cleanly"
        );
    }

    #[cfg(unix)]
    #[test]
    fn orbit_rank_ref_and_concurrent_peer_receivers_share_blobs_safely() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::Barrier;

        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let a_dir = temp.path().join("orbit-pushed");
        let (files_a, _, plan_a) = cache_tests::fixture_tps(&a_dir, "orbit-dir-ref", &[2]);
        let core_a = files_a[0].parent().unwrap();
        let (paths_a, specs_a, env_a, dep_a) =
            rank_closure_files(core_a, &plan_a.publisher, 2, 1);

        // Publish an Orbit rank-1 entry with ONLY `orbit:<directory>` ref (no `<export>-rank1`),
        // then prove peer serving resolves `orbit:<directory>` with zero CX7 bytes transferred.
        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&plan_a.model).unwrap();
        let staging = root.stage_named(&model_key, "orbit-rank1-only").unwrap();
        for (path, spec) in paths_a.iter().zip(&specs_a) {
            let dst = staging.directory().join(&spec.name);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::copy(path, &dst).unwrap();
        }
        let verified = runtime_core::VerifiedCore::open_tensor_parallel(
            &staging.directory().join("model.safetensors"),
            std::slice::from_ref(&plan_a.publisher),
            2,
            Some(1),
        )
        .unwrap();
        let evidence = verified.verify_stored_data_with_evidence(None).unwrap();
        root.deduplicate_staged_payloads_verified(&staging, &evidence)
            .unwrap();
        write_rank_slice_marker(staging.directory(), 1).unwrap();
        let orbit_entry = staging.commit().unwrap();
        let orbit_id = orbit_entry.id().to_owned();
        let orbit_dir_name = format!("{}-{}-rank1", plan_a.export, specs_a[0].size);
        root.publish_source_ref(
            &format!("orbit:{orbit_dir_name}"),
            &plan_a.export,
            &orbit_entry,
            env_a,
        )
        .unwrap();

        let mut peer_plan = plan_a.clone();
        peer_plan.rank = 1;
        peer_plan.directory = orbit_dir_name;
        peer_plan.deployment_id = dep_a;
        peer_plan.expected_envelope = env_a;
        peer_plan.files = specs_a.clone();

        let empty_handles: Vec<Arc<File>> = (0..specs_a.len())
            .map(|_| Arc::new(tempfile::tempfile().unwrap()))
            .collect();
        let reused = run_receive_rank_with_handles(
            empty_handles,
            &specs_a,
            peer_plan.clone(),
            &model_root,
        )
        .unwrap();
        assert_eq!(reused.id(), orbit_id);
        assert!(
            root.read_source_ref(&format!("{}-rank1", peer_plan.export))
                .unwrap()
                .is_some()
        );

        // Concurrent peer receivers for distinct new envelopes sharing the exact same weight
        // blobs must all reuse the blobs with zero weight transfer and identical (dev, ino).
        let seed_meta =
            fs::metadata(orbit_entry.directory().join("weights/tp2/rank1.safetensors")).unwrap();
        let barrier = Arc::new(Barrier::new(3));
        let concurrent_entries: Vec<Entry> = thread::scope(|scope| {
            let handles: Vec<_> = (0..3usize)
                .map(|idx| {
                    let temp_root = temp.path().join(format!("conc-build-{idx}"));
                    let model_root = model_root.clone();
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        let (files, _, mut plan) = cache_tests::fixture_tps(
                            &temp_root,
                            &format!("export-conc-{idx}"),
                            &[2],
                        );
                        let core_dir = files[0].parent().unwrap();
                        let (paths, specs, env, dep) =
                            rank_closure_files(core_dir, &plan.publisher, 2, 1);
                        let file_handles: Vec<Arc<File>> = paths
                            .iter()
                            .zip(&specs)
                            .map(|(path, spec)| {
                                if spec.name.starts_with("weights/") {
                                    Arc::new(tempfile::tempfile().unwrap())
                                } else {
                                    Arc::new(File::open(path).unwrap())
                                }
                            })
                            .collect();
                        plan.rank = 1;
                        plan.expected_envelope = env;
                        plan.deployment_id = dep;
                        plan.files = specs.clone();
                        barrier.wait();
                        run_receive_rank_with_handles(file_handles, &specs, plan, &model_root)
                            .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for entry in &concurrent_entries {
            let meta =
                fs::metadata(entry.directory().join("weights/tp2/rank1.safetensors")).unwrap();
            assert_eq!(
                (meta.dev(), meta.ino()),
                (seed_meta.dev(), seed_meta.ino()),
                "concurrent receiver must share the pre-staged blob inode"
            );
        }
        drop(concurrent_entries);
        drop(reused);
        drop(orbit_entry);
    }

    #[test]
    fn authenticate_staged_primary_rejects_mismatched_identities_and_accepts_valid_cores() {
        let temp = tempfile::tempdir().unwrap();
        let (files, _, base_plan) = cache_tests::fixture_tps(temp.path(), "auth-primary", &[2]);
        let core_dir = files[0].parent().unwrap();
        let (paths, specs, env, dep) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);
        let primary = &paths[0];

        let mut valid_plan = base_plan.clone();
        valid_plan.rank = 1;
        valid_plan.expected_envelope = env;
        valid_plan.deployment_id = dep.clone();
        valid_plan.files = specs;
        authenticate_staged_primary(primary, &valid_plan, 1)
            .expect("valid signed payload primary must pass");

        // 1. Envelope digest mismatch
        let mut wrong_env = valid_plan.clone();
        wrong_env.expected_envelope[0] ^= 0xFF;
        let err = authenticate_staged_primary(primary, &wrong_env, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("signed envelope"), "unexpected: {err}");

        // 2. Publisher mismatch
        let mut wrong_pub = valid_plan.clone();
        wrong_pub.publisher.public_key[0] ^= 0x01;
        assert!(authenticate_staged_primary(primary, &wrong_pub, 1).is_err());

        // 3. Model identity mismatch
        let mut wrong_model = valid_plan.clone();
        wrong_model.model = "owner/other-model".to_owned();
        let err = authenticate_staged_primary(primary, &wrong_model, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("planned verified identity"), "unexpected: {err}");

        // 4. Tensor-parallel mismatch
        let mut wrong_tp = valid_plan.clone();
        wrong_tp.tensor_parallel = 4;
        assert!(authenticate_staged_primary(primary, &wrong_tp, 1).is_err());

        // 5. Deployment ID mismatch
        let mut wrong_dep = valid_plan.clone();
        wrong_dep.deployment_id = "dep-mismatch".to_owned();
        assert!(authenticate_staged_primary(primary, &wrong_dep, 1).is_err());

        // 6. Cluster world size mismatch
        let mut wrong_world = valid_plan.clone();
        wrong_world.topology.links.pop();
        assert!(authenticate_staged_primary(primary, &wrong_world, 1).is_err());

        // 7. Cluster export_id mismatch
        let mut wrong_export = valid_plan.clone();
        wrong_export.export = "different-export-id".to_owned();
        assert!(authenticate_staged_primary(primary, &wrong_export, 1).is_err());

        // 8. Unrecognized format file
        let junk = temp.path().join("junk.safetensors");
        fs::write(&junk, b"not-a-safetensors-header").unwrap();
        assert!(authenticate_staged_primary(&junk, &valid_plan, 1).is_err());

        // 9. Legacy format rejection arms (wrong envelope and wrong publisher)
        let legacy_primary = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../helios/tests/fixtures/legacy-custom/model.safetensors");
        if legacy_primary.is_file() {
            let mut legacy_bad_env = valid_plan.clone();
            legacy_bad_env.expected_envelope = [0x42u8; 32];
            assert!(authenticate_staged_primary(&legacy_primary, &legacy_bad_env, 0).is_err());
        }
    }

    #[test]
    fn entry_has_all_plan_files_rejects_path_traversal_and_absolute_paths() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let root = Root::open(&model_root).unwrap();
        let staging = root.stage_named("traversal-model", "v1").unwrap();
        fs::write(staging.directory().join("model.safetensors"), b"primary").unwrap();
        let entry = staging.commit().unwrap();

        // Create a real file outside entry.directory() so symlink_metadata would succeed without
        // relative-path validation.
        let outside = entry.directory().parent().unwrap().join("outside.safetensors");
        fs::write(&outside, b"escape").unwrap();

        let (_, _, mut plan) = cache_tests::fixture_tps(temp.path(), "trav-test", &[2]);
        plan.primary = "model.safetensors".to_owned();
        plan.files = vec![
            FileSpec {
                name: "model.safetensors".to_owned(),
                size: 7,
                ranges: vec![(0, 7)],
            },
            FileSpec {
                name: "../outside.safetensors".to_owned(),
                size: 6,
                ranges: vec![(0, 6)],
            },
        ];
        assert!(
            !entry_has_all_plan_files(&entry, &plan),
            "parent traversal path must be rejected"
        );

        plan.files[1].name = outside.to_string_lossy().into_owned();
        assert!(
            !entry_has_all_plan_files(&entry, &plan),
            "absolute path must be rejected"
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolve_warm_rank_entry_tags_complete_entry_despite_corrupt_unrelated_source_ref() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) =
            cache_tests::fixture_tps(temp.path(), "complete-corrupt-src", &[2]);
        let core_dir = files[0].parent().unwrap();
        let (paths, specs, env, dep) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);

        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&base_plan.model).unwrap();
        let staging = root.stage_named(&model_key, "complete-entry").unwrap();
        for (path, spec) in paths.iter().zip(&specs) {
            let dst = staging.directory().join(&spec.name);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::copy(path, &dst).unwrap();
        }
        let entry = staging.commit().unwrap();
        // Publish a `-complete` ref under a different export selector so resolution hits the
        // `entries_matching_envelope` branch and evaluates `safe_to_tag`.
        root.publish_source_ref("other-export-complete", "other-export", &entry, env)
            .unwrap();

        // Inject a corrupt unrelated file into sources/.
        let corrupt = model_root
            .join("sources")
            .join(flare_helios::core::PayloadId::of(b"unrelated-corrupt").to_string());
        fs::write(&corrupt, b"{broken-json").unwrap();

        let mut plan = base_plan.clone();
        plan.rank = 1;
        plan.directory = String::new();
        plan.deployment_id = dep;
        plan.expected_envelope = env;
        plan.files = specs;
        let progress = StartupProgress::silent();
        let (resolved, safe_to_tag) = resolve_warm_rank_entry(&root, &plan, 1, &progress)
            .unwrap()
            .expect("envelope-matching entry must resolve");
        assert_eq!(resolved.id(), entry.id());
        assert!(
            safe_to_tag,
            "corrupt unrelated source ref must not suppress -complete safe_to_tag detection"
        );
    }

    #[cfg(unix)]
    #[test]
    fn cold_receive_rank_skips_malformed_sibling_and_corrupt_ref_and_transfers_cleanly() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) =
            cache_tests::fixture_tps(temp.path(), "cold-malformed-sibling", &[2]);
        let core_dir = files[0].parent().unwrap();
        let (paths, specs, env, dep) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);

        // Pre-seed malformed sibling directory under models/<model-key>/ and corrupt refs/<model-key>.
        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&base_plan.model).unwrap();
        fs::create_dir_all(model_root.join("models").join(&model_key).join(".bad sibling"))
            .unwrap();
        fs::write(model_root.join("refs").join(&model_key), b"").unwrap();

        let handles: Vec<Arc<File>> = paths
            .iter()
            .map(|p| Arc::new(File::open(p).unwrap()))
            .collect();
        let mut plan = base_plan.clone();
        plan.rank = 1;
        plan.directory = String::new();
        plan.deployment_id = dep;
        plan.expected_envelope = env;
        plan.files = specs.clone();

        let entry = run_receive_rank_with_handles(handles, &specs, plan, &model_root)
            .expect("malformed sibling and corrupt ref must not abort cold receive_rank");
        assert!(entry.directory().join("model.safetensors").is_file());
        drop(entry);
        drop(root);
    }

    #[test]
    fn resolve_warm_rank_entry_skips_foreign_rank_slice_without_verifying_or_clobbering_marker() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("flare-cache");
        let (files, _, base_plan) =
            cache_tests::fixture_tps(temp.path(), "foreign-rank-slice", &[2]);
        let core_dir = files[0].parent().unwrap();
        let (paths_r0, specs_r0, env, dep) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 0);
        let (paths_r1, specs_r1, _, _) =
            rank_closure_files(core_dir, &base_plan.publisher, 2, 1);

        // Publish a complete copy stamped as a rank-0 sparse slice with rank-0's verified marker.
        // Because all files have exact valid content and logical lengths for rank 1 as well,
        // without the RANK_SLICE_MARKER guard rank 1 would verify it and clobber .flare-verified.json.
        let root = Root::open(&model_root).unwrap();
        let model_key = core_cache::model_key(&base_plan.model).unwrap();
        let staging = root.stage(&model_key, "rank0-slice").unwrap();
        for path in paths_r0.iter().chain(paths_r1.iter()) {
            let rel = path.strip_prefix(core_dir).unwrap();
            let dst = staging.directory().join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            if !dst.exists() {
                fs::copy(path, &dst).unwrap();
            }
        }
        let mut plan_r0 = base_plan.clone();
        plan_r0.rank = 0;
        plan_r0.directory = String::new();
        plan_r0.deployment_id = dep.clone();
        plan_r0.expected_envelope = env;
        plan_r0.files = specs_r0;
        write_rank_slice_marker(staging.directory(), 0).unwrap();
        write_verified_marker(staging.directory(), &plan_r0, 0, Some(dep.as_str())).unwrap();
        let entry = staging.commit().unwrap();
        let orig_marker = fs::read(entry.directory().join(VERIFIED_MARKER)).unwrap();

        // Direct helper checks: allow rank 0, reject foreign rank 1, corrupt sentinel, and symlink.
        assert!(entry_rank_slice_allows(entry.directory(), 0));
        assert!(!entry_rank_slice_allows(entry.directory(), 1));
        let scratch = temp.path().join("sentinel-checks");
        fs::create_dir_all(&scratch).unwrap();
        assert!(entry_rank_slice_allows(&scratch, 1));
        fs::write(scratch.join(RANK_SLICE_MARKER), b"corrupt
").unwrap();
        assert!(!entry_rank_slice_allows(&scratch, 1));
        #[cfg(unix)]
        {
            let target = temp.path().join("rank1-target");
            fs::write(&target, b"rank=1
").unwrap();
            fs::remove_file(scratch.join(RANK_SLICE_MARKER)).unwrap();
            std::os::unix::fs::symlink(&target, scratch.join(RANK_SLICE_MARKER)).unwrap();
            assert!(!entry_rank_slice_allows(&scratch, 1));
        }

        // Rank 1 lookup must skip the foreign rank-0 slice without verifying or clobbering its marker.
        let mut plan_r1 = base_plan.clone();
        plan_r1.rank = 1;
        plan_r1.directory = String::new();
        plan_r1.deployment_id = dep;
        plan_r1.expected_envelope = env;
        plan_r1.files = specs_r1;
        let progress = StartupProgress::silent();
        let resolved = resolve_warm_rank_entry(&root, &plan_r1, 1, &progress).unwrap();
        assert!(
            resolved.is_none(),
            "foreign .flare-rank-slice entry must be skipped before verification"
        );
        assert_eq!(
            fs::read(entry.directory().join(VERIFIED_MARKER)).unwrap(),
            orig_marker,
            "foreign rank lookup must not clobber rank 0's .flare-verified.json"
        );
        // Rank 0 itself still resolves its own slice cleanly.
        let (resolved_r0, _) = resolve_warm_rank_entry(&root, &plan_r0, 0, &progress)
            .unwrap()
            .expect("matching rank-0 slice must still resolve for rank 0");
        assert_eq!(resolved_r0.id(), entry.id());
    }

    #[test]
    fn resolve_distribution_shape_propagates_rdma_infer_errors_instead_of_falling_back_to_mesh() {
        // Two-rank fabric where each rank has 2 RDMA devices (serving_rails == 2), IPv4 reaches
        // every peer on rail 0 (10.0.0.0/24), but rail 1 is on disjoint subnets so 2-rail RDMA
        // planning fails. Distribution must fail fast rather than silently falling back to Mesh.
        let r0 = b"r0d0 10.0.0.1/24 25g:4:4\nr0d1 10.0.1.1/24 25g:4:4\n".to_vec();
        let r1 = b"r1d0 10.0.0.2/24 25g:4:4\nr1d1 10.0.2.2/24 25g:4:4\n".to_vec();
        let args = crate::cli::Run::orbit_defaults();
        let err = resolve_distribution_shape(
            &[r0, r1],
            &args,
            false,
            crate::cluster::Shape::Mesh,
        )
        .unwrap_err()
        .to_string();
        assert!(!err.is_empty());

        // Non-RDMA / empty records still use the fallback shape.
        let fallback = resolve_distribution_shape(
            &[Vec::new(), Vec::new()],
            &args,
            false,
            crate::cluster::Shape::Mesh,
        )
        .unwrap();
        assert_eq!(fallback, crate::cluster::Shape::Mesh);
    }

}

#[cfg(test)]
pub(crate) mod cache_tests;

#[cfg(test)]
mod prestaged_tests;
