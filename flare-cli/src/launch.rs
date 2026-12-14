/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Launch explicitly ordered peer agents while rank zero serves in this process.

use crate::{
    agent_client::Client,
    cli::Run,
    fabric::Failure,
    orbit::{
        self, frame,
        grant::{Core, Grant, Member, Signed},
        session::Session,
        store::Node,
    },
};
use flare_helios::execution::roce_fabric::Shape;
use flare_helios::runtime_core::{self, AuthorizedCore, Publisher};
use serde_json::{Value, json};
use std::{
    fs::File,
    net::{IpAddr, SocketAddr, TcpStream},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

pub(crate) fn primary_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    }
}

pub struct Peers {
    client: Client,
    group: String,
    nodes: Vec<Node>,
    sockets: Vec<TcpStream>,
    workers: Vec<thread::JoinHandle<()>>,
    ended: mpsc::Receiver<Result<(), String>>,
    remaining: usize,
}
impl Peers {
    pub fn start(
        args: &mut Run,
        core: &AuthorizedCore,
        publisher: &Publisher,
        path: &Path,
    ) -> Result<Self, Failure> {
        let (world, export) =
            runtime_core::core_cluster(core).ok_or("--hosts requires a multi-host core")?;
        if args.rank.is_some_and(|rank| rank != 0) || args.hosts.len() + 1 != world {
            return Err(format!(
                "--hosts requires {} peer agents in rank order; rank zero runs locally",
                world - 1
            )
            .into());
        }
        validate_launch_roce(args, core, world)?;
        let client = Client::open(args.agents_file.as_deref(), args.controller_key.as_deref())?;
        let nodes = client.peers(&args.hosts)?;
        let mut sessions = Vec::new();
        let mut members = vec![Member {
            rank: 0,
            name: orbit::hostname(),
            public_key: client.key.public().to_hex(),
            address: String::new(),
            gpus: Vec::new(),
            rank_bytes: None,
        }];
        for (index, node) in nodes.iter().enumerate() {
            let (mut session, hello) = client.node_session(node)?;
            hello.installed_executable()?;
            if !args.stage_only && (args.roce_ring || args.roce_chain) {
                hello.require_roce_hairpin()?;
            }
            let status: Value =
                serde_json::from_slice(&session.request(frame::STATUS, &json!({}))?)?;
            let mut gpus = Vec::new();
            for &index in &args.gpus {
                let gpu = status["gpus"]
                    .as_array()
                    .and_then(|gpus| {
                        gpus.iter()
                            .find(|g| g["index"].as_i64() == Some(index as i64))
                    })
                    .ok_or_else(|| format!("{} has no GPU {index}", node.name))?;
                if !gpu["group"].is_null() {
                    return Err(format!("{} GPU {index} is in use", node.name).into());
                }
                gpus.push(
                    gpu["uuid"]
                        .as_str()
                        .ok_or("agent GPU lacks UUID")?
                        .to_owned(),
                );
            }
            members.push(Member {
                rank: index + 1,
                name: node.name.clone(),
                public_key: node.public_key.clone(),
                address: node.address.clone(),
                gpus,
                rank_bytes: None,
            });
            sessions.push(session);
        }
        let local = sessions[0].addresses()?.0.ip();
        let rendezvous = match args.rendezvous.as_deref() {
            Some(address) => {
                let (host, port) = address
                    .rsplit_once(':')
                    .ok_or("rendezvous requires HOST:PORT")?;
                if host.parse::<IpAddr>().is_ok_and(|ip| ip.is_unspecified()) {
                    SocketAddr::new(local, port.parse()?).to_string()
                } else {
                    address.to_owned()
                }
            }
            None => SocketAddr::new(local, 29800).to_string(),
        };
        args.rendezvous = Some(rendezvous.clone());
        args.rank = Some(0);
        let issued = orbit::now();
        let group = format!("manual-{}-{}", issued, orbit::hex(&orbit::random(4)?));
        let mut serving = args.serving.rank_options(Shape::Mesh);
        if args.hub.offline {
            serving.push("--offline".into());
        }
        if args.stage_only {
            serving.push("--stage-only".into());
        }
        let primary = primary_path(path);
        let grant = Grant {
            group: group.clone(),
            name: String::new(),
            core: Core {
                export,
                length: File::open(&primary)?.metadata()?.len(),
                files: vec![
                    primary
                        .file_name()
                        .and_then(|s| s.to_str())
                        .ok_or("core filename must be UTF-8")?
                        .to_owned(),
                ],
                source: None,
                envelope_digest: core.envelope_digest(),
                tensor_parallel: core
                    .identity()
                    .ok()
                    .map(|id| id.tensor_parallel)
                    .filter(|&tp| tp > 0),
                // Only pin the peer grant when the caller explicitly requested `--deployment`;
                // otherwise leave peer launch unpinned so rank zero can renegotiate a deployment
                // across heterogeneous peer capabilities during cluster bootstrap.
                deployment_id: args.deployment.clone(),
            },
            members,
            rendezvous,
            serving,
            rank_zero: Vec::new(),
            roce_ring: args.roce_ring,
            roce_chain: args.roce_chain,
            roce_hairpin: crate::cluster::Shape::from_flags(
                args.roce_ring,
                args.roce_chain,
                args.roce_proxy,
            )
            .is_hairpin(),
            spec_digest: None,
            transfer_fabric: None,
            single_host: false,
            issued,
            expires: issued + 600,
        };
        let signed = Signed::sign(&client.key, &grant)?;
        let (sender, ended) = mpsc::channel();
        let mut peers = Self {
            client,
            group,
            nodes: Vec::new(),
            sockets: Vec::new(),
            workers: Vec::new(),
            ended,
            remaining: 0,
        };
        for (index, (node, mut session)) in nodes.into_iter().zip(sessions).enumerate() {
            let rank = index + 1;
            session.request(
                frame::RUN,
                &json!({"grant": signed, "rank": rank, "publisher": publisher}),
            )?;
            peers.nodes.push(node.clone());
            peers.sockets.push(session.try_clone_stream()?);
            let sender = sender.clone();
            eprintln!("Started rank {rank} on {}", node.name);
            peers.workers.push(thread::spawn(move || {
                let result = output(&mut session, rank, &node.name);
                if result.is_err() {
                    crate::STOP.store(true, std::sync::atomic::Ordering::Release);
                }
                let _ = sender.send(result);
            }));
            peers.remaining += 1;
        }
        Ok(peers)
    }

    /// The local rank has drained; require every agent to observe a successful peer exit.
    pub fn finish(mut self) -> Result<(), Failure> {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.remaining > 0 {
            let result = self
                .ended
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|_| "peer agents did not report exit after rank zero drained")?;
            self.remaining -= 1;
            result?;
        }
        for worker in self.workers.drain(..) {
            worker.join().map_err(|_| "agent output worker panicked")?;
        }
        self.nodes.clear();
        Ok(())
    }
}
impl Drop for Peers {
    fn drop(&mut self) {
        for node in &self.nodes {
            let result = self.client.node_session(node).and_then(|(mut session, _)| {
                session.request(frame::STOP, &json!({"group": self.group}))
            });
            if let Err(e) = result {
                eprintln!("{}: could not stop peer: {e}", node.name);
            }
        }
        for socket in &self.sockets {
            let _ = socket.shutdown(std::net::Shutdown::Both);
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
fn output(session: &mut Session, rank: usize, name: &str) -> Result<(), String> {
    session
        .set_read_timeout(Some(Duration::from_secs(90)))
        .map_err(|e| e.to_string())?;
    loop {
        match session
            .read_frame()
            .map_err(|e| format!("rank {rank} on {name}: {e}"))?
        {
            (frame::LOG, line) if line.is_empty() => {}
            (frame::LOG, line) => {
                eprintln!("[rank {rank} {name}] {}", String::from_utf8_lossy(&line))
            }
            (frame::EXIT, code) => {
                let code = <[u8; 4]>::try_from(code.as_slice())
                    .map(i32::from_le_bytes)
                    .map_err(|_| "malformed agent exit status")?;
                return if code == 0 {
                    Ok(())
                } else {
                    Err(format!("rank {rank} on {name} exited with status {code}"))
                };
            }
            (frame::ERROR, message) => return Err(String::from_utf8_lossy(&message).into_owned()),
            (tag, _) => return Err(format!("unexpected agent frame {tag}")),
        }
    }
}

fn validate_launch_roce(args: &Run, core: &AuthorizedCore, world: usize) -> Result<(), Failure> {
    if !args.stage_only {
        let shape = Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy);
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        shape
            .validate_serving_collectives(runtime_core::core_requires_closed_ring_proxy(core))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse_run(args: &[&str]) -> Run {
        match crate::cli::Cli::try_parse_from(args).unwrap().command {
            crate::cli::Command::Run(run) => *run,
            other => panic!("expected Run, got {other:?}"),
        }
    }

    fn validate_launch_roce_world(args: &Run, world: usize) -> Result<(), Failure> {
        if !args.stage_only {
            Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy)
                .validate_serving_world(world)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn manual_hosts_rejects_six_rank_hairpin_serving_but_allows_proxy_and_stage_only() {
        let ring6 = parse_run(&["flare", "run", "m.safetensors", "--roce-ring"]);
        let err = validate_launch_roce_world(&ring6, 6).unwrap_err().to_string();
        assert!(err.contains("at most 4 ranks"), "{err}");
        assert!(validate_launch_roce_world(&ring6, 4).is_ok());

        let chain6 = parse_run(&["flare", "run", "m.safetensors", "--roce-chain"]);
        let err = validate_launch_roce_world(&chain6, 6).unwrap_err().to_string();
        assert!(err.contains("at most 4 ranks"), "{err}");

        let ring_proxy = parse_run(&[
            "flare",
            "run",
            "m.safetensors",
            "--roce-ring",
            "--roce-proxy",
        ]);
        assert!(validate_launch_roce_world(&ring_proxy, 6).is_ok());

        let ring_stage = parse_run(&[
            "flare",
            "run",
            "m.safetensors",
            "--roce-ring",
            "--stage-only",
        ]);
        assert!(validate_launch_roce_world(&ring_stage, 6).is_ok());
    }

    #[test]
    fn manual_hosts_stage_only_allows_legacy_v7_agent_without_hairpin_bit() {
        use crate::orbit::{
            PROTOCOL_VERSION,
            agent::{Hello, exchange_hello},
            identity::Key,
            store::{Node, Orbit},
        };
        use std::{
            collections::BTreeMap,
            net::TcpListener,
            sync::{
                Arc, Mutex,
                atomic::{AtomicBool, Ordering},
            },
        };

        let temp = tempfile::tempdir().unwrap();
        let (core_dir, authorized, publisher) =
            crate::distribution::cache_tests::fixture_authorized(temp.path(), "manual-stage", 2);
        let primary = core_dir.join("model.safetensors");

        let controller_key_path = temp.path().join("controller.key");
        let _controller_key = Key::load_or_create(&controller_key_path).unwrap();
        let agent_key = Key::from_seed(&[52; 32]).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let recorded_grants: Arc<Mutex<Vec<Grant>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_thread = recorded_grants.clone();
        let agent_thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while let Ok((stream, _)) = listener.accept() {
                if stop_thread.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                let key = Key::from_seed(&[52; 32]).unwrap();
                let grants = recorded_thread.clone();
                workers.push(thread::spawn(move || {
                    let Ok(mut session) = Session::accept(stream, &key) else {
                        return;
                    };
                    let hello = Hello {
                        version: PROTOCOL_VERSION,
                        kind: "node".into(),
                        name: "legacy-peer".into(),
                        public_key: key.public().to_hex(),
                        controllers_revision: 1,
                        free_bytes: 1 << 40,
                        executable: Some("/bin/true".into()),
                        download_progress: true,
                        roce_hairpin: false,
                        sleep: false,
                        sparse_transfer: false,
                    };
                    if exchange_hello(&mut session, &hello).is_err() {
                        return;
                    }
                    while let Ok((tag, payload)) = session.read_frame() {
                        match tag {
                            frame::STATUS => {
                                let status = serde_json::to_vec(
                                    &json!({"gpus": [{"index": 0, "uuid": "GPU-0", "group": null}]}),
                                )
                                .unwrap();
                                let _ = session.write_frame(frame::OK, &status);
                            }
                            frame::RUN => {
                                let body: Value = serde_json::from_slice(&payload).unwrap();
                                let signed: Signed =
                                    serde_json::from_value(body["grant"].clone()).unwrap();
                                let grant: Grant = serde_json::from_str(&signed.body).unwrap();
                                grants.lock().unwrap().push(grant);
                                let _ = session.write_frame(frame::OK, b"{}");
                                let _ = session.write_frame(frame::EXIT, &0i32.to_le_bytes());
                                break;
                            }
                            frame::STOP => {
                                let _ = session.write_frame(frame::OK, b"{}");
                                break;
                            }
                            _ => break,
                        }
                    }
                }));
            }
            for worker in workers {
                let _ = worker.join();
            }
        });

        let orbit_path = temp.path().join("orbit.toml");
        let orbit = Orbit {
            controllers: None,
            node: vec![Node {
                name: "legacy-peer".into(),
                fingerprint: agent_key.public().fingerprint(),
                public_key: agent_key.public().to_hex(),
                address: address.clone(),
            }],
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        orbit.save(&orbit_path).unwrap();

        let make_args = |extra: &[&str]| {
            let mut argv = vec![
                "flare".to_owned(),
                "run".to_owned(),
                primary.display().to_string(),
                "--hosts".to_owned(),
                "legacy-peer".to_owned(),
                "--agents-file".to_owned(),
                orbit_path.display().to_string(),
                "--controller-key".to_owned(),
                controller_key_path.display().to_string(),
                "--gpus".to_owned(),
                "0".to_owned(),
            ];
            argv.extend(extra.iter().map(|s| (*s).to_owned()));
            match crate::cli::Cli::try_parse_from(&argv).unwrap().command {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            }
        };

        // TCP-only staging (`--stage-only`) succeeds against a protocol-7 agent omitting
        // `roce_hairpin`, preserving `--roce-ring` / `--roce-chain` for the TCP transfer.
        for (flag, expect_ring, expect_chain) in [
            ("--roce-ring", true, false),
            ("--roce-chain", false, true),
        ] {
            let mut args = make_args(&[flag, "--stage-only"]);
            let peers = Peers::start(&mut args, &authorized, &publisher, &core_dir)
                .unwrap_or_else(|e| panic!("{flag} --stage-only must succeed on legacy agent: {e}"));
            peers.finish().unwrap();
            let grants = recorded_grants.lock().unwrap();
            let grant = grants.last().unwrap();
            assert_eq!(grant.roce_ring, expect_ring);
            assert_eq!(grant.roce_chain, expect_chain);
            assert!(grant.serving.iter().any(|arg| arg == "--stage-only"));
        }

        // Serving (without `--stage-only`) still rejects the agent lacking `roce_hairpin` at HELLO.
        for extra in [&["--roce-ring"][..], &["--roce-ring", "--roce-proxy"][..]] {
            let mut args = make_args(extra);
            let err = Peers::start(&mut args, &authorized, &publisher, &core_dir)
                .err()
                .expect("serving must reject agent without roce_hairpin")
                .to_string();
            assert!(
                err.contains("hairpin") || err.contains("update"),
                "{extra:?}: {err}"
            );
        }

        stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(&address);
        agent_thread.join().unwrap();
    }
}
