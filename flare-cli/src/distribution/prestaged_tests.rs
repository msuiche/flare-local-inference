/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Signed rank-local loading and serving bootstrap over loopback sockets.

use super::*;
use crate::cli::{Cli, Command};
use clap::Parser;
use flare_helios::startup::{StartupStage, StartupStatus};

fn network() -> (TcpListener, Endpoint) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = Endpoint {
        record: b"a 127.0.0.1/8 -\n".to_vec(),
        port: listener.local_addr().unwrap().port(),
    };
    (listener, endpoint)
}

fn local_rank(
    source: &Path,
    target: &Path,
    publisher: &Publisher,
    world: u32,
    rank: u32,
) -> PathBuf {
    let verified = match runtime_core::NativeResources::core_format(source).unwrap() {
        runtime_core::CoreFormat::Payload => runtime_core::VerifiedCore::open_tensor_parallel(
            source,
            std::slice::from_ref(publisher),
            world,
            Some(rank),
        ),
        runtime_core::CoreFormat::Legacy => runtime_core::VerifiedCore::open(
            source,
            std::slice::from_ref(publisher),
            Some(rank as usize),
        ),
    }
    .unwrap();
    let authorized = verified.authorize(&publisher.namespace, true).unwrap();
    fs::create_dir_all(target).unwrap();
    for file in runtime_core::rank_ranges(&authorized, rank as usize).unwrap() {
        let name = if file.filename.is_empty() {
            "model.safetensors"
        } else {
            &file.filename
        };
        let destination = target.join(name);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        fs::copy(source.join(name), destination).unwrap();
    }
    target.join("model.safetensors")
}

fn args(
    directory: &Path,
    primary: &Path,
    publisher: &Publisher,
    world: u32,
    rank: u32,
    address: &str,
) -> Run {
    let profile = directory.join("publisher.json");
    fs::write(&profile, serde_json::to_vec(&vec![publisher]).unwrap()).unwrap();
    let Command::Run(mut args) = Cli::try_parse_from([
        "flare",
        "run",
        primary.to_str().unwrap(),
        "--rank",
        &rank.to_string(),
        "--rendezvous",
        address,
        "--tensor-parallel",
        &world.to_string(),
        "--prestaged",
        "--stage-only",
        "--offline",
        "--verify-weights",
        "--publisher-keys",
        profile.to_str().unwrap(),
        "--dangerously-approve-key",
        &publisher.fingerprint(),
        "--dangerously-accept-publisher",
        &publisher.namespace,
    ])
    .unwrap()
    .command
    else {
        panic!("expected run")
    };
    args.serving.trust_store = Some(directory.join("trust.toml"));
    args.serving.hub.core_cache = Some(directory.join("cache"));
    *args
}

#[test]
fn prestaged_bootstrap_needs_only_each_ranks_signed_local_files() {
    for (world, pinned) in [(2, false), (4, false), (2, true)] {
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-bootstrap");
        let source = files[0].parent().unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap().to_string();
        let mut ranks = Vec::new();
        for rank in 0..world {
            let directory = temp.path().join(format!("local-{rank}"));
            let primary = local_rank(source, &directory, &plan.publisher, world, rank);
            assert!(
                runtime_core::VerifiedCore::open_tensor_parallel(
                    &primary,
                    std::slice::from_ref(&plan.publisher),
                    world,
                    Some((rank + 1) % world),
                )
                .is_err(),
                "rank {rank} unexpectedly holds a sibling rank"
            );
            ranks.push(args(
                &directory,
                &primary,
                &plan.publisher,
                world,
                rank,
                &address,
            ));
        }
        if pinned {
            for args in &mut ranks {
                args.serving.deployment = Some(format!("sm120-tp{world}"));
            }
        }
        let mut head = ranks.remove(0);
        let mut progress = StartupProgress::stderr_rows();
        let (root, publisher) =
            trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).unwrap();
        head.prestaged = false;
        assert!(trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).is_err());
        head.prestaged = true;
        thread::scope(|scope| {
            let peers = ranks
                .into_iter()
                .map(|mut args| {
                    scope.spawn(move || {
                        let received = peer_on(
                            &mut args,
                            &mut StartupProgress::stderr_rows(),
                            network(),
                            runtime_core::RankCapability::default(),
                        )?;
                        let trusted = trust::trusted_profiles(args.trust_store.as_deref()).unwrap();
                        assert_eq!(trusted.len(), 1);
                        assert_eq!(
                            Some(trusted[0].fingerprint()),
                            args.serving.dangerously_approve_key
                        );
                        Ok::<_, Failure>(received)
                    })
                })
                .collect::<Vec<_>>();
            let (negotiated, joined) = root_on(
                root,
                &publisher,
                head.core.as_ref().unwrap(),
                &head,
                &progress,
                reservation,
                network(),
                runtime_core::RankCapability::default(),
            )
            .unwrap();
            assert!(
                matches!(joined, Membership::Zero(ref peers) if peers.len() == world as usize - 1)
            );
            let received = peers
                .into_iter()
                .map(|peer| peer.join().unwrap().unwrap())
                .collect::<Vec<_>>();
            for peer in received {
                assert_eq!(
                    peer.authorized.envelope_digest(),
                    negotiated.envelope_digest()
                );
                assert!(matches!(peer.membership, Membership::Peer(_)));
            }
        });
    }
}

#[test]
fn prestaged_rank_zero_keeps_publisher_and_payload_verification() {
    let temp = tempfile::tempdir().unwrap();
    let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-trust");
    let directory = temp.path().join("local-zero");
    let primary = local_rank(
        files[0].parent().unwrap(),
        &directory,
        &plan.publisher,
        2,
        0,
    );
    let mut args = args(
        &directory,
        &primary,
        &plan.publisher,
        2,
        0,
        "127.0.0.1:29800",
    );
    let mut progress = StartupProgress::stderr_rows();
    args.serving.dangerously_approve_key = None;
    args.serving.dangerously_accept_publisher = None;
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
    assert!(!args.trust_store.as_ref().unwrap().exists());
    args.serving.dangerously_approve_key = Some(plan.publisher.fingerprint());
    args.serving.dangerously_accept_publisher = Some("local-development".into());
    let (authorized, _) = trust::load(&primary, &args, &mut progress, None).unwrap();
    let payload = runtime_core::rank_ranges(&authorized, 0)
        .unwrap()
        .into_iter()
        .find(|file| !file.filename.is_empty())
        .unwrap();
    let path = directory.join(payload.filename);
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    trust::load(&primary, &args, &mut progress, None).unwrap();
    args.serving.trust_store = Some(directory.join("other-trust.toml"));
    let mut wrong = plan.publisher.clone();
    wrong.public_key = [0; 32];
    args.serving.dangerously_approve_key = Some(wrong.fingerprint());
    fs::write(
        &args.publisher_keys[0],
        serde_json::to_vec(&vec![wrong]).unwrap(),
    )
    .unwrap();
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
}

#[test]
fn prestaged_bootstrap_rejects_missing_peer_core_mode_and_signed_identity() {
    for fault in [
        "missing",
        "peer mode",
        "root mode",
        "envelope",
        "pinned envelope",
        "corrupt payload",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-reject");
        let source = files[0].parent().unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap().to_string();
        let zero_dir = temp.path().join("local-zero");
        let primary = local_rank(source, &zero_dir, &plan.publisher, 2, 0);
        let mut head = args(&zero_dir, &primary, &plan.publisher, 2, 0, &address);
        let peer_dir = temp.path().join("local-peer");
        let (peer_source, peer_publisher) = if matches!(fault, "envelope" | "pinned envelope") {
            let (other, _, other_plan) =
                super::cache_tests::fixture(&temp.path().join("other"), "prestaged-reject");
            (
                other[0].parent().unwrap().to_path_buf(),
                other_plan.publisher,
            )
        } else {
            (source.to_path_buf(), plan.publisher.clone())
        };
        let primary = local_rank(&peer_source, &peer_dir, &peer_publisher, 2, 1);
        let mut peer = args(&peer_dir, &primary, &peer_publisher, 2, 1, &address);
        if matches!(fault, "pinned envelope" | "corrupt payload") {
            peer.serving.deployment = Some("sm120-tp2".into());
        }
        match fault {
            "corrupt payload" => {
                let verified = runtime_core::VerifiedCore::open_tensor_parallel(
                    &primary,
                    std::slice::from_ref(&peer_publisher),
                    2,
                    Some(1),
                )
                .unwrap();
                let core = verified.authorize(&peer_publisher.namespace, true).unwrap();
                let payload = runtime_core::rank_ranges(&core, 1)
                    .unwrap()
                    .into_iter()
                    .find(|f| !f.filename.is_empty())
                    .unwrap();
                let file = peer_dir.join(payload.filename);
                let mut bytes = fs::read(&file).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(file, bytes).unwrap();
            }
            "missing" => peer.core = Some(peer_dir.join("missing.safetensors")),
            "peer mode" => peer.prestaged = false,
            "root mode" => {
                head.prestaged = false;
                head.core = Some(source.join("model.safetensors"));
            }
            _ => {}
        }
        let mut progress = StartupProgress::stderr_rows();
        let (core, publisher) =
            trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).unwrap();
        thread::scope(|scope| {
            let pending = scope.spawn(move || {
                peer_on(
                    &mut peer,
                    &mut StartupProgress::stderr_rows(),
                    network(),
                    runtime_core::RankCapability::default(),
                )
            });
            let result = root_on(
                core,
                &publisher,
                head.core.as_ref().unwrap(),
                &head,
                &progress,
                reservation,
                network(),
                runtime_core::RankCapability::default(),
            );
            assert!(result.is_err(), "rank zero accepted {fault}");
            let peer = pending.join().unwrap();
            let error = match peer {
                Ok(_) => panic!("peer accepted {fault}"),
                Err(error) => error.to_string(),
            };
            let expected = match fault {
                "missing" => "independently verified local core",
                "envelope" | "pinned envelope" => "signed envelope differs",
                "corrupt payload" => "payload content does not match its signed identity",
                _ => "must agree on --prestaged",
            };
            assert!(error.contains(expected), "{fault}: {error}");
            if matches!(fault, "pinned envelope" | "corrupt payload") {
                assert!(!peer_dir.join("trust.toml").exists());
            }
        });
    }
}

#[test]
fn prestaged_loads_selected_legacy_ranks_without_sibling_companions() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../helios/tests/fixtures/legacy-cluster-custom");
    let publisher = Publisher {
        name: "Flare test publisher".into(),
        namespace: "flare-tests".into(),
        development: false,
        public_key: [
            0x19, 0x7f, 0x6b, 0x23, 0xe1, 0x6c, 0x85, 0x32, 0xc6, 0xab, 0xc8, 0x38, 0xfa, 0xcd,
            0x5e, 0xa7, 0x89, 0xbe, 0x0c, 0x76, 0xb2, 0x92, 0x03, 0x34, 0x03, 0x9b, 0xfa, 0x8b,
            0x3d, 0x36, 0x8d, 0x61,
        ],
    };
    let temp = tempfile::tempdir().unwrap();
    for rank in 0..2 {
        let directory = temp.path().join(format!("rank-{rank}"));
        let primary = local_rank(&source, &directory, &publisher, 2, rank);
        assert!(
            runtime_core::VerifiedCore::open(
                &primary,
                std::slice::from_ref(&publisher),
                Some((1 - rank) as usize),
            )
            .is_err()
        );
        let args = args(&directory, &primary, &publisher, 2, rank, "127.0.0.1:29800");
        trust::load(&primary, &args, &mut StartupProgress::stderr_rows(), None).unwrap();
    }
}

#[test]
fn distribution_plans_without_prestaged_keep_complete_source_mode() {
    let temp = tempfile::tempdir().unwrap();
    let (_, _, plan) = super::cache_tests::fixture(temp.path(), "plan-compatibility");
    let mut encoded = serde_json::to_value(&plan).unwrap();
    encoded.as_object_mut().unwrap().remove("prestaged");
    let decoded: Plan = serde_json::from_value(encoded).unwrap();
    assert!(!decoded.prestaged);
    assert_eq!(decoded.expected_envelope, plan.expected_envelope);
    assert_eq!(decoded.files.len(), plan.files.len());
}

fn two_deployment_core(dir: &Path) -> (PathBuf, Publisher) {
    use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
    use ring::signature::{Ed25519KeyPair, KeyPair};

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
    let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    let publisher = Publisher {
        name: "Cluster Test".into(),
        namespace: "local-development".into(),
        public_key,
        development: true,
    };

    let core_dir = dir.join("unified-tp2");
    fs::create_dir_all(&core_dir).unwrap();
    let graph_path = dir.join("graph.bin");
    fs::write(&graph_path, b"graph-bytes").unwrap();

    let contract = flare_helios::runtime_core::wire::ServingContract {
        model_id: "cluster-model".into(),
        identity: "cluster-sm120".into(),
        max_sequence_tokens: 8,
        prefill_chunk_size: 1,
        pages: 1,
        state_rows: 1,
        page_tokens: 1,
        reserve_bytes: Some(2 * GIB),
        model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
            vocabulary: 8,
            graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                graph: "decode".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };

    let make_dep = |id: &str, export_id: &str, fixed_gib: u64, pooled: bool| {
        let ranks = (0..2u32)
            .map(|rank| {
                let bytes = format!("{id}-rank{rank}-weights").repeat(16).into_bytes();
                let payload_id = PayloadId::of(&bytes);
                let raw = dir.join(format!("{id}-rank{rank}.bin"));
                fs::write(&raw, &bytes).unwrap();
                let mut allocations = vec![wire::Allocation {
                    name: "device-0".into(),
                    nbytes: fixed_gib * GIB,
                    alignment: 4096,
                    ..Default::default()
                }];
                if pooled {
                    allocations.push(wire::Allocation {
                        name: "pool-0".into(),
                        nbytes: 0,
                        alignment: 2 * MIB,
                        address: Some(0x1_0000_0000),
                        sizing: Some(flare_helios::runtime_core::wire::Sizing {
                            capacity: flare_helios::runtime_core::wire::Capacity::DevicePool as i32,
                            unit_bytes: 2 * MIB,
                            minimum: 16,
                            maximum: 1024,
                            pin_in_device: false,
                        }),
                        ..Default::default()
                    });
                }
                let execution = if pooled {
                    Some(flare_helios::runtime_core::wire::Execution {
                        async_transfers: vec![flare_helios::runtime_core::wire::AsyncTransfer {
                            name: "weights".into(),
                            device_pool: "pool-0".into(),
                            ring_capacity: 64,
                            alignment: 4096,
                            max_host_pool_bytes: 8 * GIB,
                            ..Default::default()
                        }],
                        ..Default::default()
                    })
                } else {
                    None
                };
                publish::PublishRank {
                    body: wire::RankBody {
                        rank,
                        deployment_id: id.into(),
                        context: Some(Default::default()),
                        allocations,
                        initializers: vec![wire::Initializer {
                            allocation: "device-0".into(),
                            destination_offset: 0,
                            source: Some(wire::PayloadUse {
                                slice: Some(wire::PayloadSlice {
                                    payload_id: payload_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: bytes.len() as u64,
                                }),
                                role: wire::PayloadRole::Weights as i32,
                            }),
                        }],
                        execution,
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                    payloads: vec![publish::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: format!("weights/{id}/rank{rank}.safetensors"),
                        source: container::Slice::new(
                            Arc::new(File::open(&raw).unwrap()),
                            0,
                            bytes.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id: payload_id,
                        tensor: None,
                    }],
                    resources: vec![publish::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                }
            })
            .collect();
        publish::PublishDeployment {
            body: wire::DeploymentBody {
                deployment_id: id.into(),
                architecture: vec![12, 0],
                tensor_parallel: 2,
                contract: Some(contract.clone()),
                cluster: Some(flare_helios::runtime_core::wire::Cluster {
                    world: 2,
                    export_id: export_id.into(),
                }),
                ..Default::default()
            },
            ranks,
            payloads: vec![],
        }
    };

    let request = publish::PublishRequest {
        core: wire::CoreBody {
            model_identity: "owner/cluster-model".into(),
            hardware_identity: "gb202".into(),
            frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
            sampling_defaults: Some(
                flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
            ),
            publisher: Some(wire::PublisherMetadata {
                namespace: publisher.namespace.clone(),
                official_source: "local-development".into(),
                development: true,
                ..Default::default()
            }),
            ..Default::default()
        },
        payloads: vec![],
        deployments: vec![
            make_dep("gb202-tp2-fixed", "export-fixed", 45, false),
            make_dep("gb202-tp2-pooled", "export-pooled", 6, true),
        ],
        core_id: [17u8; 32],
        public_key,
        accepted: publisher.namespace.clone(),
        no_weights: false,
    };
    publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
    (core_dir.join("model.safetensors"), publisher)
}

#[test]
fn distribution_negotiates_cluster_wide_deployment_across_heterogeneous_peers() {
    const GIB: u64 = 1 << 30;
    let temp = tempfile::tempdir().unwrap();
    let (primary, publisher) = two_deployment_core(temp.path());
    let gpu = |free_gib: u64, total_gib: u64| runtime_core::RankCapability {
        device: Some(runtime_core::DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: runtime_core::MemorySnapshot {
                free: free_gib * GIB,
                total: total_gib * GIB,
            },
            multi_processor_count: Some(188),
        }),
        host_ram: Some(runtime_core::MemorySnapshot {
            free: 200 * GIB,
            total: 256 * GIB,
        }),
    };

    // Case 1: Rank 0 initially opens resident (96 GiB), peer 1 joins with 32 GiB -> cluster
    // negotiates pooled, rank 0 reopens pooled, and distributes pooled rank 1 to peer 1.
    let run_case = |label: &str,
                    r0_cap: runtime_core::RankCapability,
                    r1_cap: runtime_core::RankCapability|
     -> Result<(String, String), String> {
        let case_dir = temp.path().join(label);
        fs::create_dir_all(&case_dir).unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap().to_string();
        let mut head = args(&case_dir, &primary, &publisher, 2, 0, &address);
        head.prestaged = false;
        let peer_dir = case_dir.join("peer");
        fs::create_dir_all(&peer_dir).unwrap();
        let profile = peer_dir.join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();
        let Command::Run(mut peer_args) = Cli::try_parse_from([
            "flare",
            "run",
            "--rank",
            "1",
            "--rendezvous",
            &address,
            "--stage-only",
            "--offline",
            "--publisher-keys",
            profile.to_str().unwrap(),
            "--dangerously-approve-key",
            &publisher.fingerprint(),
            "--dangerously-accept-publisher",
            &publisher.namespace,
        ])
        .unwrap()
        .command
        else {
            panic!("expected run");
        };
        peer_args.serving.trust_store = Some(peer_dir.join("trust.toml"));
        peer_args.serving.hub.core_cache = Some(peer_dir.join("cache"));

        // Rank 0 starts with resident (as its local 96 GiB GPU alone would choose).
        let verified_r0 = runtime_core::VerifiedCore::open_deployment_id(
            &primary,
            std::slice::from_ref(&publisher),
            "gb202-tp2-fixed",
            None,
        )
        .unwrap();
        let authorized_r0 = verified_r0.authorize(&publisher.namespace, false).unwrap();

        let progress = StartupProgress::silent();
        thread::scope(|scope| {
            let peer_handle = scope.spawn(move || {
                peer_on(
                    &mut peer_args,
                    &mut StartupProgress::silent(),
                    network(),
                    r1_cap,
                )
            });
            let root_result = root_on(
                authorized_r0,
                &publisher,
                &primary,
                &head,
                &progress,
                reservation,
                network(),
                r0_cap,
            );
            match root_result {
                Ok((negotiated_r0, _)) => {
                    let received = peer_handle.join().unwrap().unwrap();
                    Ok((
                        negotiated_r0.deployment_id().unwrap().to_owned(),
                        received.authorized.deployment_id().unwrap().to_owned(),
                    ))
                }
                Err(err) => {
                    let _ = peer_handle.join();
                    Err(err.to_string())
                }
            }
        })
    };

    // Heterogeneous 96 GiB + 32 GiB -> both switch to pooled.
    let (r0_dep, r1_dep) = run_case("heterogeneous", gpu(94, 96), gpu(31, 32)).unwrap();
    assert_eq!(r0_dep, "gb202-tp2-pooled");
    assert_eq!(r1_dep, "gb202-tp2-pooled");

    // Homogeneous 96 GiB + 96 GiB -> both keep resident.
    let (r0_dep, r1_dep) = run_case("homogeneous", gpu(94, 96), gpu(94, 96)).unwrap();
    assert_eq!(r0_dep, "gb202-tp2-fixed");
    assert_eq!(r1_dep, "gb202-tp2-fixed");

    // Infeasible peer (4 GiB) -> root rejects before sending Plan and names rank 1.
    let err = run_case("infeasible", gpu(94, 96), gpu(4, 32)).unwrap_err();
    assert!(err.contains("rank 1"), "{err}");

    // Legacy v4 peer omitting capabilities (`RankCapability::default()`): root negotiates using
    // rank 0's capabilities without rejecting the older peer.
    let (r0_dep, r1_dep) = run_case(
        "legacy-peer-96g",
        gpu(94, 96),
        runtime_core::RankCapability::default(),
    )
    .unwrap();
    assert_eq!(r0_dep, "gb202-tp2-fixed");
    assert_eq!(r1_dep, "gb202-tp2-fixed");

    let (r0_dep, r1_dep) = run_case(
        "legacy-peer-32g",
        gpu(31, 32),
        runtime_core::RankCapability::default(),
    )
    .unwrap();
    assert_eq!(r0_dep, "gb202-tp2-pooled");
    assert_eq!(r1_dep, "gb202-tp2-pooled");

    // Backward-compatible Join JSON without `device`/`host_ram` deserializes cleanly, and
    // serializing a default capability omits both fields.
    let legacy_join = serde_json::json!({
        "version": VERSION,
        "rank": 1,
        "endpoint": { "record": [1, 2], "port": 12345 }
    });
    let parsed: Join = serde_json::from_value(legacy_join).unwrap();
    assert!(parsed.capability.device.is_none());
    assert!(parsed.capability.host_ram.is_none());
    let reencoded = serde_json::to_value(&parsed).unwrap();
    assert!(reencoded.get("device").is_none());
    assert!(reencoded.get("host_ram").is_none());
}

#[test]
fn pinned_peer_rejects_another_signed_deployment_after_local_verification() {
    let dir = tempfile::tempdir().unwrap();
    let (primary, publisher) = two_deployment_core(dir.path());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let mut head = args(dir.path(), &primary, &publisher, 2, 0, &address);
    head.serving.deployment = Some("gb202-tp2-fixed".into());
    let peer = dir.path().join("peer");
    fs::create_dir(&peer).unwrap();
    let mut peer_args = args(&peer, &primary, &publisher, 2, 1, &address);
    peer_args.serving.deployment = Some("gb202-tp2-pooled".into());
    let mut progress = StartupProgress::silent();
    let (core, publisher) = trust::load(&primary, &head, &mut progress, None).unwrap();
    let (mut peer_progress, observed) = StartupProgress::observed();
    thread::scope(|scope| {
        let pending = scope.spawn(move || {
            peer_on(
                &mut peer_args,
                &mut peer_progress,
                network(),
                runtime_core::RankCapability::default(),
            )
        });
        let result = root_on(
            core,
            &publisher,
            &primary,
            &head,
            &progress,
            listener,
            network(),
            runtime_core::RankCapability::default(),
        );
        assert!(result.is_err());
        let error = pending.join().unwrap().err().unwrap().to_string();
        assert!(error.contains("differs from rank zero's plan"), "{error}");
    });
    let verified = observed.snapshot().unwrap();
    assert_eq!(verified.stage, StartupStage::VerifyStoredData);
    assert_eq!(verified.status, StartupStatus::Complete);
    assert!(!peer.join("trust.toml").exists());
}

#[test]
fn pinned_peer_requires_a_plan_after_local_verification() {
    let dir = tempfile::tempdir().unwrap();
    let (files, _, plan) = super::cache_tests::fixture(dir.path(), "pinned-peer");
    let peer = dir.path().join("rank-one");
    let primary = local_rank(files[0].parent().unwrap(), &peer, &plan.publisher, 2, 1);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let mut args = args(&peer, &primary, &plan.publisher, 2, 1, &address);
    args.serving.deployment = Some("sm120-tp2".into());
    let store = args.trust_store.clone().unwrap();
    let (mut progress, observed) = StartupProgress::observed();
    thread::scope(|scope| {
        let root = scope.spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let join: Join = read(&mut socket).unwrap();
            assert_eq!(join.rank, 1);
            let verified = observed.snapshot().unwrap();
            assert_eq!(verified.stage, StartupStage::VerifyStoredData);
            assert_eq!(verified.status, StartupStatus::Complete);
            assert!(!store.exists());
        });
        let result = peer_on(
            &mut args,
            &mut progress,
            network(),
            runtime_core::RankCapability::default(),
        );
        root.join().unwrap();
        assert!(result.is_err());
        assert!(!args.trust_store.as_ref().unwrap().exists());
    });
}
