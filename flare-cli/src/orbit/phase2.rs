/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Orbit Phase 2 capabilities: mDNS agent discovery helpers, fabric check with bounded Held-Karp
//! ring-order proposal, authenticated directed rail probes, agent-managed preparation helpers,
//! and declarative group reconciliation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flare::mdns::DiscoveredAgent;
use flare_helios::execution::roce_fabric::{self, Endpoint, Links, MAX_RAILS, Shape};
use serde::{Deserialize, Serialize};
use socket2::{Domain, Protocol, Socket, Type};

use super::controller::{GroupStatus, NodeStatus};
use super::plan::Placement;
use super::store::{GroupSpec, Node};
use super::{Failure, constant_time_equal, hex, hmac_sha256, random, with_port};

pub use crate::cli::DEFAULT_DISCOVER_SECONDS;
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_EXCHANGE_TIMEOUT: Duration = Duration::from_secs(5);
pub const PROBE_LISTENER_MIN_TIMEOUT: Duration = Duration::from_secs(35);
pub const PROBE_LISTENER_MAX_TIMEOUT: Duration = Duration::from_secs(360);
const PROBE_LISTENER_MARGIN_SECS: u64 = 15;
const PROBE_CONCURRENCY: usize = 8;
/// Upper bound on probe listeners or targets accepted in one `FABRIC_CHECK` frame.
pub const MAX_FABRIC_CHECK_ITEMS: usize = 256;

/// Compute a bounded probe listener lifetime sufficient for `target_budget` probes at
/// `PROBE_CONCURRENCY` workers (each taking at most connect + exchange timeout) plus margin.
pub fn probe_listener_timeout(target_budget: usize) -> Duration {
    let waves = target_budget.max(1).div_ceil(PROBE_CONCURRENCY) as u64;
    let per_probe_secs = PROBE_CONNECT_TIMEOUT
        .saturating_add(PROBE_EXCHANGE_TIMEOUT)
        .as_secs();
    let total_secs = waves
        .saturating_mul(per_probe_secs)
        .saturating_add(PROBE_LISTENER_MARGIN_SECS);
    Duration::from_secs(total_secs).clamp(PROBE_LISTENER_MIN_TIMEOUT, PROBE_LISTENER_MAX_TIMEOUT)
}

// ---- discovery ---------------------------------------------------------------------------------

/// Pair target after consulting mDNS advertisements (when the operator supplied a bare name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPairTarget {
    pub address: String,
    pub expected_fingerprint: Option<String>,
}

fn valid_fingerprint(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sanitize_terminal(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// Resolve an operator-supplied pairing target against discovered mDNS agents.
/// Explicit IP addresses and `host:port` endpoints bypass discovery; bare names match advertised
/// agent names case-insensitively and require a valid, unambiguous advertised fingerprint. Only
/// when no advertisement matches does a bare name fall back to direct `<host>:29900` resolution.
pub fn resolve_pair_target(
    host: &str,
    discovered: &[DiscoveredAgent],
) -> Result<ResolvedPairTarget, Failure> {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return Err("host name must not be empty".into());
    }
    let matches: Vec<&DiscoveredAgent> = if trimmed.parse::<IpAddr>().is_ok()
        || trimmed.parse::<SocketAddr>().is_ok()
        || trimmed.contains(':')
    {
        Vec::new()
    } else {
        discovered
            .iter()
            .filter(|agent| agent.name.eq_ignore_ascii_case(trimmed))
            .collect()
    };
    if matches.is_empty() {
        return Ok(ResolvedPairTarget {
            address: with_port(trimmed),
            expected_fingerprint: None,
        });
    }
    for agent in &matches {
        if !valid_fingerprint(&agent.fingerprint) {
            return Err(format!(
                "advertised agent {trimmed:?} at {} lacks a valid 64-hex fingerprint; pair by explicit address instead",
                agent.address
            )
            .into());
        }
    }
    let first_fp = &matches[0].fingerprint;
    if matches.iter().any(|agent| &agent.fingerprint != first_fp) {
        return Err(format!(
            "multiple advertised agents share the name {trimmed:?} with different fingerprints; pair by explicit address"
        )
        .into());
    }
    let chosen = matches[0];
    Ok(ResolvedPairTarget {
        address: chosen.address.to_string(),
        expected_fingerprint: Some(chosen.fingerprint.clone()),
    })
}

/// Format discovered agents for `flare orbit discover`, escaping untrusted control characters.
pub fn format_discovered_agents(agents: &[DiscoveredAgent]) -> String {
    if agents.is_empty() {
        return "no agents discovered".to_owned();
    }
    let rows: Vec<(String, String, String, &str, String, String)> = agents
        .iter()
        .map(|agent| {
            let name = sanitize_terminal(&agent.name);
            let addr = agent.address.to_string();
            let fp_clean = sanitize_terminal(&agent.fingerprint);
            let fp = fp_clean.get(..12).unwrap_or(&fp_clean).to_owned();
            let state = if agent.paired { "paired" } else { "unpaired" };
            let gpu = if agent.gpu.is_empty() {
                "-".to_owned()
            } else {
                sanitize_terminal(&agent.gpu)
            };
            let rails = if agent.rails.is_empty() {
                "-".to_owned()
            } else {
                sanitize_terminal(&agent.rails)
            };
            (name, addr, fp, state, gpu, rails)
        })
        .collect();
    let name_w = rows.iter().map(|r| r.0.len()).max().unwrap_or(4).max(4);
    let addr_w = rows.iter().map(|r| r.1.len()).max().unwrap_or(7).max(7);
    let gpu_w = rows.iter().map(|r| r.4.len()).max().unwrap_or(3).max(3);
    let mut out = format!(
        "{:<name_w$}  {:<addr_w$}  {:<12}  {:<8}  {:<gpu_w$}  RAILS",
        "NAME", "ADDRESS", "FINGERPRINT", "STATE", "GPU"
    );
    for (name, addr, fp, state, gpu, rails) in rows {
        out.push_str(&format!(
            "\n{:<name_w$}  {:<addr_w$}  {:<12}  {:<8}  {:<gpu_w$}  {}",
            name, addr, fp, state, gpu, rails
        ));
    }
    out
}

// ---- fabric check & ring-order proposal --------------------------------------------------------

/// One RoCE endpoint on a node whose IPv4 subnet is shared with no other node in the cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnlinkedEndpoint {
    pub node: String,
    pub device: String,
    pub address: String,
}

/// One planned directed rail between two ranks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedRail {
    pub from_rank: usize,
    pub to_rank: usize,
    pub from_node: String,
    pub to_node: String,
    pub local_device: String,
    pub local_ip: Ipv4Addr,
    pub remote_device: String,
    pub remote_ip: Ipv4Addr,
}

/// One required rank pair that could not be routed under the requested shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingLink {
    pub from_rank: usize,
    pub to_rank: usize,
    pub from_node: String,
    pub to_node: String,
    pub reason: String,
}

/// Result of planning RoCE routes for a cluster (and proposing a ring order for `--roce-ring`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FabricPlan {
    pub shape: Shape,
    /// Effective node order used to plan the routes below.
    pub order: Vec<String>,
    /// Index permutation into the caller's input slice corresponding to `order`.
    pub permutation: Vec<usize>,
    /// Non-`None` when `--roce-ring` proposed a different order than the listed cluster order.
    pub proposed_order: Option<Vec<String>>,
    /// The serving planner's rejection at its required rail width, before pairwise diagnostics.
    pub route_error: Option<String>,
    pub unlinked: Vec<UnlinkedEndpoint>,
    pub planned: Vec<PlannedRail>,
    pub missing: Vec<MissingLink>,
}

/// One outgoing rail probe requested from an agent in `FABRIC_CHECK` (`action = "probe"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailProbeTarget {
    pub from_rank: usize,
    pub to_rank: usize,
    pub from_node: String,
    pub to_node: String,
    pub local_device: String,
    pub local_ip: String,
    pub remote_device: String,
    pub remote_ip: String,
    pub remote_port: u16,
}

/// Result of exercising one planned rail between two nodes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailProbeOutcome {
    pub from_rank: usize,
    pub to_rank: usize,
    pub from_node: String,
    pub to_node: String,
    pub local_device: String,
    pub local_ip: String,
    pub remote_device: String,
    pub remote_ip: String,
    pub ok: bool,
    pub latency_us: Option<u64>,
    pub error: Option<String>,
}

fn max_pair_rails(endpoints: &[Vec<Endpoint>], a: usize, b: usize, links: Links) -> usize {
    for rails in (1..=MAX_RAILS).rev() {
        if roce_fabric::plan_link(endpoints, a, b, rails, links).is_ok() {
            return rails;
        }
    }
    0
}

fn subnet_breadths(endpoints: &[Vec<Endpoint>]) -> BTreeMap<(u32, u8), usize> {
    let mut breadths = BTreeMap::new();
    for node_eps in endpoints {
        let mut seen = BTreeSet::new();
        for ep in node_eps {
            if let Some((ip, prefix)) = ep.ipv4 {
                let net = (
                    u32::from(ip) & roce_fabric::ipv4_subnet_mask(prefix),
                    prefix,
                );
                if seen.insert(net) {
                    *breadths.entry(net).or_insert(0) += 1;
                }
            }
        }
    }
    breadths
}

fn pair_uses_narrow_subnet(
    endpoints: &[Vec<Endpoint>],
    a: usize,
    b: usize,
    rails: usize,
    links: Links,
    breadths: &BTreeMap<(u32, u8), usize>,
) -> bool {
    let world = endpoints.len();
    if rails == 0 {
        return false;
    }
    let Ok(routes) = roce_fabric::plan_link(endpoints, a, b, rails, links) else {
        return false;
    };
    let lldp_adjacent = |x: &Endpoint, y: &Endpoint| {
        let lists =
            |x: &Endpoint, y: &Endpoint| y.mac.as_ref().is_some_and(|m| x.neighbors.contains(m));
        lists(x, y) || lists(y, x)
    };
    !routes.is_empty()
        && routes.iter().all(|&(local, remote)| {
            let x = &endpoints[a][local as usize];
            let y = &endpoints[b][remote as usize];
            lldp_adjacent(x, y)
                || (world > 2
                    && match (x.ipv4, y.ipv4) {
                        (Some((x_ip, x_prefix)), Some((y_ip, y_prefix))) => {
                            let x_net = (
                                u32::from(x_ip) & roce_fabric::ipv4_subnet_mask(x_prefix),
                                x_prefix,
                            );
                            let y_net = (
                                u32::from(y_ip) & roce_fabric::ipv4_subnet_mask(y_prefix),
                                y_prefix,
                            );
                            x_net == y_net
                                && breadths.get(&x_net).is_some_and(|&count| count < world)
                        }
                        _ => false,
                    })
        })
}

/// Propose a ring permutation of `0..endpoints.len()` such that every pair of ring neighbors has
/// the rail count serving will open. Uses bounded Held-Karp subset dynamic programming
/// (`O(n^2 * 2^n)`, at most `15 * 2^15` states for `n <= 16`) parameterized over
/// `(min_rails, require_direct)` tiers so dense 16-node switched fabrics and unroutable graphs
/// both finish in milliseconds. Anchors rank 0 at index 0 and preserves the listed order
/// `0..world` whenever it ties the best `(min_rails, all_direct, total_rails)` score.
pub fn propose_ring_order(
    endpoints: &[Vec<Endpoint>],
    links: Links,
    serving_rails: usize,
) -> Option<Vec<usize>> {
    let world = endpoints.len();
    if !(2..=16).contains(&world) {
        return None;
    }
    let serving_rails = serving_rails.max(1);
    if world == 2 {
        return (max_pair_rails(endpoints, 0, 1, links) >= serving_rails).then(|| vec![0, 1]);
    }
    let breadths = subnet_breadths(endpoints);
    let mut rails = vec![vec![0usize; world]; world];
    let mut direct = vec![vec![false; world]; world];
    let mut max_edge_rails = 0usize;
    let mut any_direct = false;
    for i in 0..world {
        for j in (i + 1)..world {
            let count = max_pair_rails(endpoints, i, j, links);
            rails[i][j] = count;
            rails[j][i] = count;
            max_edge_rails = max_edge_rails.max(count);
            let narrow = pair_uses_narrow_subnet(endpoints, i, j, count, links, &breadths);
            direct[i][j] = narrow;
            direct[j][i] = narrow;
            any_direct |= narrow;
        }
    }
    if max_edge_rails == 0 {
        return None;
    }

    let eval_listed = |require_direct: bool, min_r: usize| -> Option<usize> {
        let mut total = 0usize;
        for pos in 0..world {
            let u = pos;
            let v = (pos + 1) % world;
            let r = rails[u][v];
            if r < min_r || (require_direct && !direct[u][v]) {
                return None;
            }
            total += r;
        }
        Some(total)
    };

    // Held-Karp DP for fixed `(require_direct, min_r)` maximizing total_rails along a cycle
    // anchored at node 0. Subproblem: `dp[mask * m + last]` = best total rails on a path from 0
    // visiting the bitmask `mask` of nodes in `1..world` ending at `last + 1`.
    let m = world - 1;
    let full_mask: usize = (1usize << m) - 1;
    let dp_len = (1usize << m) * m;

    let solve_tier = |require_direct: bool, min_r: usize| -> Option<(usize, Vec<usize>)> {
        let listed_total = eval_listed(require_direct, min_r);
        let mut dp = vec![0u16; dp_len];
        let mut parent = vec![u8::MAX; dp_len];

        for v in 0..m {
            let node = v + 1;
            let r = rails[0][node];
            if r >= min_r && (!require_direct || direct[0][node]) {
                let idx = (1usize << v) * m + v;
                dp[idx] = r as u16;
                parent[idx] = 0;
            }
        }

        for mask in 1usize..=full_mask {
            let base = mask * m;
            for last in 0..m {
                let cur = dp[base + last];
                if cur == 0 {
                    continue;
                }
                let u = last + 1;
                let mut rem = (!mask) & full_mask;
                while rem != 0 {
                    let next = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let v = next + 1;
                    let r = rails[u][v];
                    if r < min_r || (require_direct && !direct[u][v]) {
                        continue;
                    }
                    let next_mask = mask | (1usize << next);
                    let next_idx = next_mask * m + next;
                    let cand = cur + r as u16;
                    if cand > dp[next_idx] {
                        dp[next_idx] = cand;
                        parent[next_idx] = u as u8;
                    }
                }
            }
        }

        let mut best_total = 0usize;
        let mut best_last = None;
        let full_base = full_mask * m;
        for last in 0..m {
            let cur = dp[full_base + last];
            if cur == 0 {
                continue;
            }
            let u = last + 1;
            let close = rails[u][0];
            if close < min_r || (require_direct && !direct[u][0]) {
                continue;
            }
            let total = cur as usize + close;
            if total > best_total {
                best_total = total;
                best_last = Some(last);
            }
        }

        let last = best_last?;
        // Preserve listed order when it matches the optimal score in this tier.
        if listed_total.is_some_and(|t| t >= best_total) {
            return Some((best_total, (0..world).collect()));
        }

        let mut cycle = vec![0usize; world];
        let mut mask = full_mask;
        let mut cur_last = last;
        for pos in (1..world).rev() {
            cycle[pos] = cur_last + 1;
            let prev = parent[mask * m + cur_last] as usize;
            mask &= !(1usize << cur_last);
            if prev == 0 {
                break;
            }
            cur_last = prev - 1;
        }
        Some((best_total, cycle))
    };

    let direct_tiers: &[bool] = if any_direct { &[true, false] } else { &[false] };
    for min_r in (serving_rails..=max_edge_rails).rev() {
        for &require_direct in direct_tiers {
            if let Some((_, cycle)) = solve_tier(require_direct, min_r) {
                return Some(cycle);
            }
        }
    }
    None
}

/// Analyze a cluster's RoCE fabric records using `roce_fabric::plan_routes` (mesh) or
/// `roce_fabric::plan_shape_routes` (ring/chain), report endpoints sharing no subnet with any
/// peer, and (when `shape == Shape::Ring`) propose a ring order if reordering enables or improves
/// a physical ring.
pub fn analyze_fabric(
    nodes: &[String],
    records: &[Vec<u8>],
    shape: Shape,
    switch_only: bool,
) -> Result<FabricPlan, Failure> {
    let world = nodes.len();
    if !(2..=16).contains(&world) || records.len() != world {
        return Err(
            "fabric check requires 2..=16 cluster nodes with matching fabric records".into(),
        );
    }
    let decoded: Vec<Vec<Endpoint>> = records
        .iter()
        .enumerate()
        .map(|(i, record)| {
            roce_fabric::decode(record)
                .map_err(|e| Failure::from(format!("{}: invalid fabric endpoints: {e}", nodes[i])))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let links = Links::from_switch_only(switch_only);
    let breadths = subnet_breadths(&decoded);
    let mut unlinked = Vec::new();
    for (idx, eps) in decoded.iter().enumerate() {
        for ep in eps {
            match ep.ipv4 {
                Some((ip, prefix)) => {
                    let net = (
                        u32::from(ip) & roce_fabric::ipv4_subnet_mask(prefix),
                        prefix,
                    );
                    if breadths.get(&net).copied().unwrap_or(0) < 2 {
                        unlinked.push(UnlinkedEndpoint {
                            node: nodes[idx].clone(),
                            device: ep.name.clone(),
                            address: format!("{ip}/{prefix}"),
                        });
                    }
                }
                None => {
                    unlinked.push(UnlinkedEndpoint {
                        node: nodes[idx].clone(),
                        device: ep.name.clone(),
                        address: "-".to_owned(),
                    });
                }
            }
        }
    }

    let listed: Vec<usize> = (0..world).collect();
    let rails = roce_fabric::serving_rails(&decoded);
    let plan_order = |permutation: &[usize]| {
        let ordered_eps: Vec<Vec<Endpoint>> =
            permutation.iter().map(|&i| decoded[i].clone()).collect();
        let uniform = (0..world)
            .map(|rank| {
                roce_fabric::plan_shape_routes_with_transit(&ordered_eps, rank, rails, shape, links)
            })
            .collect::<Result<Vec<_>, _>>();
        (ordered_eps, uniform)
    };
    let ((permutation, proposed_order), (ordered_eps, uniform)) =
        if matches!(shape, Shape::Ring | Shape::HairpinRing) {
            if let Some(proposal) = propose_ring_order(&decoded, links, rails) {
                let changed = proposal != listed;
                let proposed =
                    changed.then(|| proposal.iter().map(|&i| nodes[i].clone()).collect());
                let proposal_plan = plan_order(&proposal);
                if changed && proposal_plan.1.is_err() {
                    let listed_plan = plan_order(&listed);
                    if listed_plan.1.is_ok() {
                        ((listed, None), listed_plan)
                    } else {
                        ((proposal, proposed), proposal_plan)
                    }
                } else {
                    ((proposal, proposed), proposal_plan)
                }
            } else {
                let listed_plan = plan_order(&listed);
                ((listed, None), listed_plan)
            }
        } else {
            let listed_plan = plan_order(&listed);
            ((listed, None), listed_plan)
        };

    let order: Vec<String> = permutation.iter().map(|&i| nodes[i].clone()).collect();
    let mut planned = Vec::new();
    let mut missing = Vec::new();

    let push_route = |from_rank: usize,
                      to_rank: usize,
                      local: u32,
                      remote: u32,
                      planned: &mut Vec<PlannedRail>,
                      missing: &mut Vec<MissingLink>| {
        let local_ep = &ordered_eps[from_rank][local as usize];
        let remote_ep = &ordered_eps[to_rank][remote as usize];
        match (local_ep.ipv4, remote_ep.ipv4) {
            (Some((local_ip, _)), Some((remote_ip, _))) => {
                planned.push(PlannedRail {
                    from_rank,
                    to_rank,
                    from_node: order[from_rank].clone(),
                    to_node: order[to_rank].clone(),
                    local_device: local_ep.name.clone(),
                    local_ip,
                    remote_device: remote_ep.name.clone(),
                    remote_ip,
                });
            }
            (local_ip, remote_ip) => {
                let reason = match (local_ip, remote_ip) {
                    (None, None) => format!(
                        "planned rail {} -> {} has no IPv4 GID on either endpoint and cannot be TCP-probed",
                        local_ep.name, remote_ep.name
                    ),
                    (None, Some(_)) => format!(
                        "planned rail {} -> {} lacks an IPv4 GID on local endpoint {} and cannot be TCP-probed",
                        local_ep.name, remote_ep.name, local_ep.name
                    ),
                    (Some(_), None) => format!(
                        "planned rail {} -> {} lacks an IPv4 GID on remote endpoint {} and cannot be TCP-probed",
                        local_ep.name, remote_ep.name, remote_ep.name
                    ),
                    (Some(_), Some(_)) => unreachable!(),
                };
                missing.push(MissingLink {
                    from_rank,
                    to_rank,
                    from_node: order[from_rank].clone(),
                    to_node: order[to_rank].clone(),
                    reason,
                });
            }
        }
    };

    if let Ok(all_routes) = &uniform {
        for (from_rank, (routes, transit)) in all_routes.iter().enumerate() {
            for to_rank in 0..world {
                // NIC transit forwards RoCEv2, not TCP. Its physical hops have direct probes.
                if from_rank == to_rank || transit[to_rank] {
                    continue;
                }
                for &(local, remote) in &routes[to_rank] {
                    push_route(
                        from_rank,
                        to_rank,
                        local,
                        remote,
                        &mut planned,
                        &mut missing,
                    );
                }
            }
        }
    } else {
        // Fall back to pair-by-pair diagnostics so every reachable rail and every missing link is
        // surfaced without treating the partial plan as admissible.
        for from_rank in 0..world {
            for to_rank in 0..world {
                if from_rank == to_rank || !shape.linked(from_rank, to_rank, world) {
                    continue;
                }
                let best = (1..=MAX_RAILS).rev().find_map(|rails| {
                    roce_fabric::plan_link(&ordered_eps, from_rank, to_rank, rails, links).ok()
                });
                match best {
                    Some(routes) => {
                        for (local, remote) in routes {
                            push_route(
                                from_rank,
                                to_rank,
                                local,
                                remote,
                                &mut planned,
                                &mut missing,
                            );
                        }
                    }
                    None => {
                        let reason =
                            roce_fabric::plan_link(&ordered_eps, from_rank, to_rank, 1, links)
                                .err()
                                .map(|e| e.to_string())
                                .unwrap_or_else(|| "no shared subnet".to_owned());
                        missing.push(MissingLink {
                            from_rank,
                            to_rank,
                            from_node: order[from_rank].clone(),
                            to_node: order[to_rank].clone(),
                            reason,
                        });
                    }
                }
            }
        }
    }

    Ok(FabricPlan {
        shape,
        order,
        permutation,
        proposed_order,
        route_error: uniform.err().map(|e| e.to_string()),
        unlinked,
        planned,
        missing,
    })
}

fn probe_mac(
    token: &[u8],
    kind: &str,
    from_rank: u32,
    to_rank: u32,
    remote_ip: &str,
    nonce: &[u8; 16],
) -> [u8; 32] {
    let mut msg = Vec::with_capacity(64);
    msg.extend_from_slice(kind.as_bytes());
    msg.push(b':');
    msg.extend_from_slice(&from_rank.to_le_bytes());
    msg.extend_from_slice(&to_rank.to_le_bytes());
    msg.extend_from_slice(remote_ip.as_bytes());
    msg.push(b':');
    msg.extend_from_slice(nonce);
    hmac_sha256(token, &msg)
}

/// Bind short-lived authenticated probe listeners on each requested IPv4 address. Each incoming
/// probe carries a fresh 16-byte nonce, directed `(from_rank, to_rank)` tags, and an HMAC under
/// `token`; the listener replies with a fresh directed ACK bound to the same nonce.
pub fn spawn_probe_listeners<H>(
    listeners: &[(String, usize)],
    token: &[u8],
    timeout: Option<Duration>,
    mut holds: Vec<H>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<BTreeMap<String, u16>, Failure>
where
    H: Send + 'static,
{
    let mut unique_listeners: Vec<(String, usize)> = Vec::new();
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for (ip_str, expected) in listeners {
        if *expected == 0 || *expected > MAX_FABRIC_CHECK_ITEMS {
            return Err(format!(
                "FABRIC_CHECK expected connection count for {ip_str:?} must be between 1 and {MAX_FABRIC_CHECK_ITEMS}, got {expected}"
            )
            .into());
        }
        if let Some(&prev) = seen.get(ip_str.as_str()) {
            if prev != *expected {
                return Err(format!(
                    "FABRIC_CHECK conflicting expected connection counts for {ip_str:?} ({prev} vs {expected})"
                )
                .into());
            }
            continue;
        }
        seen.insert(ip_str.as_str(), *expected);
        unique_listeners.push((ip_str.clone(), *expected));
    }
    if unique_listeners.len() > MAX_FABRIC_CHECK_ITEMS {
        return Err(format!(
            "FABRIC_CHECK requested {} listen IPs (limit {MAX_FABRIC_CHECK_ITEMS})",
            unique_listeners.len()
        )
        .into());
    }
    if holds.len() < unique_listeners.len() {
        return Err("internal error: insufficient listener guard slots".into());
    }
    // Bind every listener before spawning any background threads so partial bind errors never
    // leak active threads or hold exclusive admission guards.
    let mut bound = Vec::with_capacity(unique_listeners.len());
    let mut ports = BTreeMap::new();
    for (ip_str, expected) in &unique_listeners {
        let ip: Ipv4Addr = ip_str
            .parse()
            .map_err(|_| format!("invalid probe listen IP {ip_str:?}"))?;
        let listener = TcpListener::bind(SocketAddrV4::new(ip, 0))
            .map_err(|e| format!("cannot bind fabric probe listener on {ip}: {e}"))?;
        let port = listener.local_addr()?.port();
        ports.insert(ip_str.clone(), port);
        bound.push((ip_str.clone(), *expected, listener));
    }

    for (ip_tag, expected, listener) in bound {
        let effective_timeout = timeout
            .map(|d| d.clamp(Duration::from_secs(1), PROBE_LISTENER_MAX_TIMEOUT))
            .unwrap_or_else(|| probe_listener_timeout(expected));
        let token = token.to_vec();
        let thread_hold = holds.pop().expect("checked holds length");
        let thread_cancel = std::sync::Arc::clone(&cancel);
        std::thread::Builder::new()
            .name(format!("fabric-probe-{ip_tag}"))
            .spawn(move || {
                use std::os::unix::io::AsRawFd;

                let _hold = thread_hold;
                let _ = listener.set_nonblocking(true);
                let listener_fd = listener.as_raw_fd();
                let deadline = Instant::now() + effective_timeout;
                let mut served = 0usize;
                while served < expected
                    && !thread_cancel.load(std::sync::atomic::Ordering::Acquire)
                    && Instant::now() < deadline
                {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let timeout_ms = remaining
                        .min(Duration::from_millis(100))
                        .as_millis()
                        .clamp(1, i32::MAX as u128) as i32;
                    let mut poll_fd = libc::pollfd {
                        fd: listener_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: `poll_fd` points to one initialized pollfd and listener_fd remains open.
                    let ready = unsafe { libc::poll(&mut poll_fd, 1, timeout_ms) };
                    if ready < 0 {
                        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                        {
                            continue;
                        }
                        break;
                    }
                    if ready == 0 {
                        continue;
                    }
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            if stream.set_nonblocking(false).is_err() {
                                break;
                            }
                            let conn_deadline =
                                deadline.min(Instant::now() + Duration::from_secs(2));
                            if conn_deadline <= Instant::now() {
                                break;
                            }
                            // Wire format: [nonce: 16][from_rank: u32 LE][to_rank: u32 LE][mac: 32] = 56 bytes.
                            let mut frame = [0u8; 56];
                            if read_exact_until(&mut stream, &mut frame, conn_deadline).is_ok() {
                                let nonce: [u8; 16] = frame[0..16].try_into().unwrap();
                                let from_rank =
                                    u32::from_le_bytes(frame[16..20].try_into().unwrap());
                                let to_rank = u32::from_le_bytes(frame[20..24].try_into().unwrap());
                                let mac = &frame[24..56];
                                let expected_mac =
                                    probe_mac(&token, "probe", from_rank, to_rank, &ip_tag, &nonce);
                                if constant_time_equal(mac, &expected_mac) {
                                    let ack = probe_mac(
                                        &token, "ack", from_rank, to_rank, &ip_tag, &nonce,
                                    );
                                    let _ = write_all_until(&mut stream, &ack, conn_deadline);
                                    let _ = stream.flush();
                                    served += 1;
                                }
                            }
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                            ) => {}
                        Err(_) => break,
                    }
                }
                drop(thread_cancel);
                drop(_hold);
            })
            .map_err(|e| format!("cannot spawn fabric probe listener thread: {e}"))?;
    }
    Ok(ports)
}

/// Exercise each planned outgoing rail by binding its local IPv4 address, connecting to the peer's
/// probe listener, exchanging a fresh directed HMAC challenge/ack, and measuring round-trip time.
pub fn run_rail_probes(targets: &[RailProbeTarget], token: &[u8]) -> Vec<RailProbeOutcome> {
    run_rail_probes_with_timeouts(targets, token, PROBE_CONNECT_TIMEOUT, PROBE_EXCHANGE_TIMEOUT)
}

fn run_rail_probes_with_timeouts(
    targets: &[RailProbeTarget],
    token: &[u8],
    connect_timeout: Duration,
    exchange_timeout: Duration,
) -> Vec<RailProbeOutcome> {
    if targets.is_empty() {
        return Vec::new();
    }
    let worker_count = targets.len().min(PROBE_CONCURRENCY);
    let next_index = std::sync::atomic::AtomicUsize::new(0);
    let mut indexed: Vec<(usize, RailProbeOutcome)> = std::thread::scope(|scope| {
        let next_ref = &next_index;
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(target) = targets.get(idx) else {
                            break;
                        };
                        let outcome = match probe_one_rail(
                            target,
                            token,
                            connect_timeout,
                            exchange_timeout,
                        ) {
                            Ok(latency_us) => RailProbeOutcome {
                                from_rank: target.from_rank,
                                to_rank: target.to_rank,
                                from_node: target.from_node.clone(),
                                to_node: target.to_node.clone(),
                                local_device: target.local_device.clone(),
                                local_ip: target.local_ip.clone(),
                                remote_device: target.remote_device.clone(),
                                remote_ip: target.remote_ip.clone(),
                                ok: true,
                                latency_us: Some(latency_us),
                                error: None,
                            },
                            Err(error) => RailProbeOutcome {
                                from_rank: target.from_rank,
                                to_rank: target.to_rank,
                                from_node: target.from_node.clone(),
                                to_node: target.to_node.clone(),
                                local_device: target.local_device.clone(),
                                local_ip: target.local_ip.clone(),
                                remote_device: target.remote_device.clone(),
                                remote_ip: target.remote_ip.clone(),
                                ok: false,
                                latency_us: None,
                                error: Some(error.to_string()),
                            },
                        };
                        local.push((idx, outcome));
                    }
                    local
                })
            })
            .collect();
        let mut combined = Vec::with_capacity(targets.len());
        for handle in handles {
            match handle.join() {
                Ok(mut part) => combined.append(&mut part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        combined
    });
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, outcome)| outcome).collect()
}

fn probe_one_rail(
    target: &RailProbeTarget,
    token: &[u8],
    connect_timeout: Duration,
    exchange_timeout: Duration,
) -> Result<u64, Failure> {
    let local_ip: Ipv4Addr = target
        .local_ip
        .parse()
        .map_err(|_| format!("invalid local rail IP {:?}", target.local_ip))?;
    let remote_ip: Ipv4Addr = target
        .remote_ip
        .parse()
        .map_err(|_| format!("invalid remote rail IP {:?}", target.remote_ip))?;
    let from_rank = u32::try_from(target.from_rank).map_err(|_| "invalid from_rank")?;
    let to_rank = u32::try_from(target.to_rank).map_err(|_| "invalid to_rank")?;
    let nonce_vec = random(16)?;
    let nonce: [u8; 16] = nonce_vec.try_into().unwrap();
    let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
    socket.bind(&SocketAddr::V4(SocketAddrV4::new(local_ip, 0)).into())?;
    socket.connect_timeout(
        &SocketAddr::V4(SocketAddrV4::new(remote_ip, target.remote_port)).into(),
        connect_timeout,
    )?;
    let mut stream: TcpStream = socket.into();
    let mac = probe_mac(
        token,
        "probe",
        from_rank,
        to_rank,
        &target.remote_ip,
        &nonce,
    );
    let mut frame = [0u8; 56];
    frame[0..16].copy_from_slice(&nonce);
    frame[16..20].copy_from_slice(&from_rank.to_le_bytes());
    frame[20..24].copy_from_slice(&to_rank.to_le_bytes());
    frame[24..56].copy_from_slice(&mac);
    let start = Instant::now();
    let exchange_deadline = start + exchange_timeout;
    write_all_until(&mut stream, &frame, exchange_deadline)?;
    stream.flush()?;
    let mut ack = [0u8; 32];
    read_exact_until(&mut stream, &mut ack, exchange_deadline)?;
    let elapsed_us = start.elapsed().as_micros() as u64;
    let expected_ack = probe_mac(token, "ack", from_rank, to_rank, &target.remote_ip, &nonce);
    if !constant_time_equal(&ack, &expected_ack) {
        return Err("peer rail probe authentication failed".into());
    }
    Ok(elapsed_us)
}

fn read_exact_until(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
) -> std::io::Result<()> {
    let mut read = 0;
    while read < buf.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "probe read deadline exceeded",
            ));
        }
        stream.set_read_timeout(Some(remaining))?;
        match stream.read(&mut buf[read..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "probe peer closed connection",
                ));
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_all_until(stream: &mut TcpStream, buf: &[u8], deadline: Instant) -> std::io::Result<()> {
    let mut written = 0;
    while written < buf.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "probe write deadline exceeded",
            ));
        }
        stream.set_write_timeout(Some(remaining))?;
        match stream.write(&buf[written..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "probe ack write returned zero bytes",
                ));
            }
            Ok(n) => written += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Verify that `outcomes` matches every planned directed rail 1-to-1 with `ok == true`, and
/// contains no unmatched failed or unexpected extra outcomes.
pub fn verify_probe_completeness(
    planned: &[PlannedRail],
    outcomes: &[RailProbeOutcome],
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut used = vec![false; outcomes.len()];
    for rail in planned {
        let local_ip = rail.local_ip.to_string();
        let remote_ip = rail.remote_ip.to_string();
        let matched_idx = outcomes.iter().enumerate().position(|(idx, o)| {
            !used[idx]
                && o.from_rank == rail.from_rank
                && o.to_rank == rail.to_rank
                && o.local_device == rail.local_device
                && o.local_ip == local_ip
                && o.remote_device == rail.remote_device
                && o.remote_ip == remote_ip
        });
        match matched_idx {
            Some(idx) => {
                used[idx] = true;
                let o = &outcomes[idx];
                if !o.ok {
                    failures.push(format!(
                        "r{} {} -> r{} {} ({} {} -> {} {}): {}",
                        rail.from_rank,
                        rail.from_node,
                        rail.to_rank,
                        rail.to_node,
                        rail.local_device,
                        rail.local_ip,
                        rail.remote_device,
                        rail.remote_ip,
                        o.error.as_deref().unwrap_or("probe failed")
                    ));
                }
            }
            None => failures.push(format!(
                "r{} {} -> r{} {} ({} {} -> {} {}): missing probe outcome",
                rail.from_rank,
                rail.from_node,
                rail.to_rank,
                rail.to_node,
                rail.local_device,
                rail.local_ip,
                rail.remote_device,
                rail.remote_ip
            )),
        }
    }
    for (idx, o) in outcomes.iter().enumerate() {
        if !used[idx] {
            failures.push(format!(
                "r{} {} -> r{} {} ({} {} -> {} {}): unexpected extra probe outcome ({})",
                o.from_rank,
                o.from_node,
                o.to_rank,
                o.to_node,
                o.local_device,
                o.local_ip,
                o.remote_device,
                o.remote_ip,
                if o.ok {
                    "duplicate ok"
                } else {
                    o.error.as_deref().unwrap_or("probe failed")
                }
            ));
        }
    }
    failures
}

// ---- agent-managed preparation -----------------------------------------------------------------

/// Private temporary file (`0o600`) storing 64 hex chars + newline encoding a 32-byte ephemeral
/// preparation token. Ownership is established immediately after exclusive creation so write/sync
/// errors also unlink the file on drop.
pub struct EphemeralTokenFile {
    path: PathBuf,
}

impl EphemeralTokenFile {
    pub fn create(parent_dir: &Path, token: &[u8]) -> Result<Self, Failure> {
        if token.len() != 32 {
            return Err(format!(
                "preparation checkpoint token must be 32 bytes, got {}",
                token.len()
            )
            .into());
        }
        fs::create_dir_all(parent_dir)?;
        fs::set_permissions(parent_dir, fs::Permissions::from_mode(0o700))?;
        let suffix = hex(&random(16)?);
        let path = parent_dir.join(format!("prepare-token-{suffix}.key"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(&path)?;
        // Establish RAII unlink ownership immediately after creation so write/sync failures never
        // leave a secret file behind.
        let guard = Self { path };
        file.write_all(format!("{}\n", hex(token)).as_bytes())?;
        file.sync_all()?;
        if let Ok(dir) = fs::File::open(parent_dir) {
            let _ = dir.sync_all();
        }
        Ok(guard)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EphemeralTokenFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Format a host (IPv4, IPv6, bracketed IPv6, or hostname) and port as a rendezvous endpoint.
pub fn format_rendezvous(host: &str, port: u16) -> String {
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    match trimmed.parse::<std::net::IpAddr>() {
        Ok(ip) => std::net::SocketAddr::new(ip, port).to_string(),
        Err(_) => format!("{host}:{port}"),
    }
}

/// Reject flags in raw `export_options` that `flare orbit prepare` owns exclusively (including
/// Python `argparse` long-option prefixes/abbreviations). When `gpu` is specified, `--gpus` is
/// also reserved so Orbit's selected GPU cannot be silently overridden.
pub fn validate_prepare_export_options(
    options: &[String],
    gpu: Option<u32>,
) -> Result<(), Failure> {
    const RESERVED_LONG: &[&str] = &["checkpoint-token-file", "ranks", "rendezvous", "rank"];
    for arg in options {
        if arg == "--" {
            return Err(
                "export options must not contain `--` separator after agent-managed flags".into(),
            );
        }
        let flag = arg.split('=').next().unwrap_or(arg);
        if let Some(long) = flag.strip_prefix("--")
            && !long.is_empty()
        {
            for &reserved in RESERVED_LONG {
                if long == reserved || (long.len() >= 2 && reserved.starts_with(long)) {
                    return Err(format!(
                        "export option {flag:?} conflicts with agent-managed --{reserved} and must not be passed manually"
                    )
                    .into());
                }
            }
            if gpu.is_some() && (long == "gpus" || long == "gpu" || "gpus".starts_with(long)) {
                return Err(format!(
                    "export option {flag:?} conflicts with --gpu {gpu:?}; specify only one"
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Build the exact `ignition` command-line arguments for one preparation rank.
pub fn build_prepare_command_args(
    rank: usize,
    world: usize,
    recipe: &str,
    rendezvous: Option<&str>,
    gpu: Option<u32>,
    token_file: &Path,
    export_options: &[String],
) -> Result<Vec<String>, Failure> {
    if world == 0 || world > 16 || rank >= world {
        return Err(format!("invalid preparation rank {rank} for world {world}").into());
    }
    validate_prepare_export_options(export_options, gpu)?;
    let token_str = token_file
        .to_str()
        .ok_or("temporary checkpoint token path is not valid UTF-8")?
        .to_owned();
    let mut args = Vec::new();
    if rank == 0 {
        if recipe.trim().is_empty() || recipe.starts_with('-') {
            return Err(format!("invalid preparation recipe {recipe:?}").into());
        }
        args.push("export".to_owned());
        args.push(recipe.to_owned());
        if world > 1 {
            let rv = rendezvous.ok_or("multi-node preparation requires a rendezvous address")?;
            args.push("--ranks".to_owned());
            args.push(world.to_string());
            args.push("--rendezvous".to_owned());
            args.push(rv.to_owned());
        }
        args.push("--checkpoint-token-file".to_owned());
        args.push(token_str);
        if let Some(gpu) = gpu {
            args.push("--gpus".to_owned());
            args.push(gpu.to_string());
        }
        args.extend(export_options.iter().cloned());
    } else {
        let rv = rendezvous.ok_or("peer preparation rank requires a rendezvous address")?;
        args.push("join".to_owned());
        args.push(rv.to_owned());
        args.push("--rank".to_owned());
        args.push(rank.to_string());
        args.push("--ranks".to_owned());
        args.push(world.to_string());
        args.push("--checkpoint-token-file".to_owned());
        args.push(token_str);
        if let Some(gpu) = gpu {
            args.push("--gpu".to_owned());
            args.push(gpu.to_string());
        }
    }
    Ok(args)
}

/// Verify that every node in a preparation cluster reported the same non-empty source identity.
pub fn check_source_identities(identities: &[(String, String)]) -> Result<String, Failure> {
    let Some((first_node, first_id)) = identities.first() else {
        return Err("no cluster nodes reported a preparation source identity".into());
    };
    let first_trimmed = first_id.trim();
    if first_trimmed.is_empty() {
        return Err(format!("{first_node}: reported an empty source identity").into());
    }
    let mut mismatches = Vec::new();
    for (node, id) in identities {
        let trimmed = id.trim();
        if trimmed.is_empty() || trimmed != first_trimmed {
            let shown = if trimmed.is_empty() {
                "<empty>".to_owned()
            } else {
                sanitize_terminal(trimmed)
            };
            mismatches.push(format!("{node}={shown}"));
        }
    }
    if !mismatches.is_empty() {
        let shown_first = sanitize_terminal(first_trimmed);
        return Err(format!(
            "preparation source identity mismatch across cluster (rank 0 {first_node}={shown_first}; differs on: {})",
            mismatches.join(", ")
        )
        .into());
    }
    Ok(first_trimmed.to_owned())
}

// ---- reconciliation (`flare orbit apply`) ------------------------------------------------------

/// Aggregated running group observed across the orbit's agents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningGroup {
    pub id: String,
    pub name: String,
    /// Present only when every observed member reported the same non-empty `spec_digest`.
    pub spec_digest: Option<String>,
    /// Controller public key hex that signed the RUN grant, when reported by the agent.
    pub owner: Option<String>,
    /// True if any observed member reported a `spec_digest` (marking the group as orbit-managed).
    pub managed: bool,
    /// True if observed members disagreed on `spec_digest`.
    pub digest_conflict: bool,
    /// True if observed members disagreed on grant signer `owner`.
    pub owner_conflict: bool,
    /// Expected total rank count recorded at launch, when reported by agents.
    pub world_size: Option<usize>,
    /// `(rank, node, gpu_uuids)` sorted by rank.
    pub members: Vec<(usize, Node, Vec<String>)>,
}

/// Why a running group is scheduled to be stopped during reconciliation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReason {
    Removed,
    Changed(String),
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Removed => write!(f, "removed from orbit file"),
            Self::Changed(detail) => write!(f, "definition changed ({detail})"),
        }
    }
}

/// Pure reconciliation plan produced by comparing saved `[[group]]` definitions against live
/// agent `STATUS` reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconcilePlan {
    pub keep: Vec<String>,
    /// Running ad-hoc / unmanaged groups preserved untouched (no `spec_digest` and not in
    /// `orbit.toml`).
    pub unmanaged: Vec<String>,
    /// Unmanaged ad-hoc groups whose name collides with a saved `[[group]]`; never stopped
    /// automatically by `apply`.
    pub conflicts: Vec<(RunningGroup, String)>,
    pub stop: Vec<(RunningGroup, StopReason)>,
    pub start: Vec<GroupSpec>,
}

/// Collect running groups from every node's `STATUS` report, verifying digest consistency across
/// all members of each group.
pub fn collect_running_groups(nodes: &[Node], statuses: &[NodeStatus]) -> Vec<RunningGroup> {
    let mut by_id: BTreeMap<String, RunningGroup> = BTreeMap::new();
    for (node, status) in nodes.iter().zip(statuses) {
        for group in status.running() {
            let entry = by_id
                .entry(group.id.clone())
                .or_insert_with(|| RunningGroup {
                    id: group.id.clone(),
                    name: group.name.clone(),
                    spec_digest: group.spec_digest.clone(),
                    owner: group.owner.clone(),
                    managed: group.spec_digest.is_some(),
                    digest_conflict: false,
                    owner_conflict: false,
                    world_size: group.world_size,
                    members: Vec::new(),
                });
            if group.spec_digest.is_some() {
                entry.managed = true;
            }
            if entry.members.is_empty() {
                entry.spec_digest = group.spec_digest.clone();
                entry.owner = group.owner.clone();
            } else {
                if entry.spec_digest != group.spec_digest {
                    entry.digest_conflict = true;
                    entry.spec_digest = None;
                }
                if entry.owner != group.owner {
                    entry.owner_conflict = true;
                }
            }
            if entry.world_size.is_none() {
                entry.world_size = group.world_size;
            } else if group.world_size.is_some() && entry.world_size != group.world_size {
                entry.digest_conflict = true;
            }
            entry
                .members
                .push((group.rank, node.clone(), group.gpus.clone()));
        }
    }
    for group in by_id.values_mut() {
        group
            .members
            .sort_by(|a, b| a.0.cmp(&b.0).then(a.1.name.cmp(&b.1.name)));
    }
    by_id.into_values().collect()
}

fn check_running_matches_spec(
    running: &RunningGroup,
    spec: &GroupSpec,
    nodes: &[Node],
    statuses: &[NodeStatus],
) -> Result<(), String> {
    if running.digest_conflict {
        return Err("running ranks disagree on specification digest or world size".to_owned());
    }
    let desired_digest = spec.digest();
    match running.spec_digest.as_deref() {
        Some(actual) if actual == desired_digest => {}
        Some(_) => return Err("saved configuration differs from running launch".to_owned()),
        None => return Err("running launch has no saved specification digest".to_owned()),
    }
    // Verify ranks form a complete contiguous 0..world set with no missing tail rank or duplicate.
    if let Some(expected_world) = running.world_size
        && running.members.len() != expected_world
    {
        return Err(format!(
            "incomplete rank set ({} of {expected_world} ranks running)",
            running.members.len()
        ));
    }
    for (expected_rank, (actual_rank, _, _)) in running.members.iter().enumerate() {
        if *actual_rank != expected_rank {
            return Err(format!(
                "missing or duplicate rank (expected {expected_rank}, saw {actual_rank})"
            ));
        }
    }
    // Verify node constraint when the saved group pins candidate nodes (allowing multiple
    // ranks placed on the same pinned node while preserving non-decreasing node order).
    if !spec.nodes.is_empty() {
        let mut cursor = 0usize;
        for (_, node, _) in &running.members {
            let Some(pos) = spec.nodes[cursor..].iter().position(|n| n == &node.name) else {
                return Err(format!(
                    "node {} does not match pinned node order",
                    node.name
                ));
            };
            cursor += pos;
        }
    }
    // Verify GPU index constraint when pinned.
    if !spec.gpus.is_empty() {
        for (_, node, gpu_uuids) in &running.members {
            let Some(node_idx) = nodes.iter().position(|n| n.name == node.name) else {
                return Err(format!("node {} is absent from orbit", node.name));
            };
            let expected_uuids: Vec<String> = spec
                .gpus
                .iter()
                .filter_map(|&idx| {
                    statuses[node_idx]
                        .gpus
                        .iter()
                        .find(|g| g.index == idx)
                        .map(|g| g.uuid.clone())
                })
                .collect();
            if expected_uuids.len() != spec.gpus.len()
                || gpu_uuids.is_empty()
                || !gpu_uuids.iter().all(|u| expected_uuids.contains(u))
            {
                return Err(format!("GPUs on {} differ from pinned indices", node.name));
            }
        }
    }
    Ok(())
}

/// Compare desired saved groups against currently running groups.
/// - Groups matching a saved `[[group]]` with matching digest, complete rank set, and matching
///   constraints are kept untouched.
/// - Managed groups (carrying `spec_digest`) whose saved definition was removed are stopped.
/// - Unmanaged ad-hoc groups (no `spec_digest` and not named in `desired`) are preserved
///   untouched rather than destructively stopped.
/// - Saved groups that changed or are not running are scheduled to stop (if running) and start.
pub fn build_reconcile_plan(
    desired: &[GroupSpec],
    nodes: &[Node],
    statuses: &[NodeStatus],
    controller_public_key: &str,
) -> ReconcilePlan {
    let running = collect_running_groups(nodes, statuses);
    let desired_by_name: BTreeMap<&str, &GroupSpec> =
        desired.iter().map(|g| (g.name.as_str(), g)).collect();

    let mut keep = Vec::new();
    let mut unmanaged = Vec::new();
    let mut conflicts = Vec::new();
    let mut kept_names = BTreeSet::new();
    let mut stop = Vec::new();

    for group in running {
        let owned_by_controller = group.managed
            && !group.owner_conflict
            && group.owner.as_deref() == Some(controller_public_key);
        match desired_by_name.get(group.name.as_str()) {
            None => {
                if owned_by_controller {
                    stop.push((group, StopReason::Removed));
                } else if group.owner_conflict {
                    conflicts.push((
                        group,
                        "running group reports conflicting owners across ranks; stop it manually"
                            .to_owned(),
                    ));
                } else {
                    unmanaged.push(group.name);
                }
            }
            Some(spec) => {
                if !owned_by_controller {
                    let reason = if group.managed {
                        "managed group owned by another controller shares name with saved [[group]]; stop or rename it manually"
                    } else {
                        "unmanaged ad-hoc group shares name with saved [[group]]; stop or rename it manually"
                    };
                    conflicts.push((group, reason.to_owned()));
                    continue;
                }
                if kept_names.contains(&group.name) {
                    stop.push((
                        group,
                        StopReason::Changed("duplicate running instance".to_owned()),
                    ));
                    continue;
                }
                match check_running_matches_spec(&group, spec, nodes, statuses) {
                    Ok(()) => {
                        kept_names.insert(group.name.clone());
                        keep.push(group.name);
                    }
                    Err(reason) => stop.push((group, StopReason::Changed(reason))),
                }
            }
        }
    }

    let conflict_names: BTreeSet<&str> = conflicts.iter().map(|(g, _)| g.name.as_str()).collect();
    let start: Vec<GroupSpec> = desired
        .iter()
        .filter(|spec| {
            !kept_names.contains(&spec.name) && !conflict_names.contains(spec.name.as_str())
        })
        .cloned()
        .collect();

    ReconcilePlan {
        keep,
        unmanaged,
        conflicts,
        stop,
        start,
    }
}

/// Produce conservative post-stop `NodeStatus` snapshots with stopped groups removed and their
/// held GPU locks released. Credits ONLY the attributable `rank_bytes` reported by stopped groups
/// (never assuming `memory_free = memory_total`, which would ignore unrelated external GPU users).
pub fn simulate_post_stop_statuses(
    statuses: &[NodeStatus],
    stop_ids: &BTreeSet<String>,
) -> Vec<NodeStatus> {
    statuses
        .iter()
        .map(|status| {
            let mut freed_by_gpu: BTreeMap<String, u64> = BTreeMap::new();
            for group in &status.groups {
                // Only credit `rank_bytes` when the rank holds exactly one GPU, where total rank
                // bytes are a demonstrable per-device lower bound. Multi-GPU ranks with unknown
                // per-device splits receive no speculative credit so dry-run stays conservative.
                if group.running
                    && stop_ids.contains(&group.id)
                    && group.gpus.len() == 1
                    && let Some(bytes) = group.rank_bytes
                {
                    *freed_by_gpu.entry(group.gpus[0].clone()).or_insert(0) += bytes;
                }
            }
            let mut next = status.clone();
            next.groups.retain(|g| !stop_ids.contains(&g.id));
            if next
                .group
                .as_ref()
                .is_some_and(|g| stop_ids.contains(&g.id))
            {
                next.group = next.groups.last().cloned();
            }
            let mut freed_integrated_host: u64 = 0;
            for gpu in &mut next.gpus {
                if gpu.group.as_deref().is_some_and(|id| stop_ids.contains(id)) {
                    gpu.group = None;
                    if let Some(&freed) = freed_by_gpu.get(&gpu.uuid) {
                        gpu.memory_free =
                            gpu.memory_free.saturating_add(freed).min(gpu.memory_total);
                        if gpu.is_integrated() {
                            freed_integrated_host = freed_integrated_host.saturating_add(freed);
                        }
                    }
                }
            }
            if freed_integrated_host > 0
                && let Some(free_ram) = next.host_memory_free.as_mut()
            {
                let updated = free_ram.saturating_add(freed_integrated_host);
                *free_ram = next
                    .host_memory_total
                    .map_or(updated, |total| updated.min(total));
            }
            next
        })
        .collect()
}

/// Reserve GPUs and shared host RAM allocated by a dry-run planned start so subsequent groups in
/// the same `apply` plan cannot double-book either the same GPU or shared host memory.
pub fn simulate_reserve_placement(
    statuses: &mut [NodeStatus],
    group_id: &str,
    group_name: &str,
    placements: &[Placement],
    host_bytes_per_placement: &[u64],
) {
    let world_size = Some(placements.len());
    for (idx, member) in placements.iter().enumerate() {
        if let Some(status) = statuses.get_mut(member.node) {
            status.groups.push(GroupStatus {
                id: group_id.to_owned(),
                name: group_name.to_owned(),
                rank: member.rank,
                gpus: member.gpus.clone(),
                running: true,
                sleeping: false,
                sleep_level: None,
                exit: None,
                uptime_seconds: 0,
                spec_digest: None,
                owner: None,
                world_size,
                rank_bytes: None,
            });
            let mut integrated_member = false;
            for gpu in &mut status.gpus {
                if member.gpus.contains(&gpu.uuid) {
                    gpu.group = Some(group_id.to_owned());
                    if gpu.is_integrated() {
                        integrated_member = true;
                    }
                }
            }
            let host_debit = host_bytes_per_placement.get(idx).copied().unwrap_or(0);
            if host_debit > 0 {
                if let Some(free_ram) = status.host_memory_free.as_mut() {
                    *free_ram = free_ram.saturating_sub(host_debit);
                }
                if integrated_member {
                    for gpu in &mut status.gpus {
                        if gpu.is_integrated() && gpu.group.is_none() {
                            gpu.memory_free = gpu.memory_free.saturating_sub(host_debit);
                        }
                    }
                }
            }
        }
    }
}

/// Outcome of previewing placement for one planned group start in `flare orbit apply`.
#[derive(Clone, Debug)]
pub enum PlacementPreview {
    Planned(Vec<Placement>),
    Deferred(String),
    Failed(String),
}

/// Render a human-readable reconciliation plan (for both live `apply` and `--dry-run`).
pub fn format_reconcile_plan(
    plan: &ReconcilePlan,
    placements: &[(String, PlacementPreview)],
    node_names: &[String],
    post_stop_statuses: &[NodeStatus],
) -> String {
    let mut lines = Vec::new();
    for name in &plan.keep {
        lines.push(format!("keep  {name} (unchanged)"));
    }
    for name in &plan.unmanaged {
        lines.push(format!("keep  {name} (unmanaged)"));
    }
    for (group, reason) in &plan.conflicts {
        lines.push(format!(
            "conflict  {} [{}] ({reason})",
            group.name, group.id
        ));
    }
    for (group, reason) in &plan.stop {
        let members = group
            .members
            .iter()
            .map(|(rank, node, _)| format!("r{rank}:{}", node.name))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!(
            "stop  {} [{}] ({members}): {reason}",
            group.name, group.id
        ));
    }
    for spec in &plan.start {
        lines.push(format!("start {} ({})", spec.name, spec.core));
        if let Some((_, placement)) = placements.iter().find(|(name, _)| name == &spec.name) {
            match placement {
                PlacementPreview::Planned(members) => {
                    let rendered = super::plan::describe(members, node_names, post_stop_statuses);
                    for line in rendered.lines() {
                        lines.push(format!("  {line}"));
                    }
                }
                PlacementPreview::Deferred(note) => lines.push(format!("  placement: {note}")),
                PlacementPreview::Failed(error) => lines.push(format!("  placement: {error}")),
            }
        }
    }
    if lines.is_empty() {
        "nothing to reconcile; no saved or running groups".to_owned()
    } else {
        lines.join("\n")
    }
}

#[cfg(test)]
pub(crate) use tests::dual_rail_ring;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::controller::GpuStatus;

    fn sample_fp(fill: char) -> String {
        std::iter::repeat_n(fill, 64).collect()
    }

    fn sample_agent(name: &str, addr: &str, fp: &str, paired: bool) -> DiscoveredAgent {
        DiscoveredAgent {
            name: name.into(),
            address: addr.parse().unwrap(),
            version: Some(7),
            fingerprint: fp.into(),
            paired,
            gpu: "NVIDIA GB10".into(),
            rails: "mlx5_0 10.10.0.1/24".into(),
        }
    }

    #[test]
    fn resolve_pair_target_requires_valid_fingerprint_and_rejects_conflicts() {
        let fp1 = sample_fp('a');
        let fp2 = sample_fp('b');
        let agents = vec![
            sample_agent("spark-1", "198.51.100.11:29900", &fp1, false),
            sample_agent("spark-2", "198.51.100.12:29901", &fp2, true),
        ];
        let hit = resolve_pair_target("SPARK-2", &agents).unwrap();
        assert_eq!(hit.address, "198.51.100.12:29901");
        assert_eq!(hit.expected_fingerprint.as_deref(), Some(fp2.as_str()));

        // Missing or malformed fingerprint on a matched mDNS name must be rejected.
        let missing_fp = vec![sample_agent("no-fp", "198.51.100.15:29900", "", false)];
        assert!(resolve_pair_target("no-fp", &missing_fp).is_err());
        let bad_fp = vec![sample_agent(
            "bad-fp",
            "198.51.100.16:29900",
            "nothex",
            false,
        )];
        assert!(resolve_pair_target("bad-fp", &bad_fp).is_err());

        // Explicit IP or host:port bypasses mDNS discovery.
        let explicit_ip = resolve_pair_target("10.0.0.5", &agents).unwrap();
        assert_eq!(explicit_ip.address, "10.0.0.5:29900");
        assert!(explicit_ip.expected_fingerprint.is_none());

        let explicit_port = resolve_pair_target("spark-1:30000", &agents).unwrap();
        assert_eq!(explicit_port.address, "spark-1:30000");
        assert!(explicit_port.expected_fingerprint.is_none());

        // Unknown hostname falls back to direct hostname:29900 (multicast-blocked LAN).
        let fallback = resolve_pair_target("spark-3", &agents).unwrap();
        assert_eq!(fallback.address, "spark-3:29900");
        assert!(fallback.expected_fingerprint.is_none());

        // Ambiguous advertised name with distinct fingerprints is rejected.
        let conflict = vec![
            sample_agent("dup", "198.51.100.11:29900", &fp1, false),
            sample_agent("dup", "198.51.100.12:29900", &fp2, false),
        ];
        assert!(resolve_pair_target("dup", &conflict).is_err());

        // Control characters in untrusted mDNS fields are sanitized before terminal display.
        let mut dirty = sample_agent("spark\x1b[31m", "198.51.100.11:29900", &fp1, false);
        dirty.gpu = "GPU\x07\n".into();
        let table = format_discovered_agents(&[dirty]);
        assert!(!table.contains('\x1b'));
        assert!(!table.contains('\x07'));
    }

    pub(crate) fn dual_rail_ring() -> ([String; 4], [Vec<u8>; 4]) {
        let nodes = ["a", "c", "b", "d"].map(String::from);
        let records = [0, 2, 1, 3].map(|rank| {
            let prev = (rank + 3) % 4;
            let mut record = format!("a 127.10.{rank}.1/24 -\nb 127.11.{rank}.1/24 -\nc 127.10.{prev}.2/24 -\nd 127.11.{prev}.2/24 -\n");
            if rank == 0 { record.push_str("orphan 127.99.99.1/24 -\n"); }
            record.into_bytes()
        });
        (nodes, records)
    }
    #[test]
    fn ring_proposals_respect_serving_rails_and_lldp_direct_links() {
        let records: Vec<Vec<u8>> = (0..4)
            .map(|rank| {
                let second = if rank < 3 {
                    format!("extra 10.61.0.{}/24 -\n", rank + 1)
                } else {
                    "orphan 10.62.0.4/24 -\n".to_owned()
                };
                format!("switch 10.60.0.{}/24 -\n{second}", rank + 1).into_bytes()
            })
            .collect();
        let decoded: Vec<Vec<Endpoint>> = records
            .iter()
            .map(|record| roce_fabric::decode(record).unwrap())
            .collect();
        assert_eq!(roce_fabric::serving_rails(&decoded), 2);
        assert_eq!(propose_ring_order(&decoded, Links::All, 2), None);

        let mut link_local: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                vec![Endpoint {
                    name: format!("roce{rank}"),
                    ipv4: Some((Ipv4Addr::new(169, 254, 1, rank + 1), 16)),
                    mac: Some(format!("mac{rank}")),
                    ..Endpoint::default()
                }]
            })
            .collect();
        link_local[0][0].neighbors.push("mac1".to_owned());
        let breadths = subnet_breadths(&link_local);
        assert!(pair_uses_narrow_subnet(
            &link_local,
            0,
            1,
            1,
            Links::All,
            &breadths,
        ));
    }

    #[test]
    fn fabric_check_proposes_ring_order_and_scales_to_16_node_dense_and_acyclic_fabrics() {
        // 1. Scrambled 4-node physical ring + orphan endpoint.
        let (nodes, records) = dual_rail_ring();

        let mesh = analyze_fabric(&nodes, &records, Shape::Mesh, false).unwrap();
        assert_eq!(mesh.order, nodes);
        assert!(mesh.proposed_order.is_none());
        assert!(mesh.route_error.is_some());
        assert!(!mesh.missing.is_empty());
        assert_eq!(mesh.unlinked.len(), 1);
        assert_eq!(mesh.unlinked[0].device, "orphan");

        let ring = analyze_fabric(&nodes, &records, Shape::Ring, false).unwrap();
        assert!(ring.route_error.is_none());
        assert!(ring.missing.is_empty(), "missing: {:?}", ring.missing);
        let proposed = ring.proposed_order.expect("ring order should be proposed");
        assert!(proposed == ["a", "b", "c", "d"] || proposed == ["a", "d", "c", "b"]);
        assert_eq!(ring.order, proposed);
        assert_eq!(ring.planned.len(), 16);

        // 2. Dense 16-node switched fabric (maximum world size) finishes quickly and preserves order.
        let dense_nodes: Vec<String> = (0..16).map(|i| format!("n{i}")).collect();
        let dense_records: Vec<Vec<u8>> = (1..=16)
            .map(|i| format!("r0 10.50.0.{i}/24 -\nr1 10.50.1.{i}/24 -\n").into_bytes())
            .collect();
        let start = Instant::now();
        let dense_ring = analyze_fabric(&dense_nodes, &dense_records, Shape::Ring, false).unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "16-node Held-Karp ring search took {:?}",
            start.elapsed()
        );
        assert!(dense_ring.route_error.is_none());
        assert!(dense_ring.missing.is_empty());
        assert!(
            dense_ring.proposed_order.is_none(),
            "optimal listed order should be preserved"
        );

        // 3. 16-node star/broken fabric with no Hamiltonian cycle also finishes quickly.
        let mut acyclic_records = dense_records;
        acyclic_records[15] = b"r0 10.99.0.1/24 -\n".to_vec();
        let start = Instant::now();
        let acyclic = analyze_fabric(&dense_nodes, &acyclic_records, Shape::Ring, false).unwrap();
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(acyclic.route_error.is_some());
        assert!(!acyclic.missing.is_empty());
    }

    #[test]
    fn authenticated_directed_rail_probes_verify_freshness_completeness_and_reject_bad_tokens() {
        let token = [0x42u8; 32];
        let ports = spawn_probe_listeners(
            &[("127.0.0.1".to_owned(), 2)],
            &token,
            None,
            vec![()],
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        )
        .unwrap();
        let port = ports["127.0.0.1"];
        let target = RailProbeTarget {
            from_rank: 0,
            to_rank: 1,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "lo0".into(),
            local_ip: "127.0.0.1".into(),
            remote_device: "lo1".into(),
            remote_ip: "127.0.0.1".into(),
            remote_port: port,
        };
        let ok = run_rail_probes(std::slice::from_ref(&target), &token);
        assert_eq!(ok.len(), 1);
        assert!(ok[0].ok, "{ok:?}");
        assert!(ok[0].latency_us.is_some());

        let planned = vec![PlannedRail {
            from_rank: 0,
            to_rank: 1,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "lo0".into(),
            local_ip: Ipv4Addr::LOCALHOST,
            remote_device: "lo1".into(),
            remote_ip: Ipv4Addr::LOCALHOST,
        }];
        assert!(verify_probe_completeness(&planned, &ok).is_empty());
        // Empty outcome list must fail completeness check!
        assert_eq!(verify_probe_completeness(&planned, &[]).len(), 1);

        let bad_token = [0x99u8; 32];
        let rejected = run_rail_probes(std::slice::from_ref(&target), &bad_token);
        assert!(!rejected[0].ok);
    }

    #[test]
    fn rail_probe_deadlines_are_independent_and_do_not_starve_healthy_targets() {
        let token = [0x24u8; 32];
        let ports = spawn_probe_listeners(
            &[("127.0.0.1".to_owned(), 1)],
            &token,
            None,
            vec![()],
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        )
        .unwrap();
        let stalled = TcpListener::bind("127.0.0.1:0").unwrap();
        let stalled_port = stalled.local_addr().unwrap().port();
        let stalled_worker = std::thread::spawn(move || {
            let (_stream, _) = stalled.accept().unwrap();
            std::thread::sleep(Duration::from_millis(400));
        });
        let target = |from_rank, to_rank, remote_port| RailProbeTarget {
            from_rank,
            to_rank,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "lo0".into(),
            local_ip: "127.0.0.1".into(),
            remote_device: "lo1".into(),
            remote_ip: "127.0.0.1".into(),
            remote_port,
        };
        let targets = vec![target(0, 1, stalled_port), target(0, 2, ports["127.0.0.1"])];
        let outcomes = run_rail_probes_with_timeouts(
            &targets,
            &token,
            Duration::from_millis(100),
            Duration::from_millis(150),
        );
        assert!(!outcomes[0].ok, "stalled target unexpectedly passed");
        assert!(
            outcomes[1].ok,
            "healthy target was starved by the stalled target: {outcomes:?}"
        );
        stalled_worker.join().unwrap();
    }

    #[test]
    fn probe_worker_pool_advances_past_probe_concurrency_while_one_target_stalls() {
        let token = vec![0x5a; 32];
        let healthy_count = PROBE_CONCURRENCY + 2;
        let ports = spawn_probe_listeners(
            &[("127.0.0.1".to_owned(), healthy_count)],
            &token,
            Some(Duration::from_secs(5)),
            vec![()],
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        )
        .unwrap();
        let stalled = TcpListener::bind("127.0.0.1:0").unwrap();
        let stalled_port = stalled.local_addr().unwrap().port();
        let stalled_worker = std::thread::spawn(move || {
            let (_stream, _) = stalled.accept().unwrap();
            std::thread::sleep(Duration::from_millis(350));
        });
        let target = |idx, remote_port| RailProbeTarget {
            from_rank: 0,
            to_rank: idx,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "lo0".into(),
            local_ip: "127.0.0.1".into(),
            remote_device: "lo1".into(),
            remote_ip: "127.0.0.1".into(),
            remote_port,
        };
        let mut targets = Vec::with_capacity(healthy_count + 1);
        targets.push(target(0, stalled_port));
        for i in 1..=healthy_count {
            targets.push(target(i, ports["127.0.0.1"]));
        }
        let started = Instant::now();
        let outcomes = run_rail_probes_with_timeouts(
            &targets,
            &token,
            Duration::from_millis(100),
            Duration::from_millis(200),
        );
        assert_eq!(outcomes.len(), healthy_count + 1);
        assert!(!outcomes[0].ok);
        for (i, outcome) in outcomes.iter().enumerate().skip(1) {
            assert!(outcome.ok, "healthy target {i} failed: {outcome:?}");
            assert_eq!(outcome.to_rank, i);
        }
        // Under chunk-barrier execution, targets beyond PROBE_CONCURRENCY would have waited for
        // target 0 before starting. With a worker pool, all healthy targets finish alongside it.
        assert!(started.elapsed() < Duration::from_secs(2));
        stalled_worker.join().unwrap();
    }

    #[test]
    fn probe_listener_timeout_scales_with_target_budget_and_caps() {
        assert_eq!(probe_listener_timeout(1), PROBE_LISTENER_MIN_TIMEOUT);
        assert_eq!(probe_listener_timeout(16), PROBE_LISTENER_MIN_TIMEOUT);
        assert_eq!(probe_listener_timeout(30), Duration::from_secs(55));
        assert_eq!(probe_listener_timeout(MAX_FABRIC_CHECK_ITEMS), Duration::from_secs(335));
        assert_eq!(probe_listener_timeout(1000), PROBE_LISTENER_MAX_TIMEOUT);
    }

    #[test]
    fn spawn_probe_listeners_fails_closed_on_zero_or_conflicting_expected_counts() {
        let token = vec![0x33; 32];
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(spawn_probe_listeners(
            &[("127.0.0.1".to_owned(), 0)],
            &token,
            None,
            vec![()],
            std::sync::Arc::clone(&cancel),
        )
        .is_err());
        assert!(spawn_probe_listeners(
            &[("127.0.0.1".to_owned(), 1), ("127.0.0.1".to_owned(), 2)],
            &token,
            None,
            vec![(), ()],
            cancel,
        )
        .is_err());
    }

    #[test]
    fn check_source_identities_trims_and_sanitizes_control_sequences() {
        let ok = check_source_identities(&[
            ("a".into(), "  commit-abc123
".into()),
            ("b".into(), "commit-abc123".into()),
        ])
        .unwrap();
        assert_eq!(ok, "commit-abc123");
        let err = check_source_identities(&[
            ("a".into(), "good-rev".into()),
            ("b".into(), "bad\x1b[31m-rev".into()),
        ])
        .unwrap_err()
        .to_string();
        assert!(!err.contains('\x1b'), "control sequence leaked: {err:?}");
        assert!(err.contains("bad [31m-rev"), "unexpected mismatch text: {err}");
    }

    #[test]
    fn format_rendezvous_brackets_ipv6_hosts() {
        assert_eq!(
            format_rendezvous("198.51.100.1", 29600),
            "198.51.100.1:29600"
        );
        assert_eq!(
            format_rendezvous("2001:db8::1", 29600),
            "[2001:db8::1]:29600"
        );
        assert_eq!(
            format_rendezvous("[2001:db8::1]", 29600),
            "[2001:db8::1]:29600"
        );
        assert_eq!(format_rendezvous("node0.local", 29600), "node0.local:29600");
    }

    #[test]
    fn prepare_helpers_manage_private_token_file_abbreviations_and_identity_matching() {
        let dir = tempfile::tempdir().unwrap();
        let token = [0xabu8; 32];
        let path = {
            let ephemeral = EphemeralTokenFile::create(dir.path(), &token).unwrap();
            let path = ephemeral.path().to_path_buf();
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
            let contents = fs::read_to_string(&path).unwrap();
            assert_eq!(contents.trim(), hex(&token));
            let args0 = build_prepare_command_args(
                0,
                4,
                "qwen3.8-27b",
                Some("10.0.0.1:29600"),
                Some(0),
                &path,
                &["--autotune-effort".into(), "off".into()],
            )
            .unwrap();
            assert_eq!(
                args0,
                [
                    "export",
                    "qwen3.8-27b",
                    "--ranks",
                    "4",
                    "--rendezvous",
                    "10.0.0.1:29600",
                    "--checkpoint-token-file",
                    path.to_str().unwrap(),
                    "--gpus",
                    "0",
                    "--autotune-effort",
                    "off",
                ]
            );
            // Abbreviations and conflicting --gpus overrides must be rejected.
            assert!(
                validate_prepare_export_options(&["--checkpoint=/etc/passwd".into()], None)
                    .is_err()
            );
            assert!(validate_prepare_export_options(&["--rend=1.2.3.4:1".into()], None).is_err());
            assert!(validate_prepare_export_options(&["--ran".into(), "2".into()], None).is_err());
            assert!(
                validate_prepare_export_options(&["--gpus".into(), "1".into()], Some(0)).is_err()
            );
            assert!(validate_prepare_export_options(&["--".into()], None).is_err());
            path
        };
        assert!(
            !path.exists(),
            "ephemeral token file must be deleted on drop"
        );

        assert_eq!(
            check_source_identities(&[
                ("a".into(), "deadbeef".into()),
                ("b".into(), "deadbeef".into()),
            ])
            .unwrap(),
            "deadbeef"
        );
        assert!(
            check_source_identities(&[
                ("a".into(), "deadbeef".into()),
                ("b".into(), "cafebabe".into()),
            ])
            .is_err()
        );
    }

    fn test_node(name: &str) -> Node {
        Node {
            name: name.into(),
            fingerprint: sample_fp('f'),
            public_key: "00".repeat(32),
            address: format!("{name}:29900"),
        }
    }

    fn test_status(gpu_uuid: &str, group: Option<GroupStatus>, free_gib: u64) -> NodeStatus {
        let holder = group.as_ref().filter(|g| g.running).map(|g| g.id.clone());
        let groups = group.clone().into_iter().collect();
        NodeStatus {
            fingerprint: sample_fp('f'),
            free_bytes: 100 << 30,
            controllers_revision: 1,
            group,
            groups,
            gpus: vec![GpuStatus {
                index: 0,
                uuid: gpu_uuid.into(),
                name: "NVIDIA GB10".into(),
                revision: "gb10".into(),
                memory_total: 120 << 30,
                memory_free: free_gib << 30,
                integrated: None,
                group: holder,
                sleeping_groups: Vec::new(),
            }],
            gpus_error: None,
            cores: Vec::new(),
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        }
    }

    #[test]
    fn reconcile_preserves_unmanaged_detects_missing_tail_rank_and_credits_only_attributable_mem() {
        let keep_spec = GroupSpec {
            name: "keep-me".into(),
            core: "n0:/models/a.safetensors".into(),
            nodes: vec!["n0".into()],
            ..Default::default()
        };
        let multi_spec = GroupSpec {
            name: "tp2-svc".into(),
            core: "n1:/models/b.safetensors".into(),
            nodes: vec!["n1".into(), "n2".into()],
            ..Default::default()
        };
        let removed_managed_digest = GroupSpec {
            name: "deleted-managed".into(),
            core: "n2:/models/old.safetensors".into(),
            ..Default::default()
        }
        .digest();

        let nodes = vec![
            test_node("n0"),
            test_node("n1"),
            test_node("n2"),
            test_node("n3"),
        ];
        let statuses = vec![
            // n0: unchanged managed group
            test_status(
                "GPU-0",
                Some(GroupStatus {
                    id: "g-keep".into(),
                    name: "keep-me".into(),
                    rank: 0,
                    gpus: vec!["GPU-0".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 10,
                    spec_digest: Some(keep_spec.digest()),
                    owner: Some("ctrl-a".into()),
                    world_size: Some(1),
                    rank_bytes: Some(40 << 30),
                }),
                80,
            ),
            // n1: tp2-svc rank 0 running, but rank 1 crashed (world_size=2, only 1 rank alive!)
            test_status(
                "GPU-1",
                Some(GroupStatus {
                    id: "g-tp2".into(),
                    name: "tp2-svc".into(),
                    rank: 0,
                    gpus: vec!["GPU-1".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 20,
                    owner: Some("ctrl-a".into()),
                    spec_digest: Some(multi_spec.digest()),
                    world_size: Some(2),
                    rank_bytes: Some(50 << 30),
                }),
                20, // 50 GiB held by external process + 50 GiB by g-tp2 = 20 GiB free
            ),
            // n2: previously managed group whose definition was removed from orbit.toml
            test_status(
                "GPU-2",
                Some(GroupStatus {
                    id: "g-removed".into(),
                    name: "deleted-managed".into(),
                    rank: 0,
                    gpus: vec!["GPU-2".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 30,
                    owner: Some("ctrl-a".into()),
                    spec_digest: Some(removed_managed_digest),
                    world_size: Some(1),
                    rank_bytes: Some(30 << 30),
                }),
                50,
            ),
            // n3: ad-hoc unmanaged group (spec_digest = None, not in orbit.toml) -> preserved!
            test_status(
                "GPU-3",
                Some(GroupStatus {
                    id: "g-adhoc".into(),
                    name: "adhoc-manual".into(),
                    rank: 0,
                    gpus: vec!["GPU-3".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 40,
                    spec_digest: None,
                    owner: None,
                    world_size: Some(1),
                    rank_bytes: None,
                }),
                60,
            ),
        ];

        let plan = build_reconcile_plan(&[keep_spec, multi_spec], &nodes, &statuses, "ctrl-a");
        assert_eq!(plan.keep, ["keep-me"]);
        assert_eq!(plan.unmanaged, ["adhoc-manual"]);
        assert_eq!(plan.stop.len(), 2);
        assert!(
            plan.stop
                .iter()
                .any(|(g, r)| g.name == "deleted-managed" && *r == StopReason::Removed)
        );
        assert!(plan.stop.iter().any(|(g, r)| g.name == "tp2-svc"
            && matches!(r, StopReason::Changed(msg) if msg.contains("incomplete rank set"))));
        assert_eq!(
            plan.start
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>(),
            ["tp2-svc"]
        );

        // Conservative memory simulation: GPU-1 had 20 GiB free + 50 GiB attributable = 70 GiB (NOT 120 GiB!).
        let stop_ids: BTreeSet<String> = plan.stop.iter().map(|(g, _)| g.id.clone()).collect();
        let simulated = simulate_post_stop_statuses(&statuses, &stop_ids);
        assert_eq!(simulated[0].gpus[0].group.as_deref(), Some("g-keep"));
        assert!(simulated[1].gpus[0].group.is_none());
        assert_eq!(simulated[1].gpus[0].memory_free, 70 << 30);
        assert!(simulated[2].gpus[0].group.is_none());
        assert_eq!(simulated[2].gpus[0].memory_free, 80 << 30);
        assert_eq!(simulated[3].gpus[0].group.as_deref(), Some("g-adhoc"));
    }

    #[test]
    fn verify_probe_completeness_is_one_to_one_and_rejects_extra_failures() {
        let planned = vec![PlannedRail {
            from_rank: 0,
            to_rank: 1,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "mlx5_0".into(),
            local_ip: Ipv4Addr::new(10, 0, 0, 1),
            remote_device: "mlx5_0".into(),
            remote_ip: Ipv4Addr::new(10, 0, 0, 2),
        }];
        let ok_outcome = RailProbeOutcome {
            from_rank: 0,
            to_rank: 1,
            from_node: "a".into(),
            to_node: "b".into(),
            local_device: "mlx5_0".into(),
            local_ip: "10.0.0.1".into(),
            remote_device: "mlx5_0".into(),
            remote_ip: "10.0.0.2".into(),
            ok: true,
            latency_us: Some(50),
            error: None,
        };
        let dup_fail = RailProbeOutcome {
            ok: false,
            latency_us: None,
            error: Some("packet loss".into()),
            ..ok_outcome.clone()
        };
        assert!(verify_probe_completeness(&planned, std::slice::from_ref(&ok_outcome)).is_empty());
        // Duplicate failed outcome for the same rail must NOT be masked by an earlier ok outcome.
        let failures = verify_probe_completeness(&planned, &[ok_outcome.clone(), dup_fail]);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].contains("packet loss"), "{failures:?}");
        // Mismatched device name must fail completeness.
        let wrong_dev = RailProbeOutcome {
            local_device: "mlx5_1".into(),
            ..ok_outcome
        };
        let dev_failures = verify_probe_completeness(&planned, &[wrong_dev]);
        assert_eq!(dev_failures.len(), 2);
    }

    #[test]
    fn simulate_post_stop_statuses_is_conservative_for_multi_gpu_and_detects_unmanaged_name_conflict()
     {
        let status = NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 0,
            controllers_revision: 1,
            group: None,
            groups: vec![GroupStatus {
                id: "g1".into(),
                name: "model".into(),
                rank: 0,
                gpus: vec!["GPU-0".into(), "GPU-1".into()],
                running: true,
                sleeping: false,
                sleep_level: None,
                exit: None,
                uptime_seconds: 10,
                spec_digest: None,
                owner: None,
                world_size: Some(1),
                rank_bytes: Some(40 << 30),
            }],
            gpus: vec![
                GpuStatus {
                    index: 0,
                    uuid: "GPU-0".into(),
                    name: "GPU".into(),
                    revision: "gb202".into(),
                    memory_total: 96 << 30,
                    memory_free: 50 << 30,
                    integrated: Some(false),
                    group: Some("g1".into()),
                    sleeping_groups: Vec::new(),
                },
                GpuStatus {
                    index: 1,
                    uuid: "GPU-1".into(),
                    name: "GPU".into(),
                    revision: "gb202".into(),
                    memory_total: 96 << 30,
                    memory_free: 50 << 30,
                    integrated: Some(false),
                    group: Some("g1".into()),
                    sleeping_groups: Vec::new(),
                },
            ],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        let stop_ids = BTreeSet::from(["g1".to_owned()]);
        let after = simulate_post_stop_statuses(std::slice::from_ref(&status), &stop_ids);
        // Multi-GPU rank with unknown per-device split receives zero speculative credit.
        assert_eq!(after[0].gpus[0].memory_free, 50 << 30);
        assert_eq!(after[0].gpus[1].memory_free, 50 << 30);

        // Unmanaged ad-hoc group sharing a saved [[group]] name must become a conflict, NOT a stop.
        let desired = vec![GroupSpec {
            name: "model".into(),
            core: "/models/a".into(),
            serving: vec![],
            rank_zero: vec![],
            nodes: vec![],
            gpus: vec![],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: vec![],
            trust_store: None,
        }];
        let nodes = vec![Node {
            name: "n0".into(),
            address: "127.0.0.1:29900".into(),
            fingerprint: "fp0".into(),
            public_key: String::new(),
        }];
        let plan = build_reconcile_plan(&desired, &nodes, &[status], "ctrl-a");
        assert!(
            plan.stop.is_empty(),
            "unmanaged collision must not be stopped: {:?}",
            plan.stop
        );
        assert_eq!(plan.conflicts.len(), 1);
        assert_eq!(plan.conflicts[0].0.id, "g1");

        // Short argparse prefixes --g and --gp must be rejected when Orbit owns --gpu.
        assert!(validate_prepare_export_options(&["--gp=0".into()], Some(0)).is_err());
        assert!(validate_prepare_export_options(&["--g".into(), "0".into()], Some(0)).is_err());
    }

    #[test]
    fn reconcile_scopes_ownership_by_controller_and_allows_pinned_gpu_subset() {
        let mut spec = GroupSpec {
            name: "svc".into(),
            core: "/models/a".into(),
            serving: vec![],
            rank_zero: vec![],
            nodes: vec!["n0".into()],
            gpus: vec![0, 1],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: vec![],
            trust_store: None,
        };
        let digest = spec.digest();
        let status = NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 0,
            controllers_revision: 1,
            group: None,
            groups: vec![
                GroupStatus {
                    id: "g-ours".into(),
                    name: "svc".into(),
                    rank: 0,
                    gpus: vec!["GPU-0".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 10,
                    spec_digest: Some(digest),
                    owner: Some("ctrl-a".into()),
                    world_size: Some(1),
                    rank_bytes: Some(10 << 30),
                },
                GroupStatus {
                    id: "g-foreign".into(),
                    name: "other-svc".into(),
                    rank: 0,
                    gpus: vec!["GPU-1".into()],
                    running: true,
                    sleeping: false,
                    sleep_level: None,
                    exit: None,
                    uptime_seconds: 10,
                    spec_digest: Some("foreign-digest".into()),
                    owner: Some("ctrl-b".into()),
                    world_size: Some(1),
                    rank_bytes: Some(10 << 30),
                },
            ],
            gpus: vec![
                GpuStatus {
                    index: 0,
                    uuid: "GPU-0".into(),
                    name: "GPU".into(),
                    revision: "gb202".into(),
                    memory_total: 96 << 30,
                    memory_free: 50 << 30,
                    integrated: Some(false),
                    group: Some("g-ours".into()),
                    sleeping_groups: Vec::new(),
                },
                GpuStatus {
                    index: 1,
                    uuid: "GPU-1".into(),
                    name: "GPU".into(),
                    revision: "gb202".into(),
                    memory_total: 96 << 30,
                    memory_free: 50 << 30,
                    integrated: Some(false),
                    group: Some("g-foreign".into()),
                    sleeping_groups: Vec::new(),
                },
            ],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        let nodes = vec![Node {
            name: "n0".into(),
            address: "127.0.0.1:29900".into(),
            fingerprint: "fp0".into(),
            public_key: String::new(),
        }];
        let plan = build_reconcile_plan(
            std::slice::from_ref(&spec),
            &nodes,
            std::slice::from_ref(&status),
            "ctrl-a",
        );
        assert_eq!(plan.keep, vec!["svc".to_owned()]);
        assert_eq!(plan.unmanaged, vec!["other-svc".to_owned()]);
        assert!(
            plan.stop.is_empty(),
            "must not stop foreign or subset-GPU group: {:?}",
            plan.stop
        );
        assert!(plan.start.is_empty());
        assert!(plan.conflicts.is_empty());

        // Even with a matching spec_digest, a disallowed GPU assignment (e.g. GPU-0 when pinned
        // to [1]) must fail the GPU index check with the placement-specific reason.
        spec.gpus = vec![1];
        let mut remapped = status.clone();
        remapped.groups[0].spec_digest = Some(spec.digest());
        let plan2 =
            build_reconcile_plan(std::slice::from_ref(&spec), &nodes, &[remapped], "ctrl-a");
        assert_eq!(plan2.stop.len(), 1);
        assert_eq!(plan2.stop[0].0.id, "g-ours");
        assert!(
            matches!(
                &plan2.stop[0].1,
                StopReason::Changed(reason) if reason.contains("differ from pinned indices")
            ),
            "expected pinned-GPU mismatch reason, got {:?}",
            plan2.stop[0].1
        );
        assert_eq!(plan2.start.len(), 1);

        // An ownerless managed group (owner == None) must NEVER be auto-stopped as removed.
        let mut ownerless_status = status;
        ownerless_status.groups[1].owner = None;
        let plan3 = build_reconcile_plan(&[], &nodes, &[ownerless_status], "ctrl-a");
        assert_eq!(plan3.stop.len(), 1);
        assert_eq!(plan3.stop[0].0.id, "g-ours");
        assert_eq!(plan3.unmanaged, vec!["other-svc".to_owned()]);
    }

    #[test]
    fn simulate_post_stop_credits_integrated_host_ram_and_reserve_debits_shared_host_ram() {
        const GIB: u64 = 1 << 30;
        let stopped = GroupStatus {
            id: "g-old".into(),
            name: "svc".into(),
            rank: 0,
            gpus: vec!["GPU-0".into()],
            running: true,
            sleeping: false,
            sleep_level: None,
            exit: None,
            uptime_seconds: 10,
            spec_digest: Some("old".into()),
            owner: Some("ctrl".into()),
            world_size: Some(1),
            rank_bytes: Some(96 * GIB),
        };
        let status = NodeStatus {
            fingerprint: sample_fp('a'),
            free_bytes: 500 * GIB,
            controllers_revision: 1,
            group: Some(stopped.clone()),
            groups: vec![stopped],
            gpus: vec![GpuStatus {
                index: 0,
                uuid: "GPU-0".into(),
                name: "NVIDIA GB10".into(),
                revision: "gb10".into(),
                memory_total: 128 * GIB,
                memory_free: 16 * GIB,
                integrated: Some(true),
                group: Some("g-old".into()),
                sleeping_groups: Vec::new(),
            }],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(128 * GIB),
            host_memory_free: Some(16 * GIB),
            supports_spec_digest: true,
        };
        let stop_ids: BTreeSet<String> = ["g-old".into()].into_iter().collect();
        let mut post = simulate_post_stop_statuses(&[status], &stop_ids);
        assert_eq!(post[0].gpus[0].memory_free, 112 * GIB);
        assert_eq!(post[0].host_memory_free, Some(112 * GIB));

        let placed = vec![Placement {
            rank: 0,
            node: 0,
            gpus: vec!["GPU-0".into()],
            cached: false,
        }];
        simulate_reserve_placement(&mut post, "planned-svc", "svc", &placed, &[80 * GIB]);
        assert_eq!(post[0].host_memory_free, Some(32 * GIB));
    }

    #[test]
    fn resolve_pair_target_formats_bare_and_bracketed_ipv6_literals() {
        let agents = vec![sample_agent(
            "spark-1",
            "198.51.100.11:29900",
            &sample_fp('a'),
            false,
        )];
        for (input, expected) in [
            ("fe80::1", "[fe80::1]:29900"),
            ("fd00::1234", "[fd00::1234]:29900"),
            ("fd00::abcd", "[fd00::abcd]:29900"),
            ("[fd00::1]:30001", "[fd00::1]:30001"),
        ] {
            let target = resolve_pair_target(input, &agents).unwrap();
            assert_eq!(target.address, expected, "input={input}");
            assert!(target.expected_fingerprint.is_none());
        }
    }

    #[test]
    fn analyze_fabric_records_ipv4_less_rails_as_missing_instead_of_dropping() {
        let nodes = vec!["n0".to_owned(), "n1".to_owned()];
        // All-IPv4-less endpoints use roce_fabric index_pairing; analyze_fabric must NOT drop them.
        let ipv4_less = vec![b"mlx5_0 - -\n".to_vec(), b"mlx5_0 - -\n".to_vec()];
        let plan = analyze_fabric(&nodes, &ipv4_less, Shape::Ring, false).unwrap();
        assert!(plan.planned.is_empty());
        assert_eq!(plan.missing.len(), 2);
        assert!(
            plan.missing
                .iter()
                .all(|m| m.reason.contains("no IPv4 GID")
                    && m.reason.contains("cannot be TCP-probed")),
            "unexpected missing reasons: {:?}",
            plan.missing
        );

        // Mixed fabric: rail 0 has IPv4 on both ends, rail 1 lacks IPv4 on rank 1.
        let mixed = vec![
            b"mlx5_0 10.10.0.1/24 -\nmlx5_1 10.10.1.1/24 -\n".to_vec(),
            b"mlx5_0 10.10.0.2/24 -\nmlx5_1 - -\n".to_vec(),
        ];
        let mixed_plan = analyze_fabric(&nodes, &mixed, Shape::Ring, false).unwrap();
        assert_eq!(mixed_plan.planned.len(), 2);
        assert_eq!(mixed_plan.missing.len(), 2);
        assert!(
            mixed_plan
                .missing
                .iter()
                .any(|m| m.reason.contains("lacks an IPv4 GID")),
            "unexpected missing reasons: {:?}",
            mixed_plan.missing
        );
    }

    #[test]
    fn check_source_identities_formats_whitespace_only_identity_as_empty() {
        let err = check_source_identities(&[
            ("n0".into(), "rev-abc".into()),
            ("n1".into(), "   	 ".into()),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("n1=<empty>"), "unexpected error: {err}");
    }

    #[test]
    fn build_reconcile_plan_surfaces_owner_conflict_even_when_absent_from_desired() {
        let nodes = vec![
            Node {
                name: "n0".into(),
                fingerprint: sample_fp('1'),
                public_key: sample_fp('1'),
                address: "127.0.0.1:29901".into(),
            },
            Node {
                name: "n1".into(),
                fingerprint: sample_fp('2'),
                public_key: sample_fp('2'),
                address: "127.0.0.1:29902".into(),
            },
        ];
        let make_status = |owner: &str, rank: usize| NodeStatus {
            fingerprint: sample_fp('0'),
            free_bytes: 0,
            controllers_revision: 1,
            group: None,
            groups: vec![GroupStatus {
                id: "g-split".into(),
                name: "stray-group".into(),
                rank,
                gpus: vec![format!("GPU-{rank}")],
                running: true,
                sleeping: false,
                sleep_level: None,
                exit: None,
                uptime_seconds: 10,
                spec_digest: Some("digest-1".into()),
                owner: Some(owner.into()),
                world_size: Some(2),
                rank_bytes: None,
            }],
            gpus: vec![],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        let statuses = vec![make_status("owner-a", 0), make_status("owner-b", 1)];
        let plan = build_reconcile_plan(&[], &nodes, &statuses, "owner-a");
        assert!(
            plan.unmanaged.is_empty(),
            "must not classify owner_conflict as unmanaged"
        );
        assert_eq!(plan.conflicts.len(), 1);
        assert_eq!(plan.conflicts[0].0.id, "g-split");
        assert!(plan.conflicts[0].1.contains("conflicting owners"));
    }
}
