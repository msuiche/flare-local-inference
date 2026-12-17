/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The RoCE fabric a rank's transport uses, found on its host when it serves.
//!
//! A core records what its kernels need of the transport (world, region layout, proxy ABI),
//! but not the fabric it was prepared on: which RDMA devices a host has, their GIDs, and how
//! hosts are cabled differ between clusters and even between launches. Each rank discovers its
//! active RoCEv2 devices, ranks exchange those endpoint lists at the rendezvous, and every rank
//! plans the same routes from them: which local and remote device carries each rail to each peer.
//! A host can restrict discovery to named devices (`Selection`), for example to keep collectives
//! off a port cabled to a separate best-effort network. Its endpoint list then holds only those
//! devices, so every rank plans over the same restricted lists without exchanging the selection.
//!
//! Routing follows b12x's `_routes.py`. On a switched fabric rail `h` pairs device `h` at both
//! ends. Hosts cabled point to point (three Sparks in a ring) reach a neighbour only through
//! devices on a shared subnet, so rails then pair devices per peer by subnet. A fabric can combine
//! both: Sparks whose first port joins a switch and whose second port is cabled to one partner
//! reach that partner over subnets only the two of them hold and every other peer over the
//! switch's subnets. A subnet's breadth is the number of ranks holding an address on it: two for a
//! direct cable, the whole world for a switch. Index pairing applies only when every subnet joining
//! two or more ranks joins all of them; otherwise per-peer pairing prefers the narrowest subnets,
//! so a cabled partner is reached over its cable. IPv4 link-local subnets (169.254.0.0/16) count as
//! world-wide, because hosts using link-local addressing share that subnet whether or not their
//! ports are cabled together. A link-local pair carries a rail only between LLDP neighbors, which
//! per-peer pairing alone considers, so index pairing never applies to a rail device with a
//! link-local address. Rails are ordered by breadth and then link address so both ends agree. Every rank plans over every
//! rank's endpoints, including in ring and chain mode, so both ends of each link see the same
//! breadths and choose the same devices.
//!
//! Each endpoint also records its PCIe link (PCI domain:bus:device) and physical network port
//! (`phys_switch_id:phys_port_name` from sysfs) when available. A Spark's ConnectX-7 exposes each
//! physical QSFP port as two PCIe functions, one behind each of its two PCIe x4 links; functions
//! behind one PCIe link share that link's bandwidth, and functions on one physical port share that
//! port's wire rate. Index pairing requires distinct PCIe links and distinct physical ports among
//! every rank's rail devices. Per-peer pairing prefers rails on distinct PCIe links at both ends
//! before it compares LLDP adjacency and breadth, and among equally narrow links prefers rails on
//! distinct physical ports at both ends before breaking ties by network and address. On a dual-rail
//! switched fabric, each pair therefore places its two rails behind separate PCIe links and across
//! separate physical ports rather than saturating one wire while leaving the second port idle.
//!
//! Subnet breadth cannot identify a cable between two ranks that hold every subnet in common, such
//! as a two-rank group on a cabled pair of Sparks that also share a switch. Each endpoint therefore
//! also records its network device's MAC address and the MAC addresses that its LLDP neighbors
//! advertise as their port IDs, read from `lldpctl` when lldpd runs on the host. LLDP frames do not
//! cross a bridge, so two devices of different ranks that list each other are joined by a cable.
//! Index pairing requires that no such pair exists, and per-peer pairing prefers links between LLDP
//! neighbors after PCIe link separation and before breadth. One device listing the other suffices,
//! so lldpd on one host of a cabled pair identifies its cable. Without LLDP data, a two-rank group
//! on a cabled pair has no evidence of its cable: its rails take one device behind each PCIe link
//! and then the lowest network and addresses, which is the switch only when the switch's subnets
//! sort first. Routes and the `direct` marker describe the topology these records imply, not
//! verified reachability.

use std::net::Ipv4Addr;
use std::path::Path;

use crate::{ExecutionError, Failure, Result};

/// Each peer is reached over at most this many devices.
pub const MAX_RAILS: usize = 2;
/// A rank opens at most this many devices.
pub const MAX_DEVICES: usize = 4;
/// b12x's default GID index: RoCEv2 over IPv4 on a DGX Spark.
const PREFERRED_GID_INDEX: u32 = 3;
const GID_TABLE: u32 = 16;

fn failure(message: impl Into<String>) -> crate::Error {
    ExecutionError::Poisoned(Failure::new(message.into())).into()
}

/// One RDMA device: its name, the address and prefix length when its GID is IPv4-mapped, the PCIe
/// link it shares with sibling functions (PCI domain:bus:device) when known, its network device's
/// MAC address when known, the MAC addresses its LLDP neighbors advertise as port IDs (sorted,
/// lowercase), and its physical port identifier (`phys_switch_id:phys_port_name`) when known.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Endpoint {
    pub name: String,
    pub ipv4: Option<(Ipv4Addr, u8)>,
    pub link: Option<String>,
    pub mac: Option<String>,
    pub neighbors: Vec<String>,
    pub port: Option<String>,
}

/// The PCI domain:bus:device of an RDMA function's `device` entry under `root/name`.
fn pcie_link(root: &Path, name: &str) -> Option<String> {
    let target = std::fs::read_link(root.join(name).join("device")).ok()?;
    let address = target.file_name()?.to_str()?;
    let (base, function) = address.rsplit_once('.')?;
    (base.matches(':').count() == 2
        && !function.is_empty()
        && function.bytes().all(|b| b.is_ascii_digit()))
    .then(|| base.to_owned())
}

/// `text` as a physical port identifier (`<phys_switch_id>:<phys_port_name>`), or None.
fn physical_port(text: &str) -> Option<String> {
    let text = text.trim();
    let (switch_id, port_name) = text.split_once(':')?;
    let valid = !switch_id.is_empty()
        && !port_name.is_empty()
        && !port_name.contains(':')
        && !text.bytes().any(|b| b.is_ascii_whitespace());
    valid.then(|| text.to_owned())
}

/// `text` as a lowercase MAC address (six colon-separated pairs of hex digits), or None.
fn mac_address(text: &str) -> Option<String> {
    let text = text.trim();
    let valid = text.len() == 17
        && text.split(':').count() == 6
        && text
            .split(':')
            .all(|pair| pair.len() == 2 && pair.bytes().all(|b| b.is_ascii_hexdigit()));
    valid.then(|| text.to_ascii_lowercase())
}

/// Per network device in `netdevs`, the sorted MAC addresses that `lldpctl -f keyvalue` lists as
/// neighbor port IDs (`lldp.<netdev>.port.mac=<mac>` lines).
fn parse_lldp(text: &str, netdevs: &[String]) -> std::collections::BTreeMap<String, Vec<String>> {
    let mut neighbors = std::collections::BTreeMap::<String, Vec<String>>::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let Some(key) = key.strip_prefix("lldp.") else {
            continue;
        };
        for netdev in netdevs {
            if key.strip_prefix(netdev.as_str()) == Some(".port.mac") {
                if let Some(mac) = mac_address(value) {
                    neighbors.entry(netdev.clone()).or_default().push(mac);
                }
            }
        }
    }
    for macs in neighbors.values_mut() {
        macs.sort();
        macs.dedup();
    }
    neighbors
}

/// The standard output of `command` when it exits successfully within `limit`; None when it
/// cannot start, fails, or is still running at the deadline, which covers both its output and
/// its exit. A command still running at the deadline is killed and reaped.
#[cfg(target_os = "linux")]
fn bounded_output(
    mut command: std::process::Command,
    limit: std::time::Duration,
) -> Option<String> {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + limit;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = std::io::Read::read_to_string(&mut stdout, &mut text);
        let _ = send.send(text);
    });
    let text = receive
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .ok();
    let mut status = None;
    if text.is_some() {
        while Instant::now() < deadline {
            match child.try_wait() {
                Ok(Some(exit)) => {
                    status = Some(exit);
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
    }
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    text.filter(|_| status.is_some_and(|s| s.success()))
}

/// LLDP neighbors of `netdevs` from lldpd (see `parse_lldp`); empty when lldpctl is missing, fails,
/// or has not answered and exited within two seconds.
#[cfg(target_os = "linux")]
fn lldp_neighbors(netdevs: &[String]) -> std::collections::BTreeMap<String, Vec<String>> {
    if netdevs.is_empty() {
        return Default::default();
    }
    let mut command = std::process::Command::new("lldpctl");
    command.args(["-f", "keyvalue"]).args(netdevs);
    bounded_output(command, std::time::Duration::from_secs(2))
        .map(|text| parse_lldp(&text, netdevs))
        .unwrap_or_default()
}

impl Endpoint {
    fn network(&self) -> Option<(u32, u8)> {
        self.ipv4
            .map(|(address, prefix)| (u32::from(address) & ipv4_subnet_mask(prefix), prefix))
    }
}

/// IPv4 subnet mask for a prefix length in 0..=32, shared by route planning and `flare doctor`.
pub fn ipv4_subnet_mask(prefix: u8) -> u32 {
    u32::MAX.checked_shl(32 - u32::from(prefix)).unwrap_or(0)
}

/// A host's restriction of discovery to named RDMA devices, and the IP traffic class of the
/// packets its queue pairs send. Device names and switch QoS are properties of each host and its
/// fabric, so every host supplies its own selection rather than following another rank's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    /// The devices this host may use. Empty selects every eligible device, as discovery does
    /// without a selection.
    pub devices: Vec<String>,
    /// The IP traffic class byte (DSCP in the upper six bits, ECN in the lower two) of every queue
    /// pair's packets. Zero sends best-effort traffic.
    pub traffic_class: u8,
}

impl Selection {
    /// Checks the device list alone, before any device is opened: at most `MAX_DEVICES` names,
    /// each a nonempty bare device name, none twice. Discovery checks the rest against the host.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let devices = &self.devices;
        if devices.len() > MAX_DEVICES {
            return Err(format!(
                "names {} devices; a host opens at most {MAX_DEVICES}",
                devices.len()
            ));
        }
        for (index, name) in devices.iter().enumerate() {
            if name.is_empty() || name.trim() != name || name.contains('/') {
                return Err(format!("{name:?} is not an RDMA device name"));
            }
            if devices[..index].contains(name) {
                return Err(format!("names {name} twice"));
            }
        }
        Ok(())
    }
}

/// This host's RoCE devices in name order, and the per-device RoCEv2 GID indices and traffic class
/// they use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fabric {
    pub gid_indices: Vec<u32>,
    pub traffic_class: u32,
    pub endpoints: Vec<Endpoint>,
}

/// How the ranks of a multi-host core link over RoCE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Every rank links to every other rank.
    Mesh,
    /// Experimental ring in rank order: each rank links to its two neighbors and the native proxy
    /// forwards writes to every other rank around the shorter arc.
    Ring,
    /// Experimental chain in rank order: a ring with no link between rank 0 and the last rank, so
    /// the ends have one neighbor and the proxy forwards along the chain.
    Chain,
    /// Experimental hardware-hairpin ring in rank order: hosts are cabled as a physical ring,
    /// intermediate ConnectX-7 NICs forward non-neighbor RoCEv2 packets in hardware (`skip_sw`
    /// `in_hw`), and every rank opens direct queue pairs to every peer without CPU proxy relaying.
    HairpinRing,
    /// Experimental hardware-hairpin chain in rank order: hosts are cabled as an open physical
    /// chain (`0 - 1 - ... - (N-1)` with no closing link between rank 0 and rank `N-1`),
    /// intermediate ConnectX-7 NICs forward non-neighbor RoCEv2 packets in hardware (`skip_sw`
    /// `in_hw`), and every rank opens direct queue pairs to every peer without CPU proxy relaying.
    HairpinChain,
}

impl Shape {
    /// The shape three command-line flags select; mutually exclusive topology flags (`ring`,
    /// `chain`) and the `--roce-proxy` modifier are checked by the CLI. Both `--roce-ring` and
    /// `--roce-chain` default to hardware hairpin (`HairpinRing` / `HairpinChain`); `proxy`
    /// selects the host CPU proxy relay (`Ring` / `Chain`).
    pub fn from_flags(ring: bool, chain: bool, proxy: bool) -> Self {
        if chain {
            if proxy {
                Shape::Chain
            } else {
                Shape::HairpinChain
            }
        } else if ring {
            if proxy {
                Shape::Ring
            } else {
                Shape::HairpinRing
            }
        } else {
            Shape::Mesh
        }
    }

    /// The shape recorded by persisted booleans (`ring`, `chain`, `hairpin`) such as Orbit
    /// grants/specs or distribution topologies. Rejects contradictory combinations (`ring && chain`,
    /// or `hairpin && !ring && !chain`).
    pub fn from_persisted(ring: bool, chain: bool, hairpin: bool) -> Result<Self> {
        if ring && chain {
            return Err(failure("RoCE topology selects both ring and chain"));
        }
        if hairpin && !ring && !chain {
            return Err(failure("RoCE hardware hairpin requires ring or chain"));
        }
        Ok(Self::from_flags(ring, chain, !hairpin))
    }

    /// The command-line flags that round-trip through [`Shape::from_flags`].
    pub fn flags(self) -> &'static [&'static str] {
        match self {
            Shape::Mesh => &[],
            Shape::HairpinRing => &["--roce-ring"],
            Shape::Ring => &["--roce-ring", "--roce-proxy"],
            Shape::HairpinChain => &["--roce-chain"],
            Shape::Chain => &["--roce-chain", "--roce-proxy"],
        }
    }

    /// Decompose `self` into `(ring, chain, proxy, hairpin)` booleans matching
    /// [`Shape::from_flags`] and [`Shape::from_persisted`].
    pub fn to_flags(self) -> (bool, bool, bool, bool) {
        match self {
            Shape::Mesh => (false, false, false, false),
            Shape::Ring => (true, false, true, false),
            Shape::Chain => (false, true, true, false),
            Shape::HairpinRing => (true, false, false, true),
            Shape::HairpinChain => (false, true, false, true),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Shape::Mesh => "mesh",
            Shape::Ring => "ring",
            Shape::Chain => "chain",
            Shape::HairpinRing => "hairpin-ring",
            Shape::HairpinChain => "hairpin-chain",
        }
    }

    /// Whether this shape routes multi-hop peers through intermediate NIC hardware hairpinning.
    pub fn is_hairpin(self) -> bool {
        matches!(self, Shape::HairpinRing | Shape::HairpinChain)
    }

    /// Whether the native proxy relays writes between ranks that hold no direct link.
    pub fn relays(self) -> bool {
        matches!(self, Shape::Ring | Shape::Chain)
    }

    /// Validate that `world` ranks can serve under this RoCE shape.
    pub fn validate_serving_world(self, world: usize) -> Result<()> {
        if self == Shape::Mesh {
            return Ok(());
        }
        if !(2..=16).contains(&world) {
            return Err(failure("experimental RoCE ring requires 2..16 ranks"));
        }
        if self.is_hairpin() && world > 4 {
            return Err(failure(
                "hardware-hairpin RoCE ring/chain supports at most 4 ranks; use --roce-proxy for 5..16 ranks",
            ));
        }
        Ok(())
    }

    /// Validate that a core's captured RoCE collectives can replay under this shape.
    /// Closed-ring 1-hop kernels (`KIND_RING2_STEP1/2`, `KIND_RING_RS/AG/RSAG`) require
    /// `Shape::Ring` (`ring.is_some() && !ring_open` in `helios::execution::roce_proxy`).
    pub fn validate_serving_collectives(self, requires_closed_ring_proxy: bool) -> Result<()> {
        if requires_closed_ring_proxy && self != Shape::Ring {
            return Err(failure(format!(
                "core contains closed-ring 1-hop RoCE collective kernels that cannot replay with {}; relaunch with --roce-ring --roce-proxy",
                self.name()
            )));
        }
        Ok(())
    }

    /// Whether `rank` holds a direct queue pair to `peer` among `world` ranks; a rank never links
    /// to itself.
    pub fn linked(self, rank: usize, peer: usize, world: usize) -> bool {
        match self {
            Shape::Mesh | Shape::HairpinRing | Shape::HairpinChain => peer != rank,
            Shape::Ring => {
                peer != rank && (peer == (rank + 1) % world || peer == (rank + world - 1) % world)
            }
            Shape::Chain => peer + 1 == rank || peer == rank + 1,
        }
    }
}

/// Which links may carry rails.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Links {
    /// Every verified link. A peer reached over a direct cable (devices that are LLDP neighbors, or
    /// a subnet held by fewer ranks than the world) is reached over it rather than over a subnet
    /// every rank holds (a switch).
    #[default]
    All,
    /// Only subnets every rank holds, between devices that are not LLDP neighbors, as if the fabric
    /// were a switch alone: direct cables carry no rails. With two ranks every subnet joins both,
    /// so only LLDP identifies a cable. A device without a known subnet outside link-local space
    /// carries no rails, since nothing shows that its link joins every rank.
    Shared,
}

impl Links {
    /// The links a command-line flag selects.
    pub fn from_switch_only(switch_only: bool) -> Self {
        if switch_only {
            Links::Shared
        } else {
            Links::All
        }
    }
}

/// The devices this rank opens and, per peer, the (local, remote) device indexes of each rail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub hcas: Vec<String>,
    pub gid_indices: Vec<u32>,
    pub traffic_class: u32,
    pub rails: usize,
    pub routes: Vec<Vec<(u32, u32)>>,
    /// Per peer, whether every rail rides a direct cable as inferred from the endpoint records:
    /// devices that are LLDP neighbors, or, with three or more ranks, a subnet held by fewer ranks
    /// than the world. It does not verify that the cable carries traffic.
    pub direct: Vec<bool>,
    /// Per peer, whether traffic rides intermediate NIC hardware hairpin transit (as opposed to a
    /// direct neighbor cable or an end-to-end switched subnet). Only true for non-neighbor peers
    /// under `Shape::HairpinRing` or `Shape::HairpinChain` that lack a direct end-to-end route.
    pub hairpin_transit: Vec<bool>,
    pub shape: Shape,
    pub links: Links,
}

impl Topology {
    /// Each linked peer with the local devices carrying its rails, in rail order, marked `direct`
    /// when every rail rides a direct cable, for example `rank 1 direct roceP2p1s0f1,rocep1s0f1`.
    pub fn peer_routes(&self) -> Vec<String> {
        self.routes
            .iter()
            .enumerate()
            .filter(|(_, links)| !links.is_empty())
            .map(|(peer, links)| {
                let devices: Vec<&str> = links
                    .iter()
                    .map(|&(local, _)| self.hcas[local as usize].as_str())
                    .collect();
                let direct = if self.direct.get(peer) == Some(&true) {
                    " direct"
                } else {
                    ""
                };
                format!("rank {peer}{direct} {}", devices.join(","))
            })
            .collect()
    }
}

fn read(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_owned())
}

/// The IPv4 address an IPv4-mapped GID (::ffff:a.b.c.d) holds.
fn mapped_ipv4(gid: &str) -> Option<Ipv4Addr> {
    let hex: String = gid.chars().filter(|c| *c != ':').collect();
    if hex.len() != 32
        || !hex[..20].bytes().all(|b| b == b'0')
        || !hex[20..24].eq_ignore_ascii_case("ffff")
    {
        return None;
    }
    u32::from_str_radix(&hex[24..], 16).ok().map(Ipv4Addr::from)
}

/// Whether serving and `flare doctor` consider port 1 active, from the RDMA device's sysfs directory.
pub fn port1_active(device: &Path) -> std::io::Result<bool> {
    std::fs::read_to_string(device.join("ports/1/state")).map(|state| state.contains("ACTIVE"))
}

/// Whether port 1 advertises an IPv4-mapped RoCEv2 GID at the given index.
fn has_rocev2_ipv4_gid(device: &Path, index: u32) -> bool {
    let port = device.join("ports/1");
    read(&port.join(format!("gid_attrs/types/{index}")))
        .is_some_and(|kind| kind.eq_ignore_ascii_case("RoCE v2"))
        && read(&port.join(format!("gids/{index}")))
            .as_deref()
            .and_then(mapped_ipv4)
            .is_some()
}

/// Discover the RoCE devices under `root` (normally /sys/class/infiniband): every device whose
/// port 1 is active and holds a RoCEv2 IPv4 GID, restricted to `selection.devices` when it names
/// any. A named device that does not exist, whose port 1 is not active, or that holds no RoCEv2
/// IPv4 GID is an error naming it rather than a device silently left out. Each active device
/// selects index 3 when it has a RoCEv2 IPv4 GID there, otherwise its own lowest index with a
/// RoCEv2 IPv4 GID. The fabric carries `selection.traffic_class`. `prefix` gives a network
/// device's prefix length for an address it holds, and `lldp` the LLDP neighbor MAC addresses of
/// each listed network device (see `parse_lldp`).
pub fn discover_in(
    root: &Path,
    selection: &Selection,
    prefix: impl Fn(&str, Ipv4Addr) -> Option<u8>,
    lldp: impl Fn(&[String]) -> std::collections::BTreeMap<String, Vec<String>>,
) -> Result<Fabric> {
    let mut names: Vec<String> = std::fs::read_dir(root)
        .map_err(|error| {
            failure(format!(
                "cannot list RDMA devices in {}: {error}",
                root.display()
            ))
        })?
        .filter_map(|entry| {
            entry
                .ok()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
        })
        .collect();
    names.sort();
    let roce_v2_ipv4 = |name: &str, index: u32| has_rocev2_ipv4_gid(&root.join(name), index);
    let pick_gid_index = |name: &str| {
        if roce_v2_ipv4(name, PREFERRED_GID_INDEX) {
            Some(PREFERRED_GID_INDEX)
        } else {
            (0..GID_TABLE).find(|&index| roce_v2_ipv4(name, index))
        }
    };
    selection
        .validate()
        .map_err(|problem| failure(format!("the RoCE device selection {problem}")))?;
    for name in &selection.devices {
        let problem = if !names.contains(name) {
            "is not an RDMA device on this host"
        } else if !port1_active(&root.join(name)).unwrap_or(false) {
            "has no active port 1"
        } else if pick_gid_index(name).is_none() {
            "has no RoCEv2 IPv4 GID"
        } else {
            continue;
        };
        return Err(failure(format!("selected RoCE device {name} {problem}")));
    }
    names.retain(|name| {
        (selection.devices.is_empty() || selection.devices.contains(name))
            && port1_active(&root.join(name)).unwrap_or(false)
    });
    let devices: Vec<(&String, u32, Option<String>)> = names
        .iter()
        .filter_map(|name| {
            let gid = pick_gid_index(name)?;
            let port = root.join(name).join("ports/1");
            Some((
                name,
                gid,
                read(&port.join(format!("gid_attrs/ndevs/{gid}"))),
            ))
        })
        .take(MAX_DEVICES)
        .collect();
    if devices.is_empty() {
        return Err(failure("no active RDMA device has a RoCEv2 IPv4 GID"));
    }
    let gid_indices: Vec<u32> = devices.iter().map(|(_, gid, _)| *gid).collect();
    let netdevs: Vec<String> = devices.iter().filter_map(|(_, _, n)| n.clone()).collect();
    let mut neighbors = lldp(&netdevs);
    let endpoints: Vec<Endpoint> = devices
        .into_iter()
        .map(|(name, gid, netdev)| {
            let port = root.join(name).join("ports/1");
            let address = read(&port.join(format!("gids/{gid}")))
                .as_deref()
                .and_then(mapped_ipv4);
            let ipv4 = address
                .zip(netdev.as_deref())
                .and_then(|(address, netdev)| prefix(netdev, address).map(|p| (address, p)));
            // The network device sits under the RDMA device's PCI function.
            let net_dir = netdev
                .as_deref()
                .map(|netdev| root.join(name).join(format!("device/net/{netdev}")));
            let mac = net_dir
                .as_deref()
                .and_then(|dir| read(&dir.join("address")))
                .as_deref()
                .and_then(mac_address);
            let phys_port = net_dir.as_deref().and_then(|dir| {
                let switch_id = read(&dir.join("phys_switch_id"))?;
                let port_name = read(&dir.join("phys_port_name"))?;
                physical_port(&format!("{switch_id}:{port_name}"))
            });
            Endpoint {
                name: name.clone(),
                ipv4,
                link: pcie_link(root, name),
                mac,
                neighbors: netdev
                    .and_then(|netdev| neighbors.remove(&netdev))
                    .unwrap_or_default(),
                port: phys_port,
            }
        })
        .collect();
    Ok(Fabric {
        gid_indices,
        traffic_class: u32::from(selection.traffic_class),
        endpoints,
    })
}

/// The prefix length of the IPv4 address `address` on network device `device`, from getifaddrs.
#[cfg(target_os = "linux")]
fn interface_prefix(device: &str, address: Ipv4Addr) -> Option<u8> {
    let mut list: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills a list this function frees before returning; it reads entries only
    // while the list is live and checks every pointer it dereferences.
    unsafe {
        if libc::getifaddrs(&mut list) != 0 {
            return None;
        }
        let mut found = None;
        let mut entry = list;
        while !entry.is_null() {
            let item = &*entry;
            entry = item.ifa_next;
            if item.ifa_addr.is_null()
                || item.ifa_netmask.is_null()
                || (*item.ifa_addr).sa_family as i32 != libc::AF_INET
            {
                continue;
            }
            if std::ffi::CStr::from_ptr(item.ifa_name).to_str() != Ok(device) {
                continue;
            }
            let held = &*(item.ifa_addr as *const libc::sockaddr_in);
            if Ipv4Addr::from(u32::from_be(held.sin_addr.s_addr)) != address {
                continue;
            }
            let mask = &*(item.ifa_netmask as *const libc::sockaddr_in);
            found = Some(u32::from_be(mask.sin_addr.s_addr).count_ones() as u8);
            break;
        }
        libc::freeifaddrs(list);
        found
    }
}

/// Discover this host's RoCE devices within `selection`.
#[cfg(target_os = "linux")]
pub fn discover(selection: &Selection) -> Result<Fabric> {
    discover_in(
        Path::new("/sys/class/infiniband"),
        selection,
        interface_prefix,
        lldp_neighbors,
    )
}

/// Encode endpoints for the rendezvous exchange, one line per device: its name; `address/prefix`,
/// or `-` without an IPv4 GID; its PCIe link (domain:bus:device); its network device's MAC
/// address; its comma-separated LLDP neighbor MAC addresses; and its physical port identifier
/// (`phys_switch_id:phys_port_name`). Unknown fields are `-`, and unknown trailing fields after the
/// PCIe link are omitted. Every line has at least three fields, so builds that read only a name and
/// an address reject it instead of planning other rails.
pub fn encode(endpoints: &[Endpoint]) -> Vec<u8> {
    endpoints
        .iter()
        .map(|e| {
            let address = match e.ipv4 {
                Some((address, prefix)) => format!("{address}/{prefix}"),
                None => "-".to_owned(),
            };
            let mut fields = vec![
                e.name.clone(),
                address,
                e.link.clone().unwrap_or_else(|| "-".into()),
                e.mac.clone().unwrap_or_else(|| "-".into()),
                if e.neighbors.is_empty() {
                    "-".into()
                } else {
                    e.neighbors.join(",")
                },
                e.port.clone().unwrap_or_else(|| "-".into()),
            ];
            while fields.len() > 3 && fields.last().is_some_and(|f| f == "-") {
                fields.pop();
            }
            format!("{}\n", fields.join(" "))
        })
        .collect::<String>()
        .into_bytes()
}

/// Decode one rank's endpoints. A line with only a name and an address comes from a build that
/// plans rails without PCIe links or LLDP neighbors, which would choose other rails than this one,
/// so it is rejected.
pub fn decode(bytes: &[u8]) -> Result<Vec<Endpoint>> {
    let text = std::str::from_utf8(bytes).map_err(|_| failure("RoCE endpoints are not text"))?;
    text.lines()
        .map(|line| {
            if line.split(' ').count() == 2 {
                return Err(failure(
                    "RoCE endpoint record has no PCIe link field: its rank runs a build that \
                     plans rails from addresses alone, and every rank needs a build that records \
                     PCIe links and LLDP neighbors",
                ));
            }
            let mut fields = line.split(' ');
            let (Some(name), Some(address), Some(link), mac, neighbors, port, None) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next().filter(|f| *f != "-"),
                fields.next().filter(|f| *f != "-"),
                fields.next().filter(|f| *f != "-"),
                fields.next(),
            ) else {
                return Err(failure("malformed RoCE endpoint"));
            };
            let link = Some(link).filter(|f| *f != "-");
            if link.is_some_and(|link| link.matches(':').count() != 2) {
                return Err(failure("malformed RoCE endpoint PCIe link"));
            }
            let mac = mac
                .map(|mac| mac_address(mac).ok_or_else(|| failure("malformed RoCE endpoint MAC")))
                .transpose()?;
            let neighbors = neighbors
                .map(|list| {
                    list.split(',')
                        .map(|mac| {
                            mac_address(mac)
                                .ok_or_else(|| failure("malformed RoCE endpoint LLDP neighbor"))
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?
                .unwrap_or_default();
            let port = port
                .map(|port| {
                    physical_port(port)
                        .ok_or_else(|| failure("malformed RoCE endpoint physical port"))
                })
                .transpose()?;
            let ipv4 = match address {
                "-" => None,
                _ => {
                    let (ip, prefix) = address
                        .split_once('/')
                        .ok_or_else(|| failure("malformed RoCE endpoint"))?;
                    let ip = ip
                        .parse()
                        .map_err(|_| failure("malformed RoCE endpoint address"))?;
                    let prefix: u8 = prefix
                        .parse()
                        .map_err(|_| failure("malformed RoCE endpoint prefix"))?;
                    if prefix > 32 {
                        return Err(failure("malformed RoCE endpoint prefix"));
                    }
                    Some((ip, prefix))
                }
            };
            Ok(Endpoint {
                name: name.to_owned(),
                ipv4,
                link: link.map(str::to_owned),
                mac,
                neighbors,
                port,
            })
        })
        .collect()
}

fn same_link(a: &Endpoint, b: &Endpoint) -> bool {
    matches!((a.network(), b.network()), (Some(x), Some(y)) if x == y)
}

/// Whether either device lists the other's MAC address among its LLDP neighbors: LLDP frames do
/// not cross a bridge, so the two devices share a cable. Callers compare devices of different ranks.
fn lldp_adjacent(a: &Endpoint, b: &Endpoint) -> bool {
    let lists =
        |x: &Endpoint, y: &Endpoint| y.mac.as_ref().is_some_and(|m| x.neighbors.contains(m));
    lists(a, b) || lists(b, a)
}

/// Whether any device of one rank is an LLDP neighbor of a device of another rank.
fn any_lldp_adjacency(endpoints: &[Vec<Endpoint>]) -> bool {
    (0..endpoints.len()).any(|a| {
        (a + 1..endpoints.len()).any(|b| {
            endpoints[a]
                .iter()
                .any(|x| endpoints[b].iter().any(|y| lldp_adjacent(x, y)))
        })
    })
}

/// Whether `network` lies in IPv4 link-local space (169.254.0.0/16). Hosts using link-local
/// addressing share that subnet whether or not their ports are linked. Route planning and
/// `flare doctor` use the same link-local classification.
pub fn link_local((address, prefix): (u32, u8)) -> bool {
    prefix >= 16 && address & 0xffff_0000 == 0xa9fe_0000
}

/// Per IPv4 network, the number of ranks holding an address on it. A link-local network counts
/// as held by every rank, since sharing it does not imply a cable.
fn breadths(endpoints: &[Vec<Endpoint>]) -> std::collections::BTreeMap<(u32, u8), usize> {
    let world = endpoints.len();
    let mut counts = std::collections::BTreeMap::new();
    for devices in endpoints {
        let networks: std::collections::BTreeSet<_> =
            devices.iter().filter_map(Endpoint::network).collect();
        for network in networks {
            *counts.entry(network).or_insert(0) += 1;
        }
    }
    for (network, count) in counts.iter_mut() {
        if link_local(*network) {
            *count = world;
        }
    }
    counts
}

/// How many of `devices` share a known PCIe link with an earlier one.
fn shared_links<'a>(devices: impl IntoIterator<Item = &'a Endpoint>) -> usize {
    let known: Vec<&str> = devices
        .into_iter()
        .filter_map(|d| d.link.as_deref())
        .collect();
    let distinct: std::collections::BTreeSet<&str> = known.iter().copied().collect();
    known.len() - distinct.len()
}

/// How many of `devices` share a known physical network port with an earlier one.
fn shared_ports<'a>(devices: impl IntoIterator<Item = &'a Endpoint>) -> usize {
    let known: Vec<&str> = devices
        .into_iter()
        .filter_map(|d| d.port.as_deref())
        .collect();
    let distinct: std::collections::BTreeSet<&str> = known.iter().copied().collect();
    known.len() - distinct.len()
}

/// True when rail `h` can pair device `h` with device `h` between every pair of ranks, no rank's
/// rail devices share a PCIe link or physical port, no devices of two ranks are LLDP neighbors (a
/// cable that per-peer pairing prefers or, with `Links::Shared`, avoids), and, when `links` admits
/// direct cables, no subnet links some ranks but not all of them (a direct cable that per-peer
/// pairing prefers). No rail device may have a link-local address, which links only LLDP neighbors,
/// and LLDP neighbors already rule index pairing out. With `Links::Shared`, every rail device must
/// also have a known address, so that each rail verifiably rides a subnet every rank holds.
fn index_pairing_valid(
    endpoints: &[Vec<Endpoint>],
    rails: usize,
    breadths: &std::collections::BTreeMap<(u32, u8), usize>,
    links: Links,
) -> bool {
    let world = endpoints.len();
    if links == Links::All
        && breadths
            .values()
            .any(|&breadth| 2 <= breadth && breadth < world)
    {
        return false;
    }
    if any_lldp_adjacency(endpoints) {
        return false;
    }
    if endpoints.iter().any(|devices| devices.len() < rails) {
        return false;
    }
    if endpoints
        .iter()
        .any(|devices| shared_links(&devices[..rails]) != 0 || shared_ports(&devices[..rails]) != 0)
    {
        return false;
    }
    if endpoints.iter().any(|devices| {
        devices[..rails].iter().any(|d| match d.network() {
            Some(network) => link_local(network),
            None => links == Links::Shared,
        })
    }) {
        return false;
    }
    for a in 0..endpoints.len() {
        for b in a + 1..endpoints.len() {
            for h in 0..rails {
                let (x, y) = (&endpoints[a][h], &endpoints[b][h]);
                // A device without an IPv4 GID cannot be checked: trust the device order.
                if x.ipv4.is_some() && y.ipv4.is_some() && !same_link(x, y) {
                    return false;
                }
            }
        }
    }
    true
}

/// (unverified, not LLDP neighbors, subnet breadth, network, lower address, higher address) of a
/// candidate link.
type Key = (u32, u32, u64, u64, u64, u64);

/// The `rails` candidates with distinct local and remote devices that use the most verified
/// links, then the fewest rails sharing a PCIe link at either end (`local` and `remote` name the
/// devices), then the most links between LLDP neighbors, then the narrowest subnets (smallest
/// total breadth), then the fewest rails sharing a physical port at either end, ties broken by the
/// smallest sorted keys; None when no such set exists.
fn best_matching(
    candidates: &[(Key, u32, u32)],
    rails: usize,
    local: &[Endpoint],
    remote: &[Endpoint],
) -> Option<Vec<(u32, u32)>> {
    let mut best: Option<((u32, usize, u32, u64, usize, Vec<Key>), Vec<(u32, u32)>)> = None;
    let mut visit = |combo: &[usize]| {
        let chosen: Vec<_> = combo.iter().map(|&i| candidates[i]).collect();
        let locals: std::collections::BTreeSet<_> = chosen.iter().map(|c| c.1).collect();
        let remotes: std::collections::BTreeSet<_> = chosen.iter().map(|c| c.2).collect();
        if locals.len() < rails || remotes.len() < rails {
            return;
        }
        let shared = shared_links(chosen.iter().filter_map(|c| local.get(c.1 as usize)))
            + shared_links(chosen.iter().filter_map(|c| remote.get(c.2 as usize)));
        let shared_port = shared_ports(chosen.iter().filter_map(|c| local.get(c.1 as usize)))
            + shared_ports(chosen.iter().filter_map(|c| remote.get(c.2 as usize)));
        let score = (
            chosen.iter().map(|c| c.0.0).sum(),
            shared,
            chosen.iter().map(|c| c.0.1).sum(),
            chosen.iter().map(|c| c.0.2).sum(),
            shared_port,
            chosen.iter().map(|c| c.0).collect(),
        );
        if best.as_ref().is_none_or(|(current, _)| score < *current) {
            best = Some((score, chosen.iter().map(|c| (c.1, c.2)).collect()));
        }
    };
    // Combinations in lexicographic order, as itertools.combinations yields them.
    let n = candidates.len();
    if rails == 0 || rails > n {
        return None;
    }
    let mut index: Vec<usize> = (0..rails).collect();
    loop {
        visit(&index);
        let Some(i) = (0..rails).rev().find(|&i| index[i] != i + n - rails) else {
            break;
        };
        index[i] += 1;
        for j in i + 1..rails {
            index[j] = index[j - 1] + 1;
        }
    }
    best.map(|(_, links)| links)
}

/// Route planning over every rank's endpoints: subnet breadths and whether index pairing applies
/// are properties of the whole fabric, so every rank and every peer see the same ones.
struct Planner<'a> {
    endpoints: &'a [Vec<Endpoint>],
    breadths: std::collections::BTreeMap<(u32, u8), usize>,
    rails: usize,
    links: Links,
    index_pairing: bool,
}

impl<'a> Planner<'a> {
    fn new(endpoints: &'a [Vec<Endpoint>], rails: usize, links: Links) -> Result<Self> {
        if !(1..=MAX_RAILS).contains(&rails) {
            return Err(failure("invalid RoCE route request"));
        }
        let breadths = breadths(endpoints);
        let index_pairing = index_pairing_valid(endpoints, rails, &breadths, links);
        Ok(Self {
            endpoints,
            breadths,
            rails,
            links,
            index_pairing,
        })
    }

    /// The (local device, remote device) indexes carrying each rail from `rank` to `peer`.
    fn peer(&self, rank: usize, peer: usize) -> Result<Vec<(u32, u32)>> {
        let rails = self.rails;
        if rank >= self.endpoints.len() || peer >= self.endpoints.len() {
            return Err(failure("invalid RoCE route request"));
        }
        if peer == rank {
            return Ok(Vec::new());
        }
        if self.index_pairing {
            return Ok((0..rails as u32).map(|h| (h, h)).collect());
        }
        let (local, remote) = (&self.endpoints[rank], &self.endpoints[peer]);
        let world = self.endpoints.len();
        // Verified same-subnet links keyed by LLDP adjacency and subnet breadth (a cable precedes a
        // switch), network and the link's two addresses. Keys are symmetric. A link-local pair is
        // a link only when its devices are LLDP neighbors. Links::Shared admits only subnets every
        // rank holds between devices that are not LLDP neighbors.
        let mut candidates: Vec<(Key, u32, u32)> = Vec::new();
        let mut unverified_link_local = false;
        for (l, x) in local.iter().enumerate() {
            for (r, y) in remote.iter().enumerate() {
                if !same_link(x, y) {
                    continue;
                }
                let network = x.network().unwrap();
                let breadth = self.breadths[&network];
                let adjacent = lldp_adjacent(x, y);
                if link_local(network) && !adjacent {
                    unverified_link_local = true;
                    continue;
                }
                if self.links == Links::Shared && (breadth < world || adjacent) {
                    continue;
                }
                let (a, b) = (
                    u32::from(x.ipv4.unwrap().0) as u64,
                    u32::from(y.ipv4.unwrap().0) as u64,
                );
                candidates.push((
                    (
                        0,
                        u32::from(!adjacent),
                        breadth as u64,
                        network.0 as u64,
                        a.min(b),
                        a.max(b),
                    ),
                    l as u32,
                    r as u32,
                ));
            }
        }
        // Same-index pairs without an IPv4 GID at either end are trusted in device order. Their
        // subnet is unknown, so Links::Shared cannot admit them.
        if self.links == Links::All {
            for h in 0..local.len().min(remote.len()) {
                if local[h].ipv4.is_none() || remote[h].ipv4.is_none() {
                    candidates.push(((1, 1, 0, h as u64, 0, 0), h as u32, h as u32));
                }
            }
        }
        candidates.sort();
        best_matching(&candidates, rails, local, remote).ok_or_else(|| {
            let reach = (1..rails).rev().find(|&k| best_matching(&candidates, k, local, remote).is_some()).unwrap_or(0);
            let hint = if unverified_link_local {
                "; link-local addresses link only devices that are LLDP neighbors"
            } else {
                ""
            };
            failure(format!(
                "rank {rank}: {reach} of {rails} RoCE rails have a link to rank {peer}{hint}; local {local:?}, remote {remote:?}"
            ))
        })
    }
}

/// Per peer, the (local device, remote device) indexes carrying each rail; empty for `rank`.
pub fn plan_routes(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    rails: usize,
    links: Links,
) -> Result<Vec<Vec<(u32, u32)>>> {
    if rank >= endpoints.len() {
        return Err(failure("invalid RoCE route request"));
    }
    let planner = Planner::new(endpoints, rails, links)?;
    (0..endpoints.len())
        .map(|peer| planner.peer(rank, peer))
        .collect()
}

/// The rails from `rank` to `peer` alone, planned over every rank's endpoints exactly as
/// `plan_routes` plans them, so that a caller connecting one pair at a time (fabric TCP transfers)
/// uses the links the RDMA transport uses.
pub fn plan_link(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    peer: usize,
    rails: usize,
    links: Links,
) -> Result<Vec<(u32, u32)>> {
    Planner::new(endpoints, rails, links)?.peer(rank, peer)
}

/// Per peer of `rank`, whether every rail rides a direct 1-hop physical cable (not a multi-hop
/// hardware-hairpin transit route): its two devices are LLDP neighbors, or, with three or more
/// ranks, both ends share a subnet narrower than the world.
fn direct_peers(endpoints: &[Vec<Endpoint>], rank: usize, routes: &[Vec<(u32, u32)>]) -> Vec<bool> {
    let world = endpoints.len();
    let breadths = breadths(endpoints);
    routes
        .iter()
        .enumerate()
        .map(|(peer, links)| {
            !links.is_empty()
                && links.iter().all(|&(local, remote)| {
                    let x = &endpoints[rank][local as usize];
                    let y = &endpoints[peer][remote as usize];
                    lldp_adjacent(x, y)
                        || (world > 2
                            && same_link(x, y)
                            && x.network()
                                .is_some_and(|network| breadths[&network] < world))
                })
        })
        .collect()
}

/// Pair rails for two opposite ranks (`dist_cw == dist_ccw`) in a hardware-hairpin ring.
/// Rail 0 rides the clockwise arc from `a` to `b`; when a second rail is present, Rail 1 rides
/// the opposite counter-clockwise arc. Searches all clockwise and counter-clockwise rail slots so
/// hybrid topologies never emit duplicate HCAs (`l0 == l1` or `r0 == r1`), preferring distinct
/// PCIe links and physical ports at both ends. Callers pass `a < b` and mirror pairs when
/// `rank > peer` so both ends agree.
fn hairpin_equal_arc_pair(
    endpoints: &[Vec<Endpoint>],
    a: usize,
    b: usize,
    cw_a: &[u32],
    ccw_a: &[u32],
    cw_b: &[u32],
    ccw_b: &[u32],
    rails: usize,
) -> Result<Vec<(u32, u32)>> {
    if rails > 2 {
        return Err(failure(format!(
            "equal-arc hairpin pairing supports at most 2 rails, got {rails}"
        )));
    }
    if rails == 1 {
        return Ok(vec![(cw_a[0], ccw_b[0])]);
    }
    let mut best: Option<((usize, usize, usize, usize, usize), [(u32, u32); 2])> = None;
    for i in 0..rails {
        let (l0, r0) = (cw_a[i], ccw_b[i]);
        for j in 0..rails {
            let (l1, r1) = (ccw_a[j], cw_b[j]);
            if l0 == l1 || r0 == r1 {
                continue;
            }
            let shared_link = shared_links([&endpoints[a][l0 as usize], &endpoints[a][l1 as usize]])
                + shared_links([&endpoints[b][r0 as usize], &endpoints[b][r1 as usize]]);
            let shared_port = shared_ports([&endpoints[a][l0 as usize], &endpoints[a][l1 as usize]])
                + shared_ports([&endpoints[b][r0 as usize], &endpoints[b][r1 as usize]]);
            let same_slot = usize::from(i == j);
            let score = (shared_link, shared_port, same_slot, i, j);
            if best.as_ref().is_none_or(|(current, _)| score < *current) {
                best = Some((score, [(l0, r0), (l1, r1)]));
            }
        }
    }
    best.map(|(_, pairs)| pairs.to_vec()).ok_or_else(|| {
        failure(format!(
            "ranks {a} and {b} lack distinct RoCE devices across equal-arc hairpin rails"
        ))
    })
}

/// Try to route `(rank, peer)` directly end to end over a shared switched subnet (or direct link)
/// without stitching intermediate hairpin hops. Returns `Some(pairs)` when `planner.peer` finds a
/// complete `rails`-wide verified matching (or index pairing applies), so both endpoints of every
/// rail share a subnet and both ranks agree symmetrically.
fn direct_end_to_end_pair(
    planner: &Planner<'_>,
    rank: usize,
    peer: usize,
) -> Option<Vec<(u32, u32)>> {
    let pairs = planner.peer(rank, peer).ok()?;
    if planner.index_pairing
        || pairs.iter().all(|&(l, r)| {
            same_link(
                &planner.endpoints[rank][l as usize],
                &planner.endpoints[peer][r as usize],
            )
        })
    {
        Some(pairs)
    } else {
        None
    }
}

/// Plan direct all-to-all routes and per-peer hardware-hairpin transit flags for a hardware-hairpin
/// ring: switch-only or directly reachable non-neighbor pairs are planned end to end without
/// hairpin transit; remaining non-neighbors pair each rank's arc-entry device with the peer's
/// arc-exit device so intermediate ConnectX-7 NICs hairpin transit RoCEv2 packets in hardware.
fn plan_hairpin_ring_routes(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    rails: usize,
    links: Links,
) -> Result<(Vec<Vec<(u32, u32)>>, Vec<bool>)> {
    let world = endpoints.len();
    let planner = Planner::new(endpoints, rails, links)?;
    if links == Links::Shared {
        let routes = (0..world)
            .map(|peer| planner.peer(rank, peer))
            .collect::<Result<Vec<_>>>()?;
        return Ok((routes, vec![false; world]));
    }
    let cw_edges: Vec<Vec<(u32, u32)>> = (0..world)
        .map(|r| planner.peer(r, (r + 1) % world))
        .collect::<Result<Vec<_>>>()?;
    let cw_out: Vec<Vec<u32>> = cw_edges
        .iter()
        .map(|edge| edge.iter().map(|&(l, _)| l).collect())
        .collect();
    let ccw_out: Vec<Vec<u32>> = (0..world)
        .map(|r| {
            cw_edges[(r + world - 1) % world]
                .iter()
                .map(|&(_, rem)| rem)
                .collect()
        })
        .collect();
    let mut routes = Vec::with_capacity(world);
    let mut transit = vec![false; world];
    for peer in 0..world {
        if peer == rank {
            routes.push(Vec::new());
            continue;
        }
        let dist_cw = (peer + world - rank) % world;
        let dist_ccw = world - dist_cw;
        if dist_cw == 1 {
            routes.push(cw_edges[rank].clone());
        } else if dist_ccw == 1 {
            routes.push(cw_edges[peer].iter().map(|&(l, r)| (r, l)).collect());
        } else if let Some(direct) = direct_end_to_end_pair(&planner, rank, peer) {
            routes.push(direct);
        } else if dist_cw < dist_ccw {
            transit[peer] = true;
            routes.push(
                (0..rails)
                    .map(|h| (cw_out[rank][h], ccw_out[peer][h]))
                    .collect(),
            );
        } else if dist_ccw < dist_cw {
            transit[peer] = true;
            routes.push(
                (0..rails)
                    .map(|h| (ccw_out[rank][h], cw_out[peer][h]))
                    .collect(),
            );
        } else {
            transit[peer] = true;
            let (a, b) = if rank < peer {
                (rank, peer)
            } else {
                (peer, rank)
            };
            let mut pairs = hairpin_equal_arc_pair(
                endpoints, a, b, &cw_out[a], &ccw_out[a], &cw_out[b], &ccw_out[b], rails,
            )?;
            if rank > peer {
                for pair in &mut pairs {
                    *pair = (pair.1, pair.0);
                }
            }
            routes.push(pairs);
        }
    }
    Ok((routes, transit))
}

/// Plan direct all-to-all routes and per-peer hardware-hairpin transit flags for a hardware-hairpin
/// open chain (`0 - 1 - ... - (N-1)` with no closing link between rank 0 and rank `N-1`):
/// switch-only or directly reachable non-neighbor pairs are planned end to end without hairpin
/// transit; remaining non-neighbors pair each rank's chain-facing exit device with the peer's
/// facing entry device so intermediate ConnectX-7 NICs hairpin transit RoCEv2 packets in hardware.
fn plan_hairpin_chain_routes(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    rails: usize,
    links: Links,
) -> Result<(Vec<Vec<(u32, u32)>>, Vec<bool>)> {
    let world = endpoints.len();
    let planner = Planner::new(endpoints, rails, links)?;
    if links == Links::Shared {
        let routes = (0..world)
            .map(|peer| planner.peer(rank, peer))
            .collect::<Result<Vec<_>>>()?;
        return Ok((routes, vec![false; world]));
    }
    let edges: Vec<Vec<(u32, u32)>> = (0..world - 1)
        .map(|r| planner.peer(r, r + 1))
        .collect::<Result<Vec<_>>>()?;
    let right_out: Vec<Vec<u32>> = edges
        .iter()
        .map(|edge| edge.iter().map(|&(l, _)| l).collect())
        .collect();
    let left_out: Vec<Vec<u32>> = edges
        .iter()
        .map(|edge| edge.iter().map(|&(_, r)| r).collect())
        .collect();
    let mut routes = Vec::with_capacity(world);
    let mut transit = vec![false; world];
    for peer in 0..world {
        if peer == rank {
            routes.push(Vec::new());
        } else if peer == rank + 1 {
            routes.push(edges[rank].clone());
        } else if rank == peer + 1 {
            routes.push(edges[peer].iter().map(|&(l, r)| (r, l)).collect());
        } else if let Some(direct) = direct_end_to_end_pair(&planner, rank, peer) {
            routes.push(direct);
        } else if peer > rank {
            transit[peer] = true;
            routes.push(
                (0..rails)
                    .map(|h| (right_out[rank][h], left_out[peer - 1][h]))
                    .collect(),
            );
        } else {
            transit[peer] = true;
            routes.push(
                (0..rails)
                    .map(|h| (left_out[rank - 1][h], right_out[peer][h]))
                    .collect(),
            );
        }
    }
    Ok((routes, transit))
}

/// Plan every peer route and mark the ones that require NIC transit rather than a direct link.
pub fn plan_shape_routes_with_transit(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    rails: usize,
    shape: Shape,
    links: Links,
) -> Result<(Vec<Vec<(u32, u32)>>, Vec<bool>)> {
    if shape == Shape::Mesh {
        let routes = plan_routes(endpoints, rank, rails, links)?;
        return Ok((routes, vec![false; endpoints.len()]));
    }
    shape.validate_serving_world(endpoints.len())?;
    if rank >= endpoints.len() {
        return Err(failure("experimental RoCE ring requires 2..16 ranks"));
    }
    if shape == Shape::HairpinRing {
        return plan_hairpin_ring_routes(endpoints, rank, rails, links);
    }
    if shape == Shape::HairpinChain {
        return plan_hairpin_chain_routes(endpoints, rank, rails, links);
    }
    let world = endpoints.len();
    let planner = Planner::new(endpoints, rails, links)?;
    let routes = (0..world)
        .map(|peer| {
            if peer != rank && shape.linked(rank, peer, world) {
                planner.peer(rank, peer)
            } else {
                Ok(Vec::new())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((routes, vec![false; world]))
}

/// The routes of `shape` for `rank`: a mesh routes to every rank; a CPU-proxy ring or chain routes
/// only to the ranks `shape` links, and the native proxy forwards writes to the others; a hairpin
/// ring or hairpin chain routes every rank directly using neighbor links for adjacent ranks,
/// end-to-end direct or switched links when available, and arc/chain entry-exit device pairs for
/// non-neighbors forwarded by ConnectX-7 hardware hairpin.
/// The same plan works over a switch while keeping unlinked QPs unconnected in proxy ring/chain
/// mode. Routes are planned over every rank's endpoints, so both ends of an edge see the same
/// subnet breadths and index-pairing validity.
pub fn plan_shape_routes(
    endpoints: &[Vec<Endpoint>],
    rank: usize,
    rails: usize,
    shape: Shape,
    links: Links,
) -> Result<Vec<Vec<(u32, u32)>>> {
    plan_shape_routes_with_transit(endpoints, rank, rails, shape, links).map(|(routes, _)| routes)
}

/// Number of rails opened by every rank during serving bootstrap.
pub fn serving_rails(endpoints: &[Vec<Endpoint>]) -> usize {
    endpoints.iter().map(Vec::len).min().unwrap_or(0).min(MAX_RAILS)
}

/// Infer the RoCE fabric shape and relay mode from rendezvous RDMA endpoints and core
/// collective requirements, delegating policy rules to `runtime_core::policy::infer_roce_shape`.
#[cfg(feature = "runtime-core")]
pub fn infer_shape(
    endpoints: &[Vec<Endpoint>],
    links: Links,
    requires_closed_ring_proxy: bool,
    explicit_shape: Option<Shape>,
) -> Result<Shape> {
    let world = endpoints.len();
    if world < 2 {
        return Ok(Shape::Mesh);
    }
    if endpoints.iter().any(Vec::is_empty) {
        return Err(failure("every rank needs at least one RoCE device"));
    }
    let rails = serving_rails(endpoints);
    let planner = Planner::new(endpoints, rails, links)?;
    let mut reachable = vec![vec![false; world]; world];
    for (u, row) in reachable.iter_mut().enumerate() {
        for (v, cell) in row.iter_mut().enumerate() {
            if u == v || planner.peer(u, v).is_ok() {
                *cell = true;
            }
        }
    }
    let hairpin_ring_capable = world <= 4
        && (0..world).all(|r| {
            plan_shape_routes_with_transit(endpoints, r, rails, Shape::HairpinRing, links).is_ok()
        });
    let hairpin_chain_capable = world <= 4
        && (0..world).all(|r| {
            plan_shape_routes_with_transit(endpoints, r, rails, Shape::HairpinChain, links).is_ok()
        });
    crate::runtime_core::policy::infer_roce_shape(
        world,
        requires_closed_ring_proxy,
        explicit_shape,
        &reachable,
        hairpin_ring_capable,
        hairpin_chain_capable,
    )
    .map_err(failure)
}

impl Fabric {
    /// The first selected device's RoCEv2 GID index, or `PREFERRED_GID_INDEX` when empty.
    pub fn gid_index(&self) -> u32 {
        self.gid_indices
            .first()
            .copied()
            .unwrap_or(PREFERRED_GID_INDEX)
    }

    /// The RoCEv2 GID index selected for endpoint `index`.
    pub fn gid_index_for(&self, index: usize) -> Option<u32> {
        self.gid_indices.get(index).copied()
    }

    /// The topology this rank opens for `shape` over `links`, from every rank's endpoints in rank
    /// order.
    pub fn topology(
        &self,
        endpoints: &[Vec<Endpoint>],
        rank: usize,
        shape: Shape,
        links: Links,
    ) -> Result<Topology> {
        if endpoints.get(rank) != Some(&self.endpoints) || endpoints.iter().any(Vec::is_empty) {
            return Err(failure("every rank needs at least one RoCE device"));
        }
        if self.gid_indices.len() != self.endpoints.len() {
            return Err(failure(format!(
                "RoCE fabric has {} GID indices for {} devices",
                self.gid_indices.len(),
                self.endpoints.len()
            )));
        }
        let rails = serving_rails(endpoints);
        let (routes, hairpin_transit) =
            plan_shape_routes_with_transit(endpoints, rank, rails, shape, links)?;
        Ok(Topology {
            hcas: self.endpoints.iter().map(|e| e.name.clone()).collect(),
            gid_indices: self.gid_indices.clone(),
            traffic_class: self.traffic_class,
            rails,
            direct: direct_peers(endpoints, rank, &routes),
            hairpin_transit,
            routes,
            shape,
            links,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint(name: &str, address: &str) -> Endpoint {
        let (ip, prefix) = address.split_once('/').unwrap();
        Endpoint {
            name: name.into(),
            ipv4: Some((ip.parse().unwrap(), prefix.parse().unwrap())),
            ..Default::default()
        }
    }

    fn gid(address: Ipv4Addr) -> String {
        let [a, b, c, d] = address.octets();
        format!("0000:0000:0000:0000:0000:ffff:{a:02x}{b:02x}:{c:02x}{d:02x}")
    }

    fn device(root: &Path, name: &str, state: &str, gids: &[(u32, &str, Ipv4Addr)]) {
        let port = root.join(name).join("ports/1");
        for directory in ["gids", "gid_attrs/types", "gid_attrs/ndevs"] {
            std::fs::create_dir_all(port.join(directory)).unwrap();
        }
        std::fs::write(port.join("state"), format!("{state}\n")).unwrap();
        for (index, kind, address) in gids {
            std::fs::write(port.join(format!("gids/{index}")), gid(*address)).unwrap();
            std::fs::write(
                port.join(format!("gid_attrs/types/{index}")),
                format!("{kind}\n"),
            )
            .unwrap();
            std::fs::write(
                port.join(format!("gid_attrs/ndevs/{index}")),
                format!("net-{name}\n"),
            )
            .unwrap();
        }
    }

    /// Discovery without a selection, with every network device holding `prefix`-bit subnets.
    fn discover_every(root: &Path, prefix: u8) -> Result<Fabric> {
        discover_in(
            root,
            &Selection::default(),
            |_, _| Some(prefix),
            |_| Default::default(),
        )
    }

    fn scratch(label: &str) -> std::path::PathBuf {
        let root =
            std::env::temp_dir().join(format!("helios-fabric-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_roce_v2_devices_are_found_in_name_order_with_their_prefixes() {
        let root = scratch("found");
        let (a, b) = (Ipv4Addr::new(10, 200, 1, 12), Ipv4Addr::new(10, 200, 0, 12));
        device(
            &root,
            "rocep1s0f0",
            "4: ACTIVE",
            &[(1, "IB/RoCE v1", a), (3, "RoCE v2", a)],
        );
        device(&root, "roceP2p1s0f0", "4: ACTIVE", &[(3, "RoCE v2", b)]);
        // sysfs links each RDMA device to its PCI function; the link drops the function number.
        let function = root.join("pci/0002:01:00.0");
        std::fs::create_dir_all(&function).unwrap();
        std::os::unix::fs::symlink(&function, root.join("roceP2p1s0f0/device")).unwrap();
        // The network device, MAC address, and physical port sit under the PCI function.
        std::fs::create_dir_all(function.join("net/net-roceP2p1s0f0")).unwrap();
        std::fs::write(
            function.join("net/net-roceP2p1s0f0/address"),
            "4C:BB:47:2C:1E:AA\n",
        )
        .unwrap();
        std::fs::write(
            function.join("net/net-roceP2p1s0f0/phys_switch_id"),
            "c6d47f000347bb4c\n",
        )
        .unwrap();
        std::fs::write(function.join("net/net-roceP2p1s0f0/phys_port_name"), "p0\n").unwrap();
        device(
            &root,
            "rocep1s0f1",
            "1: DOWN",
            &[(3, "RoCE v2", Ipv4Addr::new(10, 9, 9, 9))],
        );
        let asked = std::cell::RefCell::new(Vec::new());
        let fabric = discover_in(
            &root,
            &Selection::default(),
            |device, _| (device != "net-rocep1s0f0").then_some(24),
            |netdevs| {
                asked.borrow_mut().extend_from_slice(netdevs);
                [(
                    "net-roceP2p1s0f0".to_owned(),
                    vec!["4c:bb:47:7f:c3:c6".to_owned()],
                )]
                .into()
            },
        )
        .unwrap();
        assert_eq!(*asked.borrow(), ["net-roceP2p1s0f0", "net-rocep1s0f0"]);
        assert_eq!(fabric.gid_index(), 3);
        assert_eq!(fabric.gid_indices, vec![3, 3]);
        assert_eq!(
            fabric.endpoints,
            vec![
                Endpoint {
                    name: "roceP2p1s0f0".into(),
                    ipv4: Some((b, 24)),
                    link: Some("0002:01:00".into()),
                    mac: Some("4c:bb:47:2c:1e:aa".into()),
                    neighbors: vec!["4c:bb:47:7f:c3:c6".into()],
                    port: Some("c6d47f000347bb4c:p0".into()),
                },
                // A device whose netmask cannot be read has no checkable address.
                Endpoint {
                    name: "rocep1s0f0".into(),
                    ..Default::default()
                },
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn another_roce_v2_index_serves_when_index_three_is_not_one() {
        let root = scratch("index");
        let a = Ipv4Addr::new(192, 168, 7, 2);
        device(
            &root,
            "mlx5_0",
            "4: ACTIVE",
            &[(1, "RoCE v2", a), (3, "IB/RoCE v1", a)],
        );
        let fabric = discover_every(&root, 16).unwrap();
        assert_eq!((fabric.gid_index(), fabric.endpoints.len()), (1, 1));
        assert_eq!(fabric.gid_indices, vec![1]);
        std::fs::remove_dir_all(&root).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        assert!(discover_every(&root, 16).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mixed_per_hca_gid_indices_discover_both_ipv4_rails() {
        let root = scratch("mixed-gid");
        let a = Ipv4Addr::new(10, 200, 1, 10);
        let b = Ipv4Addr::new(10, 200, 2, 10);
        device(&root, "roceP2p1s0f0", "4: ACTIVE", &[(3, "RoCE v2", b)]);
        device(&root, "rocep1s0f0", "4: ACTIVE", &[(5, "RoCE v2", a)]);
        // Link-local IPv6 occupies index 3 on rocep1s0f0, while its IPv4 RoCEv2 GID sits at 5.
        let port = root.join("rocep1s0f0/ports/1");
        std::fs::write(
            port.join("gids/3"),
            "fe80:0000:0000:0000:0200:00ff:fe00:0001\n",
        )
        .unwrap();
        std::fs::write(port.join("gid_attrs/types/3"), "RoCE v2\n").unwrap();
        std::fs::write(port.join("gid_attrs/ndevs/3"), "net-rocep1s0f0\n").unwrap();

        let fabric = discover_every(&root, 24).unwrap();
        assert_eq!(fabric.endpoints.len(), 2);
        assert_eq!(fabric.gid_index(), 3);
        assert_eq!(fabric.gid_indices, vec![3, 5]);
        assert_eq!(fabric.gid_index_for(0), Some(3));
        assert_eq!(fabric.gid_index_for(1), Some(5));
        assert_eq!(fabric.gid_index_for(2), None);
        assert_eq!(fabric.endpoints[0].name, "roceP2p1s0f0");
        assert_eq!(fabric.endpoints[0].ipv4, Some((b, 24)));
        assert_eq!(fabric.endpoints[1].name, "rocep1s0f0");
        assert_eq!(fabric.endpoints[1].ipv4, Some((a, 24)));

        let peer = vec![
            endpoint("roceP2p1s0f0", "10.200.2.11/24"),
            endpoint("rocep1s0f0", "10.200.1.11/24"),
        ];
        let topology = fabric
            .topology(
                &[fabric.endpoints.clone(), peer],
                0,
                Shape::Mesh,
                Links::All,
            )
            .unwrap();
        assert_eq!(topology.rails, 2);
        assert_eq!(topology.gid_indices, vec![3, 5]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preferred_gid_index_wins_per_hca_over_lower_roce_v2_index() {
        let root = scratch("prefer-three-per-hca");
        let a = Ipv4Addr::new(10, 200, 1, 10);
        let b = Ipv4Addr::new(10, 200, 2, 10);
        // First HCA has valid RoCE v2 IPv4 GIDs at both 1 and 3: preferred index 3 must win.
        device(
            &root,
            "roceP2p1s0f0",
            "4: ACTIVE",
            &[(1, "RoCE v2", a), (3, "RoCE v2", b)],
        );
        // Sibling HCA only has its RoCE v2 IPv4 GID at index 5.
        device(&root, "rocep1s0f0", "4: ACTIVE", &[(5, "RoCE v2", a)]);
        let fabric = discover_every(&root, 24).unwrap();
        assert_eq!(fabric.gid_indices, vec![3, 5]);
        assert_eq!(fabric.endpoints[0].ipv4, Some((b, 24)));
        assert_eq!(fabric.endpoints[1].ipv4, Some((a, 24)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn endpoints_survive_the_rendezvous_encoding() {
        let endpoints = vec![
            spark("rocep1s0f0", "10.200.1.11/24"),
            endpoint("rocep1s0f1", "10.200.5.11/24"),
            Endpoint {
                name: "x".into(),
                link: Some("0002:01:00".into()),
                ..Default::default()
            },
            Endpoint {
                mac: Some("4c:bb:47:2c:1e:a7".into()),
                neighbors: vec!["4c:bb:47:7f:c3:c3".into(), "4c:bb:47:7f:c3:c7".into()],
                ..spark("rocep1s0f1", "10.200.5.14/24")
            },
            Endpoint {
                name: "y".into(),
                mac: Some("4c:bb:47:2c:1e:ab".into()),
                ..Default::default()
            },
        ];
        assert_eq!(decode(&encode(&endpoints)).unwrap(), endpoints);
        assert_eq!(
            String::from_utf8(encode(&endpoints[3..])).unwrap(),
            "rocep1s0f1 10.200.5.14/24 0000:01:00 4c:bb:47:2c:1e:a7 \
             4c:bb:47:7f:c3:c3,4c:bb:47:7f:c3:c7\ny - - 4c:bb:47:2c:1e:ab\n"
        );
        // Every line carries the PCIe link field, which builds reading two fields reject; this
        // build rejects their two-field lines in turn.
        assert_eq!(
            encode(&[endpoint("rocep1s0f0", "10.200.1.11/24")]),
            b"rocep1s0f0 10.200.1.11/24 -\n"
        );
        assert_eq!(
            decode(b"rocep1s0f0 10.200.1.11/24 -\n").unwrap(),
            vec![endpoint("rocep1s0f0", "10.200.1.11/24")]
        );
        let error = decode(b"rocep1s0f0 10.200.1.11/24\n")
            .unwrap_err()
            .to_string();
        assert!(error.contains("no PCIe link field"), "{error}");
        assert!(decode(b"rocep1s0f0 10.0.0.1/40 -\n").is_err());
        assert!(decode(b"rocep1s0f0 10.0.0.1/24 0000:01\n").is_err());
        assert!(decode(b"rocep1s0f0 10.0.0.1/24 0000:01:00 extra\n").is_err());
        assert!(decode(b"rocep1s0f0 10.0.0.1/24 - 4c:bb:47:2c:1e:a7 4c:bb\n").is_err());
        assert!(
            decode(b"rocep1s0f0 10.0.0.1/24 - 4c:bb:47:2c:1e:a7 4c:bb:47:2c:1e:a6 x\n").is_err()
        );
        assert!(
            decode(b"rocep1s0f0 10.0.0.1/24 - 4c:bb:47:2c:1e:a7 - c6d47f000347bb4c:p0 extra\n")
                .is_err()
        );
        let with_port = Endpoint {
            port: Some("c6d47f000347bb4c:p0".into()),
            ..spark("roceP2p1s0f0", "10.200.0.12/24")
        };
        assert_eq!(
            String::from_utf8(encode(&[with_port.clone()])).unwrap(),
            "roceP2p1s0f0 10.200.0.12/24 0002:01:00 - - c6d47f000347bb4c:p0\n"
        );
        assert_eq!(
            decode(&encode(&[with_port.clone()])).unwrap(),
            vec![with_port]
        );
    }

    #[test]
    fn lldp_neighbors_are_the_port_mac_addresses_listed_per_network_device() {
        let text = "lldp.enp1s0f1np1.via=LLDP\n\
                    lldp.enp1s0f1np1.chassis.mac=4c:bb:47:7f:c3:c1\n\
                    lldp.enp1s0f1np1.port.mac=4C:BB:47:7F:C3:C3\n\
                    lldp.enp1s0f1np1.port.mac=4c:bb:47:2c:1e:ab\n\
                    lldp.enp1s0f1np1.port.mac=4c:bb:47:7f:c3:c3\n\
                    lldp.enp1s0f0np0.port.ifname=qsfp56-dd-1-1\n\
                    lldp.enp1s0f1np1.100.port.mac=02:00:00:00:00:01\n\
                    lldp.other.port.mac=02:00:00:00:00:02\n";
        let netdevs = ["enp1s0f1np1".to_owned(), "enp1s0f0np0".to_owned()];
        assert_eq!(
            parse_lldp(text, &netdevs),
            [(
                "enp1s0f1np1".to_owned(),
                vec![
                    "4c:bb:47:2c:1e:ab".to_owned(),
                    "4c:bb:47:7f:c3:c3".to_owned()
                ]
            )]
            .into()
        );
        assert_eq!(mac_address("4c:bb:47:2c:1e"), None);
        assert_eq!(mac_address("4c:bb:47:2c:1e:zz"), None);
    }

    #[test]
    fn a_switched_fabric_pairs_devices_by_index() {
        let rank = |host: u8| {
            vec![
                endpoint("f0", &format!("10.200.1.{host}/24")),
                endpoint("f1", &format!("10.200.0.{host}/24")),
            ]
        };
        let endpoints = vec![rank(12), rank(13), rank(11), rank(14)];
        let routes = plan_routes(&endpoints, 1, 2, Links::All).unwrap();
        assert_eq!(
            routes,
            vec![
                vec![(0, 0), (1, 1)],
                vec![],
                vec![(0, 0), (1, 1)],
                vec![(0, 0), (1, 1)]
            ]
        );
    }

    /// Four Sparks whose first port joins a switch (10.200.0.0/24 and 10.200.1.0/24) and whose
    /// second port is cabled to one partner: ranks 1 and 2 over 10.200.2.0/24 and 10.200.3.0/24,
    /// ranks 0 and 3 over 10.200.4.0/24 and 10.200.5.0/24. Devices are in discovery (name) order.
    /// A DGX Spark ConnectX-7 function: each PCIe x4 link carries one function of each port.
    fn spark(name: &str, address: &str) -> Endpoint {
        let link = if name.starts_with("roceP2") {
            "0002:01:00"
        } else {
            "0000:01:00"
        };
        Endpoint {
            link: Some(link.into()),
            ..endpoint(name, address)
        }
    }

    fn switch_with_partner_cables() -> Vec<Vec<Endpoint>> {
        (0..4u32)
            .map(|rank| {
                let host = 11 + rank;
                let direct = if rank == 1 || rank == 2 { 2 } else { 4 };
                vec![
                    spark("roceP2p1s0f0", &format!("10.200.0.{host}/24")),
                    spark("roceP2p1s0f1", &format!("10.200.{direct}.{host}/24")),
                    spark("rocep1s0f0", &format!("10.200.1.{host}/24")),
                    spark("rocep1s0f1", &format!("10.200.{}.{host}/24", direct + 1)),
                ]
            })
            .collect()
    }

    const PARTNER: [usize; 4] = [3, 2, 1, 0];
    const SWITCH_DEVICES: [&str; 2] = ["roceP2p1s0f0", "rocep1s0f0"];
    const DIRECT_DEVICES: [&str; 2] = ["roceP2p1s0f1", "rocep1s0f1"];

    fn route_devices(
        endpoints: &[Vec<Endpoint>],
        rank: usize,
        links: &[(u32, u32)],
    ) -> Vec<String> {
        let mut names: Vec<_> = links
            .iter()
            .map(|&(local, _)| endpoints[rank][local as usize].name.clone())
            .collect();
        names.sort();
        names
    }

    fn sorted(names: [&str; 2]) -> Vec<String> {
        let mut names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        names.sort();
        names
    }

    #[test]
    fn a_partner_cable_carries_both_rails_to_the_partner_and_the_switch_the_rest() {
        // Listing the switch functions first would make index pairing valid; the cable still wins.
        for switch_first in [false, true] {
            let mut endpoints = switch_with_partner_cables();
            if switch_first {
                for devices in &mut endpoints {
                    devices.sort_by_key(|e| !SWITCH_DEVICES.contains(&e.name.as_str()));
                }
            }
            let plans: Vec<_> = (0..4)
                .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
                .collect();
            for rank in 0..4 {
                assert!(plans[rank][rank].is_empty());
                for peer in (0..4).filter(|&p| p != rank) {
                    let links = &plans[rank][peer];
                    let expected = if peer == PARTNER[rank] {
                        DIRECT_DEVICES
                    } else {
                        SWITCH_DEVICES
                    };
                    assert_eq!(route_devices(&endpoints, rank, links), sorted(expected));
                    for &(l, r) in links {
                        assert!(same_link(
                            &endpoints[rank][l as usize],
                            &endpoints[peer][r as usize]
                        ));
                    }
                    let mirrored: Vec<_> = plans[peer][rank].iter().map(|&(l, r)| (r, l)).collect();
                    assert_eq!(*links, mirrored, "ranks {rank} and {peer} disagree");
                }
            }
        }
    }

    #[test]
    fn a_partner_cable_down_at_one_end_moves_that_pair_to_the_switch() {
        let mut endpoints = switch_with_partner_cables();
        endpoints[2].retain(|e| SWITCH_DEVICES.contains(&e.name.as_str()));
        let plans: Vec<_> = (0..4)
            .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
            .collect();
        let devices =
            |rank: usize, peer: usize| route_devices(&endpoints, rank, &plans[rank][peer]);
        assert_eq!(devices(1, 2), sorted(SWITCH_DEVICES));
        let mirrored: Vec<_> = plans[2][1].iter().map(|&(l, r)| (r, l)).collect();
        assert_eq!(plans[1][2], mirrored);
        assert_eq!(devices(0, 3), sorted(DIRECT_DEVICES));
        assert_eq!(devices(3, 0), sorted(DIRECT_DEVICES));
    }

    #[test]
    fn link_local_addresses_on_two_uncabled_ports_do_not_attract_rails() {
        // Ranks 1 and 3 share 169.254.0.0/16 on ports cabled to other hosts.
        let switch = |host: u8| {
            vec![
                endpoint("roceP2p1s0f0", &format!("10.200.0.{host}/24")),
                endpoint("rocep1s0f0", &format!("10.200.1.{host}/24")),
            ]
        };
        let mut endpoints = vec![switch(14), switch(12), switch(13), switch(11)];
        endpoints[1].push(endpoint("rocep1s0f1", "169.254.210.217/16"));
        endpoints[3].push(endpoint("rocep1s0f1", "169.254.21.112/16"));
        for rank in 0..4 {
            let routes = plan_routes(&endpoints, rank, 2, Links::All).unwrap();
            for (peer, links) in routes.iter().enumerate() {
                let expected = if peer == rank {
                    vec![]
                } else {
                    vec![(0, 0), (1, 1)]
                };
                assert_eq!(*links, expected, "rank {rank} to {peer}");
            }
        }
    }

    #[test]
    fn a_cabled_pair_keeps_its_two_rails_on_separate_pcie_links() {
        // Two ranks cabled to each other and to a switch hold every subnet in common, and without
        // LLDP neighbors nothing identifies the cable; index pairing in name order would put both
        // rails behind one PCIe x4 link.
        let all = switch_with_partner_cables();
        let pair = vec![all[0].clone(), all[3].clone()];
        for rank in 0..2 {
            let links = &plan_routes(&pair, rank, 2, Links::All).unwrap()[1 - rank];
            let pcie: std::collections::BTreeSet<_> = links
                .iter()
                .map(|&(l, _)| pair[rank][l as usize].link.clone())
                .collect();
            assert_eq!(pcie.len(), 2, "rank {rank}: {links:?}");
            assert_eq!(route_devices(&pair, rank, links), sorted(SWITCH_DEVICES));
        }
        // Without PCIe link information the planner keeps device order.
        let unknown: Vec<Vec<Endpoint>> = pair
            .iter()
            .map(|devices| {
                devices
                    .iter()
                    .map(|e| Endpoint {
                        link: None,
                        ..e.clone()
                    })
                    .collect()
            })
            .collect();
        assert_eq!(
            plan_routes(&unknown, 0, 2, Links::All).unwrap()[1],
            vec![(0, 0), (1, 1)]
        );
    }

    /// `endpoints` with the LLDP view of DGX Sparks whose cable joins rank `r` to `partner[r]`:
    /// each function has its own MAC address and lists its sibling function on the same port; a
    /// switch function also lists the switch, and a cable function both functions of the partner's
    /// cable port.
    fn with_lldp(endpoints: &[Vec<Endpoint>], partner: &[usize]) -> Vec<Vec<Endpoint>> {
        let cable = |e: &Endpoint| DIRECT_DEVICES.contains(&e.name.as_str());
        let mac = |rank: usize, device: usize| format!("02:00:00:00:{rank:02x}:{device:02x}");
        let ports = |rank: usize, on_cable: bool| -> Vec<String> {
            endpoints[rank]
                .iter()
                .enumerate()
                .filter(|(_, e)| cable(e) == on_cable)
                .map(|(device, _)| mac(rank, device))
                .collect()
        };
        (0..endpoints.len())
            .map(|rank| {
                endpoints[rank]
                    .iter()
                    .enumerate()
                    .map(|(device, e)| {
                        let mut neighbors = ports(rank, cable(e));
                        neighbors.retain(|m| *m != mac(rank, device));
                        if cable(e) {
                            neighbors.extend(ports(partner[rank], true));
                        } else {
                            neighbors.push("02:00:00:00:ff:00".into());
                        }
                        neighbors.sort();
                        Endpoint {
                            mac: Some(mac(rank, device)),
                            neighbors,
                            ..e.clone()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn lldp_neighbors_route_a_two_rank_cabled_pair_over_its_cable() {
        let all = with_lldp(&switch_with_partner_cables(), &PARTNER);
        let pair = vec![all[0].clone(), all[3].clone()];
        let plans: Vec<_> = (0..2)
            .map(|rank| plan_routes(&pair, rank, 2, Links::All).unwrap())
            .collect();
        for rank in 0..2 {
            let links = &plans[rank][1 - rank];
            assert_eq!(route_devices(&pair, rank, links), sorted(DIRECT_DEVICES));
            let pcie: std::collections::BTreeSet<_> = links
                .iter()
                .map(|&(l, _)| pair[rank][l as usize].link.clone())
                .collect();
            assert_eq!(pcie.len(), 2, "rank {rank}: {links:?}");
            let mirrored: Vec<_> = plans[1 - rank][rank].iter().map(|&(l, r)| (r, l)).collect();
            assert_eq!(*links, mirrored, "the pair disagrees");
            assert_eq!(
                plan_link(&pair, rank, 1 - rank, 2, Links::All).unwrap(),
                *links
            );
            // Switch-only links leave the cable unused.
            let switched = &plan_routes(&pair, rank, 2, Links::Shared).unwrap()[1 - rank];
            assert_eq!(route_devices(&pair, rank, switched), sorted(SWITCH_DEVICES));
        }
        let fabric = Fabric {
            gid_indices: vec![3; pair[0].len()],
            traffic_class: 0,
            endpoints: pair[0].clone(),
        };
        let topology = fabric.topology(&pair, 0, Shape::Mesh, Links::All).unwrap();
        assert_eq!(topology.direct, vec![false, true]);
        assert_eq!(
            topology.peer_routes(),
            vec!["rank 1 direct roceP2p1s0f1,rocep1s0f1"]
        );
        let switched = fabric
            .topology(&pair, 0, Shape::Mesh, Links::Shared)
            .unwrap();
        assert_eq!(
            switched.peer_routes(),
            vec!["rank 1 roceP2p1s0f0,rocep1s0f0"]
        );
        let decoded: Vec<_> = pair.iter().map(|d| decode(&encode(d)).unwrap()).collect();
        assert_eq!(decoded, pair);
    }

    /// `2 * pairs` ranks on one switch; ranks 2i and 2i + 1 are also cabled to each other.
    fn paired_switch(pairs: usize) -> Vec<Vec<Endpoint>> {
        (0..2 * pairs)
            .map(|rank| {
                let (host, pair) = (11 + rank, rank / 2);
                vec![
                    spark("roceP2p1s0f0", &format!("10.200.0.{host}/24")),
                    spark("roceP2p1s0f1", &format!("10.201.{}.{host}/24", 2 * pair)),
                    spark("rocep1s0f0", &format!("10.200.1.{host}/24")),
                    spark("rocep1s0f1", &format!("10.201.{}.{host}/24", 2 * pair + 1)),
                ]
            })
            .collect()
    }

    #[test]
    fn lldp_neighbors_leave_routes_planned_by_breadth_unchanged() {
        for (endpoints, partner) in [
            (switch_with_partner_cables(), PARTNER.to_vec()),
            (paired_switch(2), vec![1, 0, 3, 2]),
        ] {
            let lldp = with_lldp(&endpoints, &partner);
            for links in [Links::All, Links::Shared] {
                for rank in 0..endpoints.len() {
                    let routes = plan_routes(&lldp, rank, 2, links).unwrap();
                    assert_eq!(
                        routes,
                        plan_routes(&endpoints, rank, 2, links).unwrap(),
                        "{links:?} rank {rank}"
                    );
                    assert_eq!(
                        direct_peers(&lldp, rank, &routes),
                        direct_peers(&endpoints, rank, &routes)
                    );
                }
            }
        }
    }

    #[test]
    fn switch_only_links_route_every_peer_over_the_switch_despite_partner_cables() {
        let endpoints = switch_with_partner_cables();
        let plans: Vec<_> = (0..4)
            .map(|rank| plan_routes(&endpoints, rank, 2, Links::Shared).unwrap())
            .collect();
        for rank in 0..4 {
            for peer in (0..4).filter(|&p| p != rank) {
                let links = &plans[rank][peer];
                assert_eq!(
                    route_devices(&endpoints, rank, links),
                    sorted(SWITCH_DEVICES)
                );
                let mirrored: Vec<_> = plans[peer][rank].iter().map(|&(l, r)| (r, l)).collect();
                assert_eq!(*links, mirrored, "ranks {rank} and {peer} disagree");
            }
        }
        // Hosts cabled only to each other have no subnet every rank holds.
        let ring: Vec<Vec<Endpoint>> = (0..4u32)
            .map(|rank| {
                let previous = (rank + 3) % 4;
                vec![
                    endpoint("p0f0", &format!("10.{}.0.1/30", rank + 1)),
                    endpoint("p1f0", &format!("10.{}.0.2/30", previous + 1)),
                ]
            })
            .collect();
        let error = plan_shape_routes(&ring, 0, 1, Shape::Ring, Links::Shared)
            .unwrap_err()
            .to_string();
        assert!(error.contains("0 of 1 RoCE rails"), "{error}");
    }

    #[test]
    fn a_single_link_plan_matches_the_full_plan_for_every_pair() {
        let mut down = switch_with_partner_cables();
        down[2].retain(|e| SWITCH_DEVICES.contains(&e.name.as_str()));
        for endpoints in [switch_with_partner_cables(), down] {
            for links in [Links::All, Links::Shared] {
                for rank in 0..4 {
                    let full = plan_routes(&endpoints, rank, 2, links).unwrap();
                    for peer in 0..4 {
                        let link = plan_link(&endpoints, rank, peer, 2, links).unwrap();
                        assert_eq!(link, full[peer], "{links:?} rank {rank} to {peer}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_topology_marks_and_lists_each_peer_route() {
        let endpoints = switch_with_partner_cables();
        let fabric = Fabric {
            gid_indices: vec![3; endpoints[1].len()],
            traffic_class: 0,
            endpoints: endpoints[1].clone(),
        };
        let topology = fabric
            .topology(&endpoints, 1, Shape::Mesh, Links::All)
            .unwrap();
        assert_eq!(topology.direct, vec![false, false, true, false]);
        assert_eq!(
            topology.peer_routes(),
            vec![
                "rank 0 roceP2p1s0f0,rocep1s0f0",
                "rank 2 direct roceP2p1s0f1,rocep1s0f1",
                "rank 3 roceP2p1s0f0,rocep1s0f0",
            ]
        );
        let switched = fabric
            .topology(&endpoints, 1, Shape::Mesh, Links::Shared)
            .unwrap();
        assert_eq!(switched.direct, vec![false; 4]);
        assert_eq!(switched.peer_routes()[1], "rank 2 roceP2p1s0f0,rocep1s0f0");
    }

    #[test]
    fn a_ring_of_sparks_pairs_devices_by_subnet_and_both_ends_agree() {
        // Each Spark's port 0 is cabled to the next Spark's port 1; each port is two functions on
        // their own point-to-point subnets.
        // The subnet between Sparks a and b (port 0 of a, port 1 of b) is 10.<link>.<function>.0/30.
        let link = |a: u32, b: u32| 10 * (a + 1) + b + 1;
        let spark = |me: u32| {
            let next = (me + 1) % 3;
            let previous = (me + 2) % 3;
            vec![
                endpoint("p0f0", &format!("10.{}.0.1/30", link(me, next))),
                endpoint("p0f1", &format!("10.{}.1.1/30", link(me, next))),
                endpoint("p1f0", &format!("10.{}.0.2/30", link(previous, me))),
                endpoint("p1f1", &format!("10.{}.1.2/30", link(previous, me))),
            ]
        };
        let endpoints: Vec<_> = (0..3).map(spark).collect();
        let plans: Vec<_> = (0..3)
            .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
            .collect();
        for a in 0..3 {
            for b in 0..3 {
                if a == b {
                    continue;
                }
                let mirrored: Vec<_> = plans[b][a].iter().map(|&(l, r)| (r, l)).collect();
                assert_eq!(plans[a][b], mirrored, "ranks {a} and {b} disagree");
                for &(l, r) in &plans[a][b] {
                    assert!(same_link(
                        &endpoints[a][l as usize],
                        &endpoints[b][r as usize]
                    ));
                }
            }
        }
        // Rank 0 reaches rank 1 over its port 0 and rank 2 over its port 1.
        assert_eq!(plans[0][1], vec![(0, 2), (1, 3)]);
        assert_eq!(plans[0][2], vec![(2, 0), (3, 1)]);
        // With one function per port, only one rail reaches each neighbour.
        let single: Vec<Vec<Endpoint>> = endpoints
            .iter()
            .map(|e| vec![e[0].clone(), e[2].clone()])
            .collect();
        let error = plan_routes(&single, 0, 2, Links::All)
            .unwrap_err()
            .to_string();
        assert!(error.contains("1 of 2 RoCE rails"), "{error}");
    }

    #[test]
    fn variable_size_rings_route_only_neighbors_on_physical_and_switched_fabrics() {
        for world in [2, 3, 4, 5, 6, 8, 16] {
            for switched in [false, true] {
                let endpoints: Vec<Vec<Endpoint>> = (0..world)
                    .map(|rank| {
                        if switched {
                            return vec![
                                endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                                endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                            ];
                        }
                        let previous = (rank + world - 1) % world;
                        vec![
                            endpoint("p0f0", &format!("10.{}.0.1/30", rank + 1)),
                            endpoint("p0f1", &format!("10.{}.1.1/30", rank + 1)),
                            endpoint("p1f0", &format!("10.{}.0.2/30", previous + 1)),
                            endpoint("p1f1", &format!("10.{}.1.2/30", previous + 1)),
                        ]
                    })
                    .collect();
                if !switched && world > 3 {
                    assert!(plan_routes(&endpoints, 0, 2, Links::All).is_err());
                }
                let plans: Vec<_> = (0..world)
                    .map(|r| plan_shape_routes(&endpoints, r, 2, Shape::Ring, Links::All).unwrap())
                    .collect();
                for rank in 0..world {
                    assert!(plans[rank][rank].is_empty());
                    for peer in 0..world {
                        if peer == rank
                            || peer == (rank + 1) % world
                            || peer == (rank + world - 1) % world
                        {
                            continue;
                        }
                        assert!(plans[rank][peer].is_empty());
                    }
                    for peer in [(rank + 1) % world, (rank + world - 1) % world] {
                        assert_eq!(plans[rank][peer].len(), 2);
                        let reverse: Vec<_> =
                            plans[peer][rank].iter().map(|&(r, l)| (l, r)).collect();
                        assert_eq!(plans[rank][peer], reverse);
                    }
                }
            }
        }
    }

    #[test]
    fn ring_rejects_wrong_world_size_and_missing_neighbor_links() {
        assert!(plan_shape_routes(&[], 0, 2, Shape::Ring, Links::All).is_err());
        let endpoints = vec![vec![endpoint("f0", "10.0.0.1/30")]; 4];
        assert!(plan_shape_routes(&endpoints, 4, 2, Shape::Ring, Links::All).is_err());
        assert!(plan_shape_routes(&endpoints, 0, 2, Shape::Ring, Links::All).is_err());
    }

    #[test]
    fn a_line_connects_neighbors_only_and_needs_no_link_between_its_ends() {
        // Four hosts cabled 0-1, 1-2, 2-3 on distinct /30 subnets; the ends share no subnet.
        let endpoints = vec![
            vec![endpoint("a", "10.0.0.1/30")],
            vec![endpoint("b", "10.0.0.2/30"), endpoint("c", "10.0.1.1/30")],
            vec![endpoint("d", "10.0.1.2/30"), endpoint("e", "10.0.2.1/30")],
            vec![endpoint("f", "10.0.2.2/30")],
        ];
        let routes = plan_shape_routes(&endpoints, 0, 1, Shape::Chain, Links::All).unwrap();
        assert_eq!(routes, vec![vec![], vec![(0, 0)], vec![], vec![]]);
        let routes = plan_shape_routes(&endpoints, 3, 1, Shape::Chain, Links::All).unwrap();
        assert_eq!(routes, vec![vec![], vec![], vec![(0, 1)], vec![]]);
        let routes = plan_shape_routes(&endpoints, 1, 1, Shape::Chain, Links::All).unwrap();
        assert_eq!(routes, vec![vec![(0, 0)], vec![], vec![(1, 0)], vec![]]);
        // The same hosts as a ring need the missing 3-0 link.
        assert!(plan_shape_routes(&endpoints, 0, 1, Shape::Ring, Links::All).is_err());
    }

    #[test]
    fn a_topology_opens_every_device_and_caps_rails_at_the_smallest_rank() {
        let fabric = Fabric {
            gid_indices: vec![3, 3],
            traffic_class: 0,
            endpoints: vec![endpoint("a", "10.0.0.1/24"), endpoint("b", "10.0.1.1/24")],
        };
        let peer = vec![endpoint("c", "10.0.0.2/24")];
        let topology = fabric
            .topology(
                &[fabric.endpoints.clone(), peer],
                0,
                Shape::Mesh,
                Links::All,
            )
            .unwrap();
        assert_eq!(
            (
                topology.hcas.len(),
                topology.rails,
                topology.routes[1].clone()
            ),
            (2, 1, vec![(0, 0)])
        );
        assert!(
            fabric
                .topology(
                    &[fabric.endpoints.clone(), vec![]],
                    0,
                    Shape::Mesh,
                    Links::All
                )
                .is_err()
        );
    }

    /// Asserts that `plans[a][b]` mirrors `plans[b][a]` for every pair of ranks.
    fn assert_both_ends_agree(plans: &[Vec<Vec<(u32, u32)>>], label: &str) {
        for a in 0..plans.len() {
            for b in 0..plans.len() {
                let mirrored: Vec<_> = plans[b][a].iter().map(|&(l, r)| (r, l)).collect();
                assert_eq!(plans[a][b], mirrored, "{label}: ranks {a} and {b} disagree");
            }
        }
    }

    #[test]
    fn ring_and_chain_ends_agree_when_subnets_differ_between_neighborhoods() {
        // Rank 0 and rank 1 share two subnets. Rank 0's neighborhood (ranks 3, 0 and 1) and rank
        // 1's (ranks 0, 1 and 2) hold them with different breadths, so planning each rank over its
        // neighborhood alone chose a different subnet at each end of that edge.
        let endpoints = vec![
            vec![endpoint("a", "10.0.0.1/24"), endpoint("b", "10.0.1.1/24")],
            vec![endpoint("a", "10.0.0.2/24"), endpoint("b", "10.0.1.2/24")],
            vec![endpoint("a", "10.0.0.3/24"), endpoint("c", "10.0.2.3/24")],
            vec![endpoint("b", "10.0.1.4/24"), endpoint("c", "10.0.2.4/24")],
        ];
        for shape in [Shape::Ring, Shape::Chain] {
            let plans: Vec<_> = (0..4)
                .map(|rank| plan_shape_routes(&endpoints, rank, 1, shape, Links::All).unwrap())
                .collect();
            assert_both_ends_agree(&plans, shape.name());
            for (rank, plan) in plans.iter().enumerate() {
                for (peer, links) in plan.iter().enumerate() {
                    let linked = peer != rank && shape.linked(rank, peer, 4);
                    assert_eq!(links.len(), usize::from(linked), "{rank} to {peer}");
                    for &(l, r) in links {
                        assert!(same_link(
                            &endpoints[rank][l as usize],
                            &endpoints[peer][r as usize]
                        ));
                    }
                }
            }
        }
    }

    /// Four ranks on a switch (192.168.0.0/24 and 192.168.1.0/24, devices 0 and 1) whose device 2
    /// holds a private cable subnet between ranks 0 and 2, which rules out index pairing, and
    /// link-local addresses on unrelated ports of ranks 1 and 3.
    fn switch_with_a_cable_and_link_local_ports() -> Vec<Vec<Endpoint>> {
        let third = [
            "10.9.0.1/24",
            "169.254.7.1/16",
            "10.9.0.3/24",
            "169.254.9.4/16",
        ];
        (0..4)
            .map(|rank| {
                vec![
                    endpoint("s0", &format!("192.168.0.{}/24", rank + 1)),
                    endpoint("s1", &format!("192.168.1.{}/24", rank + 1)),
                    endpoint("c", third[rank]),
                ]
            })
            .collect()
    }

    #[test]
    fn link_local_pairs_carry_rails_only_between_lldp_neighbors() {
        let endpoints = switch_with_a_cable_and_link_local_ports();
        let plans: Vec<_> = (0..4)
            .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
            .collect();
        assert_both_ends_agree(&plans, "unverified link-local");
        assert_eq!(plans[1][3], vec![(0, 0), (1, 1)]);
        assert_eq!(plans[0][2], vec![(2, 2), (0, 0)]);
        // LLDP adjacency is positive evidence that the two link-local ports share a cable.
        let mut adjacent = endpoints.clone();
        adjacent[1][2].mac = Some("02:00:00:00:01:02".into());
        adjacent[3][2].mac = Some("02:00:00:00:03:02".into());
        adjacent[3][2].neighbors = vec!["02:00:00:00:01:02".into()];
        let plans: Vec<_> = (0..4)
            .map(|rank| plan_routes(&adjacent, rank, 2, Links::All).unwrap())
            .collect();
        assert_both_ends_agree(&plans, "LLDP-adjacent link-local");
        assert_eq!(plans[1][3], vec![(2, 2), (0, 0)]);
        // Switch-only routing never uses either link-local pair or the private cable.
        for rank in 0..4 {
            for fabric in [&endpoints, &adjacent] {
                let routes = plan_routes(fabric, rank, 2, Links::Shared).unwrap();
                for (peer, links) in routes.iter().enumerate() {
                    let expected = if peer == rank {
                        vec![]
                    } else {
                        vec![(0, 0), (1, 1)]
                    };
                    assert_eq!(*links, expected, "switch-only rank {rank} to {peer}");
                }
            }
        }
    }

    #[test]
    fn index_pairing_admits_no_link_local_rail_device() {
        // Device 0 holds a link-local address on an unconnected private port, and devices 1 and 2
        // are on a switch. Every subnet joins every rank and no PCIe link is shared, so only the
        // link-local device stands between this fabric and index pairing.
        let rank = |r: u8| {
            vec![
                endpoint("p", &format!("169.254.1.{r}/16")),
                endpoint("s0", &format!("192.168.0.{r}/24")),
                endpoint("s1", &format!("192.168.1.{r}/24")),
            ]
        };
        let endpoints: Vec<_> = (1..=4).map(rank).collect();
        let plans: Vec<_> = (0..4)
            .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
            .collect();
        assert_both_ends_agree(&plans, "link-local device first");
        for rank in 0..4 {
            for peer in (0..4).filter(|&p| p != rank) {
                assert_eq!(plans[rank][peer], vec![(1, 1), (2, 2)], "{rank} to {peer}");
            }
        }
        // With the link-local device after the rail devices, index pairing still applies.
        let last: Vec<Vec<Endpoint>> = endpoints
            .iter()
            .map(|d| vec![d[1].clone(), d[2].clone(), d[0].clone()])
            .collect();
        assert!(index_pairing_valid(&last, 2, &breadths(&last), Links::All));
        assert_eq!(
            plan_routes(&last, 0, 2, Links::All).unwrap()[2],
            vec![(0, 0), (1, 1)]
        );
        // Ranks addressed only by link-local addresses have a link only between LLDP neighbors.
        let only: Vec<Vec<Endpoint>> = (1..=2)
            .map(|r| vec![endpoint("p", &format!("169.254.1.{r}/16"))])
            .collect();
        let error = plan_routes(&only, 0, 1, Links::All)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("link-local addresses link only devices that are LLDP neighbors"),
            "{error}"
        );
        let mut cabled = only.clone();
        cabled[0][0].mac = Some("02:00:00:00:00:01".into());
        cabled[1][0].neighbors = vec!["02:00:00:00:00:01".into()];
        assert_eq!(
            plan_routes(&cabled, 0, 1, Links::All).unwrap()[1],
            vec![(0, 0)]
        );
    }

    #[test]
    fn switch_only_routing_rejects_links_whose_subnet_is_unknown() {
        // Discovery leaves an address unknown when it cannot resolve the interface prefix.
        let unaddressed = |rank: u8| Endpoint {
            name: "a".into(),
            mac: Some(format!("02:00:00:00:{rank:02x}:00")),
            ..Default::default()
        };
        let mut cabled = vec![vec![unaddressed(0)], vec![unaddressed(1)]];
        cabled[1][0].neighbors = vec!["02:00:00:00:00:00".into()];
        assert_eq!(
            plan_routes(&cabled, 0, 1, Links::All).unwrap()[1],
            vec![(0, 0)]
        );
        let error = plan_routes(&cabled, 0, 1, Links::Shared)
            .unwrap_err()
            .to_string();
        assert!(error.contains("0 of 1 RoCE rails"), "{error}");
        // Without LLDP data the subnet is still unknown, so index pairing cannot admit it either.
        let unknown = vec![vec![unaddressed(0)], vec![unaddressed(1)]];
        assert!(plan_routes(&unknown, 0, 1, Links::Shared).is_err());
        // A device with a known switch subnet still carries the rail.
        let mixed: Vec<Vec<Endpoint>> = (0..2)
            .map(|rank| {
                vec![
                    unaddressed(rank),
                    endpoint("b", &format!("10.200.0.{}/24", rank + 11)),
                ]
            })
            .collect();
        assert_eq!(
            plan_routes(&mixed, 0, 1, Links::Shared).unwrap()[1],
            vec![(1, 1)]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_command_is_bounded_by_one_deadline_for_its_output_and_exit() {
        let shell = |script: &str| {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", script]);
            command
        };
        let limit = std::time::Duration::from_millis(300);
        assert_eq!(
            bounded_output(shell("echo listed"), limit).as_deref(),
            Some("listed\n")
        );
        assert_eq!(bounded_output(shell("echo listed; exit 1"), limit), None);
        // Closing standard output and staying alive, or holding it open, both meet the deadline.
        for script in ["echo listed; exec >&-; sleep 10", "sleep 10"] {
            let started = std::time::Instant::now();
            assert_eq!(bounded_output(shell(script), limit), None, "{script}");
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "{script}"
            );
        }
        assert_eq!(
            bounded_output(std::process::Command::new("/nonexistent/lldpctl"), limit),
            None
        );
    }

    fn spark_with_port(rank: usize, name: &str, address: &str) -> Endpoint {
        let port_name = if name.ends_with("f0") { "p0" } else { "p1" };
        Endpoint {
            port: Some(format!("switch{rank:02x}:{port_name}")),
            ..spark(name, address)
        }
    }

    #[test]
    fn dual_rail_switch_spreads_rails_across_pcie_links_and_physical_ports() {
        // Four Sparks with both ConnectX-7 ports on a dual-rail switch: all four subnets join every
        // rank, so placing one rail on each PCIe link and physical port avoids both PCIe x4
        // contention and single-wire saturation.
        let endpoints: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let host = 11 + rank;
                vec![
                    spark_with_port(rank, "roceP2p1s0f0", &format!("10.200.0.{host}/24")),
                    spark_with_port(rank, "roceP2p1s0f1", &format!("10.200.2.{host}/24")),
                    spark_with_port(rank, "rocep1s0f0", &format!("10.200.1.{host}/24")),
                    spark_with_port(rank, "rocep1s0f1", &format!("10.200.3.{host}/24")),
                ]
            })
            .collect();
        for links in [Links::All, Links::Shared] {
            let plans: Vec<_> = (0..4)
                .map(|rank| plan_routes(&endpoints, rank, 2, links).unwrap())
                .collect();
            assert_both_ends_agree(&plans, "dual-rail switch");
            for rank in 0..4 {
                for peer in (0..4).filter(|&p| p != rank) {
                    let chosen = &plans[rank][peer];
                    assert_eq!(
                        route_devices(&endpoints, rank, chosen),
                        sorted(["roceP2p1s0f0", "rocep1s0f1"]),
                        "{links:?} rank {rank} to {peer}"
                    );
                    let pcie: std::collections::BTreeSet<_> = chosen
                        .iter()
                        .map(|&(l, _)| endpoints[rank][l as usize].link.clone())
                        .collect();
                    let ports: std::collections::BTreeSet<_> = chosen
                        .iter()
                        .map(|&(l, _)| endpoints[rank][l as usize].port.clone())
                        .collect();
                    assert_eq!((pcie.len(), ports.len()), (2, 2));
                }
            }
        }
        // When only port 0 is active on a single-rail switch, both functions of port 0 still pair.
        let single_rail: Vec<Vec<Endpoint>> = endpoints
            .iter()
            .map(|devices| vec![devices[0].clone(), devices[2].clone()])
            .collect();
        for rank in 0..4 {
            let routes = plan_routes(&single_rail, rank, 2, Links::All).unwrap();
            for peer in (0..4).filter(|&p| p != rank) {
                assert_eq!(
                    route_devices(&single_rail, rank, &routes[peer]),
                    sorted(SWITCH_DEVICES)
                );
            }
        }
    }

    #[test]
    fn physical_port_separation_preserves_direct_partner_cable_routing() {
        let with_ports: Vec<Vec<Endpoint>> = switch_with_partner_cables()
            .into_iter()
            .enumerate()
            .map(|(rank, devices)| {
                devices
                    .into_iter()
                    .map(|e| {
                        let port_name = if e.name.ends_with("f0") { "p0" } else { "p1" };
                        Endpoint {
                            port: Some(format!("switch{rank:02x}:{port_name}")),
                            ..e
                        }
                    })
                    .collect()
            })
            .collect();
        for endpoints in [with_ports.clone(), with_lldp(&with_ports, &PARTNER)] {
            let plans: Vec<_> = (0..4)
                .map(|rank| plan_routes(&endpoints, rank, 2, Links::All).unwrap())
                .collect();
            assert_both_ends_agree(&plans, "hybrid with physical ports");
            for rank in 0..4 {
                for peer in (0..4).filter(|&p| p != rank) {
                    let expected = if peer == PARTNER[rank] {
                        DIRECT_DEVICES
                    } else {
                        SWITCH_DEVICES
                    };
                    assert_eq!(
                        route_devices(&endpoints, rank, &plans[rank][peer]),
                        sorted(expected),
                        "rank {rank} to {peer}"
                    );
                }
            }
        }
    }

    #[test]
    fn hairpin_ring_on_four_sparks_splits_diagonals_across_both_arcs_and_pcie_links() {
        // Four Sparks cabled in a physical ring: each host's port 0 connects to (rank + 1) % 4's
        // port 1 across two PCIe Gen5 x4 functions on distinct /30 subnets.
        let endpoints: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let prev = (rank + 3) % 4;
                vec![
                    Endpoint {
                        link: Some("0000:01:00".into()),
                        port: Some(format!("sw{rank}:p0")),
                        ..endpoint("p0f0", &format!("10.{}.0.1/30", rank + 1))
                    },
                    Endpoint {
                        link: Some("0002:01:00".into()),
                        port: Some(format!("sw{rank}:p0")),
                        ..endpoint("p0f1", &format!("10.{}.1.1/30", rank + 1))
                    },
                    Endpoint {
                        link: Some("0000:01:00".into()),
                        port: Some(format!("sw{rank}:p1")),
                        ..endpoint("p1f0", &format!("10.{}.0.2/30", prev + 1))
                    },
                    Endpoint {
                        link: Some("0002:01:00".into()),
                        port: Some(format!("sw{rank}:p1")),
                        ..endpoint("p1f1", &format!("10.{}.1.2/30", prev + 1))
                    },
                ]
            })
            .collect();
        let plans: Vec<_> = (0..4)
            .map(|r| plan_shape_routes(&endpoints, r, 2, Shape::HairpinRing, Links::All).unwrap())
            .collect();
        assert_both_ends_agree(&plans, "4-spark hairpin ring");
        // Direct neighbors ride their physical cables; diagonals split Rail 0 CW and Rail 1 CCW
        // across disjoint PCIe links and physical ports.
        assert_eq!(plans[0][1], vec![(0, 2), (1, 3)]);
        assert_eq!(plans[0][3], vec![(2, 0), (3, 1)]);
        assert_eq!(plans[0][2], vec![(0, 2), (3, 1)]);
        assert_eq!(plans[2][0], vec![(2, 0), (1, 3)]);
        assert_eq!(plans[1][3], vec![(0, 2), (3, 1)]);
        assert_eq!(plans[3][1], vec![(2, 0), (1, 3)]);
        for rank in 0..4 {
            let fabric = Fabric {
                gid_indices: vec![3; endpoints[rank].len()],
                traffic_class: 0,
                endpoints: endpoints[rank].clone(),
            };
            let topo = fabric
                .topology(&endpoints, rank, Shape::HairpinRing, Links::All)
                .unwrap();
            assert!(!topo.shape.relays());
            assert_eq!(topo.rails, 2);
            for peer in 0..4 {
                if peer == rank {
                    assert!(topo.routes[peer].is_empty());
                    assert!(!topo.direct[peer]);
                    continue;
                }
                let is_neighbor = peer == (rank + 1) % 4 || peer == (rank + 3) % 4;
                assert_eq!(topo.direct[peer], is_neighbor, "rank {rank} to {peer}");
                assert_eq!(
                    topo.hairpin_transit[peer], !is_neighbor,
                    "rank {rank} to {peer}"
                );
                let local_devs: Vec<&Endpoint> = topo.routes[peer]
                    .iter()
                    .map(|&(l, _)| &endpoints[rank][l as usize])
                    .collect();
                assert_eq!(shared_links(local_devs.iter().copied()), 0);
                if !is_neighbor {
                    assert_eq!(shared_ports(local_devs.iter().copied()), 0);
                }
            }
        }
    }

    #[test]
    fn variable_size_hairpin_rings_route_all_peers_symmetrically() {
        for world in [2, 3, 4] {
            for switched in [false, true] {
                let endpoints: Vec<Vec<Endpoint>> = (0..world)
                    .map(|rank| {
                        if switched {
                            return vec![
                                endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                                endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                            ];
                        }
                        let previous = (rank + world - 1) % world;
                        vec![
                            endpoint("p0f0", &format!("10.{}.0.1/30", rank + 1)),
                            endpoint("p0f1", &format!("10.{}.1.1/30", rank + 1)),
                            endpoint("p1f0", &format!("10.{}.0.2/30", previous + 1)),
                            endpoint("p1f1", &format!("10.{}.1.2/30", previous + 1)),
                        ]
                    })
                    .collect();
                let plans: Vec<_> = (0..world)
                    .map(|r| {
                        plan_shape_routes(&endpoints, r, 2, Shape::HairpinRing, Links::All)
                            .unwrap()
                    })
                    .collect();
                assert_both_ends_agree(&plans, &format!("hairpin world={world} switched={switched}"));
                for rank in 0..world {
                    let fabric = Fabric {
                        gid_indices: vec![3; endpoints[rank].len()],
                        traffic_class: 0,
                        endpoints: endpoints[rank].clone(),
                    };
                    let topo = fabric
                        .topology(&endpoints, rank, Shape::HairpinRing, Links::All)
                        .unwrap();
                    assert!(plans[rank][rank].is_empty());
                    assert!(!topo.hairpin_transit[rank]);
                    for peer in (0..world).filter(|&p| p != rank) {
                        assert_eq!(plans[rank][peer].len(), 2);
                        assert_ne!(plans[rank][peer][0].0, plans[rank][peer][1].0);
                        assert_ne!(plans[rank][peer][0].1, plans[rank][peer][1].1);
                        if switched {
                            assert!(!topo.hairpin_transit[peer]);
                            for &(l, r) in &plans[rank][peer] {
                                assert!(
                                    same_link(&endpoints[rank][l as usize], &endpoints[peer][r as usize]),
                                    "switched world={world} rank={rank} peer={peer}: rail ({l},{r}) crossed subnets"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Hardware hairpin is capped at 4 ranks (the qualified multi-hop envelope; larger rings and
        // chains route distinct origin ranks through shared intermediate hairpin RQs and require
        // --roce-proxy).
        for world in [5, 8] {
            let switched: Vec<Vec<Endpoint>> = (0..world)
                .map(|rank| {
                    vec![
                        endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                        endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                    ]
                })
                .collect();
            for shape in [Shape::HairpinRing, Shape::HairpinChain] {
                let err = plan_shape_routes(&switched, 0, 2, shape, Links::All).unwrap_err();
                assert!(
                    err.to_string().contains("at most 4 ranks"),
                    "{shape:?} world={world}: {err}"
                );
            }
            assert!(plan_shape_routes(&switched, 0, 2, Shape::Ring, Links::All).is_ok());
            assert!(plan_shape_routes(&switched, 0, 2, Shape::Chain, Links::All).is_ok());
        }
        assert!(plan_shape_routes(&[], 0, 2, Shape::HairpinRing, Links::All).is_err());
        let single = vec![vec![endpoint("f0", "10.0.0.1/30")]; 4];
        assert!(plan_shape_routes(&single, 0, 2, Shape::HairpinRing, Links::All).is_err());
    }

    #[test]
    fn hairpin_equal_arc_pair_searches_all_cw_slots_to_avoid_duplicate_hcas() {
        // Hybrid 2-rail case where cw slot 0 collides at rank 0 (j=0) and at rank 2 (j=1),
        // while cw slot 1 paired with ccw slot 0 gives distinct HCAs at both ends.
        let endpoints = vec![
            vec![
                endpoint("d0", "10.1.0.1/24"),
                endpoint("d1", "10.1.1.1/24"),
                endpoint("d2", "10.1.2.1/24"),
            ],
            vec![
                endpoint("d0", "10.1.0.2/24"),
                endpoint("d1", "10.1.1.2/24"),
            ],
            vec![
                endpoint("d0", "10.1.0.3/24"),
                endpoint("d1", "10.1.1.3/24"),
                endpoint("d2", "10.1.2.3/24"),
            ],
        ];
        let pairs = hairpin_equal_arc_pair(
            &endpoints,
            0,
            2,
            &[0, 1],
            &[0, 2],
            &[0, 2],
            &[2, 1],
            2,
        )
        .unwrap();
        assert_eq!(pairs, vec![(1, 1), (0, 0)]);
        assert_ne!(pairs[0].0, pairs[1].0);
        assert_ne!(pairs[0].1, pairs[1].1);
    }

    #[test]
    fn hairpin_equal_arc_pair_rejects_topology_with_no_distinct_hca_pair() {
        let endpoints = vec![
            vec![endpoint("d0", "10.1.0.1/24"), endpoint("d1", "10.1.1.1/24")],
            vec![endpoint("d0", "10.1.0.2/24"), endpoint("d1", "10.1.1.2/24")],
        ];
        let err = hairpin_equal_arc_pair(
            &endpoints,
            0,
            1,
            &[0, 1],
            &[0, 1],
            &[1, 0],
            &[0, 1],
            2,
        )
        .unwrap_err();
        assert!(err.to_string().contains("distinct RoCE devices"), "{err}");
        let err = hairpin_equal_arc_pair(
            &endpoints,
            0,
            1,
            &[0, 1, 2],
            &[0, 1, 2],
            &[0, 1, 2],
            &[0, 1, 2],
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("at most 2 rails"), "{err}");
    }

    #[test]
    fn hairpin_chain_routes_every_pair_without_closing_link() {
        // Four Sparks cabled in an open chain 0-1-2-3 (no 3 <-> 0 cable).
        let endpoints: Vec<Vec<Endpoint>> = vec![
            vec![
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw0:p0".into()),
                    ..endpoint("p0f0", "10.1.0.1/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw0:p0".into()),
                    ..endpoint("p0f1", "10.1.1.1/30")
                },
            ],
            vec![
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw1:p1".into()),
                    ..endpoint("p1f0", "10.1.0.2/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw1:p1".into()),
                    ..endpoint("p1f1", "10.1.1.2/30")
                },
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw1:p0".into()),
                    ..endpoint("p0f0", "10.2.0.1/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw1:p0".into()),
                    ..endpoint("p0f1", "10.2.1.1/30")
                },
            ],
            vec![
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw2:p1".into()),
                    ..endpoint("p1f0", "10.2.0.2/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw2:p1".into()),
                    ..endpoint("p1f1", "10.2.1.2/30")
                },
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw2:p0".into()),
                    ..endpoint("p0f0", "10.3.0.1/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw2:p0".into()),
                    ..endpoint("p0f1", "10.3.1.1/30")
                },
            ],
            vec![
                Endpoint {
                    link: Some("0000:01:00".into()),
                    port: Some("sw3:p1".into()),
                    ..endpoint("p1f0", "10.3.0.2/30")
                },
                Endpoint {
                    link: Some("0002:01:00".into()),
                    port: Some("sw3:p1".into()),
                    ..endpoint("p1f1", "10.3.1.2/30")
                },
            ],
        ];
        // A ring requires the closing 3 <-> 0 cable; a hairpin chain does not.
        assert!(plan_shape_routes(&endpoints, 0, 2, Shape::HairpinRing, Links::All).is_err());
        let plans: Vec<_> = (0..4)
            .map(|r| plan_shape_routes(&endpoints, r, 2, Shape::HairpinChain, Links::All).unwrap())
            .collect();
        assert_both_ends_agree(&plans, "4-spark hairpin chain");
        assert_eq!(plans[0][1], vec![(0, 0), (1, 1)]);
        assert_eq!(plans[0][2], vec![(0, 0), (1, 1)]);
        assert_eq!(plans[0][3], vec![(0, 0), (1, 1)]);
        assert_eq!(plans[1][3], vec![(2, 0), (3, 1)]);
        assert_eq!(plans[3][0], vec![(0, 0), (1, 1)]);
        for rank in 0..4 {
            let fabric = Fabric {
                gid_indices: vec![3; endpoints[rank].len()],
                traffic_class: 0,
                endpoints: endpoints[rank].clone(),
            };
            let topo = fabric
                .topology(&endpoints, rank, Shape::HairpinChain, Links::All)
                .unwrap();
            assert!(!topo.shape.relays());
            assert_eq!(topo.rails, 2);
            for peer in 0..4 {
                if peer == rank {
                    assert!(topo.routes[peer].is_empty());
                    assert!(!topo.direct[peer]);
                    continue;
                }
                assert_eq!(topo.direct[peer], peer.abs_diff(rank) == 1);
                assert_eq!(topo.hairpin_transit[peer], peer.abs_diff(rank) > 1);
                let local_devs: Vec<&Endpoint> = topo.routes[peer]
                    .iter()
                    .map(|&(l, _)| &endpoints[rank][l as usize])
                    .collect();
                assert_eq!(shared_links(local_devs.iter().copied()), 0);
            }
        }
    }

    #[test]
    fn shape_flags_round_trip_through_from_flags() {
        for shape in [
            Shape::Mesh,
            Shape::Ring,
            Shape::Chain,
            Shape::HairpinRing,
            Shape::HairpinChain,
        ] {
            let flags = shape.flags();
            assert_eq!(
                Shape::from_flags(
                    flags.contains(&"--roce-ring"),
                    flags.contains(&"--roce-chain"),
                    flags.contains(&"--roce-proxy"),
                ),
                shape
            );
            assert_eq!(
                Shape::from_persisted(
                    flags.contains(&"--roce-ring"),
                    flags.contains(&"--roce-chain"),
                    shape.is_hairpin(),
                )
                .unwrap(),
                shape
            );
        }
        assert!(Shape::from_persisted(true, true, false).is_err());
        assert!(Shape::from_persisted(false, false, true).is_err());
    }

    #[test]
    fn switched_hairpin_ring_and_chain_plan_end_to_end_matching_subnets_without_transit() {
        // Four ranks on three isolated switched subnets A < B < C, no LLDP neighbors, no port
        // tie-breaker. On rank 0, A and B share a PCIe link; on ranks 1..3, B and C share a PCIe
        // link. Neighbor scoring picks A/C for edge 0-1 and A/B for edge 1-2, so stitching
        // neighbor slots would pair rank 0's C with rank 2's B. End-to-end pair planning must
        // select A/A and C/C for (0, 2) and clear hairpin_transit for every switched pair.
        let endpoints: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let (link_a, link_b, link_c) = if rank == 0 {
                    ("pcie0", "pcie0", "pcie1")
                } else {
                    ("pcie0", "pcie1", "pcie1")
                };
                vec![
                    Endpoint {
                        link: Some(link_a.into()),
                        ..endpoint("a", &format!("10.1.0.{}/24", rank + 1))
                    },
                    Endpoint {
                        link: Some(link_b.into()),
                        ..endpoint("b", &format!("10.2.0.{}/24", rank + 1))
                    },
                    Endpoint {
                        link: Some(link_c.into()),
                        ..endpoint("c", &format!("10.3.0.{}/24", rank + 1))
                    },
                ]
            })
            .collect();

        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            for links in [Links::All, Links::Shared] {
                let plans: Vec<_> = (0..4)
                    .map(|rank| plan_shape_routes(&endpoints, rank, 2, shape, links).unwrap())
                    .collect();
                assert_both_ends_agree(&plans, &format!("{shape:?} {links:?}"));
                assert_eq!(plans[0][2], vec![(0, 0), (2, 2)], "{shape:?} {links:?}");
                assert_eq!(plans[2][0], vec![(0, 0), (2, 2)], "{shape:?} {links:?}");
                for rank in 0..4 {
                    let fabric = Fabric {
                        gid_indices: vec![3; endpoints[rank].len()],
                        traffic_class: 0,
                        endpoints: endpoints[rank].clone(),
                    };
                    let topo = fabric.topology(&endpoints, rank, shape, links).unwrap();
                    assert_eq!(
                        topo.hairpin_transit,
                        vec![false; 4],
                        "{shape:?} {links:?} rank {rank}"
                    );
                    for peer in (0..4).filter(|&p| p != rank) {
                        assert_eq!(topo.routes[peer].len(), 2);
                        for &(l, r) in &topo.routes[peer] {
                            assert!(
                                same_link(
                                    &endpoints[rank][l as usize],
                                    &endpoints[peer][r as usize]
                                ),
                                "{shape:?} {links:?} rank {rank} -> {peer}: ({l}, {r}) crossed subnets"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The RDMA tree of DGX Spark `host` whose cage B port (p1) joins a lossless RoCE switch with
    /// both PCIe functions, on 10.77.1.0/24 and 10.77.3.0/24, and whose cage A port (p0) joins a
    /// separate best-effort transfer network through the function behind PCIe domain 0002, on
    /// 10.77.2.0/24. The cage A function behind domain 0000 has no IPv4 address, so its only RoCEv2
    /// GID is IPv6 link-local. Both ports report the adapter's switch ID, as mlx5 does.
    #[cfg(target_os = "linux")]
    fn spark_host(root: &Path, host: u8) {
        for (name, function, port, subnet) in [
            ("rocep1s0f0", "0000:01:00.0", "p0", None),
            ("rocep1s0f1", "0000:01:00.1", "p1", Some(1)),
            ("roceP2p1s0f0", "0002:01:00.0", "p0", Some(2)),
            ("roceP2p1s0f1", "0002:01:00.1", "p1", Some(3)),
        ] {
            match subnet {
                Some(subnet) => device(
                    root,
                    name,
                    "4: ACTIVE",
                    &[(3, "RoCE v2", Ipv4Addr::new(10, 77, subnet, host))],
                ),
                None => {
                    device(root, name, "4: ACTIVE", &[]);
                    let gids = root.join(name).join("ports/1");
                    std::fs::write(
                        gids.join("gids/3"),
                        "fe80:0000:0000:0000:7979:6812:f611:848a\n",
                    )
                    .unwrap();
                    std::fs::write(gids.join("gid_attrs/types/3"), "RoCE v2\n").unwrap();
                }
            }
            let function = root.join("pci").join(function);
            let net = function.join(format!("net/net-{name}"));
            std::fs::create_dir_all(&net).unwrap();
            let switch_id = format!("f96bc0000399c5{host:02x}\n");
            std::fs::write(net.join("phys_switch_id"), switch_id).unwrap();
            std::fs::write(net.join("phys_port_name"), format!("{port}\n")).unwrap();
            std::os::unix::fs::symlink(&function, root.join(name).join("device")).unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    fn names(endpoints: &[Endpoint]) -> Vec<&str> {
        endpoints.iter().map(|e| e.name.as_str()).collect()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_selection_keeps_rails_off_a_best_effort_port_that_planning_otherwise_uses() {
        let roots: Vec<_> = (0..4u8)
            .map(|rank| {
                let root = scratch(&format!("spark-host-{rank}"));
                spark_host(&root, 15 + rank);
                root
            })
            .collect();
        let discover = |selection: &Selection| -> Vec<Fabric> {
            roots
                .iter()
                .map(|root| discover_in(root, selection, |_, _| Some(24), |_| Default::default()))
                .collect::<Result<_>>()
                .unwrap()
        };
        let every_rank = |fabrics: &[Fabric]| -> Vec<Vec<Endpoint>> {
            fabrics.iter().map(|f| f.endpoints.clone()).collect()
        };

        // Every rank holds the transfer subnet, so it is as eligible as the switch's subnets. Rails
        // behind separate PCIe links on separate physical ports put one rail of every peer on it.
        let unselected = discover(&Selection::default());
        let endpoints = every_rank(&unselected);
        assert_eq!(names(&endpoints[0]), ["roceP2p1s0f0", "roceP2p1s0f1", "rocep1s0f1"]);
        let plans: Vec<_> = (0..4)
            .map(|rank| {
                let topology = unselected[rank]
                    .topology(&endpoints, rank, Shape::Mesh, Links::All)
                    .unwrap();
                assert_eq!(topology.traffic_class, 0);
                topology.routes
            })
            .collect();
        assert_both_ends_agree(&plans, "unselected");
        for rank in 0..4 {
            for peer in (0..4).filter(|&p| p != rank) {
                assert_eq!(
                    route_devices(&endpoints, rank, &plans[rank][peer]),
                    sorted(["roceP2p1s0f0", "rocep1s0f1"]),
                    "rank {rank} to {peer}"
                );
            }
        }
        // Without physical port records, the lower transfer subnet (10.77.2.0/24 before
        // 10.77.3.0/24) breaks the tie the same way.
        let portless: Vec<Vec<Endpoint>> = endpoints
            .iter()
            .map(|devices| {
                devices
                    .iter()
                    .map(|e| Endpoint {
                        port: None,
                        ..e.clone()
                    })
                    .collect()
            })
            .collect();
        let routes = plan_routes(&portless, 0, 2, Links::All).unwrap();
        for peer in 1..4 {
            assert_eq!(
                route_devices(&portless, 0, &routes[peer]),
                sorted(["roceP2p1s0f0", "rocep1s0f1"])
            );
        }

        // Selecting both functions of the switch port removes the transfer port from every
        // endpoint list, so every rank plans both rails over the switch, with the selected class.
        let selection = Selection {
            devices: vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()],
            traffic_class: 106,
        };
        let selected = discover(&selection);
        let endpoints = every_rank(&selected);
        for devices in &endpoints {
            assert_eq!(names(devices), ["roceP2p1s0f1", "rocep1s0f1"]);
            assert!(devices.iter().all(|e| e.ipv4.unwrap().0.octets()[2] != 2));
        }
        let plans: Vec<_> = (0..4)
            .map(|rank| {
                let topology = selected[rank]
                    .topology(&endpoints, rank, Shape::Mesh, Links::All)
                    .unwrap();
                assert_eq!((topology.rails, topology.traffic_class), (2, 106));
                assert_eq!(topology.hcas, ["roceP2p1s0f1", "rocep1s0f1"]);
                topology.routes
            })
            .collect();
        assert_both_ends_agree(&plans, "selected");
        for rank in 0..4 {
            for peer in (0..4).filter(|&p| p != rank) {
                assert_eq!(
                    route_devices(&endpoints, rank, &plans[rank][peer]),
                    sorted(["roceP2p1s0f1", "rocep1s0f1"]),
                    "rank {rank} to {peer}"
                );
            }
        }
        for root in roots {
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_selection_names_the_device_it_cannot_use_instead_of_dropping_it() {
        let root = scratch("selection-errors");
        spark_host(&root, 15);
        device(
            &root,
            "rocep9s0f0",
            "1: DOWN",
            &[(3, "RoCE v2", Ipv4Addr::new(10, 77, 9, 15))],
        );
        let discover = |devices: &[&str]| {
            let selection = Selection {
                devices: devices.iter().map(|&name| name.to_owned()).collect(),
                traffic_class: 106,
            };
            discover_in(&root, &selection, |_, _| Some(24), |_| Default::default())
        };
        for (name, problem) in [
            ("mlx5_7", "is not an RDMA device on this host"),
            ("rocep9s0f0", "has no active port 1"),
            ("rocep1s0f0", "has no RoCEv2 IPv4 GID"),
        ] {
            let error = discover(&["rocep1s0f1", name]).unwrap_err().to_string();
            assert!(
                error.contains(&format!("selected RoCE device {name} {problem}")),
                "{error}"
            );
        }
        let error = discover(&["a", "b", "c", "d", "e"]).unwrap_err().to_string();
        assert!(error.contains("names 5 devices; a host opens at most 4"), "{error}");
        // Discovery checks the list as the configuration file does, for callers that skip it.
        for (devices, problem) in [
            (&["rocep1s0f1", "rocep1s0f1"][..], "names rocep1s0f1 twice"),
            (&[" rocep1s0f1"][..], "\" rocep1s0f1\" is not an RDMA device name"),
            (&["mlx5/0"][..], "\"mlx5/0\" is not an RDMA device name"),
            (&[""][..], "\"\" is not an RDMA device name"),
        ] {
            let error = discover(devices).unwrap_err().to_string();
            assert!(error.contains(&format!("the RoCE device selection {problem}")), "{error}");
        }
        let fabric = discover(&["rocep1s0f1"]).unwrap();
        assert_eq!(names(&fabric.endpoints), ["rocep1s0f1"]);
        assert_eq!((fabric.gid_indices.as_slice(), fabric.traffic_class), (&[3][..], 106));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn shape_to_flags_round_trips_cli_and_persisted_forms() {
        for shape in [
            Shape::Mesh,
            Shape::Ring,
            Shape::Chain,
            Shape::HairpinRing,
            Shape::HairpinChain,
        ] {
            let (ring, chain, proxy, hairpin) = shape.to_flags();
            assert_eq!(Shape::from_flags(ring, chain, proxy), shape);
            assert_eq!(Shape::from_persisted(ring, chain, hairpin).unwrap(), shape);
        }
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn infer_shape_falls_back_to_proxy_ring_when_hairpin_ring_fails_but_hairpin_chain_passes() {
        // 4-rank closed ring with 2 link-local LLDP-paired rails per neighbor edge where rank 2's
        // CW and CCW rail indices are inverted relative to rank 0. `HairpinRing` fails equal-arc
        // HCA disjointness while `HairpinChain` still plans every rank on the open chain.
        let ll = |name: &str, host: u8, mac: &str, neighbors: &[&str]| Endpoint {
            name: name.into(),
            ipv4: Some((Ipv4Addr::new(169, 254, 1, host), 16)),
            mac: Some(mac.into()),
            neighbors: neighbors.iter().map(|s| (*s).into()).collect(),
            ..Endpoint::default()
        };
        let endpoints = vec![
            vec![
                ll("r0d0", 1, "00:00:00:00:00:00", &["00:00:00:00:00:10", "00:00:00:00:00:30"]),
                ll("r0d1", 2, "00:00:00:00:00:01", &["00:00:00:00:00:11", "00:00:00:00:00:31"]),
            ],
            vec![
                ll("r1d0", 3, "00:00:00:00:00:10", &["00:00:00:00:00:00", "00:00:00:00:00:21"]),
                ll("r1d1", 4, "00:00:00:00:00:11", &["00:00:00:00:00:01", "00:00:00:00:00:20"]),
            ],
            vec![
                ll("r2d0", 5, "00:00:00:00:00:20", &["00:00:00:00:00:11", "00:00:00:00:00:30"]),
                ll("r2d1", 6, "00:00:00:00:00:21", &["00:00:00:00:00:10", "00:00:00:00:00:31"]),
            ],
            vec![
                ll("r3d0", 7, "00:00:00:00:00:30", &["00:00:00:00:00:20", "00:00:00:00:00:00"]),
                ll("r3d1", 8, "00:00:00:00:00:31", &["00:00:00:00:00:21", "00:00:00:00:00:01"]),
            ],
        ];
        assert!(
            plan_shape_routes_with_transit(&endpoints, 0, 2, Shape::HairpinRing, Links::All)
                .is_err(),
            "HairpinRing must fail equal-arc disjointness on inverted CW/CCW pairs"
        );
        assert!(
            (0..4).all(|r| {
                plan_shape_routes_with_transit(&endpoints, r, 2, Shape::HairpinChain, Links::All)
                    .is_ok()
            }),
            "HairpinChain must still succeed on the underlying open chain"
        );
        assert_eq!(
            infer_shape(&endpoints, Links::All, false, None).unwrap(),
            Shape::Ring
        );
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn infer_shape_propagates_empty_rank_device_error() {
        let ep = Endpoint {
            name: "r0d0".into(),
            ipv4: Some((Ipv4Addr::new(10, 0, 0, 1), 24)),
            ..Endpoint::default()
        };
        let err = infer_shape(&[vec![ep], Vec::new()], Links::All, false, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("every rank needs at least one RoCE device"),
            "{err}"
        );
    }
}
