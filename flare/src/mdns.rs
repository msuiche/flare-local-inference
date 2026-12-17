// SPDX-License-Identifier: Apache-2.0
//! mDNS/DNS-SD advertisement for HTTP serving endpoints and Orbit agents.
//!
//! A serving process registers one `_ai-gateway._tcp.local.` instance while its HTTP listener is
//! bound to a non-loopback address, unless advertisement is disabled, following the DNS-SD profile
//! of `draft-su-ai-gateway-discovery-00`. A resident Orbit agent (`flare agent`) registers one
//! `_flare-agent._tcp.local.` instance on non-loopback addresses unless `--no-mdns` is set, and
//! `flare orbit discover` / `flare orbit pair` browse that service type. `docs/api.md` specifies
//! both profiles.

use flare_helios::{
    model::{CoreCapabilities, Modality},
    server::Server,
};
use mdns_sd::{
    DaemonStatus, IfKind, IfPredicate, Membership, ResolvedService, RunningState, ServiceDaemon,
    ServiceEvent, ServiceInfo, UnregisterStatus,
};
use std::{
    net::{IpAddr, SocketAddr},
    time::{Duration, Instant},
};

/// DNS-SD service type of an HTTP endpoint that serves AI wire protocols.
pub const SERVICE_TYPE: &str = "_ai-gateway._tcp.local.";
/// DNS-SD service type of a resident Orbit agent.
pub const AGENT_SERVICE_TYPE: &str = "_flare-agent._tcp.local.";
/// Maximum length of one DNS-SD TXT entry (`key=value`).
const MAX_TXT_ENTRY_BYTES: usize = 255;
/// Value of the TXT key `txtvers`, which versions the TXT key set.
const TXT_VERSION: &str = "1";
/// The profile's tokens for text-generation routes under `/v1`.
const TEXT_PROTOCOLS: [&str; 5] = [
    "chat-completions",
    "responses",
    "messages",
    "completions",
    "count-tokens",
];
/// The profile's token for the image-generation route under `/v1`.
const IMAGE_PROTOCOL: &str = "images-generations";
/// The profile's token for the video-generation route under `/v1`.
const VIDEO_PROTOCOL: &str = "videos";
/// The profile's token for the audio-speech route under `/v1`.
const AUDIO_SPEECH_PROTOCOL: &str = "audio-speech";
/// Longest wait for the mDNS thread to report its interfaces while registering.
const REPLY_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest time withdrawing an advertisement and stopping the mDNS thread takes in total, so an
/// unresponsive thread delays closing the server by no more than this.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(1);
/// mdns-sd repeats a goodbye 120 ms after the first; stopping its thread sooner drops the repeat.
const GOODBYE_REPEAT: Duration = Duration::from_millis(150);
/// A DNS label holds 63 bytes; an instance name appends `:` and up to five port digits.
const HOST_LABEL_BYTES: usize = 57;

/// The serving endpoint one advertisement describes.
#[derive(Clone, Debug)]
pub struct Endpoint {
    /// Address the HTTP listener is bound to.
    pub address: SocketAddr,
    /// Random identifier of this server start, as response IDs carry it.
    pub run: u64,
    /// Whether the authenticated routes require the serving key.
    pub authenticated: bool,
    /// Comma-separated protocol tokens derived from the loaded core's output modalities.
    pub protocols: String,
}

/// Derives the comma-separated mDNS `protocols` value from the core's structural capabilities,
/// returning `None` if no supported HTTP serving modality is advertised.
pub fn protocols_for_capabilities(capabilities: &CoreCapabilities) -> Option<String> {
    let mut tokens = Vec::new();
    if capabilities.produces(Modality::Text) {
        tokens.extend(TEXT_PROTOCOLS);
    }
    if capabilities.produces(Modality::Image) {
        tokens.push(IMAGE_PROTOCOL);
    }
    if capabilities.serves_video() {
        tokens.push(VIDEO_PROTOCOL);
    }
    if capabilities.serves_audio_speech() {
        tokens.push(AUDIO_SPEECH_PROTOCOL);
    }
    (!tokens.is_empty()).then(|| tokens.join(","))
}

/// The addresses an advertisement publishes for a listener's bind address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Every address of the selected families on a non-loopback interface.
    Interfaces { ipv4: bool, ipv6: bool },
    /// One non-loopback address, on the interface that holds it.
    Address(IpAddr),
}

impl Scope {
    /// Whether the advertisement publishes a local interface address. A wildcard listener
    /// publishes no IPv6 link-local address: mdns-sd assigns addresses to interfaces by prefix,
    /// and every link-local address has the same one, so each would be announced on every link.
    pub fn publishes(self, address: IpAddr) -> bool {
        match self {
            Self::Interfaces { ipv4, ipv6 } => match address {
                IpAddr::V4(address) => ipv4 && !address.is_loopback(),
                IpAddr::V6(address) => {
                    ipv6 && !address.is_loopback() && !address.is_unicast_link_local()
                }
            },
            Self::Address(bound) => address == bound,
        }
    }
}

/// The scope for a listener bound to `bind`; a loopback listener is not advertised.
/// `ipv6_wildcard_accepts_ipv4` states whether a `::` listener also accepts IPv4 connections.
pub fn scope(bind: IpAddr, ipv6_wildcard_accepts_ipv4: bool) -> Option<Scope> {
    match bind.to_canonical() {
        bind if bind.is_loopback() => None,
        IpAddr::V4(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: true,
            ipv6: false,
        }),
        IpAddr::V6(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: ipv6_wildcard_accepts_ipv4,
            ipv6: true,
        }),
        bind => Some(Scope::Address(bind)),
    }
}

/// The TXT record of an endpoint, in publication order: the profile's four required keys, then
/// its optional ones. `path` is the prefix the `/v1` routes are mounted under, and `tls` is `0`
/// because the listener speaks plain HTTP.
pub fn txt(endpoint: &Endpoint) -> [(&'static str, String); 7] {
    [
        ("txtvers", TXT_VERSION.into()),
        ("path", "/".into()),
        ("tls", "0".into()),
        (
            "auth",
            if endpoint.authenticated { "1" } else { "0" }.into(),
        ),
        ("protocols", endpoint.protocols.clone()),
        ("product", "flare".into()),
        ("id", format!("{:016x}", endpoint.run)),
    ]
}

/// A registered advertisement. Dropping it sends the goodbye and stops the mDNS thread.
pub struct Advertisement {
    daemon: ServiceDaemon,
    fullname: String,
}

impl Advertisement {
    /// Advertises the endpoint `server` serves. Returns `None` when its listener is bound to a
    /// loopback address. An error leaves no mDNS thread behind and does not affect `server`.
    pub fn start(server: &Server) -> Result<Option<Self>, String> {
        let Some(protocols) = protocols_for_capabilities(server.capabilities()) else {
            return Ok(None);
        };
        Self::register(&Endpoint {
            address: server.address(),
            run: server.snapshot().session_id,
            authenticated: server.requires_api_key(),
            protocols,
        })
    }

    /// Advertises `endpoint`, or returns `None` when its address is a loopback address.
    pub fn register(endpoint: &Endpoint) -> Result<Option<Self>, String> {
        let Some(scope) = scope(endpoint.address.ip(), ipv6_wildcard_accepts_ipv4()) else {
            return Ok(None);
        };
        let name = host_name()?;
        let label = host_label(&name)?;
        let port = endpoint.address.port();
        let instance = format!("{label}:{port}");
        // The operating system's mDNS responder owns `<hostname>.local.`; claiming it would
        // conflict with that responder, and probing would rename the advertised host.
        let host = format!("flare-{:016x}.local.", endpoint.run);
        let properties = txt(endpoint);
        let info = match scope {
            // The mDNS thread fills in the interface addresses and follows their changes.
            Scope::Interfaces { .. } => {
                ServiceInfo::new(SERVICE_TYPE, &instance, &host, (), port, &properties[..])
                    .map(ServiceInfo::enable_addr_auto)
            }
            Scope::Address(address) => ServiceInfo::new(
                SERVICE_TYPE,
                &instance,
                &host,
                address,
                port,
                &properties[..],
            ),
        }
        .map_err(|error| error.to_string())?;
        let fullname = info.get_fullname().to_owned();
        let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
        if let Err(error) = publish(&daemon, scope, info) {
            // Nothing is registered, so the thread stops without a goodbye.
            stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
            return Err(error);
        }
        Ok(Some(Self { daemon, fullname }))
    }
}

/// Limits `daemon` to the scope's addresses and registers `info` on them.
fn publish(daemon: &ServiceDaemon, scope: Scope, info: ServiceInfo) -> Result<(), String> {
    let failed = |error: mdns_sd::Error| error.to_string();
    // A later selection overrides an earlier one, so only the scope's addresses stay enabled.
    daemon.disable_interface(IfKind::All).map_err(failed)?;
    daemon
        .enable_interface(IfKind::Predicate(IfPredicate::new(move |interface| {
            scope.publishes(interface.ip())
        })))
        .map_err(failed)?;
    let status = daemon
        .status()
        .map_err(failed)?
        .recv_timeout(REPLY_TIMEOUT)
        .map_err(|_| "the mDNS thread did not report its interfaces")?;
    match status {
        DaemonStatus::Running(state) => joined(&state)?,
        _ => return Err("the mDNS thread stopped".into()),
    }
    daemon.register(info).map_err(failed)
}

/// Stops the mDNS thread, waiting for its confirmation until `deadline`.
fn stop(daemon: &ServiceDaemon, deadline: Instant) {
    if let Ok(reply) = daemon.shutdown() {
        let _ = reply.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    }
}

impl Drop for Advertisement {
    fn drop(&mut self) {
        let deadline = Instant::now() + TEARDOWN_TIMEOUT;
        let left = || deadline.saturating_duration_since(Instant::now());
        // The reply arrives after the first goodbye left on every interface.
        let withdrawn = self
            .daemon
            .unregister(&self.fullname)
            .ok()
            .and_then(|reply| reply.recv_timeout(left()).ok());
        if matches!(withdrawn, Some(UnregisterStatus::OK)) {
            std::thread::sleep(GOODBYE_REPEAT.min(left()));
        }
        stop(&self.daemon, deadline);
    }
}

/// Requires one enabled interface in the mDNS multicast group; without one nothing is announced.
fn joined(state: &RunningState) -> Result<(), String> {
    let memberships = || {
        state
            .enabled_intfs()
            .iter()
            .flat_map(|interface| [interface.ipv4(), interface.ipv6()])
            .flatten()
    };
    if memberships().any(Membership::is_joined) {
        return Ok(());
    }
    let cause = [
        state.ipv4_socket().bind_error(),
        state.ipv6_socket().bind_error(),
    ]
    .into_iter()
    .flatten()
    .chain(memberships().filter_map(Membership::join_error))
    .next();
    Err(match cause {
        Some(cause) => format!("no network interface joined the mDNS multicast group: {cause}"),
        None => "no network interface that is up holds an address to advertise".into(),
    })
}

/// Whether a listener bound to `::` also accepts IPv4 connections. Helios leaves `IPV6_V6ONLY`
/// at the operating system's default: Linux takes it from `net.ipv6.bindv6only`, and Windows
/// sets it.
fn ipv6_wildcard_accepts_ipv4() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/sys/net/ipv6/bindv6only")
            .is_ok_and(|value| value.trim() == "0")
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(unix)]
fn host_name() -> Result<String, String> {
    let mut name = [0u8; 256];
    // SAFETY: gethostname writes within the given length, which keeps the last byte zero.
    if unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len() - 1) } != 0 {
        return Err(format!(
            "cannot read the host name: {}",
            std::io::Error::last_os_error()
        ));
    }
    let length = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len());
    String::from_utf8(name[..length].to_vec()).map_err(|_| "the host name is not UTF-8".into())
}

#[cfg(windows)]
fn host_name() -> Result<String, String> {
    crate::windows::host_name().map_err(|error| format!("cannot read the host name: {error}"))
}

/// The first DNS label of the host name, cut so that an instance name with a port fits a label.
fn host_label(name: &str) -> Result<&str, String> {
    let label = name.trim().split('.').next().unwrap_or_default();
    let mut end = label.len().min(HOST_LABEL_BYTES);
    while !label.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        return Err("the host name is empty".into());
    }
    Ok(&label[..end])
}

/// The Orbit agent endpoint one mDNS advertisement describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentEndpoint {
    /// Address the agent TCP listener is bound to.
    pub address: SocketAddr,
    /// Host or node name advertised for discovery and pairing.
    pub name: String,
    /// Agent wire protocol version.
    pub version: u32,
    /// Node public-key fingerprint.
    pub fingerprint: String,
    /// Whether the node holds an authorized controller set.
    pub paired: bool,
    /// GPU product name read without creating a CUDA context, or empty when absent.
    pub gpu: String,
    /// RoCE endpoints formatted as `name address/prefix` or `name -`.
    pub rails: String,
}

/// One Orbit agent resolved from `_flare-agent._tcp.local.`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredAgent {
    /// Advertised node name (instance label before any `:port` suffix).
    pub name: String,
    /// Address the advertisement reported for reaching the agent.
    pub address: SocketAddr,
    pub version: Option<u32>,
    pub fingerprint: String,
    pub paired: bool,
    pub gpu: String,
    pub rails: String,
}

/// Format encoded `roce_fabric` lines (`name ipv4/prefix lldp` or `name - -`) into the compact
/// `rails` TXT value (`name address/prefix` per device with an IPv4 GID, `name -` otherwise).
pub fn format_rails_txt(encoded_fabric: &[u8]) -> String {
    let Ok(text) = std::str::from_utf8(encoded_fabric) else {
        return String::new();
    };
    let mut parts = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        let address = fields.next().unwrap_or("-");
        if address == "-" {
            parts.push(format!("{name} -"));
        } else {
            parts.push(format!("{name} {address}"));
        }
    }
    parts.join(", ")
}

fn clamp_txt_value(key: &str, value: &str) -> String {
    let max_val = MAX_TXT_ENTRY_BYTES.saturating_sub(key.len() + 1);
    if value.len() <= max_val {
        return value.to_owned();
    }
    let mut end = max_val;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

/// The TXT record of an Orbit agent advertisement.
pub fn agent_txt(endpoint: &AgentEndpoint) -> [(&'static str, String); 5] {
    [
        ("v", clamp_txt_value("v", &endpoint.version.to_string())),
        ("fp", clamp_txt_value("fp", &endpoint.fingerprint)),
        ("paired", if endpoint.paired { "1" } else { "0" }.to_owned()),
        ("gpu", clamp_txt_value("gpu", &endpoint.gpu)),
        ("rails", clamp_txt_value("rails", &endpoint.rails)),
    ]
}

/// Parse one `_flare-agent._tcp.local.` instance name, socket address, and TXT entries into a
/// [`DiscoveredAgent`].
pub fn parse_agent_txt<'a>(
    instance_or_fullname: &str,
    address: SocketAddr,
    properties: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> DiscoveredAgent {
    let stripped = instance_or_fullname
        .strip_suffix(AGENT_SERVICE_TYPE)
        .unwrap_or(instance_or_fullname)
        .trim_end_matches('.');
    let name = stripped
        .rsplit_once(':')
        .filter(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()))
        .map_or(stripped, |(prefix, _)| prefix)
        .to_owned();

    let mut version = None;
    let mut fingerprint = String::new();
    let mut paired = false;
    let mut gpu = String::new();
    let mut rails = String::new();

    for (key, value) in properties {
        match key.to_ascii_lowercase().as_str() {
            "v" => version = value.parse::<u32>().ok(),
            "fp" => fingerprint = value.to_owned(),
            "paired" => paired = value == "1",
            "gpu" => gpu = value.to_owned(),
            "rails" => rails = value.to_owned(),
            _ => {}
        }
    }

    DiscoveredAgent {
        name,
        address,
        version,
        fingerprint,
        paired,
        gpu,
        rails,
    }
}

/// A registered Orbit agent advertisement. Dropping it sends the goodbye and stops the mDNS thread.
pub struct AgentAdvertisement {
    daemon: ServiceDaemon,
    fullname: String,
    scope: Option<Scope>,
}

fn build_agent_service_info(
    endpoint: &AgentEndpoint,
) -> Result<Option<(Scope, ServiceInfo)>, String> {
    let Some(scope) = scope(endpoint.address.ip(), ipv6_wildcard_accepts_ipv4()) else {
        return Ok(None);
    };
    let raw_name = if endpoint.name.trim().is_empty() {
        host_name()?
    } else {
        endpoint.name.clone()
    };
    let label = host_label(&raw_name)?;
    let port = endpoint.address.port();
    let instance = format!("{label}:{port}");
    let fp_suffix: String = endpoint
        .fingerprint
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(16)
        .collect();
    let host = if fp_suffix.is_empty() {
        format!("flare-agent-{port}.local.")
    } else {
        format!("flare-agent-{fp_suffix}.local.")
    };
    let properties = agent_txt(endpoint);
    let info = match scope {
        Scope::Interfaces { .. } => ServiceInfo::new(
            AGENT_SERVICE_TYPE,
            &instance,
            &host,
            (),
            port,
            &properties[..],
        )
        .map(ServiceInfo::enable_addr_auto),
        Scope::Address(address) => ServiceInfo::new(
            AGENT_SERVICE_TYPE,
            &instance,
            &host,
            address,
            port,
            &properties[..],
        ),
    }
    .map_err(|error| error.to_string())?;
    Ok(Some((scope, info)))
}

impl AgentAdvertisement {
    /// Advertises `endpoint` as `_flare-agent._tcp.local.`, or returns `None` when bound to a
    /// loopback address.
    pub fn register(endpoint: &AgentEndpoint) -> Result<Option<Self>, String> {
        let Some((scope, info)) = build_agent_service_info(endpoint)? else {
            return Ok(None);
        };
        let fullname = info.get_fullname().to_owned();
        let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
        if let Err(error) = publish(&daemon, scope, info) {
            stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
            return Err(error);
        }
        Ok(Some(Self {
            daemon,
            fullname,
            scope: Some(scope),
        }))
    }

    /// Re-registers the advertisement with refreshed TXT records (for example after pairing or
    /// controller-set changes) without restarting the mDNS daemon or disrupting unchanged scopes.
    pub fn update(&mut self, endpoint: &AgentEndpoint) -> Result<(), String> {
        let Some((scope, info)) = build_agent_service_info(endpoint)? else {
            return Err("cannot update mDNS advertisement to a loopback address".into());
        };
        let next_fullname = info.get_fullname().to_owned();
        let old_fullname = (next_fullname != self.fullname).then(|| self.fullname.clone());
        if self.scope != Some(scope) {
            // `publish` disables all interfaces before enabling `scope`, so a failed scope change
            // leaves the daemon interface set unknown; clear `self.scope` before calling `publish`
            // so any subsequent update re-enables interfaces instead of taking the fast path.
            self.scope = None;
            publish(&self.daemon, scope, info)?;
            self.scope = Some(scope);
        } else {
            self.daemon
                .register(info)
                .map_err(|error| error.to_string())?;
        }
        if let Some(old) = old_fullname {
            let _ = self.daemon.unregister(&old);
        }
        self.fullname = next_fullname;
        Ok(())
    }

    pub fn fullname(&self) -> &str {
        &self.fullname
    }
}

impl Drop for AgentAdvertisement {
    fn drop(&mut self) {
        let deadline = Instant::now() + TEARDOWN_TIMEOUT;
        let left = || deadline.saturating_duration_since(Instant::now());
        let withdrawn = self
            .daemon
            .unregister(&self.fullname)
            .ok()
            .and_then(|reply| reply.recv_timeout(left()).ok());
        if matches!(withdrawn, Some(UnregisterStatus::OK)) {
            std::thread::sleep(GOODBYE_REPEAT.min(left()));
        }
        stop(&self.daemon, deadline);
    }
}

fn preferred_address(service: &ResolvedService) -> Option<IpAddr> {
    let mut fallback = None;
    for addr in &service.addresses {
        let ip = addr.to_ip_addr();
        if ip.is_loopback() {
            continue;
        }
        if ip.is_ipv4() {
            return Some(ip);
        }
        if fallback.is_none() {
            fallback = Some(ip);
        }
    }
    fallback
}

/// Browse `_flare-agent._tcp.local.` for `timeout` and return resolved agents sorted by name and
/// address.
pub fn discover_agents(timeout: Duration) -> Result<Vec<DiscoveredAgent>, String> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| "discovery timeout exceeds maximum representable duration".to_owned())?;
    let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
    let receiver = daemon
        .browse(AGENT_SERVICE_TYPE)
        .map_err(|error| error.to_string())?;
    let mut seen = std::collections::BTreeMap::<(String, String), DiscoveredAgent>::new();
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        match receiver.recv_timeout(remaining) {
            Ok(ServiceEvent::ServiceResolved(service)) => {
                let Some(ip) = preferred_address(&service) else {
                    continue;
                };
                let socket = SocketAddr::new(ip, service.port);
                let props: Vec<(&str, &str)> = service
                    .txt_properties
                    .iter()
                    .map(|p| (p.key(), p.val_str()))
                    .collect();
                let discovered = parse_agent_txt(&service.fullname, socket, props);
                let key = (service.fullname.clone(), discovered.fingerprint.clone());
                seen.insert(key, discovered);
            }
            Ok(ServiceEvent::ServiceRemoved(_, fullname)) => {
                seen.retain(|(name, _), _| name != &fullname);
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    let _ = daemon.stop_browse(AGENT_SERVICE_TYPE);
    stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
    let mut results: Vec<DiscoveredAgent> = seen.into_values().collect();
    results.sort_by(|a, b| a.name.cmp(&b.name).then(a.address.cmp(&b.address)));
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mdns_sd::{ResolvedService, ServiceEvent};
    use std::{
        net::{Ipv4Addr, Ipv6Addr, TcpListener},
        time::Instant,
    };

    const LAN_V4: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20));
    const LAN_V6: IpAddr = IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 0x20));

    fn endpoint(address: SocketAddr) -> Endpoint {
        Endpoint {
            address,
            run: 0x00ab_cdef_0123_4567,
            authenticated: true,
            protocols: TEXT_PROTOCOLS.join(","),
        }
    }

    /// An endpoint on `listener` with a random run, as a server start has: the advertised
    /// host name derives from the run, and concurrent test runs on one link must not share it.
    fn started(listener: &TcpListener) -> Endpoint {
        use std::hash::BuildHasher;
        Endpoint {
            run: std::collections::hash_map::RandomState::new().hash_one(0u8),
            ..endpoint(listener.local_addr().unwrap())
        }
    }

    #[test]
    fn loopback_binds_are_not_advertised() {
        for bind in ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"] {
            let bind: IpAddr = bind.parse().unwrap();
            assert_eq!(scope(bind, true), None, "{bind}");
            assert_eq!(scope(bind, false), None, "{bind}");
        }
        let registered = Advertisement::register(&endpoint("127.0.0.1:8000".parse().unwrap()));
        assert!(registered.unwrap().is_none());
    }

    #[test]
    fn wildcard_binds_advertise_the_families_the_listener_accepts() {
        let ipv4: IpAddr = Ipv4Addr::UNSPECIFIED.into();
        let ipv6: IpAddr = Ipv6Addr::UNSPECIFIED.into();
        for dual in [false, true] {
            assert_eq!(
                scope(ipv4, dual),
                Some(Scope::Interfaces {
                    ipv4: true,
                    ipv6: false
                })
            );
            assert_eq!(
                scope(ipv6, dual),
                Some(Scope::Interfaces {
                    ipv4: dual,
                    ipv6: true
                })
            );
        }
        let ipv4_only = scope(ipv4, true).unwrap();
        assert!(ipv4_only.publishes(LAN_V4));
        assert!(!ipv4_only.publishes(LAN_V6));
        assert!(!ipv4_only.publishes(Ipv4Addr::LOCALHOST.into()));
        let ipv6_only = scope(ipv6, false).unwrap();
        assert!(ipv6_only.publishes(LAN_V6));
        let link_local: IpAddr = "fe80::1".parse().unwrap();
        assert!(!ipv6_only.publishes(link_local));
        assert!(!scope(ipv6, true).unwrap().publishes(link_local));
        // A listener bound to one link-local address still advertises it.
        assert!(scope(link_local, true).unwrap().publishes(link_local));
        assert!(!ipv6_only.publishes(LAN_V4));
        assert!(!ipv6_only.publishes(Ipv6Addr::LOCALHOST.into()));
        let dual = scope(ipv6, true).unwrap();
        assert!(dual.publishes(LAN_V4) && dual.publishes(LAN_V6));
        assert!(!dual.publishes(Ipv4Addr::LOCALHOST.into()));
        assert!(!dual.publishes(Ipv6Addr::LOCALHOST.into()));
    }

    #[test]
    fn specific_binds_advertise_only_their_address() {
        for (bind, bound) in [
            (LAN_V4, LAN_V4),
            (LAN_V6, LAN_V6),
            ("::ffff:192.168.1.20".parse().unwrap(), LAN_V4),
        ] {
            let scope = scope(bind, true).unwrap();
            assert_eq!(scope, Scope::Address(bound));
            assert!(scope.publishes(bound));
            assert!(!scope.publishes(Ipv4Addr::new(192, 168, 1, 21).into()));
            assert!(!scope.publishes(Ipv4Addr::LOCALHOST.into()));
            assert!(!scope.publishes(if bound == LAN_V4 { LAN_V6 } else { LAN_V4 }));
        }
    }

    #[test]
    fn txt_record_follows_the_ai_gateway_profile() {
        let mut described = endpoint("0.0.0.0:8000".parse().unwrap());
        assert_eq!(
            txt(&described),
            [
                ("txtvers", "1".to_owned()),
                ("path", "/".to_owned()),
                ("tls", "0".to_owned()),
                ("auth", "1".to_owned()),
                (
                    "protocols",
                    "chat-completions,responses,messages,completions,count-tokens".to_owned()
                ),
                ("product", "flare".to_owned()),
                ("id", "00abcdef01234567".to_owned()),
            ]
        );
        described.authenticated = false;
        described.run = u64::MAX;
        let record = txt(&described);
        assert_eq!(record[3], ("auth", "0".to_owned()));
        assert_eq!(record[6], ("id", "ffffffffffffffff".to_owned()));
        // The profile caps the TXT payload, with one length byte per string, at 400 bytes.
        let payload: usize = record
            .iter()
            .map(|(key, value)| 1 + key.len() + 1 + value.len())
            .sum();
        assert!(payload <= 400, "{payload}");

        let caps = |outputs: Vec<Modality>| CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: outputs,
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: vec![],
            video_outputs: vec![],
            audio_outputs: vec![],
            speech: None,
            iteration_bounds: None,
        };
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text])).as_deref(),
            Some("chat-completions,responses,messages,completions,count-tokens")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Image])).as_deref(),
            Some("images-generations")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text, Modality::Image])).as_deref(),
            Some("chat-completions,responses,messages,completions,count-tokens,images-generations")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Video])),
            None
        );
        let mut nv12_video = caps(vec![Modality::Video]);
        nv12_video
            .video_outputs
            .push(flare_helios::model::VideoOutputVariant {
                graph_name: "decode_video".into(),
                graph_index: 0,
                buffer: "video_out".into(),
                kind: flare_helios::model::contract::OutputKind::VideoNv12U8,
                width: 640,
                height: 360,
                frames: 24,
                fps: 24,
                patch_tokens: 1024,
                default_variant: true,
                audio: None,
            });
        assert_eq!(
            protocols_for_capabilities(&nv12_video).as_deref(),
            Some("videos")
        );
        assert_eq!(protocols_for_capabilities(&caps(vec![Modality::Audio])), None);
    }

    #[test]
    fn host_labels_keep_the_first_label_within_the_instance_name_limit() {
        assert_eq!(host_label("maxwell"), Ok("maxwell"));
        assert_eq!(host_label("maxwell.example.com\n"), Ok("maxwell"));
        assert_eq!(host_label(&"a".repeat(64)), Ok(&*"a".repeat(57)));
        // A two-byte character that straddles the limit is dropped whole.
        assert_eq!(
            host_label(&format!("{}é", "a".repeat(56))),
            Ok(&*"a".repeat(56))
        );
        assert!(host_label("").is_err());
        assert!(host_label(".example.com").is_err());
    }

    /// Waits for `wanted` on `events`, failing after ten seconds.
    fn expect<T>(
        events: &mdns_sd::Receiver<ServiceEvent>,
        what: &str,
        mut wanted: impl FnMut(ServiceEvent) -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let event = events
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|_| {
                    panic!(
                        "{what} did not arrive within ten seconds; this test needs a \
                         non-loopback network interface that delivers multicast"
                    )
                });
            if let Some(found) = wanted(event) {
                return found;
            }
        }
    }

    fn resolved(events: &mdns_sd::Receiver<ServiceEvent>, fullname: &str) -> Box<ResolvedService> {
        expect(events, "the advertised instance", |event| match event {
            ServiceEvent::ServiceResolved(service)
                if service.fullname.eq_ignore_ascii_case(fullname) =>
            {
                Some(service)
            }
            _ => None,
        })
    }

    fn register(endpoint: &Endpoint) -> Advertisement {
        Advertisement::register(endpoint)
            .unwrap_or_else(|error| {
                panic!(
                    "{error}; this test needs a non-loopback network interface that delivers \
                     multicast"
                )
            })
            .expect("a non-loopback endpoint is advertised")
    }

    fn addresses(service: &ResolvedService) -> Vec<IpAddr> {
        service
            .addresses
            .iter()
            .map(|address| address.to_ip_addr())
            .collect()
    }

    #[test]
    fn a_browser_discovers_and_loses_the_registered_endpoint() {
        // Held listeners reserve ports, so the instance names are unique on this host.
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        let wildcard = started(&listener);
        let advertisement = register(&wildcard);
        let fullname = advertisement.fullname.clone();
        let label = host_name().unwrap();
        let label = host_label(&label).unwrap();
        assert_eq!(
            fullname,
            format!("{label}:{}.{SERVICE_TYPE}", wildcard.address.port())
        );

        let browser = ServiceDaemon::new().unwrap();
        let events = browser.browse(SERVICE_TYPE).unwrap();
        let service = resolved(&events, &fullname);
        assert_eq!(service.ty_domain, SERVICE_TYPE);
        assert_eq!(service.port, wildcard.address.port());
        assert_eq!(service.host, format!("flare-{:016x}.local.", wildcard.run));
        let properties: Vec<_> = service
            .txt_properties
            .iter()
            .map(|property| (property.key().to_owned(), property.val_str().to_owned()))
            .collect();
        let expected: Vec<_> = txt(&wildcard)
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        assert_eq!(properties, expected);
        let published = addresses(&service);
        assert!(!published.is_empty());
        assert!(
            published
                .iter()
                .all(|address| address.is_ipv4() && !address.is_loopback()),
            "{published:?}"
        );

        drop(advertisement);
        expect(&events, "the goodbye", |event| match event {
            ServiceEvent::ServiceRemoved(_, removed) if removed.eq_ignore_ascii_case(&fullname) => {
                Some(())
            }
            _ => None,
        });

        // A listener on one address publishes that address alone.
        let bound = published[0];
        let listener = TcpListener::bind((bound, 0)).unwrap();
        let specific = started(&listener);
        let advertisement = register(&specific);
        let service = resolved(&events, &advertisement.fullname);
        assert_eq!(service.port, specific.address.port());
        assert_eq!(addresses(&service), [bound]);
        drop(advertisement);
        let _ = browser.shutdown();
    }

    #[test]
    fn discover_agents_rejects_unrepresentable_timeout_without_panicking() {
        let error = discover_agents(Duration::MAX).expect_err("Duration::MAX must return Err");
        assert!(error.contains("timeout"), "unexpected error: {error}");
    }

    #[test]
    fn agent_txt_and_parser_round_trip_and_clamp_long_values() {
        let encoded = b"rocep1s0f0 10.10.0.1/24 peer-a\nrocep1s0f1 - -\n";
        let rails = format_rails_txt(encoded);
        assert_eq!(rails, "rocep1s0f0 10.10.0.1/24, rocep1s0f1 -");

        let endpoint = AgentEndpoint {
            address: "0.0.0.0:29900".parse().unwrap(),
            name: "spark-1.local".into(),
            version: 7,
            fingerprint: "0123456789abcdef".into(),
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: rails.clone(),
        };
        let props = agent_txt(&endpoint);
        let addr: SocketAddr = "198.51.100.20:29900".parse().unwrap();
        let parsed = parse_agent_txt(
            "spark-1:29900._flare-agent._tcp.local.",
            addr,
            props.iter().map(|(k, v)| (*k, v.as_str())),
        );
        assert_eq!(parsed.name, "spark-1");
        assert_eq!(parsed.address, addr);
        assert_eq!(parsed.version, Some(7));
        assert_eq!(parsed.fingerprint, "0123456789abcdef");
        assert!(!parsed.paired);
        assert_eq!(parsed.gpu, "NVIDIA GB10");
        assert_eq!(parsed.rails, rails);

        // DNS-SD TXT entries must not exceed 255 bytes (`key=value`).
        let long_endpoint = AgentEndpoint {
            rails: "r".repeat(400),
            ..endpoint
        };
        for (key, value) in agent_txt(&long_endpoint) {
            assert!(key.len() + 1 + value.len() <= MAX_TXT_ENTRY_BYTES);
        }
    }

    #[test]
    fn loopback_agent_is_not_advertised() {
        let endpoint = AgentEndpoint {
            address: "127.0.0.1:29900".parse().unwrap(),
            name: "local".into(),
            version: 7,
            fingerprint: "abcdef0123456789".into(),
            paired: true,
            gpu: String::new(),
            rails: String::new(),
        };
        assert!(AgentAdvertisement::register(&endpoint).unwrap().is_none());
    }

    #[test]
    fn agent_advertisement_is_discovered_and_updated_with_its_txt_fields() {
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let fp = format!("fp{:014x}", addr.port());
        let endpoint = AgentEndpoint {
            address: addr,
            name: format!("orbit-test-{}", addr.port()),
            version: 7,
            fingerprint: fp.clone(),
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: "mlx5_0 10.10.0.1/24".into(),
        };
        let mut adv = AgentAdvertisement::register(&endpoint)
            .unwrap()
            .expect("wildcard agent address advertises");
        let found = discover_agents(Duration::from_secs(2)).unwrap();
        let matched = found
            .iter()
            .find(|agent| agent.fingerprint == fp)
            .unwrap_or_else(|| panic!("expected agent {fp} in {found:?}"));
        assert_eq!(matched.name, endpoint.name);
        assert_eq!(matched.address.port(), addr.port());
        assert_eq!(matched.version, Some(7));
        assert!(!matched.paired);
        assert_eq!(matched.gpu, "NVIDIA GB10");
        assert_eq!(matched.rails, "mlx5_0 10.10.0.1/24");

        // Loopback update must fail cleanly instead of silently keeping stale records.
        let loopback = AgentEndpoint {
            address: "127.0.0.1:29900".parse().unwrap(),
            ..endpoint.clone()
        };
        let loopback_err = adv
            .update(&loopback)
            .expect_err("loopback update must fail");
        assert!(loopback_err.contains("loopback"), "{loopback_err}");

        // Refreshing TXT fields (e.g. unpaired -> paired) updates the live advertisement.
        let paired_endpoint = AgentEndpoint {
            paired: true,
            ..endpoint.clone()
        };
        adv.update(&paired_endpoint).unwrap();
        let refreshed = discover_agents(Duration::from_secs(2)).unwrap();
        let matched_after = refreshed
            .iter()
            .find(|agent| agent.fingerprint == fp)
            .unwrap_or_else(|| panic!("expected updated agent {fp} in {refreshed:?}"));
        assert!(matched_after.paired);

        // Failed scope change must invalidate cached scope so restoring the original scope
        // re-enables interfaces instead of registering on a disabled daemon.
        let unreachable_scope = AgentEndpoint {
            address: "198.51.100.99:29900".parse().unwrap(),
            ..paired_endpoint.clone()
        };
        assert!(
            adv.update(&unreachable_scope).is_err(),
            "unassigned address scope update must fail"
        );
        assert_eq!(adv.scope, None);
        adv.update(&paired_endpoint).unwrap();
        assert!(adv.scope.is_some());
        let recovered = discover_agents(Duration::from_secs(2)).unwrap();
        assert!(
            recovered.iter().any(|agent| agent.fingerprint == fp && agent.paired),
            "expected recovered agent {fp} after failed scope change in {recovered:?}"
        );
        drop(adv);
    }

    #[test]
    fn parse_agent_txt_accepts_only_literal_one_for_paired() {
        let addr: SocketAddr = "10.0.0.1:29900".parse().unwrap();
        assert!(parse_agent_txt("n._flare-agent._tcp.local.", addr, [("paired", "1")]).paired);
        for raw in ["0", "", "false", "true", "yes", "2"] {
            assert!(
                !parse_agent_txt("n._flare-agent._tcp.local.", addr, [("paired", raw)]).paired,
                "unexpected paired=true for {raw:?}"
            );
        }
    }

    #[test]
    fn protocols_for_capabilities_advertises_videos_only_when_nv12_variants_exist() {
        let rgb_only = CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Video],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            video_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            speech: None,
            iteration_bounds: None,
        };
        assert_eq!(protocols_for_capabilities(&rgb_only), None);

        let mut nv12 = rgb_only;
        nv12.video_outputs.push(flare_helios::model::VideoOutputVariant {
            graph_name: "decode_video".into(),
            graph_index: 0,
            buffer: "video_out".into(),
            kind: flare_helios::model::contract::OutputKind::VideoNv12U8,
            width: 640,
            height: 360,
            frames: 24,
            fps: 24,
            patch_tokens: 1024,
            default_variant: true,
            audio: None,
        });
        assert_eq!(protocols_for_capabilities(&nv12).as_deref(), Some("videos"));
    }
}
