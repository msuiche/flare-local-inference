//! Terminal publisher disclosure and consent.
use flare::trust::{Acceptance, Identity, ReviewOptions};
#[cfg(unix)]
pub use flare::trust::{publishers, trusted_profiles};
use flare_helios::runtime_core::{AuthorizedCore, Publisher, VerifiedCore};
use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(test)]
pub fn load(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
) -> Result<(AuthorizedCore, Publisher)> {
    let (authorized, publisher, _, _) = load_with(
        root,
        args,
        progress,
        origin,
        true,
        args.deployment.as_deref(),
        false,
        false,
        true,
    )?;
    Ok((authorized, publisher))
}
fn build_capability_selection(
    args: &crate::cli::Run,
) -> (
    flare_helios::runtime_core::CapabilitySelection,
    flare_helios::runtime_core::RankCapability,
    Option<flare_helios::runtime_core::policy::GpuTopology>,
) {
    let ordinals: Vec<i32> = if !args.gpus.is_empty() {
        (0..args.gpus.len() as i32).collect()
    } else {
        Vec::new()
    };
    let (devices, host_ram, topology) = match crate::hardware::probe_capabilities_isolated(&ordinals)
    {
        Ok(probed) => {
            if let Some(err) = probed.probe_error.as_deref() {
                eprintln!("warning: pre-context device capability probe failed: {err}");
            }
            (
                probed.devices,
                probed
                    .host_ram
                    .or_else(flare_helios::runtime_core::host_ram_bytes),
                probed.topology.map(|topo| topo.to_policy()),
            )
        }
        Err(err) => {
            eprintln!("warning: pre-context device capability probe failed: {err}");
            (
                Vec::new(),
                flare_helios::runtime_core::host_ram_bytes(),
                None,
            )
        }
    };
    let rank0 = flare_helios::runtime_core::RankCapability {
        device: devices.first().copied(),
        host_ram,
    };
    (
        flare_helios::runtime_core::CapabilitySelection {
            devices,
            host_ram,
            options: args.load_options(),
        },
        rank0,
        topology,
    )
}

pub fn load_for_run(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
) -> Result<(
    AuthorizedCore,
    Publisher,
    flare_helios::runtime_core::RankCapability,
    Option<flare_helios::runtime_core::policy::GpuTopology>,
)> {
    load_with(
        root,
        args,
        progress,
        origin,
        true,
        args.deployment.as_deref(),
        args.deployment.is_none(),
        io::stdin().is_terminal() && io::stderr().is_terminal(),
        true,
    )
}
pub fn load_deployment(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    deployment_id: Option<&str>,
) -> Result<(AuthorizedCore, Publisher)> {
    let effective = deployment_id.or(args.deployment.as_deref());
    let (authorized, publisher, _, _) = load_with(
        root,
        args,
        progress,
        origin,
        true,
        effective,
        false,
        io::stdin().is_terminal() && io::stderr().is_terminal(),
        true,
    )?;
    Ok((authorized, publisher))
}
pub fn load_deployment_readonly(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    deployment_id: Option<&str>,
) -> Result<(AuthorizedCore, Publisher)> {
    let effective = deployment_id.or(args.deployment.as_deref());
    let (authorized, publisher, _, _) =
        load_with(root, args, progress, origin, true, effective, false, false, false)?;
    Ok((authorized, publisher))
}
pub fn load_metadata_deployment(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    deployment_id: Option<&str>,
) -> Result<(AuthorizedCore, Publisher)> {
    let effective = deployment_id.or(args.deployment.as_deref());
    let (authorized, publisher, _, _) = load_with(
        root,
        args,
        progress,
        origin,
        false,
        effective,
        false,
        io::stdin().is_terminal() && io::stderr().is_terminal(),
        true,
    )?;
    Ok((authorized, publisher))
}
pub fn load_metadata_deployment_readonly(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    deployment_id: Option<&str>,
) -> Result<(AuthorizedCore, Publisher)> {
    let effective = deployment_id.or(args.deployment.as_deref());
    let (authorized, publisher, _, _) =
        load_with(root, args, progress, origin, false, effective, false, false, false)?;
    Ok((authorized, publisher))
}
#[allow(clippy::too_many_arguments)]
fn load_with(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    verify_payloads: bool,
    deployment_id: Option<&str>,
    probe_capabilities: bool,
    interactive: bool,
    persist_trust: bool,
) -> Result<(
    AuthorizedCore,
    Publisher,
    flare_helios::runtime_core::RankCapability,
    Option<flare_helios::runtime_core::policy::GpuTopology>,
)> {
    let (review, acceptance, rank0_capability, probed_topology) = review_with(
        root,
        args,
        progress,
        origin,
        deployment_id,
        probe_capabilities,
        interactive,
        persist_trust,
    )?;
    let first_use = !review.disclosure.remembered;
    let (authorized, publisher) = if persist_trust {
        review.accept(
            &acceptance,
            args.verify_weights,
            verify_payloads,
            Some(progress),
        )?
    } else {
        review.authorize_without_persisting(
            &acceptance,
            args.verify_weights,
            verify_payloads,
            Some(progress),
        )?
    };
    if persist_trust && first_use {
        eprintln!("Signing key accepted for {}.\n", acceptance.namespace);
    }
    Ok((authorized, publisher, rank0_capability, probed_topology))
}

#[cfg(unix)]
pub fn preload_deployment(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    deployment_id: &str,
) -> Result<(AuthorizedCore, flare::trust::PendingAcceptance)> {
    let (review, acceptance, _, _) = review_with(
        root,
        args,
        progress,
        None,
        Some(deployment_id),
        false,
        false,
        false,
    )?;
    let (authorized, _, pending) =
        review.accept_deferred(&acceptance, args.verify_weights, true, Some(progress))?;
    Ok((authorized, pending))
}

#[allow(clippy::too_many_arguments)]
fn review_with(
    root: &Path,
    args: &crate::cli::Run,
    progress: &mut flare_helios::startup::StartupProgress,
    origin: Option<&str>,
    deployment_id: Option<&str>,
    probe_capabilities: bool,
    interactive: bool,
    persist_trust: bool,
) -> Result<(
    flare::trust::Review,
    Acceptance,
    flare_helios::runtime_core::RankCapability,
    Option<flare_helios::runtime_core::policy::GpuTopology>,
)> {
    if args.hub.tensor_parallel.len() > 1 {
        return Err("select one tensor-parallel size for a run".into());
    }
    let tensor_parallel = args.hub.tensor_parallel.first().copied().or_else(|| {
        if !args.hosts.is_empty() {
            Some((args.hosts.len() + 1) as u32)
        } else if deployment_id.is_none() && args.rank.is_none() && !args.gpus.is_empty() {
            Some(args.gpus.len() as u32)
        } else {
            None
        }
    });
    let phase = progress.phase("Verify core", None);
    let (capability_selection, rank0_capability, probed_topology) = if probe_capabilities {
        phase.detail("probing GPUs");
        let (selection, rank0, topology) = build_capability_selection(args);
        (Some(selection), rank0, topology)
    } else {
        (None, flare_helios::runtime_core::RankCapability::default(), None)
    };
    phase.detail("checking signatures");
    let review = flare::trust::review(
        root,
        &ReviewOptions {
            publisher_keys: args.publisher_keys.clone(),
            profiles: Vec::new(),
            hub: (&args.hub).into(),
            trust_store: args.trust_store.clone(),
            rank: args.rank.filter(|&rank| rank != 0 || args.prestaged),
            tensor_parallel,
            deployment_id: deployment_id.map(str::to_owned),
            capability_selection,
        },
    )?;
    let signatures = review.core().signature_count();
    let mut summary = format!(
        "{signatures} {}",
        if signatures == 1 {
            "signature"
        } else {
            "signatures"
        }
    );
    if let Some(selected) = &review.selected_deployment {
        summary.push_str(&format!(" · {}", selected.summary));
    }
    phase.finish(summary);
    let disclosure = &review.disclosure;
    if let Some(origin) = origin {
        let downloaded = format!("https://huggingface.co/{origin}");
        if downloaded != disclosure.official_source {
            progress.finish_animation();
            eprintln!(
                "\nWarning: downloaded from {downloaded}; the publisher signed {} as its source.",
                disclosure.official_source
            );
        }
    }
    let explicit = match (&args.dangerously_approve_key, &args.dangerously_accept_publisher) {
        (Some(key), Some(owner)) if key == &disclosure.fingerprint && owner == &disclosure.namespace => Some(owner.clone()),
        (None, None) => None,
        _ => return Err("--dangerously-approve-key and --dangerously-accept-publisher must exactly match the authenticated key and namespace".into()),
    };
    if !disclosure.remembered {
        progress.finish_animation();
        eprintln!(
            "\n{}",
            signing_info(
                review.core(),
                &disclosure.fingerprint,
                &disclosure.identity,
                args.verify_weights
            )
        );
    }
    let accepted = if disclosure.remembered {
        disclosure.namespace.clone()
    } else if let Some(owner) = explicit {
        owner
    } else if !persist_trust {
        return Err("publisher is not trusted in trust store; dry-run will not prompt or persist trust".into());
    } else {
        if !interactive {
            return Err("unattended first use requires --dangerously-approve-key FINGERPRINT --dangerously-accept-publisher NAMESPACE".into());
        }
        let namespace = &disclosure.namespace;
        match &disclosure.license_name {
            Some(license) => eprint!(
                "\nType \x1b[1m{namespace}\x1b[0m to agree to the {license} terms and trust this signing key: "
            ),
            None => eprint!("\nType \x1b[1m{namespace}\x1b[0m to trust this signing key: "),
        }
        io::stderr().flush()?;
        let response = acceptance_line(io::stdin().lock())?;
        if response != *namespace {
            return Err("publisher acceptance declined or did not match".into());
        }
        response
    };
    let acceptance = Acceptance {
        fingerprint: disclosure.fingerprint.clone(),
        namespace: accepted,
    };
    Ok((review, acceptance, rank0_capability, probed_topology))
}

pub fn revoke(fingerprint: &str, path: Option<&Path>) -> Result<()> {
    flare::trust::revoke(fingerprint, path)?;
    eprintln!("Removed trust for signer {fingerprint}.");
    Ok(())
}

pub fn import_publisher_key(
    required: &flare::hub::PublisherKeyRequired,
    options: &ReviewOptions,
) -> Result<()> {
    if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return Err("an unknown publisher key requires interactive review; supply its public profile with --publisher-keys PATH for unattended acquisition".into());
    }
    let review = required.review(options)?;
    confirm_key_import(
        &review,
        options.trust_store.as_deref(),
        io::stdin().lock(),
        io::stderr().lock(),
    )
}

fn confirm_key_import(
    review: &flare::hub::PublisherKeyReview,
    trust_store: Option<&Path>,
    input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    let disclosure = &review.disclosure;
    writeln!(output, "\nReview publisher key")?;
    writeln!(output, "Publisher:   {}", review.profile.name)?;
    writeln!(output, "Namespace:   {}", disclosure.namespace)?;
    writeln!(output, "Fingerprint: {}", disclosure.fingerprint)?;
    writeln!(output, "Profile:     {}", review.profile_url)?;
    writeln!(output, "Source:      {}", disclosure.official_source)?;
    writeln!(
        output,
        "Identity:    {}",
        match &disclosure.identity {
            Identity::Verified => "Verified via the publisher's repository".to_owned(),
            Identity::Unverified(reason) => format!("Unverified; {reason}"),
            Identity::Development => "Local development key; verified by no publisher".to_owned(),
        }
    )?;
    writeln!(output, "Signature:   Valid")?;
    if let Some(license) = &disclosure.license_name {
        writeln!(output, "License:     {license}")?;
    }
    if let Some(url) = &disclosure.license_url {
        writeln!(output, "             {url}")?;
    }
    writeln!(
        output,
        "\nImport enables signature verification. Running the model requires separate publisher and license acceptance."
    )?;
    write!(
        output,
        "Type {} to import this public profile and continue downloading, or press Enter to cancel: ",
        disclosure.namespace
    )?;
    output.flush()?;
    let namespace = acceptance_line(input)?;
    if namespace != disclosure.namespace {
        return Err("publisher key import declined or did not match".into());
    }
    review.import(
        &Acceptance {
            fingerprint: disclosure.fingerprint.clone(),
            namespace,
        },
        trust_store,
    )?;
    writeln!(output, "Publisher profile imported.\n")?;
    Ok(())
}

fn signing_info(
    core: &VerifiedCore,
    fingerprint: &str,
    identity: &Identity,
    verify_weights: bool,
) -> String {
    let publisher = core.publisher();
    let mut lines = vec![
        format!("Publisher:  {} ({})", publisher.name, publisher.namespace),
        format!(
            "Identity:   {}",
            match identity {
                Identity::Verified =>
                    format!("Verified via huggingface.co/{}", publisher.namespace),
                Identity::Unverified(reason) => format!("Unverified; {reason}"),
                Identity::Development => "Local development key; verified by no publisher".into(),
            }
        ),
        "Signature:  Valid".into(),
        format!("Source:     {}", core.official_source()),
    ];
    if let Some(license) = core.license() {
        lines.push(format!("License:    {}", license.name));
        if !license.link.is_empty() {
            lines.push(format!("            {}", license.link));
        }
    }
    lines.extend([
        format!(
            "Stored data: {}",
            if verify_weights {
                "Verification enabled"
            } else {
                "Not checked (--verify-weights to check)"
            }
        ),
        String::new(),
        "Signing key:".into(),
        fingerprint.to_owned(),
        String::new(),
        "Executable GPU code can access your process and data.".into(),
    ]);
    if matches!(identity, Identity::Unverified(_)) {
        lines.push("A valid signature does not verify the claimed name or source.".into());
    }
    if publisher.development {
        lines.push("Local development core; not an official published checkpoint.".into());
    } else {
        lines.push("Do not proceed if this core came from another source.".into());
    }
    if core.license().is_some() {
        lines.push(
            "Typing the publisher namespace agrees to the license terms at the link above.".into(),
        );
    }
    lines.push("Only approve a signing key you independently trust.".into());
    if !io::stderr().is_terminal() {
        return format!("Signing key acceptance\n{}", lines.join("\n"));
    }
    #[cfg(windows)]
    let columns = crate::windows::terminal_columns();
    #[cfg(unix)]
    let columns = {
        let mut size: libc::winsize = unsafe { std::mem::zeroed() };
        // SAFETY: ioctl writes terminal dimensions into a valid winsize.
        unsafe { libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size) };
        if size.ws_col == 0 {
            80
        } else {
            usize::from(size.ws_col)
        }
    };
    if columns < 28 {
        return format!("Signing key acceptance\n{}", lines.join("\n"));
    }
    let width = columns.min(80) - 4;
    // Only a publisher-confirmed identity earns the calm frame; development and unknown keys warn.
    let color = if matches!(identity, Identity::Verified) {
        "36"
    } else {
        "33"
    };
    let border = format!("\x1b[{color}m");
    let title = " Signing key acceptance ";
    let mut output = format!(
        "{border}╭─{title}{}╮\x1b[0m\n",
        "─".repeat(width + 1 - title.len())
    );
    for line in lines {
        let mut remaining = line.as_str();
        while remaining.chars().count() > width {
            let end = remaining.char_indices().nth(width).unwrap().0;
            let split = remaining[..end]
                .rfind(' ')
                .filter(|n| *n > width / 2)
                .unwrap_or(end);
            let row = remaining[..split].trim_end();
            output.push_str(&format!(
                "{border}│\x1b[0m {row}{} {border}│\x1b[0m\n",
                " ".repeat(width - row.chars().count())
            ));
            remaining = remaining[split..].trim_start();
        }
        output.push_str(&format!(
            "{border}│\x1b[0m {remaining}{} {border}│\x1b[0m\n",
            " ".repeat(width - remaining.chars().count())
        ));
    }
    output.push_str(&format!("{border}╰{}╯\x1b[0m", "─".repeat(width + 2)));
    output
}

fn acceptance_line(input: impl BufRead) -> io::Result<String> {
    let mut response = String::new();
    input.take(256).read_line(&mut response)?;
    if !response.ends_with('\n') {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "publisher acceptance requires a complete line",
        ));
    }
    response.pop();
    if response.ends_with('\r') {
        response.pop();
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_review(parent: &Path) -> (flare::hub::PublisherKeyReview, std::path::PathBuf) {
        let (core, profile_path, profile, _) = crate::hub::tests::signed_payload_fixture(parent);
        let disclosure = flare::trust::review(
            &core,
            &ReviewOptions {
                publisher_keys: vec![profile_path],
                trust_store: Some(parent.join("trust.toml")),
                hub: flare::options::HubOptions {
                    offline: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
        .disclosure;
        (
            flare::hub::PublisherKeyReview {
                profile,
                disclosure,
                profile_url: "https://huggingface.co/publisher/model/resolve/commit/publisher.json"
                    .into(),
            },
            core,
        )
    }

    #[test]
    fn key_import_persists_verification_without_execution_acceptance() {
        let temp = tempfile::tempdir().unwrap();
        let trust = temp.path().join("trust.toml");
        let (review, core) = key_review(temp.path());
        let mut output = Vec::new();
        confirm_key_import(
            &review,
            Some(&trust),
            &b"local-development\r\n"[..],
            &mut output,
        )
        .unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains(&review.disclosure.fingerprint));
        assert!(output.contains(&review.profile_url));
        assert!(output.contains("Signature:   Valid"));
        assert!(output.contains("separate publisher and license acceptance"));
        let empty = temp.path().join("empty.json");
        std::fs::write(&empty, "[]").unwrap();
        let imported = flare::trust::review(
            &core,
            &ReviewOptions {
                publisher_keys: vec![empty],
                trust_store: Some(trust),
                hub: flare::options::HubOptions {
                    offline: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!imported.disclosure.remembered);
        assert_eq!(
            imported.disclosure.fingerprint,
            review.disclosure.fingerprint
        );
    }

    #[test]
    fn declining_or_incomplete_key_import_never_persists_a_profile() {
        let temp = tempfile::tempdir().unwrap();
        let trust = temp.path().join("trust.toml");
        let (review, _) = key_review(temp.path());
        for input in [
            "\n",
            "wrong\n",
            " local-development\n",
            "local-development \n",
            "local-development",
            "",
        ] {
            assert!(
                confirm_key_import(&review, Some(&trust), input.as_bytes(), Vec::new()).is_err()
            );
            assert!(!trust.exists());
        }
    }

    #[test]
    fn acceptance_is_exact_and_requires_a_complete_bounded_line() {
        assert_eq!(
            acceptance_line(&b"example-publisher\n"[..]).unwrap(),
            "example-publisher"
        );
        assert_eq!(
            acceptance_line(&b"example-publisher\r\n"[..]).unwrap(),
            "example-publisher"
        );
        assert_eq!(
            acceptance_line(&b" example-publisher \n"[..]).unwrap(),
            " example-publisher "
        );
        assert!(acceptance_line(&b"example-publisher"[..]).is_err());
        assert!(acceptance_line([vec![b'x'; 256], vec![b'\n']].concat().as_slice()).is_err());
        assert!(acceptance_line(&b""[..]).is_err());
    }

    #[test]
    fn load_for_run_selects_explicit_deployment_and_rejects_tp_conflict() {
        use clap::Parser as _;
        let temp = tempfile::tempdir().unwrap();
        let (core, profile_path, profile, _) = crate::hub::tests::signed_payload_fixture(temp.path());
        let trust_store = temp.path().join("trust.toml");
        let dep_id = flare_helios::runtime_core::VerifiedCore::open(
            &core,
            std::slice::from_ref(&profile),
            None,
        )
        .unwrap()
        .deployment_id()
        .unwrap()
        .to_owned();

        let make_run = |extra: &[&str]| {
            let mut argv = vec![
                "flare".to_owned(),
                "run".to_owned(),
                core.display().to_string(),
                "--publisher-keys".to_owned(),
                profile_path.display().to_string(),
                "--trust-store".to_owned(),
                trust_store.display().to_string(),
                "--dangerously-approve-key".to_owned(),
                profile.fingerprint(),
                "--dangerously-accept-publisher".to_owned(),
                profile.namespace.clone(),
                "--offline".to_owned(),
            ];
            argv.extend(extra.iter().map(|s| (*s).to_owned()));
            match crate::cli::Cli::try_parse_from(argv).unwrap().command {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            }
        };

        let mut progress = flare_helios::startup::StartupProgress::silent();
        let ok_args = make_run(&["--deployment", &dep_id]);
        let (authorized, _, _, _) = load_for_run(&core, &ok_args, &mut progress, None).unwrap();
        assert_eq!(authorized.deployment_id(), Some(dep_id.as_str()));

        let bad_dep = make_run(&["--deployment", "nonexistent-deployment"]);
        assert!(load_for_run(&core, &bad_dep, &mut progress, None).is_err());

        let conflict_tp = make_run(&["--deployment", &dep_id, "--tensor-parallel", "4"]);
        let err = load_for_run(&core, &conflict_tp, &mut progress, None)
            .err()
            .expect("conflicting --deployment and --tensor-parallel must fail")
            .to_string();
        assert!(err.contains("tensor-parallel"), "{err}");
    }

    #[test]
    fn test_load_rejects_unapproved_key_without_prompting_on_tty() {
        use clap::Parser as _;
        let temp = tempfile::tempdir().unwrap();
        let (core, profile_path, _, _) = crate::hub::tests::signed_payload_fixture(temp.path());
        let trust_store = temp.path().join("trust.toml");
        let argv = vec![
            "flare".to_owned(),
            "run".to_owned(),
            core.display().to_string(),
            "--publisher-keys".to_owned(),
            profile_path.display().to_string(),
            "--trust-store".to_owned(),
            trust_store.display().to_string(),
            "--offline".to_owned(),
        ];
        let run = match crate::cli::Cli::try_parse_from(argv).unwrap().command {
            crate::cli::Command::Run(run) => *run,
            other => panic!("expected Run, got {other:?}"),
        };
        let mut progress = flare_helios::startup::StartupProgress::silent();
        let err = load(&core, &run, &mut progress, None)
            .err()
            .expect("unapproved first use must fail without interactive prompt")
            .to_string();
        assert!(err.contains("unattended first use requires"), "{err}");
        assert!(!trust_store.exists());
    }
}
