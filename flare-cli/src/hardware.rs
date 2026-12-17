//! Terminal launcher hardware discovery.
pub use flare::hardware::detect;
use flare_helios::runtime_core::{DeviceCapability, MemorySnapshot, NativeResources, host_ram_bytes};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::Path,
    process::Stdio,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// Serializable snapshot of one visible GPU for subprocess capability probing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedVisibleGpu {
    pub ordinal: i32,
    pub architecture: [i32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    pub integrated: bool,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Serializable host GPU topology (visible GPUs + NVLink P2P pairs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedTopology {
    pub gpus: Vec<ProbedVisibleGpu>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nvlink_pairs: Vec<(usize, usize)>,
}

impl ProbedTopology {
    pub fn from_policy(topology: &flare_helios::runtime_core::policy::GpuTopology) -> Self {
        Self {
            gpus: topology
                .gpus
                .iter()
                .map(|g| ProbedVisibleGpu {
                    ordinal: g.ordinal,
                    architecture: g.architecture,
                    platform: g.platform.map(str::to_owned),
                    integrated: g.integrated,
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                })
                .collect(),
            nvlink_pairs: topology.nvlink_pairs.clone(),
        }
    }

    pub fn to_policy(&self) -> flare_helios::runtime_core::policy::GpuTopology {
        use flare_helios::runtime_core::policy::{GpuTopology, VisibleGpu};
        GpuTopology {
            gpus: self
                .gpus
                .iter()
                .map(|g| VisibleGpu {
                    ordinal: g.ordinal,
                    architecture: g.architecture,
                    platform: g.platform.as_deref().and_then(|slug| {
                        flare_helios::core::naming::PLATFORMS
                            .iter()
                            .copied()
                            .find(|&p| p == slug)
                    }),
                    integrated: g.integrated,
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                })
                .collect(),
            nvlink_pairs: self.nvlink_pairs.clone(),
        }
    }
}

/// Serializable result of the isolated `hardware-plan` probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedHubPlan {
    pub platform: String,
    pub compatible_gpu_count: usize,
}

/// Pre-context device capabilities and host RAM observed inside a short-lived probe process.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedCapabilities {
    pub devices: Vec<DeviceCapability>,
    pub host_ram: Option<MemorySnapshot>,
    /// Driver or NVML probe error when device discovery failed, distinct from an empty mask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
    /// Visible GPU topology and NVLink P2P pairs for zero-argument placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<ProbedTopology>,
}

/// Overlay CUDA driver-reported `integrated` and memory snapshots onto a CUDA-ordered topology.
fn overlay_device_capabilities(
    topo: &mut flare_helios::runtime_core::policy::GpuTopology,
    devices: &[DeviceCapability],
) {
    for gpu in &mut topo.gpus {
        if let Ok(idx) = usize::try_from(gpu.ordinal)
            && let Some(cap) = devices.get(idx)
            && cap.architecture == gpu.architecture
        {
            let was_integrated = gpu.integrated;
            gpu.integrated = cap.integrated;
            if cap.integrated || was_integrated || gpu.total_bytes == 0 {
                gpu.total_bytes = cap.memory.total;
                gpu.free_bytes = cap.memory.free;
            }
        }
    }
}

/// Probe pre-context device capabilities and host RAM in the current process.
/// Intended for the hidden `device-capabilities` subprocess so neither NVML background threads nor
/// early `cuInit(0)` driver state enter the parent launcher before `environment::configure`.
pub fn probe_capabilities(ordinals: &[i32]) -> ProbedCapabilities {
    let (devices, probe_error) = match NativeResources::visible_device_capabilities(ordinals) {
        Ok(devices) => (devices, None),
        Err(err) => (Vec::new(), Some(err.to_string())),
    };
    let topology = if ordinals.is_empty() && !devices.is_empty() {
        flare::hardware::visible_gpu_topology()
            .ok()
            .filter(|topo| !topo.gpus.is_empty())
            .map(|mut topo| {
                overlay_device_capabilities(&mut topo, &devices);
                ProbedTopology::from_policy(&topo)
            })
    } else {
        None
    };
    ProbedCapabilities {
        devices,
        host_ram: host_ram_bytes(),
        probe_error,
        topology,
    }
}

/// Probe the Hub platform slug and compatible GPU count in the current process.
pub fn probe_hub_plan(requested_revision: Option<&str>) -> Result<ProbedHubPlan> {
    if let Some(rev) = requested_revision {
        let topology = flare::hardware::visible_gpu_topology()?;
        let count = topology
            .gpus
            .iter()
            .filter(|gpu| gpu.platform == Some(rev))
            .count();
        return Ok(ProbedHubPlan {
            platform: rev.to_owned(),
            compatible_gpu_count: count,
        });
    }
    let plan = flare::hardware::detect_hub_plan(None)?;
    Ok(ProbedHubPlan {
        platform: plan.platform.to_owned(),
        compatible_gpu_count: plan.compatible_gpu_count,
    })
}

/// Detect the Hub platform and compatible GPU count in a short-lived subprocess so NVML threads
/// stay out of the launcher process before `environment::configure`.
pub fn detect_hub_plan_isolated(requested_revision: Option<&str>) -> Result<ProbedHubPlan> {
    let mut command = std::process::Command::new(std::env::current_exe()?);
    command.arg("hardware-plan");
    if let Some(rev) = requested_revision {
        command.arg("--revision").arg(rev);
    }
    let output = command.output()?;
    if !output.status.success() {
        return Err(format!(
            "hardware detection failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

/// Keep NVML's background threads out of the process that sets CUDA visibility.
pub fn detect_isolated(count: usize) -> Result<String> {
    let output = std::process::Command::new(std::env::current_exe()?)
        .arg("hardware-revision")
        .arg(count.to_string())
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "hardware detection failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

/// Keep NVML's background threads and any fallback `cuInit(0)` driver state out of the launcher
/// process before `environment::configure` finalizes `CUDA_VISIBLE_DEVICES`.
pub fn probe_capabilities_isolated(ordinals: &[i32]) -> Result<ProbedCapabilities> {
    probe_capabilities_with_exe(&std::env::current_exe()?, ordinals, PROBE_TIMEOUT)
}

fn probe_capabilities_with_exe(
    executable: &Path,
    ordinals: &[i32],
    timeout: Duration,
) -> Result<ProbedCapabilities> {
    let mut command = std::process::Command::new(executable);
    command
        .arg("device-capabilities")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for ordinal in ordinals {
        command.arg(ordinal.to_string());
    }
    let mut child = command.spawn()?;
    let mut stdout = child.stdout.take().ok_or("missing probe stdout pipe")?;
    let mut stderr = child.stderr.take().ok_or("missing probe stderr pipe")?;
    let (status, stdout_bytes, stderr_bytes) = std::thread::scope(|scope| {
        let out_reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.read_to_end(&mut buf);
            buf
        });
        let err_reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            buf
        });
        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(Some(status)),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Ok(None);
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(err);
                }
            }
        };
        let out = out_reader.join().unwrap_or_default();
        let err = err_reader.join().unwrap_or_default();
        (status, out, err)
    });
    let Some(status) = status? else {
        return Err(format!(
            "device capability detection timed out after {}s",
            timeout.as_secs_f64()
        )
        .into());
    };
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        let detail = stderr.trim();
        let reason = if detail.is_empty() {
            status.to_string()
        } else {
            detail.to_owned()
        };
        return Err(format!("device capability detection failed: {reason}").into());
    }
    Ok(serde_json::from_slice(&stdout_bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probed_capabilities_round_trip_json() {
        let sample = ProbedCapabilities {
            devices: vec![DeviceCapability {
                architecture: [12, 1],
                integrated: true,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
            }],
            host_ram: Some(MemorySnapshot {
                free: 112 << 30,
                total: 128 << 30,
            }),
            probe_error: None,
            topology: None,
        };
        let encoded = serde_json::to_vec(&sample).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert!(value.get("probe_error").is_none());
        let decoded: ProbedCapabilities = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, sample);

        let with_err = ProbedCapabilities {
            devices: Vec::new(),
            host_ram: sample.host_ram,
            probe_error: Some("cuInit failed".into()),
            topology: None,
        };
        let decoded_err: ProbedCapabilities =
            serde_json::from_slice(&serde_json::to_vec(&with_err).unwrap()).unwrap();
        assert_eq!(decoded_err, with_err);
    }

    #[test]
    fn probe_capabilities_with_exe_reports_spawn_exit_json_and_timeout_errors() {
        let missing = probe_capabilities_with_exe(
            Path::new("/nonexistent-flare-probe-binary"),
            &[0],
            Duration::from_secs(1),
        );
        assert!(missing.is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let dir = tempfile::tempdir().unwrap();
            let write_script = |name: &str, body: &str| {
                let path = dir.path().join(name);
                std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
                path
            };

            let failing = write_script("fail.sh", "echo 'driver fault' >&2; exit 2");
            let err = probe_capabilities_with_exe(&failing, &[0], Duration::from_secs(5))
                .unwrap_err()
                .to_string();
            assert!(err.contains("driver fault"), "{err}");

            let bad_json = write_script("bad_json.sh", "printf 'not-json'");
            assert!(
                probe_capabilities_with_exe(&bad_json, &[0], Duration::from_secs(5)).is_err()
            );

            let hanging = write_script("hang.sh", "sleep 5");
            let timeout_err = probe_capabilities_with_exe(
                &hanging,
                &[0],
                Duration::from_millis(100),
            )
            .unwrap_err()
            .to_string();
            assert!(timeout_err.contains("timed out"), "{timeout_err}");
        }
    }

    #[test]
    fn overlay_device_capabilities_matches_cuda_fastest_first_order_and_guards_architecture() {
        use flare_helios::runtime_core::policy::{GpuTopology, VisibleGpu};

        // CUDA FASTEST_FIRST order: ordinal 0 is discrete SM12.0, ordinal 1 is integrated SM12.1.
        let mut topo = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    integrated: false,
                    total_bytes: 32 << 30,
                    free_bytes: 31 << 30,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 1],
                    platform: Some("gb10"),
                    integrated: false,
                    total_bytes: 0,
                    free_bytes: 0,
                },
            ],
            nvlink_pairs: Vec::new(),
        };
        let devices = vec![
            DeviceCapability {
                architecture: [12, 0],
                integrated: false,
                memory: MemorySnapshot {
                    free: 31 << 30,
                    total: 32 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 1],
                integrated: true,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
            },
        ];
        overlay_device_capabilities(&mut topo, &devices);
        assert!(!topo.gpus[0].integrated);
        assert_eq!(topo.gpus[0].total_bytes, 32 << 30);
        assert!(topo.gpus[1].integrated);
        assert_eq!(topo.gpus[1].total_bytes, 128 << 30);
        assert_eq!(topo.gpus[1].free_bytes, 112 << 30);

        // Even if a caller passes a mismatched device slice, architecture guard prevents stamping
        // integrated/memory metadata onto the wrong GPU.
        let swapped = vec![devices[1], devices[0]];
        let mut mismatch = GpuTopology {
            gpus: vec![VisibleGpu {
                ordinal: 0,
                architecture: [8, 6],
                platform: None,
                integrated: false,
                total_bytes: 12 << 30,
                free_bytes: 10 << 30,
            }],
            nvlink_pairs: Vec::new(),
        };
        overlay_device_capabilities(&mut mismatch, &swapped);
        assert!(!mismatch.gpus[0].integrated);
        assert_eq!(mismatch.gpus[0].total_bytes, 12 << 30);

        // When NVML memory query fails on a discrete GPU, `visible_gpu_topology` tentatively marks
        // `integrated = true` with host RAM; overlaying a discrete `DeviceCapability` must replace
        // those host-RAM totals with the GPU's actual VRAM instead of leaving host RAM behind.
        let mut nvml_failed_discrete = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    integrated: true,
                    total_bytes: 256 << 30,
                    free_bytes: 240 << 30,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    integrated: false,
                    total_bytes: 0,
                    free_bytes: 0,
                },
                VisibleGpu {
                    ordinal: 2,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    integrated: false,
                    total_bytes: 32 << 30,
                    free_bytes: 18 << 30,
                },
            ],
            nvlink_pairs: Vec::new(),
        };
        let discrete_caps = vec![
            DeviceCapability {
                architecture: [12, 0],
                integrated: false,
                memory: MemorySnapshot {
                    free: 23 << 30,
                    total: 24 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 0],
                integrated: false,
                memory: MemorySnapshot {
                    free: 24 << 30,
                    total: 24 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 0],
                integrated: false,
                memory: MemorySnapshot {
                    free: 32 << 30,
                    total: 32 << 30,
                },
                multi_processor_count: Some(170),
            },
        ];
        overlay_device_capabilities(&mut nvml_failed_discrete, &discrete_caps);
        assert!(!nvml_failed_discrete.gpus[0].integrated);
        assert_eq!(nvml_failed_discrete.gpus[0].total_bytes, 24 << 30);
        assert_eq!(nvml_failed_discrete.gpus[0].free_bytes, 23 << 30);
        assert!(!nvml_failed_discrete.gpus[1].integrated);
        assert_eq!(nvml_failed_discrete.gpus[1].total_bytes, 24 << 30);
        assert_eq!(nvml_failed_discrete.gpus[1].free_bytes, 24 << 30);
        // Healthy discrete NVML entry retains its observed NVML `free_bytes` instead of adopting
        // a CUDA-fallback `free == total` snapshot.
        assert_eq!(nvml_failed_discrete.gpus[2].total_bytes, 32 << 30);
        assert_eq!(nvml_failed_discrete.gpus[2].free_bytes, 18 << 30);
    }
}
