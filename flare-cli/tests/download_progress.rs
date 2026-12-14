// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

use std::{fs::File, io::Read, os::fd::FromRawFd, process::Command, ptr};

#[test]
fn offline_download_progress_respects_dumb_terminals() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "").unwrap();

    for term in ["xterm-256color", "dumb"] {
        // SAFETY: openpty writes two fresh descriptors, each owned by one File on success.
        let (mut master, slave) = unsafe {
            let (mut master, mut slave) = (-1, -1);
            assert_eq!(
                libc::openpty(
                    &mut master,
                    &mut slave,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                0
            );
            (File::from_raw_fd(master), File::from_raw_fd(slave))
        };
        let mut child = Command::new(env!("CARGO_BIN_EXE_flare"))
            .env("TERM", term)
            .args(["download", "example/model@main", "--offline", "--config"])
            .arg(&config)
            .arg("--core-cache")
            .arg(temp.path().join("cache"))
            .stderr(slave)
            .spawn()
            .unwrap();
        let mut output = Vec::new();
        if let Err(error) = master.read_to_end(&mut output) {
            // Linux reports EIO rather than EOF when the slave closes.
            assert_eq!(error.raw_os_error(), Some(libc::EIO));
        }
        assert_eq!(child.wait().unwrap().code(), Some(1));
        let text = String::from_utf8(output).unwrap();
        assert!(
            text.contains("not available in the Flare cache"),
            "{text:?}"
        );
        assert!(text.contains("Acquire core"), "{text:?}");
        assert!(text.contains("FAILED"), "{text:?}");
        assert_eq!(text.contains('\x1b'), term != "dumb", "{term}: {text:?}");
    }
}
