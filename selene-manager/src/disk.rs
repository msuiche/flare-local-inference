/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{
    Result, invalid,
    record::{self, Descriptor},
};
use flare_selene::shared::record::Header;
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub use flare_selene::shared::record::DirectoryLock as RootLock;

pub struct DiskExtent {
    pub path: PathBuf,
    pub(crate) directory: Arc<File>,
    file_name: String,
    retired: AtomicBool,
}
impl DiskExtent {
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(path: PathBuf) -> Self {
        let parent = path.parent().expect("record path has a parent directory");
        let directory = Arc::new(open_pinned_root(parent).expect("open record directory"));
        Self::new_pinned(path, directory)
    }

    pub(crate) fn new_pinned(path: PathBuf, directory: Arc<File>) -> Self {
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("record path has a UTF-8 file name")
            .to_owned();
        Self {
            path,
            directory,
            file_name,
            retired: AtomicBool::new(false),
        }
    }

    pub fn reader(&self) -> Result<Arc<File>> {
        flare_eos::dirfd_open_direct(&self.directory, &self.file_name, false)
            .map(Arc::new)
            .map_err(Into::into)
    }
    pub fn keep(&self) {
        self.retired.store(false, Ordering::Release);
    }
    pub fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }
    pub(crate) fn unlink(&self) -> io::Result<()> {
        flare_eos::dirfd_unlink_file(&self.directory, &self.file_name)
    }
}
impl Drop for DiskExtent {
    fn drop(&mut self) {
        if self.retired.load(Ordering::Acquire) {
            let _ = self.unlink();
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
pub use flare_selene::shared::disk::{Faults, IoGate};
pub struct RecoveredRecord {
    pub header: Header,
    pub row: bool,
    pub modified: std::time::SystemTime,
    pub extent: Arc<DiskExtent>,
}

pub struct Recovered {
    pub descriptor: Descriptor,
    pub records: Vec<RecoveredRecord>,
}

pub const POOL_NAME_FILE: &str = ".pool-name";
const POOL_NAME_TMP_PREFIX: &str = ".pool-name-";
static POOL_NAME_SEQ: AtomicU64 = AtomicU64::new(0);

/// Opens `root` as an `O_DIRECTORY | O_CLOEXEC` descriptor so subsequent pool-name
/// operations stay pinned to the same directory inode.
pub(crate) fn open_pinned_root(root: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(root)
}

/// Verifies that `root` still resolves to the same `(dev, ino)` as `pinned`.
pub(crate) fn verify_pinned_root(root: &Path, pinned: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let expected = pinned.metadata()?;
    let current = fs::metadata(root)?;
    if (current.dev(), current.ino()) != (expected.dev(), expected.ino()) {
        return Err(invalid(format!(
            "root directory {} changed while opening store",
            root.display()
        )));
    }
    Ok(())
}

/// Create a namespace subdirectory directly under the locked root fd (`mkdirat`),
/// returning `Ok(true)` if newly created or `Ok(false)` if an existing non-symlink
/// directory is already present. Refuses symlinks and non-directories fail-closed.
pub(crate) fn ensure_namespace_dir_at(root_dir: &File, name: &str) -> io::Result<bool> {
    match flare_eos::dirfd_mkdir(root_dir, name, 0o755) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let st = flare_eos::dirfd_fstatat_nofollow(root_dir, name)?;
            if (st.st_mode & libc::S_IFMT) == libc::S_IFDIR {
                Ok(false)
            } else {
                Err(err)
            }
        }
        Err(err) => Err(err),
    }
}

/// Remove an empty namespace subdirectory directly under the locked root fd (`unlinkat`).
pub(crate) fn remove_empty_dir_at(root_dir: &File, name: &str) -> io::Result<()> {
    flare_eos::dirfd_unlink_dir(root_dir, name)
}

fn read_dir_names_at(dir: &File) -> io::Result<Vec<String>> {
    // Namespace directories (`<64-hex>-<32-hex>`), `.ckpt` files, and generated
    // `.pool-name-<pid>-<seq>.tmp` names are strictly ASCII, so UTF-8 filtering
    // in `dirfd_read_entries` never skips pool entries.
    Ok(flare_eos::dirfd_read_entries(dir)?
        .into_iter()
        .map(|(_, name)| name)
        .collect())
}

fn is_generated_pool_name_temp(name: &str) -> bool {
    let Some(middle) = name
        .strip_prefix(POOL_NAME_TMP_PREFIX)
        .and_then(|rest| rest.strip_suffix(".tmp"))
    else {
        return false;
    };
    let Some((pid, seq)) = middle.split_once('-') else {
        return false;
    };
    !pid.is_empty()
        && !seq.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && seq.bytes().all(|b| b.is_ascii_digit())
}

struct DirTempGuard<'a> {
    dir: &'a File,
    name: Option<String>,
}

impl Drop for DirTempGuard<'_> {
    fn drop(&mut self) {
        if let Some(name) = self.name.take() {
            let _ = flare_eos::dirfd_unlink_file(self.dir, &name);
        }
    }
}

fn read_pool_name_at(dir: &File, root: &Path) -> Result<Option<String>> {
    let display = root.join(POOL_NAME_FILE);
    let file = match flare_eos::dirfd_open_read_nofollow_nonblock(dir, POOL_NAME_FILE) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) if error.raw_os_error() == Some(libc::ELOOP) => {
            return Err(invalid(format!(
                "pool name marker {} is a symbolic link",
                display.display()
            )));
        }
        Err(error) => return Err(error),
    };
    if !file.metadata()?.is_file() {
        return Err(invalid(format!(
            "pool name marker {} is not a regular file",
            display.display()
        )));
    }
    let max_bytes = crate::config::MAX_NAME + 2;
    let mut bytes = Vec::new();
    file.take(max_bytes as u64).read_to_end(&mut bytes)?;
    if bytes.len() > crate::config::MAX_NAME + 1 {
        return Err(invalid(format!(
            "pool name marker {} exceeds maximum length",
            display.display()
        )));
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        invalid(format!(
            "pool name marker {} is not valid UTF-8",
            display.display()
        ))
    })?;
    let name = text.strip_suffix('\n').unwrap_or(text);
    if !crate::config::valid_name(name) {
        return Err(invalid(format!(
            "pool name marker {} contains an invalid pool name",
            display.display()
        )));
    }
    Ok(Some(name.to_owned()))
}

fn validate_pool_name(pool_name: &str) -> Result<()> {
    if !crate::config::valid_name(pool_name) {
        return Err(invalid(format!(
            "pool name must be 1-{} bytes of letters, digits, '.', '_' or '-'",
            crate::config::MAX_NAME
        )));
    }
    Ok(())
}

pub(crate) fn check_pool_name_at(dir: &File, root: &Path, pool_name: &str) -> Result<()> {
    validate_pool_name(pool_name)?;
    if let Some(stored) = read_pool_name_at(dir, root)?
        && stored != pool_name
    {
        return Err(pool_name_mismatch_error(root, &stored, pool_name));
    }
    Ok(())
}

/// Verifies that `root`, if already bound to a pool name, matches `pool_name`.
pub fn check_pool_name(root: &Path, pool_name: &str) -> Result<()> {
    let dir = open_pinned_root(root)?;
    check_pool_name_at(&dir, root, pool_name)
}

fn cleanup_stale_pool_name_temps(dir: &File) {
    let _ = flare_eos::dirfd_for_each_entry(dir, |_, text| {
        if is_generated_pool_name_temp(text)
            && let Ok(file) = flare_eos::dirfd_open_read_nofollow_nonblock(dir, text)
            && file.metadata().is_ok_and(|meta| meta.is_file())
        {
            drop(file);
            let _ = flare_eos::dirfd_unlink_file(dir, text);
        }
        Ok(std::ops::ControlFlow::Continue(()))
    });
}

pub(crate) fn bind_pool_name_at(dir: &File, root: &Path, pool_name: &str) -> Result<()> {
    bind_pool_name_at_with_hooks(
        dir,
        root,
        pool_name,
        || POOL_NAME_SEQ.fetch_add(1, Ordering::Relaxed),
        |d| d.sync_all(),
    )
}

#[cfg(test)]
fn bind_pool_name_at_with_seq(
    dir: &File,
    root: &Path,
    pool_name: &str,
    next_seq: impl FnMut() -> u64,
) -> Result<()> {
    bind_pool_name_at_with_hooks(dir, root, pool_name, next_seq, |d| d.sync_all())
}

fn pool_name_mismatch_error(root: &Path, existing: &str, pool_name: &str) -> io::Error {
    invalid(format!(
        "root {} belongs to pool '{existing}', not '{pool_name}'; use a dedicated --root per pool or remove its records and {} while stopped",
        root.display(),
        POOL_NAME_FILE,
    ))
}

fn bind_pool_name_at_with_hooks(
    dir: &File,
    root: &Path,
    pool_name: &str,
    mut next_seq: impl FnMut() -> u64,
    mut sync_dir: impl FnMut(&File) -> io::Result<()>,
) -> Result<()> {
    validate_pool_name(pool_name)?;
    cleanup_stale_pool_name_temps(dir);
    match read_pool_name_at(dir, root)? {
        Some(existing) if existing == pool_name => {
            // Sync the directory on every successful bind path so a retry after an interrupted
            // directory sync cannot return Ok with an unsynced pool-name marker.
            sync_dir(dir)?;
            return Ok(());
        }
        Some(existing) => return Err(pool_name_mismatch_error(root, &existing, pool_name)),
        None => {}
    }
    let mut has_namespaces = false;
    flare_eos::dirfd_for_each_entry(dir, |_, name| {
        if flare_eos::dirfd_fstatat_nofollow(dir, name)
            .is_ok_and(|st| (st.st_mode & libc::S_IFMT) == libc::S_IFDIR)
        {
            has_namespaces = true;
            return Ok(std::ops::ControlFlow::Break(()));
        }
        Ok(std::ops::ControlFlow::Continue(()))
    })?;
    for attempt in 0..MAX_PROBE_ATTEMPTS {
        let seq = next_seq();
        let temp_name = format!("{POOL_NAME_TMP_PREFIX}{}-{seq}.tmp", std::process::id());
        match flare_eos::dirfd_create_new_nofollow(dir, &temp_name, 0o600) {
            Ok(mut file) => {
                let _guard = DirTempGuard {
                    dir,
                    name: Some(temp_name.clone()),
                };
                file.write_all(format!("{pool_name}\n").as_bytes())?;
                file.sync_all()?;
                drop(file);
                // No-replace install via linkat: never clobbers a marker installed concurrently.
                match flare_eos::dirfd_link_no_replace(dir, &temp_name, POOL_NAME_FILE) {
                    Ok(()) => {
                        // Drop temp guard before syncing the directory so both the new
                        // `.pool-name` link and temp unlink are flushed together.
                        drop(_guard);
                        sync_dir(dir)?;
                        if has_namespaces {
                            eprintln!(
                                "selene: bound existing --root {} to pool '{pool_name}'",
                                root.display()
                            );
                        }
                        return Ok(());
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                        drop(_guard);
                        match read_pool_name_at(dir, root)? {
                            Some(existing) if existing == pool_name => {
                                sync_dir(dir)?;
                                return Ok(());
                            }
                            Some(existing) => {
                                return Err(pool_name_mismatch_error(root, &existing, pool_name));
                            }
                            None => {
                                return Err(invalid(format!(
                                    "pool name marker {} disappeared during bind",
                                    root.join(POOL_NAME_FILE).display()
                                )));
                            }
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
            Err(error)
                if error.kind() == io::ErrorKind::AlreadyExists
                    && attempt + 1 < MAX_PROBE_ATTEMPTS =>
            {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("MAX_PROBE_ATTEMPTS is nonzero")
}

/// Binds `root` durably to `pool_name` via `<root>/.pool-name`, refusing to open a root
/// already bound to a different pool name. Callers must hold [`RootLock`] on `root`.
pub fn bind_pool_name(root: &Path, pool_name: &str) -> Result<()> {
    let dir = open_pinned_root(root)?;
    bind_pool_name_at(&dir, root, pool_name)
}

pub(crate) fn recover_pinned(
    pinned: &File,
    root: &Path,
    pool_name: &str,
) -> Result<Vec<Recovered>> {
    verify_pinned_root(root, pinned)?;
    check_pool_name_at(pinned, root, pool_name)?;
    let namespaces = recover_with_guard(root, pool_name, pinned)?;
    verify_pinned_root(root, pinned)?;
    Ok(namespaces)
}

pub fn recover(root: &Path, pool_name: &str) -> Result<Vec<Recovered>> {
    let pinned = open_pinned_root(root)?;
    recover_pinned(&pinned, root, pool_name)
}

fn recover_with_guard(
    root: &Path,
    pool_name: &str,
    pinned: &File,
) -> Result<Vec<Recovered>> {
    use flare_selene::shared::record::{DirectoryLock, directory_name, scan};
    use std::os::unix::fs::MetadataExt;
    let mut namespaces = Vec::new();
    for dir_name in read_dir_names_at(pinned)? {
        verify_pinned_root(root, pinned)?;
        let st = match flare_eos::dirfd_fstatat_nofollow(pinned, &dir_name) {
            Ok(st) => st,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            continue;
        }
        let directory = root.join(&dir_name);
        let lock = DirectoryLock::acquire_at(pinned, &dir_name, directory.clone())
            .map_err(|e| invalid(e.to_string()))?;
        let locked_meta = lock.directory_file().metadata()?;
        if (locked_meta.dev(), locked_meta.ino()) != (st.st_dev as u64, st.st_ino as u64) {
            return Err(invalid(format!(
                "namespace directory {} changed while opening store",
                directory.display()
            )));
        }
        let mut header = None;
        flare_eos::dirfd_for_each_entry(lock.directory_file(), |_ino, file_name| {
            if !file_name.ends_with(".ckpt") {
                return Ok(std::ops::ControlFlow::Continue(()));
            }
            let entry_st = match flare_eos::dirfd_fstatat_nofollow(lock.directory_file(), file_name) {
                Ok(st) => st,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    return Ok(std::ops::ControlFlow::Continue(()));
                }
                Err(e) => return Err(e),
            };
            if (entry_st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                return Ok(std::ops::ControlFlow::Continue(()));
            }
            let file =
                match flare_eos::dirfd_open_read_nofollow_nonblock(lock.directory_file(), file_name) {
                    Ok(f) => f,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        return Ok(std::ops::ControlFlow::Continue(()));
                    }
                    Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                        return Ok(std::ops::ControlFlow::Continue(()));
                    }
                    Err(e) => return Err(e),
                };
            if !file.metadata()?.is_file() {
                return Ok(std::ops::ControlFlow::Continue(()));
            }
            let block = match Header::read_metadata(file) {
                Ok(block) => block,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::UnexpectedEof | io::ErrorKind::InvalidData
                    ) =>
                {
                    return Ok(std::ops::ControlFlow::Continue(()));
                }
                Err(e) => return Err(e),
            };
            if let Ok(value) = Header::decode(&block)
                && record::parse_file_name(file_name) == Some(value.key)
                && dir_name == directory_name(&value.identity, &value.fingerprint)
            {
                header = Some(value);
                return Ok(std::ops::ControlFlow::Break(()));
            }
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        let identity = header.as_ref().map_or([0; 32], |h| h.identity);
        let fingerprint = header.as_ref().map_or([0; 16], |h| h.fingerprint);
        let records = scan(
            &lock,
            &identity,
            &fingerprint,
            header.as_ref().map_or(0, |h| h.page_tokens),
            header.as_ref().map_or(&[], |h| h.ranks.as_slice()),
        )
        .map_err(|e| invalid(e.to_string()))?;
        if let Some(header) = header {
            let directory_fd = Arc::new(flare_eos::dirfd_reopen_dir(lock.directory_file())?);
            namespaces.push(Recovered {
                descriptor: Descriptor {
                    identity,
                    fingerprint,
                    page_tokens: header.page_tokens,
                    ranks: header.ranks,
                    pool_name: pool_name.to_owned(),
                },
                records: records
                    .into_iter()
                    .map(|r| RecoveredRecord {
                        header: r.header,
                        row: r.row,
                        modified: r.modified,
                        extent: Arc::new(DiskExtent::new_pinned(
                            r.path,
                            directory_fd.clone(),
                        )),
                    })
                    .collect(),
            });
        }
    }
    Ok(namespaces)
}

static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_PROBE_ATTEMPTS: usize = 16;

#[repr(C, align(4096))]
struct DirectBlock([u8; 4096]);

fn is_direct_unsupported(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP))
}

fn classify_direct_error(error: io::Error) -> io::Error {
    if is_direct_unsupported(&error) {
        invalid("the filesystem refuses direct I/O (O_DIRECT)")
    } else {
        error
    }
}

fn probe_direct_io_named(
    dir: &File,
    probe_name: &str,
    open_direct: &impl Fn(&File, &str, bool) -> io::Result<File>,
) -> Result<()> {
    let created = flare_eos::dirfd_create_new_nofollow(dir, probe_name, 0o600)?;
    drop(created);
    // Arm cleanup immediately after exclusive creation so an EINVAL/EOPNOTSUPP
    // from open(O_DIRECT) or any mid-probe I/O failure always unlinks the file.
    let mut guard = DirTempGuard {
        dir,
        name: Some(probe_name.to_owned()),
    };
    let mut writer = open_direct(dir, probe_name, true).map_err(classify_direct_error)?;
    let write_block = Box::new(DirectBlock([0x5a; 4096]));
    writer
        .write_all(&write_block.0)
        .map_err(classify_direct_error)?;
    drop(writer);

    let mut reader = open_direct(dir, probe_name, false).map_err(classify_direct_error)?;
    let mut read_block = Box::new(DirectBlock([0; 4096]));
    reader
        .read_exact(&mut read_block.0)
        .map_err(classify_direct_error)?;
    drop(reader);

    if read_block.0 != write_block.0 {
        return Err(invalid("direct I/O probe read mismatch"));
    }
    match flare_eos::dirfd_unlink_file(dir, probe_name) {
        Ok(()) => {
            guard.name = None;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            guard.name = None;
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

pub(crate) fn probe_direct_io_in_dir_with(
    dir: &File,
    open_direct: impl Fn(&File, &str, bool) -> io::Result<File>,
) -> Result<()> {
    for attempt in 0..MAX_PROBE_ATTEMPTS {
        let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let probe_name = format!(".selene-odirect-probe-{}-{seq}", std::process::id());
        match probe_direct_io_named(dir, &probe_name, &open_direct) {
            Ok(()) => return Ok(()),
            Err(error)
                if error.kind() == io::ErrorKind::AlreadyExists
                    && attempt + 1 < MAX_PROBE_ATTEMPTS =>
            {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("MAX_PROBE_ATTEMPTS is nonzero")
}

/// Verify that the pinned root directory supports 4096-byte `O_DIRECT` writes and reads.
pub(crate) fn probe_direct_io_in_dir(dir: &File) -> Result<()> {
    probe_direct_io_in_dir_with(dir, flare_eos::dirfd_open_direct)
}

/// Verify that `root` supports 4096-byte `O_DIRECT` writes and reads before serving.
pub fn probe_direct_io(root: &Path) -> Result<()> {
    let dir = open_pinned_root(root)?;
    probe_direct_io_in_dir(&dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::symlink;

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_probe_dir(label: &str) -> TempDir {
        let base = std::env::var_os("FLARE_OFFLOAD_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "selene-odirect-test-{}-{label}-{}",
            std::process::id(),
            PROBE_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    #[test]
    fn probe_direct_io_round_trips_with_odirect_flag_and_cleans_up() {
        let dir = temp_probe_dir("roundtrip");
        let dir_fd = open_pinned_root(&dir.0).unwrap();
        let checked = std::cell::Cell::new(0u32);
        let result = probe_direct_io_in_dir_with(&dir_fd, |fd, name, write| {
            let file = flare_eos::dirfd_open_direct(fd, name, write)?;
            // SAFETY: `file` is an open descriptor owned by this scope.
            let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
            assert!(flags >= 0, "fcntl(F_GETFL) failed");
            assert_ne!(flags & libc::O_DIRECT, 0, "expected O_DIRECT flag");
            checked.set(checked.get() + 1);
            Ok(file)
        });
        match result {
            Ok(()) => {
                assert_eq!(
                    checked.get(),
                    2,
                    "expected both write and read O_DIRECT opens"
                );
            }
            Err(err) if err.to_string().contains("refuses direct I/O (O_DIRECT)") => {
                eprintln!(
                    "skipping round-trip assertion: {} refuses O_DIRECT",
                    dir.0.display()
                );
            }
            Err(err) => panic!("unexpected probe error: {err}"),
        }
        let remaining: Vec<_> = fs::read_dir(&dir.0).unwrap().collect();
        assert!(remaining.is_empty(), "leftover files: {remaining:?}");
    }

    #[test]
    fn probe_direct_io_classifies_unsupported_and_cleans_up_created_file() {
        let dir = temp_probe_dir("unsupported");
        let dir_fd = open_pinned_root(&dir.0).unwrap();
        for code in [libc::EINVAL, libc::EOPNOTSUPP] {
            let name = format!(".probe-open-{code}");
            let probe = dir.0.join(&name);
            let err = probe_direct_io_named(&dir_fd, &name, &|fd, entry, write| {
                assert!(write);
                assert!(
                    flare_eos::dirfd_fstatat_nofollow(fd, entry).is_ok(),
                    "probe file must exist before open_direct runs"
                );
                Err(io::Error::from_raw_os_error(code))
            })
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("O_DIRECT"), "{err}");
            assert!(
                !probe.exists(),
                "probe file must be unlinked even when open(O_DIRECT) fails"
            );
        }

        // Write failure (read-only fd passed for writer -> EBADF) must still clean up.
        let name = ".probe-write-fail";
        let probe = dir.0.join(name);
        let err = probe_direct_io_named(&dir_fd, name, &|_, entry, write| {
            assert!(write);
            File::open(dir.0.join(entry))
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on write failure"
        );

        // Read-open failure after successful write must classify and clean up.
        let name = ".probe-read-fail";
        let probe = dir.0.join(name);
        let err = probe_direct_io_named(&dir_fd, name, &|_, entry, write| {
            if write {
                fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(dir.0.join(entry))
            } else {
                Err(io::Error::from_raw_os_error(libc::EINVAL))
            }
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on read failure"
        );

        // Read content mismatch must fail with InvalidData and clean up.
        let name = ".probe-mismatch";
        let probe = dir.0.join(name);
        let err = probe_direct_io_named(&dir_fd, name, &|_, entry, write| {
            let path = dir.0.join(entry);
            if write {
                fs::OpenOptions::new().read(true).write(true).open(&path)
            } else {
                fs::write(&path, [0xa5; 4096])?;
                File::open(&path)
            }
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("mismatch"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on read mismatch"
        );
    }

    #[test]
    fn probe_direct_io_preserves_other_errors() {
        let dir = temp_probe_dir("other-err");
        let dir_fd = open_pinned_root(&dir.0).unwrap();
        let name = ".probe-eacces";
        let probe = dir.0.join(name);
        let err = probe_direct_io_named(&dir_fd, name, &|_, _, _| {
            Err(io::Error::from_raw_os_error(libc::EACCES))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(!probe.exists());

        // Synthetic InvalidInput without EINVAL/EOPNOTSUPP errno is not misclassified.
        let name = ".probe-synthetic-invalid";
        let probe = dir.0.join(name);
        let err = probe_direct_io_named(&dir_fd, name, &|_, _, _| {
            Err(io::Error::new(io::ErrorKind::InvalidInput, "synthetic"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(!probe.exists());
    }

    #[test]
    fn probe_direct_io_refuses_preexisting_symlink_and_retries_past_collision() {
        let dir = temp_probe_dir("symlink");
        let dir_fd = open_pinned_root(&dir.0).unwrap();
        let target = dir.0.join("target");
        fs::write(&target, b"keep").unwrap();
        let link = dir.0.join(".probe-link");
        symlink(&target, &link).unwrap();

        let err =
            probe_direct_io_named(&dir_fd, ".probe-link", &flare_eos::dirfd_open_direct).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep");

        // Pre-occupying the next sequence filename with a symlink must not break
        // probe_direct_io_in_dir_with; it retries the next sequence number and leaves the link intact.
        let occupied = dir.0.join(format!(
            ".selene-odirect-probe-{}-{}",
            std::process::id(),
            PROBE_SEQ.load(Ordering::Relaxed)
        ));
        symlink(&target, &occupied).unwrap();
        probe_direct_io_in_dir_with(&dir_fd, |_, entry, write| {
            fs::OpenOptions::new()
                .read(true)
                .write(write)
                .open(dir.0.join(entry))
        })
        .unwrap();
        assert!(
            fs::symlink_metadata(&occupied)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep");
    }

    #[test]
    fn pool_name_binding_isolates_roots_and_rejects_mismatches() {
        let dir = temp_probe_dir("pool-bind");
        bind_pool_name(&dir.0, "pool-a").unwrap();
        assert_eq!(
            fs::read_to_string(dir.0.join(POOL_NAME_FILE)).unwrap(),
            "pool-a\n"
        );
        // Same name succeeds for both bind and recover.
        bind_pool_name(&dir.0, "pool-a").unwrap();
        assert!(recover(&dir.0, "pool-a").unwrap().is_empty());

        // Different name fails closed for check, bind, and recover.
        for err in [
            check_pool_name(&dir.0, "pool-b").unwrap_err(),
            bind_pool_name(&dir.0, "pool-b").unwrap_err(),
            recover(&dir.0, "pool-b").err().unwrap(),
        ] {
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            let msg = err.to_string();
            assert!(msg.contains("pool-a") && msg.contains("pool-b"), "{msg}");
        }
        // Invalid pool names fail closed even on an unbound root.
        let fresh = temp_probe_dir("pool-invalid-arg");
        assert_eq!(
            bind_pool_name(&fresh.0, "").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            recover(&fresh.0, "bad/name").err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(!fresh.0.join(POOL_NAME_FILE).exists());
    }

    #[test]
    fn pool_name_marker_rejects_symlinks_directories_and_corrupt_contents() {
        // Symlink marker must be rejected without modifying its target.
        let dir = temp_probe_dir("pool-symlink");
        let target = dir.0.join("secret");
        fs::write(&target, b"keep").unwrap();
        symlink(&target, dir.0.join(POOL_NAME_FILE)).unwrap();
        let err = bind_pool_name(&dir.0, "pool-a").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&target).unwrap(), b"keep");

        // Directory at .pool-name fails closed.
        let dir = temp_probe_dir("pool-dir");
        fs::create_dir(dir.0.join(POOL_NAME_FILE)).unwrap();
        assert_eq!(
            bind_pool_name(&dir.0, "pool-a").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // Corrupt, empty, multi-line, or oversized contents fail closed.
        for bad in [
            b"".as_slice(),
            b"\n".as_slice(),
            b"pool-a\nextra\n".as_slice(),
            b"bad/name\n".as_slice(),
            &[b'a'; crate::config::MAX_NAME + 2],
        ] {
            let dir = temp_probe_dir("pool-corrupt");
            fs::write(dir.0.join(POOL_NAME_FILE), bad).unwrap();
            assert_eq!(
                check_pool_name(&dir.0, "pool-a").unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(
                bind_pool_name(&dir.0, "pool-a").unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn bind_pool_name_cleans_stale_regular_temps_and_preserves_symlinks() {
        let dir = temp_probe_dir("pool-tmp");
        let stale = dir.0.join(format!("{POOL_NAME_TMP_PREFIX}99999-0.tmp"));
        fs::write(&stale, b"partial").unwrap();
        let target = dir.0.join("keep");
        fs::write(&target, b"safe").unwrap();
        // Deterministically occupy seq 0 with a symlink so bind_pool_name_at_with_seq
        // must hit AlreadyExists on attempt 0 and retry on seq 1.
        let colliding_tmp = dir.0.join(format!(
            "{POOL_NAME_TMP_PREFIX}{}-0.tmp",
            std::process::id()
        ));
        symlink(&target, &colliding_tmp).unwrap();

        let pinned = open_pinned_root(&dir.0).unwrap();
        let mut seq = 0u64;
        bind_pool_name_at_with_seq(&pinned, &dir.0, "pool-a", || {
            let current = seq;
            seq += 1;
            current
        })
        .unwrap();
        assert_eq!(seq, 2, "must collide on seq 0 and succeed on seq 1");
        assert!(!stale.exists(), "stale regular temp must be cleaned up");
        assert!(
            fs::symlink_metadata(&colliding_tmp)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlink temp must never be unlinked or overwritten"
        );
        assert_eq!(fs::read(&target).unwrap(), b"safe");
        assert_eq!(
            fs::read_to_string(dir.0.join(POOL_NAME_FILE)).unwrap(),
            "pool-a\n"
        );
        assert!(
            !dir.0
                .join(format!("{POOL_NAME_TMP_PREFIX}{}-1.tmp", std::process::id()))
                .exists(),
            "temporary file must be unlinked after linkat install"
        );
    }

    #[test]
    fn bind_pool_name_syncs_directory_on_retry_after_failed_sync() {
        let root = temp_probe_dir("sync-retry");
        let dir = open_pinned_root(&root.0).unwrap();
        let mut sync_calls = 0usize;
        let err = bind_pool_name_at_with_hooks(
            &dir,
            &root.0,
            "alpha",
            || 1,
            |_| {
                sync_calls += 1;
                Err(io::Error::other("injected dir sync failure"))
            },
        )
        .unwrap_err();
        assert_eq!(sync_calls, 1);
        assert!(err.to_string().contains("injected dir sync failure"));
        assert!(root.0.join(POOL_NAME_FILE).exists());

        // Retry sees the visible marker and must still sync the directory before succeeding.
        let mut retry_syncs = 0usize;
        bind_pool_name_at_with_hooks(
            &dir,
            &root.0,
            "alpha",
            || 2,
            |d| {
                retry_syncs += 1;
                d.sync_all()
            },
        )
        .unwrap();
        assert_eq!(retry_syncs, 1);
    }

    #[test]
    fn cleanup_stale_pool_name_temps_preserves_unrelated_tmp_files() {
        let root = temp_probe_dir("strict-temp-cleanup");
        fs::write(root.0.join(".pool-name-1234-5.tmp"), b"stale").unwrap();
        fs::write(root.0.join(".pool-name-custom.tmp"), b"keep1").unwrap();
        fs::write(root.0.join(".pool-name-abc-1.tmp"), b"keep2").unwrap();
        bind_pool_name(&root.0, "alpha").unwrap();
        assert!(!root.0.join(".pool-name-1234-5.tmp").exists());
        assert_eq!(fs::read(root.0.join(".pool-name-custom.tmp")).unwrap(), b"keep1");
        assert_eq!(fs::read(root.0.join(".pool-name-abc-1.tmp")).unwrap(), b"keep2");
    }

    #[test]
    fn root_lock_descriptor_anchors_marker_and_rejects_swapped_root_path() {
        let base = temp_probe_dir("locked-root-swap");
        let dir_a = base.0.join("dir_a");
        let dir_b = base.0.join("dir_b");
        fs::create_dir(&dir_a).unwrap();
        fs::create_dir(&dir_b).unwrap();
        let link = base.0.join("root-link");
        symlink(&dir_a, &link).unwrap();

        let lock = RootLock::acquire(&link).unwrap();
        let pinned = lock.directory_file();
        // Swap the pathname to dir_b after acquiring RootLock on dir_a.
        fs::remove_file(&link).unwrap();
        symlink(&dir_b, &link).unwrap();

        // Operations on the locked descriptor still target dir_a and never touch dir_b.
        bind_pool_name_at(pinned, &link, "alpha").unwrap();
        assert!(dir_a.join(POOL_NAME_FILE).exists());
        assert!(!dir_b.join(POOL_NAME_FILE).exists());
        // Path verification and pinned recovery immediately reject the swapped pathname.
        let err = verify_pinned_root(&link, pinned).unwrap_err();
        assert!(err.to_string().contains("changed while opening store"));
        let decoy = dir_b.join("decoy.txt");
        fs::write(&decoy, b"keep").unwrap();
        let err = recover_pinned(pinned, &link, "alpha").err().expect("swapped root must fail");
        assert!(err.to_string().contains("changed while opening store"));
        assert_eq!(fs::read_to_string(&decoy).unwrap(), "keep");
        assert_eq!(fs::read_dir(&dir_b).unwrap().count(), 1);
    }

    #[test]
    fn recover_releases_namespace_directory_flock_while_extents_remain_held() {
        let root = temp_probe_dir("recover-flock-release");
        let desc = Descriptor {
            identity: [0x11; 32],
            fingerprint: [0x22; 16],
            page_tokens: 64,
            ranks: vec![flare_selene::shared::record::RankSizes {
                planes: vec![4000],
                row_bytes: 1000,
            }],
            pool_name: "alpha".to_owned(),
        };
        let ns_dir = root.0.join(desc.name());
        fs::create_dir_all(&ns_dir).unwrap();
        let key = crate::Key {
            consumed_tokens: 64,
            digest: [0x33; 16],
        };
        let mut header = crate::record::new_header(&desc, key, None, [0; 16], 1).unwrap();
        let mut bytes = vec![0u8; header.length(true) as usize];
        let page_hash = flare_selene::shared::record::checksum(
            &bytes[header.page_segment as usize..header.row_segment as usize],
        );
        header.row_checksum =
            flare_selene::shared::record::checksum(&bytes[header.row_segment as usize..]);
        bytes[..4096].copy_from_slice(&header.encode().unwrap());
        bytes[4096..4104].copy_from_slice(&page_hash.to_le_bytes());
        let file_name = flare_selene::shared::record::file_name(&key);
        fs::write(ns_dir.join(&file_name), &bytes).unwrap();

        let recovered = recover(&root.0, "alpha").unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].records.len(), 1);
        let extent = recovered[0].records[0].extent.clone();

        // While recovered DiskExtents remain live, the namespace directory flock acquired
        // during recovery must already be released so DirectoryLock::acquire and re-recovery
        // succeed without WouldBlock. Retry briefly for transient fork/exec O_CLOEXEC overlap
        // from sibling tests while `extent` remains live throughout.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let lock = loop {
            match RootLock::acquire(&ns_dir) {
                Ok(lock) => break lock,
                Err(err)
                    if std::error::Error::source(&err)
                        .and_then(|source| source.downcast_ref::<std::io::Error>())
                        .is_some_and(|io_err| io_err.kind() == std::io::ErrorKind::WouldBlock)
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(err) => {
                    panic!("namespace directory flock must not leak into recovered DiskExtent: {err:?}");
                }
            }
        };
        drop(lock);
        let second = loop {
            match recover(&root.0, "alpha") {
                Ok(second) => break second,
                Err(err)
                    if err.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(err) => {
                    panic!("second recover while first extents are held must succeed: {err:?}");
                }
            }
        };
        assert_eq!(second.len(), 1);
        let meta = Header::read_metadata(extent.reader().unwrap()).unwrap();
        assert_eq!(Header::decode(&meta).unwrap(), header);
        drop(second);
        drop(recovered);
        drop(extent);
    }
}
