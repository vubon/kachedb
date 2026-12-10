//! Low-level POSIX / `F_NOCACHE` / `O_DIRECT` / Linux `io_uring` segment file I/O
//! and directory security helpers (`C-04`, §3.4).

use std::ffi::CString;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::align::{AlignedBuffer, DioAlignment, probe_dio_alignment};
use crate::epoch::NvmeBackendEpoch;
use crate::error::NvmeError;

/// Active Tier 3 NVMe I/O backend identifier reported in `INFO kvcache` / `KVSTATS` (§3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeBackendKind {
    IoUringDirect,
    PreadDirect,
    PreadNocache,
    PreadBuffered,
    DisabledDegraded,
    RuntimeDegraded,
}

impl NvmeBackendKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IoUringDirect => "io_uring_direct",
            Self::PreadDirect => "pread_direct",
            Self::PreadNocache => "pread_nocache",
            Self::PreadBuffered => "pread_buffered",
            Self::DisabledDegraded => "disabled_degraded",
            Self::RuntimeDegraded => "runtime_degraded",
        }
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        matches!(
            self,
            Self::IoUringDirect | Self::PreadDirect | Self::PreadNocache | Self::PreadBuffered
        )
    }
}

/// Direction of a segment I/O call (used by fault injectors in tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoDirection {
    Read,
    Write,
}

/// Optional fault-injection decision for deterministic testing of `EIO`, `ENOSPC`,
/// `EINVAL` fallback, short I/O, and CRC corruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectedFault {
    None,
    /// Return OS error code (`libc::EIO`, `libc::ENOSPC`, `libc::EINVAL`, ...).
    OsError(i32),
    /// Transfer only `n` bytes instead of the full requested length.
    ShortTransfer(usize),
    /// Flip one bit inside the transferred buffer after a read (simulating silent media corruption).
    CorruptByteAt(usize),
}

/// Callback invoked before/after raw segment I/O for deterministic fault injection.
pub type FaultInjector =
    Arc<dyn Fn(IoDirection, u64, u16, u64, usize) -> InjectedFault + Send + Sync>;

/// Returns current effective UID.
#[inline]
pub fn current_euid() -> u32 {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() }
}

/// Creates `<dir>` with mode `0700` if absent, and verifies via `lstat` that it is a real
/// directory (not a symlink) owned by `expected_uid` with exact mode `0700`.
///
/// Never calls `chmod` on an existing directory (preserving shared directory permissions).
pub fn ensure_nvme_dir_0700(dir: &Path, expected_uid: u32) -> Result<PathBuf, NvmeError> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|source| NvmeError::OsIo {
            op: "create_dir_all",
            path: dir.display().to_string(),
            source,
        })?;

    let original = nvme_dir_metadata(dir, expected_uid)?;
    let resolved = dir.canonicalize().map_err(|source| NvmeError::OsIo {
        op: "canonicalize",
        path: dir.display().to_string(),
        source,
    })?;
    let canonical = nvme_dir_metadata(&resolved, expected_uid)?;
    if (original.dev(), original.ino()) != (canonical.dev(), canonical.ino()) {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "kv-nvme-dir '{}' changed while resolving its path",
            dir.display()
        )));
    }
    Ok(resolved)
}

fn nvme_dir_metadata(dir: &Path, expected_uid: u32) -> Result<std::fs::Metadata, NvmeError> {
    let st = std::fs::symlink_metadata(dir).map_err(|source| NvmeError::OsIo {
        op: "lstat",
        path: dir.display().to_string(),
        source,
    })?;
    if !st.is_dir() {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "kv-nvme-dir '{}' is not a regular directory",
            dir.display()
        )));
    }
    if st.uid() != expected_uid {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "kv-nvme-dir '{}' owner UID {} != server EUID {}",
            dir.display(),
            st.uid(),
            expected_uid
        )));
    }
    if (st.mode() & 0o7777) != 0o700 {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "kv-nvme-dir '{}' has mode {:o}; must be 0700",
            dir.display(),
            st.mode() & 0o7777
        )));
    }

    Ok(st)
}

/// Acquires an exclusive non-blocking `flock` on `<nvme_dir>/.kachedb-nvme.lock` (`O_NOFOLLOW`, `0600`).
pub fn acquire_nvme_lock(nvme_dir: &Path, expected_uid: u32) -> Result<OwnedFd, NvmeError> {
    let lock_path = nvme_dir.join(".kachedb-nvme.lock");
    let c_path = CString::new(lock_path.as_os_str().as_bytes())
        .map_err(|_| NvmeError::DirectoryUnsafe("lock path contains NUL".into()))?;
    // SAFETY: `c_path` is NUL-terminated; `O_NOFOLLOW | O_CLOEXEC` prevents symlink traversal/leak.
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(NvmeError::OsIo {
            op: "open(.kachedb-nvme.lock)",
            path: lock_path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: `fd >= 0` is a freshly opened owned descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };

    // SAFETY: `libc::stat` is valid when zeroed prior to `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `owned` is an open descriptor and `st` is writable.
    if unsafe { libc::fstat(owned.as_raw_fd(), &mut st) } != 0 {
        return Err(NvmeError::OsIo {
            op: "fstat(.kachedb-nvme.lock)",
            path: lock_path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG || st.st_uid != expected_uid {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "NVMe lockfile '{}' is not a regular file owned by EUID {}",
            lock_path.display(),
            expected_uid
        )));
    }
    // SAFETY: `owned` is an open regular file owned by `expected_uid`.
    if unsafe { libc::fchmod(owned.as_raw_fd(), 0o600) } != 0 {
        return Err(NvmeError::OsIo {
            op: "fchmod(.kachedb-nvme.lock)",
            path: lock_path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: `owned` is a valid open descriptor for `flock`.
    if unsafe { libc::flock(owned.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::WouldBlock {
            return Err(NvmeError::LockHeld(lock_path.display().to_string()));
        }
        return Err(NvmeError::OsIo {
            op: "flock(.kachedb-nvme.lock)",
            path: lock_path.display().to_string(),
            source: err,
        });
    }
    Ok(owned)
}

/// Verifies that the current directory entry is the file covered by our flock.
pub(crate) fn verify_nvme_lock(
    nvme_dir: &Path,
    fd: RawFd,
    expected_uid: u32,
) -> Result<(), NvmeError> {
    let path = nvme_dir.join(".kachedb-nvme.lock");
    // SAFETY: A zeroed stat is valid storage, and the store owns fd throughout the call.
    let mut locked: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: fd is live and locked is writable.
    if unsafe { libc::fstat(fd, &mut locked) } != 0 {
        return Err(NvmeError::OsIo {
            op: "fstat(cached NVMe lock)",
            path: path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| NvmeError::DirectoryUnsafe("lock path contains NUL".into()))?;
    let mut current = locked;
    // SAFETY: c_path is NUL-terminated and current is writable.
    if unsafe { libc::lstat(c_path.as_ptr(), &mut current) } != 0 {
        return Err(NvmeError::OsIo {
            op: "lstat(current NVMe lock)",
            path: path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    if (current.st_mode & libc::S_IFMT) != libc::S_IFREG
        || (current.st_dev, current.st_ino) != (locked.st_dev, locked.st_ino)
    {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "NVMe lock '{}' was replaced while held; restart the store to acquire a new lock",
            path.display()
        )));
    }
    if current.st_uid != expected_uid || (current.st_mode & 0o7777) != 0o600 {
        return Err(NvmeError::DirectoryUnsafe(format!(
            "NVMe lock '{}' must be owned by EUID {expected_uid} with mode 0600",
            path.display()
        )));
    }
    Ok(())
}

/// Removes stale volatile `kachedb_nvme_*.seg` files left behind by a previous crashed daemon.
/// Caller MUST hold `.kachedb-nvme.lock`.
pub fn cleanup_stale_segments(nvme_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(nvme_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("kachedb_nvme_") && name_str.ends_with(".seg") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Queries available disk space in `dir` via `statvfs`.
pub fn probe_statvfs_available_bytes(dir: &Path) -> io::Result<u64> {
    let c_dir = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "path contains NUL"))?;
    // SAFETY: `libc::statvfs` is a plain C struct valid when zeroed prior to `statvfs`.
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c_dir` is NUL-terminated and `vfs` is writable.
    if unsafe { libc::statvfs(c_dir.as_ptr(), &mut vfs) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let frsize = if vfs.f_frsize > 0 {
        vfs.f_frsize as u64
    } else {
        vfs.f_bsize as u64
    };
    Ok((vfs.f_bavail as u64).saturating_mul(frsize))
}

/// Result of creating and probing one NVMe segment file.
pub struct OpenedSegmentFile {
    pub file: File,
    pub path: PathBuf,
    pub alignment: DioAlignment,
    pub backend_kind: NvmeBackendKind,
}

/// Creates a brand-new `O_CREAT | O_EXCL | O_NOFOLLOW` `0600` segment file, preallocates
/// `total_bytes`, probes direct-I/O alignment, and selects the active backend kind.
///
/// If setup fails after creating the file and unlinking `path` also fails, returns
/// [`NvmeError::UnlinkFailedAfterSetup`] so the caller keeps `total_bytes` charged and
/// hands `path` to `epoch_reaper` for retry.
#[allow(clippy::too_many_arguments)]
pub fn create_segment_file<U>(
    path: &Path,
    total_bytes: u64,
    direct_io_requested: bool,
    mem_align_override: Option<usize>,
    file_align_override: Option<usize>,
    force_direct_einval: bool,
    force_dio_setup_error: bool,
    prefer_io_uring: bool,
    unlink_fn: U,
) -> Result<OpenedSegmentFile, NvmeError>
where
    U: Fn(&Path) -> io::Result<()>,
{
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|source| NvmeError::OsIo {
            op: "open(O_CREAT|O_EXCL)",
            path: path.display().to_string(),
            source,
        })?;

    let remove_or_wrap = |setup_err: NvmeError, reserved_bytes: u64| -> NvmeError {
        match unlink_fn(path) {
            Ok(()) => setup_err,
            Err(e) if e.kind() == ErrorKind::NotFound => setup_err,
            Err(_) => NvmeError::UnlinkFailedAfterSetup {
                path: path.to_path_buf(),
                reserved_bytes,
                source: Box::new(setup_err),
            },
        }
    };

    if let Err(err) = preallocate_file(&file, path, total_bytes) {
        drop(file);
        return Err(remove_or_wrap(err, total_bytes));
    }

    let mut alignment = probe_dio_alignment(
        file.as_raw_fd(),
        path,
        direct_io_requested,
        mem_align_override,
        file_align_override,
    );

    let dio_res = if force_dio_setup_error {
        drop(file);
        Err(NvmeError::OsIo {
            op: "configure_direct_io(injected)",
            path: path.display().to_string(),
            source: io::Error::from_raw_os_error(libc::EIO),
        })
    } else {
        configure_direct_io(
            file,
            path,
            &mut alignment,
            force_direct_einval,
            prefer_io_uring,
        )
    };

    let (file, backend_kind) = match dio_res {
        Ok(pair) => pair,
        Err(err) => {
            return Err(remove_or_wrap(err, total_bytes));
        }
    };

    Ok(OpenedSegmentFile {
        file,
        path: path.to_path_buf(),
        alignment,
        backend_kind,
    })
}

fn preallocate_file(file: &File, path: &Path, total_bytes: u64) -> Result<(), NvmeError> {
    let fd = file.as_raw_fd();
    #[cfg(target_os = "linux")]
    {
        let len = i64::try_from(total_bytes)
            .map_err(|_| NvmeError::InvalidConfig("segment total_bytes exceeds i64::MAX".into()))?;
        // SAFETY: `fd` is a valid writable file descriptor; `posix_fallocate` returns 0 or errno.
        let rc = unsafe { libc::posix_fallocate(fd, 0, len) };
        if rc != 0 {
            return Err(NvmeError::OsIo {
                op: "posix_fallocate",
                path: path.display().to_string(),
                source: io::Error::from_raw_os_error(rc),
            });
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        let len = i64::try_from(total_bytes)
            .map_err(|_| NvmeError::InvalidConfig("segment total_bytes exceeds i64::MAX".into()))?;
        let mut store = libc::fstore_t {
            fst_flags: libc::F_ALLOCATECONTIG,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: len,
            fst_bytesalloc: 0,
        };
        // SAFETY: `fd` is open RW and `store` is a valid `fstore_t` struct.
        let rc = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &mut store) };
        if rc == -1 {
            store.fst_flags = libc::F_ALLOCATEALL;
            store.fst_bytesalloc = 0;
            // Non-contiguous physical block reservation MUST succeed; surface `ENOSPC`/`EINVAL`
            // rather than creating a sparse file via `ftruncate`.
            // SAFETY: `fd` is open RW and `store` is valid.
            let rc_all = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &mut store) };
            if rc_all == -1 {
                return Err(NvmeError::OsIo {
                    op: "fcntl(F_PREALLOCATE)",
                    path: path.display().to_string(),
                    source: io::Error::last_os_error(),
                });
            }
        }
        file.set_len(total_bytes)
            .map_err(|source| NvmeError::OsIo {
                op: "ftruncate",
                path: path.display().to_string(),
                source,
            })?;
        Ok(())
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        file.set_len(total_bytes).map_err(|source| NvmeError::OsIo {
            op: "set_len",
            path: path.display().to_string(),
            source,
        })
    }
}

#[cfg(target_os = "linux")]
fn configure_direct_io(
    file: File,
    path: &Path,
    alignment: &mut DioAlignment,
    force_direct_einval: bool,
    prefer_io_uring: bool,
) -> Result<(File, NvmeBackendKind), NvmeError> {
    if !alignment.direct_io_supported {
        return Ok((file, NvmeBackendKind::PreadBuffered));
    }
    if force_direct_einval {
        log::warn!(
            "NVMe O_DIRECT probe returned EINVAL on '{}'; falling back to buffered I/O + POSIX_FADV_DONTNEED",
            path.display()
        );
        alignment.direct_io_supported = false;
        return Ok((file, NvmeBackendKind::PreadBuffered));
    }

    // Enable O_DIRECT on the original descriptor so a pathname replacement cannot
    // redirect the probe to a different inode.
    let fd = file.as_raw_fd();
    // SAFETY: file owns the live descriptor, and F_GETFL does not take a third argument.
    let original_flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if original_flags == -1 {
        return Err(NvmeError::OsIo {
            op: "fcntl(F_GETFL)",
            path: path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: file owns the live descriptor and F_SETFL takes an integer flag mask.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, original_flags | libc::O_DIRECT) } == -1 {
        let err = io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP)) {
            log::warn!(
                "NVMe could not enable O_DIRECT on '{}' ({err}); falling back to buffered I/O + POSIX_FADV_DONTNEED",
                path.display(),
            );
            alignment.direct_io_supported = false;
            return Ok((file, NvmeBackendKind::PreadBuffered));
        }
        return Err(NvmeError::OsIo {
            op: "fcntl(enable O_DIRECT)",
            path: path.display().to_string(),
            source: err,
        });
    }

    // Probe one aligned write at offset 0 to confirm filesystem accepts `O_DIRECT`.
    let probe = AlignedBuffer::new_zeroed(alignment.file_align, alignment.mem_align)?;
    match pwrite_exact_raw(fd, &probe, 0) {
        Ok(()) => {
            let kind = if prefer_io_uring && probe_io_uring_available() {
                NvmeBackendKind::IoUringDirect
            } else {
                NvmeBackendKind::PreadDirect
            };
            Ok((file, kind))
        }
        Err(err) if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP)) => {
            // SAFETY: fd remains live and original_flags came from F_GETFL on this fd.
            if unsafe { libc::fcntl(fd, libc::F_SETFL, original_flags) } == -1 {
                return Err(NvmeError::OsIo {
                    op: "fcntl(disable O_DIRECT)",
                    path: path.display().to_string(),
                    source: io::Error::last_os_error(),
                });
            }
            log::warn!(
                "NVMe O_DIRECT probe write failed on '{}' ({err}); falling back to buffered I/O + POSIX_FADV_DONTNEED",
                path.display()
            );
            alignment.direct_io_supported = false;
            Ok((file, NvmeBackendKind::PreadBuffered))
        }
        Err(source) => Err(NvmeError::OsIo {
            op: "pwrite(O_DIRECT probe)",
            path: path.display().to_string(),
            source,
        }),
    }
}

#[cfg(target_os = "linux")]
fn probe_io_uring_available() -> bool {
    io_uring::IoUring::new(8).is_ok()
}

#[cfg(target_os = "macos")]
fn configure_direct_io(
    file: File,
    path: &Path,
    alignment: &mut DioAlignment,
    force_direct_einval: bool,
    _prefer_io_uring: bool,
) -> Result<(File, NvmeBackendKind), NvmeError> {
    if !alignment.direct_io_supported {
        return Ok((file, NvmeBackendKind::PreadBuffered));
    }
    if force_direct_einval {
        log::warn!(
            "NVMe direct I/O probe returned EINVAL on '{}'; falling back to buffered I/O",
            path.display()
        );
        alignment.direct_io_supported = false;
        return Ok((file, NvmeBackendKind::PreadBuffered));
    }
    // SAFETY: `file` owns an open descriptor; `F_NOCACHE` toggles page-cache bypass on macOS.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    if rc == -1 {
        let err = io::Error::last_os_error();
        log::warn!(
            "NVMe F_NOCACHE failed on '{}' ({err}); falling back to buffered I/O",
            path.display()
        );
        alignment.direct_io_supported = false;
        return Ok((file, NvmeBackendKind::PreadBuffered));
    }
    Ok((file, NvmeBackendKind::PreadNocache))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn configure_direct_io(
    file: File,
    _path: &Path,
    alignment: &mut DioAlignment,
    _force_direct_einval: bool,
    _prefer_io_uring: bool,
) -> Result<(File, NvmeBackendKind), NvmeError> {
    alignment.direct_io_supported = false;
    Ok((file, NvmeBackendKind::PreadBuffered))
}

/// Thread-local I/O executor held by each dedicated NVMe worker thread (zero async runtime).
pub struct WorkerIoExecutor {
    #[cfg(target_os = "linux")]
    ring: Option<io_uring::IoUring>,
    #[cfg(target_os = "linux")]
    next_req_id: u64,
}

impl WorkerIoExecutor {
    pub fn new(enable_io_uring: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            let ring = if enable_io_uring {
                io_uring::IoUring::new(64).ok()
            } else {
                None
            };
            Self {
                ring,
                next_req_id: 1,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = enable_io_uring;
            Self {}
        }
    }

    /// Writes `bounce` at `offset` in `fd`, retaining `bounce` and `epoch` until any submitted
    /// `io_uring` SQE completes in the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn write_at(
        &mut self,
        epoch: &Arc<NvmeBackendEpoch>,
        fd: RawFd,
        backend_kind: NvmeBackendKind,
        bounce: AlignedBuffer,
        offset: u64,
        segment_id: u16,
        fault_injector: Option<&FaultInjector>,
    ) -> Result<(), NvmeError> {
        let _ = epoch;
        if let Some(fi) = fault_injector {
            match fi(
                IoDirection::Write,
                epoch.backend_gen,
                segment_id,
                offset,
                bounce.len(),
            ) {
                InjectedFault::None => {}
                InjectedFault::OsError(code) => {
                    return Err(NvmeError::OsIo {
                        op: "pwrite(injected)",
                        path: format!("seg:{segment_id}@{offset}"),
                        source: io::Error::from_raw_os_error(code),
                    });
                }
                InjectedFault::ShortTransfer(n) => {
                    return Err(NvmeError::ShortIo {
                        expected: bounce.len(),
                        actual: n.min(bounce.len().saturating_sub(1)),
                    });
                }
                InjectedFault::CorruptByteAt(_) => {}
            }
        }

        #[cfg(target_os = "linux")]
        if backend_kind == NvmeBackendKind::IoUringDirect && self.ring.is_some() {
            return io_uring_write_exact(&mut self.ring, &mut self.next_req_id, fd, bounce, offset);
        }

        pwrite_exact_checked(fd, &bounce, offset, segment_id)?;

        #[cfg(target_os = "linux")]
        if backend_kind == NvmeBackendKind::PreadBuffered {
            advise_dontneed(fd, offset, bounce.len());
        }

        #[cfg(not(target_os = "linux"))]
        let _ = backend_kind;

        Ok(())
    }

    /// Reads exact `bounce.len()` bytes from `offset` in `fd`, retaining `bounce` and `epoch`
    /// until any submitted `io_uring` SQE completes in the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn read_at(
        &mut self,
        epoch: &Arc<NvmeBackendEpoch>,
        fd: RawFd,
        backend_kind: NvmeBackendKind,
        mut bounce: AlignedBuffer,
        offset: u64,
        segment_id: u16,
        fault_injector: Option<&FaultInjector>,
    ) -> Result<AlignedBuffer, NvmeError> {
        let _ = epoch;
        let mut corrupt_pos: Option<usize> = None;
        if let Some(fi) = fault_injector {
            match fi(
                IoDirection::Read,
                epoch.backend_gen,
                segment_id,
                offset,
                bounce.len(),
            ) {
                InjectedFault::None => {}
                InjectedFault::OsError(code) => {
                    return Err(NvmeError::OsIo {
                        op: "pread(injected)",
                        path: format!("seg:{segment_id}@{offset}"),
                        source: io::Error::from_raw_os_error(code),
                    });
                }
                InjectedFault::ShortTransfer(n) => {
                    return Err(NvmeError::ShortIo {
                        expected: bounce.len(),
                        actual: n.min(bounce.len().saturating_sub(1)),
                    });
                }
                InjectedFault::CorruptByteAt(pos) => {
                    corrupt_pos = Some(pos);
                }
            }
        }

        #[cfg(target_os = "linux")]
        if backend_kind == NvmeBackendKind::IoUringDirect && self.ring.is_some() {
            let mut out =
                io_uring_read_exact(&mut self.ring, &mut self.next_req_id, fd, bounce, offset)?;
            if let Some(pos) = corrupt_pos
                && let Some(byte) = out.get_mut(pos)
            {
                *byte ^= 0xFF;
            }
            return Ok(out);
        }

        pread_exact_checked(fd, &mut bounce, offset, segment_id)?;

        #[cfg(target_os = "linux")]
        if backend_kind == NvmeBackendKind::PreadBuffered {
            advise_dontneed(fd, offset, bounce.len());
        }

        #[cfg(not(target_os = "linux"))]
        let _ = backend_kind;

        if let Some(pos) = corrupt_pos
            && let Some(byte) = bounce.get_mut(pos)
        {
            *byte ^= 0xFF;
        }

        Ok(bounce)
    }
}

#[cfg(target_os = "linux")]
fn advise_dontneed(fd: RawFd, offset: u64, len: usize) {
    if let (Ok(off), Ok(l)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) {
        // SAFETY: `fd` is a valid open segment descriptor; `POSIX_FADV_DONTNEED` is advisory.
        unsafe {
            libc::posix_fadvise(fd, off, l, libc::POSIX_FADV_DONTNEED);
        }
    }
}

#[cfg(target_os = "linux")]
fn wait_for_uring_completion(
    req_id: u64,
    mut poll: impl FnMut() -> io::Result<Option<(u64, i32)>>,
) -> i32 {
    let mut logged_error = false;
    loop {
        match poll() {
            Ok(Some((id, result))) if id == req_id => return result,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => {
                if !logged_error {
                    log::warn!(
                        "NVMe io_uring wait failed for request {req_id}: {err}; waiting for its completion"
                    );
                    logged_error = true;
                }
                // A wait error cannot establish that the kernel has stopped accessing the buffer.
                // Keep the job on its worker; shutdown can detach the worker at its deadline.
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn wait_matching_cqe(ring: &mut io_uring::IoUring, req_id: u64) -> i32 {
    wait_for_uring_completion(req_id, || {
        if let Some(cqe) = ring.completion().next() {
            return Ok(Some((cqe.user_data(), cqe.result())));
        }
        ring.submit_and_wait(1)?;
        Ok(None)
    })
}

#[cfg(target_os = "linux")]
fn confirm_uring_submission(
    mut submit: impl FnMut() -> (io::Result<usize>, bool),
) -> io::Result<()> {
    let mut retries_left = 8;
    loop {
        let (result, consumed) = submit();
        if consumed {
            // The kernel owns the request even if the submission syscall reported an error.
            return Ok(());
        }
        match result {
            Err(err)
                if retries_left > 0
                    && matches!(
                        err.raw_os_error(),
                        Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    ) =>
            {
                retries_left -= 1;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(err) => return Err(err),
            Ok(_) => return Err(io::Error::other("io_uring did not consume the request")),
        }
    }
}

/// The buffer referenced by `sqe` must remain live and accessible, and `fd` open, until
/// this call returns. A read requires exclusive access to the buffer during the call.
#[cfg(target_os = "linux")]
unsafe fn run_uring_request(
    ring_slot: &mut Option<io_uring::IoUring>,
    sqe: &io_uring::squeue::Entry,
    req_id: u64,
    fd: RawFd,
    offset: u64,
) -> Result<i32, NvmeError> {
    let os_error = |op, source| NvmeError::OsIo {
        op,
        path: format!("fd:{fd}@{offset}"),
        source,
    };
    let ring = ring_slot
        .as_mut()
        .ok_or_else(|| os_error("io_uring::push", io::Error::other("io_uring unavailable")))?;
    // A dedicated worker submits one request at a time and never uses kernel SQ polling.
    // The latter matters when discarding a request the kernel has not consumed.
    if ring.params().is_setup_sqpoll() || !ring.submission().is_empty() {
        return Err(os_error(
            "io_uring::push",
            io::Error::other("expected an empty submission queue without kernel polling"),
        ));
    }
    // SAFETY: The caller retains the buffer and fd. We wait for the matching
    // completion, or retire the ring while the SQE is still unconsumed.
    unsafe { ring.submission().push(sqe) }.map_err(|_| {
        os_error(
            "io_uring::push",
            io::Error::other("io_uring submission queue full"),
        )
    })?;

    let submitted = confirm_uring_submission(|| {
        let result = ring.submit();
        // Acquiring a fresh queue view reloads the kernel's SQ head after the syscall.
        (result, ring.submission().is_empty())
    });
    if let Err(err) = submitted {
        // A non-SQPOLL ring with only this still-queued SQE has no request in flight.
        // Discard the ring before returning so no later operation can submit that SQE.
        *ring_slot = None;
        log::warn!("NVMe io_uring submission failed: {err}; this worker will use positional I/O");
        return Err(os_error("io_uring::submit", err));
    }
    Ok(wait_matching_cqe(ring, req_id))
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn uring_submission_classifies_errors_by_kernel_consumption() {
    let denied = || Err(io::Error::from_raw_os_error(libc::EPERM));
    assert_eq!(
        confirm_uring_submission(|| (denied(), false))
            .unwrap_err()
            .raw_os_error(),
        Some(libc::EPERM)
    );
    assert!(confirm_uring_submission(|| (denied(), true)).is_ok());
    assert!(confirm_uring_submission(|| (Ok(0), false)).is_err());
    let mut attempts = 0;
    assert_eq!(
        confirm_uring_submission(|| {
            attempts += 1;
            (Err(io::Error::from_raw_os_error(libc::EAGAIN)), false)
        })
        .unwrap_err()
        .raw_os_error(),
        Some(libc::EAGAIN)
    );
    assert_eq!(attempts, 9);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn uring_wait_requires_matching_completion_after_wait_error() {
    let mut events = [
        Err(io::Error::from_raw_os_error(libc::EIO)),
        Ok(None),
        Ok(Some((2, 0))),
        Err(io::Error::from(io::ErrorKind::Interrupted)),
        Ok(Some((1, -libc::ECANCELED))),
    ]
    .into_iter();

    assert_eq!(
        wait_for_uring_completion(1, || events.next().expect("missing matching CQE")),
        -libc::ECANCELED
    );
    assert!(events.next().is_none());
}

#[cfg(target_os = "linux")]
fn io_uring_write_exact(
    ring: &mut Option<io_uring::IoUring>,
    next_req_id: &mut u64,
    fd: RawFd,
    bounce: AlignedBuffer,
    offset: u64,
) -> Result<(), NvmeError> {
    let total_len = bounce.len();
    let mut done = 0usize;
    while done < total_len {
        let rem = &bounce[done..];
        let len_u32 = u32::try_from(rem.len())
            .map_err(|_| NvmeError::InvalidConfig("write length exceeds u32::MAX".into()))?;
        let req_id = *next_req_id;
        *next_req_id = next_req_id.wrapping_add(1).max(1);

        let sqe = io_uring::opcode::Write::new(io_uring::types::Fd(fd), rem.as_ptr(), len_u32)
            .offset(offset + done as u64)
            .build()
            .user_data(req_id);
        // SAFETY: The worker owns the bounce buffer and keeps the job's epoch and slot pinned.
        let result = unsafe { run_uring_request(ring, &sqe, req_id, fd, offset) }?;
        match result {
            res if res < 0 => {
                let err = io::Error::from_raw_os_error(-res);
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(NvmeError::OsIo {
                    op: "io_uring::write",
                    path: format!("fd:{fd}@{offset}"),
                    source: err,
                });
            }
            0 => {
                return Err(NvmeError::ShortIo {
                    expected: total_len,
                    actual: done,
                });
            }
            res => {
                done += res as usize;
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn io_uring_read_exact(
    ring: &mut Option<io_uring::IoUring>,
    next_req_id: &mut u64,
    fd: RawFd,
    mut bounce: AlignedBuffer,
    offset: u64,
) -> Result<AlignedBuffer, NvmeError> {
    let total_len = bounce.len();
    let mut done = 0usize;
    while done < total_len {
        let rem_len = total_len - done;
        let len_u32 = u32::try_from(rem_len)
            .map_err(|_| NvmeError::InvalidConfig("read length exceeds u32::MAX".into()))?;
        let req_id = *next_req_id;
        *next_req_id = next_req_id.wrapping_add(1).max(1);
        // SAFETY: `done < total_len` and `bounce` owns `total_len` contiguous heap bytes.
        let dst_ptr = unsafe { bounce.as_mut_ptr().add(done) };

        let sqe = io_uring::opcode::Read::new(io_uring::types::Fd(fd), dst_ptr, len_u32)
            .offset(offset + done as u64)
            .build()
            .user_data(req_id);
        // SAFETY: The worker exclusively owns the bounce buffer and pins the epoch and slot.
        let result = unsafe { run_uring_request(ring, &sqe, req_id, fd, offset) }?;
        match result {
            res if res < 0 => {
                let err = io::Error::from_raw_os_error(-res);
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(NvmeError::OsIo {
                    op: "io_uring::read",
                    path: format!("fd:{fd}@{offset}"),
                    source: err,
                });
            }
            0 => {
                return Err(NvmeError::ShortIo {
                    expected: total_len,
                    actual: done,
                });
            }
            res => {
                done += res as usize;
            }
        }
    }
    Ok(bounce)
}

#[cfg(target_os = "linux")]
fn pwrite_exact_raw(fd: RawFd, buf: &[u8], offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let off = libc::off_t::try_from(offset + done as u64)
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "offset overflow"))?;
        // SAFETY: `fd` is open RW, pointer/len lie within `buf[done..]`.
        let n = unsafe { libc::pwrite(fd, buf[done..].as_ptr().cast(), buf.len() - done, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(ErrorKind::WriteZero, "short pwrite"));
        }
        done += n as usize;
    }
    Ok(())
}

fn pwrite_exact_checked(
    fd: RawFd,
    buf: &[u8],
    offset: u64,
    segment_id: u16,
) -> Result<(), NvmeError> {
    let mut done = 0usize;
    while done < buf.len() {
        let off = libc::off_t::try_from(offset + done as u64)
            .map_err(|_| NvmeError::InvalidConfig("pwrite offset overflow".into()))?;
        // SAFETY: `fd` is an open segment descriptor; `buf[done..]` is valid for `buf.len() - done` bytes.
        let n = unsafe { libc::pwrite(fd, buf[done..].as_ptr().cast(), buf.len() - done, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(NvmeError::OsIo {
                op: "pwrite",
                path: format!("seg:{segment_id}@{offset}"),
                source: err,
            });
        }
        if n == 0 {
            return Err(NvmeError::ShortIo {
                expected: buf.len(),
                actual: done,
            });
        }
        done += n as usize;
    }
    Ok(())
}

fn pread_exact_checked(
    fd: RawFd,
    buf: &mut [u8],
    offset: u64,
    segment_id: u16,
) -> Result<(), NvmeError> {
    let mut done = 0usize;
    while done < buf.len() {
        let off = libc::off_t::try_from(offset + done as u64)
            .map_err(|_| NvmeError::InvalidConfig("pread offset overflow".into()))?;
        // SAFETY: `fd` is an open segment descriptor; `buf[done..]` is exclusively writable.
        let n = unsafe { libc::pread(fd, buf[done..].as_mut_ptr().cast(), buf.len() - done, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(NvmeError::OsIo {
                op: "pread",
                path: format!("seg:{segment_id}@{offset}"),
                source: err,
            });
        }
        if n == 0 {
            return Err(NvmeError::ShortIo {
                expected: buf.len(),
                actual: done,
            });
        }
        done += n as usize;
    }
    Ok(())
}
