//! Direct I/O alignment probing (`statx(STATX_DIOALIGN)`, `BLKSSZGET`, `fstatvfs`)
//! and page/DIO-aligned RAII bounce buffers (`C-04`, §3.4).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::os::fd::RawFd;
use std::path::Path;
use std::ptr::NonNull;

use kachedb_shm::KvSlabClass;

use crate::error::NvmeError;

/// Minimum alignment (4 KiB) for both memory bounce buffers and file offsets.
pub const MIN_DIO_ALIGN: usize = 4096;
/// Maximum supported direct-I/O file offset alignment (`64 KiB`); larger alignments
/// fall back to buffered `pread`/`pwrite` + `POSIX_FADV_DONTNEED` (§3.4).
pub const MAX_DIRECT_FILE_ALIGN: usize = 64 * 1024;

/// Effective direct-I/O alignment parameters probed for a Tier 3 NVMe directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DioAlignment {
    /// Required memory alignment for bounce buffers (`>= 4096`, power of two).
    pub mem_align: usize,
    /// Required file offset & transfer length alignment (`4096..=65536`, power of two).
    pub file_align: usize,
    /// `true` if direct/uncached I/O can be used with these alignments; `false` if buffered fallback is required.
    pub direct_io_supported: bool,
}

impl Default for DioAlignment {
    fn default() -> Self {
        Self {
            mem_align: MIN_DIO_ALIGN,
            file_align: MIN_DIO_ALIGN,
            direct_io_supported: true,
        }
    }
}

/// Rounds `value` up to the next multiple of `align` (which must be a non-zero power of two).
#[inline]
pub const fn round_up_u64(value: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Computes the exact aligned on-disk stride for `class` at `file_align`:
/// `round_up(file_align + class.max_payload(), file_align)` (§3.4).
///
/// Examples:
/// - `file_align = 4096`: `Kv64KB -> 68 KiB`, `Kv256KB -> 260 KiB`, `Kv2MB -> 2,052 KiB`
/// - `file_align = 8192`: `Kv64KB -> 72 KiB`, `Kv256KB -> 264 KiB`, `Kv2MB -> 2,056 KiB`
/// - `file_align = 16384`: `Kv64KB -> 80 KiB`, `Kv256KB -> 272 KiB`, `Kv2MB -> 2,064 KiB`
#[inline]
pub fn disk_slot_stride(class: KvSlabClass, file_align: usize) -> Result<u64, NvmeError> {
    if file_align < MIN_DIO_ALIGN || !file_align.is_power_of_two() {
        return Err(NvmeError::InvalidConfig(format!(
            "invalid file_align {file_align}: must be power of two >= {MIN_DIO_ALIGN}"
        )));
    }
    let align_u64 = file_align as u64;
    let raw = align_u64
        .checked_add(u64::from(class.max_payload()))
        .ok_or_else(|| NvmeError::InvalidConfig("disk slot stride overflow".into()))?;
    round_up_u64(raw, align_u64)
        .ok_or_else(|| NvmeError::InvalidConfig("disk slot stride rounding overflow".into()))
}

/// Computes the exact aligned transfer size for a single slot read/write covering
/// header at `+0` and `payload_bytes` at `+file_align`.
#[inline]
pub fn aligned_transfer_len(
    payload_bytes: u32,
    file_align: usize,
    max_stride: u64,
) -> Result<usize, NvmeError> {
    let raw = (file_align as u64)
        .checked_add(u64::from(payload_bytes))
        .ok_or_else(|| NvmeError::InvalidConfig("transfer length overflow".into()))?;
    let aligned = round_up_u64(raw, file_align as u64)
        .ok_or_else(|| NvmeError::InvalidConfig("transfer length rounding overflow".into()))?;
    if aligned > max_stride {
        return Err(NvmeError::PayloadExceedsClassMax {
            payload_bytes,
            max_payload: max_stride.saturating_sub(file_align as u64) as u32,
        });
    }
    usize::try_from(aligned)
        .map_err(|_| NvmeError::InvalidConfig("aligned transfer length exceeds usize".into()))
}

/// Probes effective `mem_align` and `file_align` independently for `fd` / `path` (§3.4).
///
/// If `file_align_override` is provided (used by alignment regression tests), validates it
/// through the exact same `<= 64 KiB` direct-I/O rule so `> 64 KiB` triggers buffered fallback.
pub fn probe_dio_alignment(
    fd: RawFd,
    path: &Path,
    direct_io_requested: bool,
    mem_align_override: Option<usize>,
    file_align_override: Option<usize>,
) -> DioAlignment {
    let (probed_mem, probed_file) = probe_os_dio_alignment(fd, path);
    let raw_mem = mem_align_override.unwrap_or(probed_mem);
    let raw_file = file_align_override.unwrap_or(probed_file);

    let mem_align = normalize_power_of_two_align(raw_mem, MIN_DIO_ALIGN);
    let normalized_file = normalize_power_of_two_align(raw_file, MIN_DIO_ALIGN);

    if !direct_io_requested {
        return DioAlignment {
            mem_align,
            file_align: MIN_DIO_ALIGN,
            direct_io_supported: false,
        };
    }

    if normalized_file > MAX_DIRECT_FILE_ALIGN {
        log::warn!(
            "NVMe path '{}' reported DIO offset alignment {} B > {} B; falling back to buffered I/O + POSIX_FADV_DONTNEED",
            path.display(),
            normalized_file,
            MAX_DIRECT_FILE_ALIGN
        );
        return DioAlignment {
            mem_align,
            file_align: MIN_DIO_ALIGN,
            direct_io_supported: false,
        };
    }

    DioAlignment {
        mem_align,
        file_align: normalized_file,
        direct_io_supported: true,
    }
}

fn normalize_power_of_two_align(raw: usize, min_align: usize) -> usize {
    let clamped = raw.max(min_align);
    clamped.checked_next_power_of_two().unwrap_or(min_align)
}

#[cfg(target_os = "linux")]
fn probe_os_dio_alignment(fd: RawFd, _path: &Path) -> (usize, usize) {
    // 1. Primary Linux probe: `statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx)`.
    // SAFETY: `libc::statx` is a plain C struct where zero-initialization is valid prior to `statx`.
    let mut stx: libc::statx = unsafe { std::mem::zeroed() };
    let empty = b"\0";
    // SAFETY: `fd` is a live file descriptor, `empty` is NUL-terminated, `stx` is valid writable storage.
    let rc = unsafe {
        libc::statx(
            fd,
            empty.as_ptr().cast(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            &mut stx,
        )
    };
    if rc == 0 && (stx.stx_mask & libc::STATX_DIOALIGN) != 0 {
        let mem = (stx.stx_dio_mem_align as usize).max(MIN_DIO_ALIGN);
        let file = (stx.stx_dio_offset_align as usize).max(MIN_DIO_ALIGN);
        return (mem, file);
    }

    // 2. Fallback: `fstatvfs` fundamental block size (`f_bsize` / `f_frsize`).
    // SAFETY: `libc::statvfs` is a plain C struct valid when zeroed prior to `fstatvfs`.
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open descriptor and `vfs` is writable.
    if unsafe { libc::fstatvfs(fd, &mut vfs) } == 0 {
        let blk = (vfs.f_bsize as usize).max(MIN_DIO_ALIGN);
        return (blk, blk);
    }

    (MIN_DIO_ALIGN, MIN_DIO_ALIGN)
}

#[cfg(not(target_os = "linux"))]
fn probe_os_dio_alignment(fd: RawFd, _path: &Path) -> (usize, usize) {
    // macOS uses `F_NOCACHE` with 4 KiB page-aligned buffers; check `fstatvfs` only for sanity.
    // SAFETY: `libc::statvfs` is a plain C struct valid when zeroed prior to `fstatvfs`.
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open descriptor and `vfs` is writable.
    if unsafe { libc::fstatvfs(fd, &mut vfs) } == 0 && vfs.f_frsize > 0 {
        let blk = (vfs.f_frsize as usize).clamp(MIN_DIO_ALIGN, MAX_DIRECT_FILE_ALIGN);
        return (blk, MIN_DIO_ALIGN);
    }
    (MIN_DIO_ALIGN, MIN_DIO_ALIGN)
}

/// Heap-allocated buffer with guaranteed `align` (`>= 4096`, power of two) suitable for
/// `O_DIRECT` / `F_NOCACHE` / `io_uring` transfers.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively with no interior shared mutability.
unsafe impl Send for AlignedBuffer {}
// SAFETY: Shared references only allow immutable slice reads (`&[u8]`).
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates a zero-initialized buffer of `len` bytes aligned to `align`.
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self, NvmeError> {
        if len == 0 || align < MIN_DIO_ALIGN || !align.is_power_of_two() {
            return Err(NvmeError::InvalidConfig(format!(
                "invalid aligned buffer geometry: len={len}, align={align}"
            )));
        }
        let layout = Layout::from_size_align(len, align).map_err(|e| {
            NvmeError::InvalidConfig(format!("invalid layout (len={len}, align={align}): {e}"))
        })?;
        // SAFETY: `layout.size() > 0` and `layout.align()` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            NvmeError::InvalidConfig(format!(
                "failed to allocate aligned bounce buffer of {len} bytes (align {align})"
            ))
        })?;
        Ok(Self { ptr, len, layout })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.layout.align()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is exclusively owned and valid for `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)` and is freed once here.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}
