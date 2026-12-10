//! Per-boot unique-inode 4 KiB-aligned `/dev/shm` KV-cache arenas and reserve-aware
//! slot allocation (`C-02`, `FR1.1`, `FR1.2`, `FR6.3`).

use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kachedb_proto_tensor::{KVB1_HEADER_BYTES, Kvb1Header, ProtoTensorError};
use parking_lot::Mutex;
use thiserror::Error;

/// Arena superblock size at offset `0..4096` of every `.arena` file.
pub const ARENA_SUPERBLOCK_BYTES: u64 = 4096;
/// Offset of the 128-byte `Kvb1Header` within each slot.
pub const SLOT_HEADER_OFFSET: usize = 0;
/// Offset of the 4 KiB-aligned tensor payload within each slot.
pub const SLOT_PAYLOAD_OFFSET: usize = 4096;
/// 8-byte magic written at offset `0..8` of the arena superblock.
const ARENA_SUPERBLOCK_MAGIC: [u8; 8] = *b"KDBKVA01";

static LAST_BOOT_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Typed error enumeration for KV shared-memory arena setup and slot operations.
#[derive(Debug, Error)]
pub enum KvArenaError {
    #[error("invalid KV arena config: {0}")]
    InvalidConfig(String),
    #[error(
        "insufficient shared memory in {dir}: required {required} bytes (1.05x), available {available} bytes"
    )]
    InsufficientShmSpace {
        dir: String,
        required: u64,
        available: u64,
    },
    #[error("unsafe arena directory or file permissions at {path}: {reason}")]
    UnsafePermissions { path: String, reason: String },
    #[error("another kachedb-server instance already holds lock {0}")]
    InstanceLocked(String),
    #[error("unsupported KV slab class id: {0}")]
    UnsupportedClass(u8),
    #[error("arena id {0} is not enabled")]
    ArenaNotEnabled(u16),
    #[error("invalid slot index {slot_index} for arena {arena_id}")]
    InvalidSlotIndex { arena_id: u16, slot_index: u32 },
    #[error(
        "RAM slab class {class:?} exhausted (requested {requested}, free {free}, reserve {reserve})"
    )]
    RamExhausted {
        class: KvSlabClass,
        requested: usize,
        free: u32,
        reserve: u32,
    },
    #[error(
        "invalid slot state transition on slot {slot_index}: expected {expected:?}, got {actual:?}"
    )]
    InvalidSlotTransition {
        slot_index: u32,
        expected: SlotAllocationState,
        actual: SlotAllocationState,
    },
    #[error("cannot free PublishedRam slot {slot_index} without superseding/detaching first")]
    CannotFreePublishedSlot { slot_index: u32 },
    #[error("KVB1 slot validation failed: {0}")]
    InvalidKvb1(#[from] ProtoTensorError),
    #[error("OS I/O error during {op} on {path}: {source}")]
    OsIo {
        op: &'static str,
        path: String,
        #[source]
        source: io::Error,
    },
}

/// Fixed KV-cache shared-memory slab size classes (`C-02`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvSlabClass {
    /// Max payload 64 KiB, stride 68 KiB (`69,632` B).
    Kv64KB = 0,
    /// Max payload 256 KiB, stride 260 KiB (`266,240` B).
    Kv256KB = 1,
    /// Max payload 2 MiB, stride 2,052 KiB (`2,101,248` B).
    Kv2MB = 2,
}

impl KvSlabClass {
    pub const ALL: [Self; 3] = [Self::Kv64KB, Self::Kv256KB, Self::Kv2MB];

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn arena_id(self) -> u16 {
        self as u16
    }

    #[inline(always)]
    pub const fn max_payload(self) -> u32 {
        match self {
            Self::Kv64KB => 65_536,
            Self::Kv256KB => 262_144,
            Self::Kv2MB => 2_097_152,
        }
    }

    #[inline(always)]
    pub const fn slot_stride(self) -> u64 {
        match self {
            Self::Kv64KB => 69_632,
            Self::Kv256KB => 266_240,
            Self::Kv2MB => 2_101_248,
        }
    }
}

impl TryFrom<u8> for KvSlabClass {
    type Error = KvArenaError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Kv64KB),
            1 => Ok(Self::Kv256KB),
            2 => Ok(Self::Kv2MB),
            other => Err(KvArenaError::UnsupportedClass(other)),
        }
    }
}

/// Single-charge residency/allocation state of a physical `RamSlot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotAllocationState {
    Free,
    Writing,
    PublishedRam,
    Quarantined,
}

/// Composite unique identity of a physical shared-memory slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RamSlotRef {
    pub boot_epoch_id: u64,
    pub arena_id: u16,
    pub slot_index: u32,
}

/// Metadata tracking one 4 KiB-header + payload slot inside a [`ShmArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamSlot {
    pub slot_ref: RamSlotRef,
    pub arena_key: (u64, u16),
    pub slot_index: u32,
    pub byte_offset: u64,
    pub generation: u64,
    pub allocation_state: SlotAllocationState,
}

/// Serializable arena descriptor advertised in `KVHELLO` replies (`C-03`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaDescriptor {
    pub arena_id: u16,
    pub size_class: KvSlabClass,
    pub shm_path: PathBuf,
    pub inode_number: u64,
    pub total_arena_bytes: u64,
    pub slots_base_offset: u64,
    pub slot_stride: u64,
    pub slot_count: u32,
    pub header_bytes: u16,
    pub payload_offset: u64,
    pub reserve_slots: u32,
}

/// Boot-time arena provisioning inputs passed to [`KvShmArenaManager`].
#[derive(Debug, Clone)]
pub struct KvShmArenaConfig {
    pub instance_id: String,
    pub shm_dir: PathBuf,
    pub ram_max_mb: usize,
    pub class_weights: [u32; 3],
    pub high_watermark: u8,
    pub low_watermark: u8,
    pub promotion_reserve_pct: u8,
    pub nvme_active: bool,
}

/// Reserve-aware single-charge slot allocator for one enabled [`ShmArena`].
pub struct ClassSlotAllocator {
    slab_class: KvSlabClass,
    slots: Vec<RamSlot>,
    free_list: Vec<u32>,
    reserve_slots: u32,
    configured_reserve_slots: u32,
}

impl ClassSlotAllocator {
    fn new(
        boot_epoch_id: u64,
        arena_id: u16,
        slab_class: KvSlabClass,
        slot_count: u32,
        reserve_slots: u32,
        configured_reserve_slots: u32,
    ) -> Self {
        let stride = slab_class.slot_stride();
        let mut slots = Vec::with_capacity(slot_count as usize);
        let mut free_list = Vec::with_capacity(slot_count as usize);
        for idx in 0..slot_count {
            slots.push(RamSlot {
                slot_ref: RamSlotRef {
                    boot_epoch_id,
                    arena_id,
                    slot_index: idx,
                },
                arena_key: (boot_epoch_id, arena_id),
                slot_index: idx,
                byte_offset: ARENA_SUPERBLOCK_BYTES + u64::from(idx) * stride,
                generation: 0,
                allocation_state: SlotAllocationState::Free,
            });
        }
        // Push in reverse so slot 0 is allocated first (deterministic ordering).
        for idx in (0..slot_count).rev() {
            free_list.push(idx);
        }
        Self {
            slab_class,
            slots,
            free_list,
            reserve_slots,
            configured_reserve_slots,
        }
    }

    #[inline]
    pub fn free_slots(&self) -> u32 {
        self.free_list.len() as u32
    }

    #[inline]
    pub fn used_slots(&self) -> u32 {
        self.slot_count().saturating_sub(self.free_slots())
    }

    #[inline]
    pub fn reserve_slots(&self) -> u32 {
        self.reserve_slots
    }

    #[inline]
    pub fn configured_reserve_slots(&self) -> u32 {
        self.configured_reserve_slots
    }

    /// Updates effective `reserve_slots` (`configured_reserve_slots` when NVMe is active, `0` when degraded/disabled).
    #[inline]
    pub fn set_nvme_active(&mut self, active: bool) {
        self.reserve_slots = if active {
            self.configured_reserve_slots
        } else {
            0
        };
    }

    /// Returns currently free slots inside this class's promotion reserve (`min(free_slots, reserve_slots)`, §3.8).
    #[inline]
    pub fn promotion_reserve_free_slots(&self) -> u32 {
        self.free_slots().min(self.reserve_slots)
    }

    #[inline]
    pub fn slot_count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Returns free slots available to non-reserve `KVALLOC` callers.
    #[inline]
    pub fn kvalloc_available_slots(&self) -> u32 {
        self.free_slots().saturating_sub(self.reserve_slots)
    }

    /// Returns a snapshot of slot metadata if `slot_index` is in bounds.
    #[inline]
    pub fn slot(&self, slot_index: u32) -> Option<&RamSlot> {
        self.slots.get(slot_index as usize)
    }

    /// Atomically allocates `count` slots for `KVALLOC` strictly respecting
    /// `free_slots - count >= reserve_slots` (`C-02`, `BR3.1`).
    pub fn alloc_for_kvalloc(&mut self, count: usize) -> Result<Vec<(u32, u64)>, KvArenaError> {
        let free = self.free_slots() as usize;
        let reserve = self.reserve_slots as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        if free < count || (free - count) < reserve {
            return Err(KvArenaError::RamExhausted {
                class: self.slab_class,
                requested: count,
                free: self.free_slots(),
                reserve: self.reserve_slots,
            });
        }

        let mut allocated = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(idx) = self.free_list.pop() else {
                // Defensive rollback (unreachable given the upfront check above).
                for (prev_idx, _) in allocated.drain(..) {
                    if let Some(s) = self.slots.get_mut(prev_idx as usize) {
                        s.allocation_state = SlotAllocationState::Free;
                        self.free_list.push(prev_idx);
                    }
                }
                return Err(KvArenaError::RamExhausted {
                    class: self.slab_class,
                    requested: count,
                    free: self.free_slots(),
                    reserve: self.reserve_slots,
                });
            };
            let slot = &mut self.slots[idx as usize];
            slot.generation = slot.generation.saturating_add(1).max(1);
            slot.allocation_state = SlotAllocationState::Writing;
            allocated.push((idx, slot.generation));
        }
        Ok(allocated)
    }

    /// Allocates 1 slot for Tier-3 promotion down to `free_slots >= 1` (`C-02`).
    pub fn alloc_for_promotion(&mut self) -> Result<(u32, u64), KvArenaError> {
        let Some(idx) = self.free_list.pop() else {
            return Err(KvArenaError::RamExhausted {
                class: self.slab_class,
                requested: 1,
                free: 0,
                reserve: self.reserve_slots,
            });
        };
        let slot = &mut self.slots[idx as usize];
        slot.generation = slot.generation.saturating_add(1).max(1);
        slot.allocation_state = SlotAllocationState::Writing;
        Ok((idx, slot.generation))
    }

    /// Transitions a slot's `allocation_state`, checking `expected`.
    pub fn transition_state(
        &mut self,
        slot_index: u32,
        expected: SlotAllocationState,
        next: SlotAllocationState,
    ) -> Result<(), KvArenaError> {
        let arena_id = self.slab_class.arena_id();
        let slot =
            self.slots
                .get_mut(slot_index as usize)
                .ok_or(KvArenaError::InvalidSlotIndex {
                    arena_id,
                    slot_index,
                })?;
        if slot.allocation_state != expected {
            return Err(KvArenaError::InvalidSlotTransition {
                slot_index,
                expected,
                actual: slot.allocation_state,
            });
        }
        slot.allocation_state = next;
        Ok(())
    }

    /// Marks a slot as `Quarantined` (from `Writing` or `PublishedRam`).
    pub fn mark_quarantined(&mut self, slot_index: u32) -> Result<(), KvArenaError> {
        let arena_id = self.slab_class.arena_id();
        let slot =
            self.slots
                .get_mut(slot_index as usize)
                .ok_or(KvArenaError::InvalidSlotIndex {
                    arena_id,
                    slot_index,
                })?;
        if slot.allocation_state == SlotAllocationState::Free {
            return Err(KvArenaError::InvalidSlotTransition {
                slot_index,
                expected: SlotAllocationState::Writing,
                actual: SlotAllocationState::Free,
            });
        }
        slot.allocation_state = SlotAllocationState::Quarantined;
        Ok(())
    }

    /// Returns a non-published slot to `Free` (idempotent if already `Free`).
    pub fn free_slot(&mut self, slot_index: u32) -> Result<bool, KvArenaError> {
        let arena_id = self.slab_class.arena_id();
        let slot =
            self.slots
                .get_mut(slot_index as usize)
                .ok_or(KvArenaError::InvalidSlotIndex {
                    arena_id,
                    slot_index,
                })?;
        match slot.allocation_state {
            SlotAllocationState::Free => Ok(false),
            SlotAllocationState::PublishedRam => {
                Err(KvArenaError::CannotFreePublishedSlot { slot_index })
            }
            SlotAllocationState::Writing | SlotAllocationState::Quarantined => {
                slot.allocation_state = SlotAllocationState::Free;
                self.free_list.push(slot_index);
                Ok(true)
            }
        }
    }

    /// Transitions a superseded `PublishedRam` slot directly to `Free` once its last hold drops.
    pub fn free_retired_published_slot(&mut self, slot_index: u32) -> Result<bool, KvArenaError> {
        let arena_id = self.slab_class.arena_id();
        let slot =
            self.slots
                .get_mut(slot_index as usize)
                .ok_or(KvArenaError::InvalidSlotIndex {
                    arena_id,
                    slot_index,
                })?;
        if slot.allocation_state == SlotAllocationState::Free {
            return Ok(false);
        }
        slot.allocation_state = SlotAllocationState::Free;
        self.free_list.push(slot_index);
        Ok(true)
    }
}

/// One per-boot unique-inode 4 KiB-aligned `/dev/shm` arena for a single [`KvSlabClass`].
pub struct ShmArena {
    pub arena_key: (u64, u16),
    pub instance_id: String,
    pub boot_epoch_id: u64,
    pub arena_id: u16,
    pub slab_class: KvSlabClass,
    pub file_path: PathBuf,
    pub inode_number: u64,
    pub slots_base_offset: u64,
    pub slot_stride: u64,
    pub slot_count: u32,
    pub total_arena_bytes: u64,
    pub allocator: Mutex<ClassSlotAllocator>,
    base_ptr: *mut u8,
    mapped_len: usize,
    fd: RawFd,
}

// SAFETY: `ShmArena` owns a process-wide `MAP_SHARED` virtual memory mapping whose
// lifetime spans the arena's existence. Mutable slot accesses are serialized via
// `ClassSlotAllocator` / lease ownership, and server reads copy via `ptr::copy_nonoverlapping`.
unsafe impl Send for ShmArena {}
unsafe impl Sync for ShmArena {}

impl ShmArena {
    /// Returns the live effective `reserve_slots` (`0` when NVMe is inactive/degraded).
    #[inline]
    pub fn reserve_slots(&self) -> u32 {
        self.allocator.lock().reserve_slots()
    }

    /// Returns the wire descriptor advertised in `KVHELLO`.
    pub fn descriptor(&self) -> ArenaDescriptor {
        let reserve_slots = self.reserve_slots();
        ArenaDescriptor {
            arena_id: self.arena_id,
            size_class: self.slab_class,
            shm_path: self.file_path.clone(),
            inode_number: self.inode_number,
            total_arena_bytes: self.total_arena_bytes,
            slots_base_offset: self.slots_base_offset,
            slot_stride: self.slot_stride,
            slot_count: self.slot_count,
            header_bytes: KVB1_HEADER_BYTES as u16,
            payload_offset: SLOT_PAYLOAD_OFFSET as u64,
            reserve_slots,
        }
    }

    /// Returns the raw base pointer for `slot_index` after bounds checking.
    pub fn slot_base_ptr(&self, slot_index: u32) -> Result<*mut u8, KvArenaError> {
        if slot_index >= self.slot_count {
            return Err(KvArenaError::InvalidSlotIndex {
                arena_id: self.arena_id,
                slot_index,
            });
        }
        let byte_offset =
            (self.slots_base_offset + u64::from(slot_index) * self.slot_stride) as usize;
        let end = byte_offset + self.slot_stride as usize;
        if end > self.mapped_len {
            return Err(KvArenaError::InvalidSlotIndex {
                arena_id: self.arena_id,
                slot_index,
            });
        }
        // SAFETY: `byte_offset + slot_stride <= self.mapped_len` within the live mmap.
        Ok(unsafe { self.base_ptr.add(byte_offset) })
    }

    /// Reads and validates a `Kvb1Header` and full IEEE CRC32 from `slot_index` using
    /// private stack-chunk copies (never forming `&[u8]` over cross-process `MAP_SHARED`).
    ///
    /// # Safety
    /// The caller must hold the slot against reuse and prevent writes to it for
    /// the entire verification, including writes through another process's mapping.
    pub unsafe fn verify_slot_kvb1(
        &self,
        slot_index: u32,
        expected_generation: u64,
    ) -> Result<Kvb1Header, KvArenaError> {
        let ptr = self.slot_base_ptr(slot_index)?;
        // SAFETY: `slot_base_ptr` verified that `[ptr, ptr + slot_stride)` lies inside
        // `self.base_ptr..self.base_ptr + self.mapped_len`, and `SLOT_PAYLOAD_OFFSET + max_payload == slot_stride`.
        let hdr = unsafe {
            Kvb1Header::verify_raw_slot_and_decode(
                ptr.cast_const(),
                SLOT_PAYLOAD_OFFSET,
                self.slab_class.max_payload(),
                self.boot_epoch_id,
                expected_generation,
            )
        }?;
        Ok(hdr)
    }

    /// Writes a header and payload directly into `slot_index`.
    ///
    /// # Safety
    /// The caller must own exclusive access to the destination slot, including
    /// excluding other processes' readers and writers. The payload must not alias it.
    pub unsafe fn write_slot_frame(
        &self,
        slot_index: u32,
        header: &Kvb1Header,
        payload: &[u8],
    ) -> Result<(), KvArenaError> {
        if payload.len() > self.slab_class.max_payload() as usize {
            return Err(KvArenaError::InvalidKvb1(
                ProtoTensorError::PayloadExceedsClassMax {
                    payload_bytes: u32::try_from(payload.len()).unwrap_or(u32::MAX),
                    max_payload: self.slab_class.max_payload(),
                },
            ));
        }
        let ptr = self.slot_base_ptr(slot_index)?;
        let hdr_bytes = header.encode();
        // SAFETY: `slot_base_ptr` verified `[ptr, ptr + slot_stride)` is mapped RW,
        // `hdr_bytes.len() == 128 <= 4096`, and `SLOT_PAYLOAD_OFFSET + payload.len() <= slot_stride`.
        unsafe {
            std::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), ptr, KVB1_HEADER_BYTES);
            std::ptr::copy_nonoverlapping(
                payload.as_ptr(),
                ptr.add(SLOT_PAYLOAD_OFFSET),
                payload.len(),
            );
        }
        Ok(())
    }
}

impl Drop for ShmArena {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() && self.mapped_len > 0 {
            // SAFETY: `base_ptr` and `mapped_len` were produced by `libc::mmap` in `create_arena_file`.
            unsafe {
                libc::munmap(self.base_ptr.cast(), self.mapped_len);
            }
            self.base_ptr = std::ptr::null_mut();
        }
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an owned file descriptor opened by `create_arena_file`.
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
        // Unlink pathname on clean drop; any already-mapped client retains the inode safely.
        let _ = std::fs::remove_file(&self.file_path);
    }
}

/// Manages all enabled `/dev/shm` KV-cache arenas and the exclusive `.server.lock` for one daemon boot.
pub struct KvShmArenaManager {
    instance_id: String,
    boot_epoch_id: u64,
    arena_dir: PathBuf,
    _lock_fd: OwnedFd,
    arenas: [Option<ShmArena>; 3],
}

// SAFETY: The lock descriptor is owned by the manager; arena access is synchronized via `ShmArena`.
unsafe impl Send for KvShmArenaManager {}
unsafe impl Sync for KvShmArenaManager {}

impl KvShmArenaManager {
    /// Provisions enabled per-class `/dev/shm` arenas using the host `statvfs` capacity probe.
    pub fn create(cfg: KvShmArenaConfig) -> Result<Self, KvArenaError> {
        Self::create_with_capacity_probe(cfg, probe_statvfs_available_bytes)
    }

    /// Provisions enabled per-class `/dev/shm` arenas with an injectable capacity probe
    /// for deterministic fault-injection testing.
    pub fn create_with_capacity_probe<F>(
        cfg: KvShmArenaConfig,
        capacity_probe: F,
    ) -> Result<Self, KvArenaError>
    where
        F: Fn(&Path) -> io::Result<u64>,
    {
        validate_instance_id(&cfg.instance_id)?;
        if cfg.ram_max_mb == 0 {
            return Err(KvArenaError::InvalidConfig(
                "kv-ram-max-mb must be >= 1".into(),
            ));
        }
        if cfg.low_watermark == 0
            || cfg.high_watermark > 100
            || cfg.low_watermark >= cfg.high_watermark
        {
            return Err(KvArenaError::InvalidConfig(format!(
                "invalid watermarks: low={} high={} (require 0 < low < high <= 100)",
                cfg.low_watermark, cfg.high_watermark
            )));
        }
        if cfg.promotion_reserve_pct > 50 {
            return Err(KvArenaError::InvalidConfig(format!(
                "kv-ram-promotion-reserve-pct {} exceeds 50",
                cfg.promotion_reserve_pct
            )));
        }

        let weight_sum: u64 = cfg.class_weights.iter().map(|&w| u64::from(w)).sum();
        if weight_sum == 0 {
            return Err(KvArenaError::InvalidConfig(
                "kv-ram-class-weights sum must be > 0".into(),
            ));
        }

        let total_ram_bytes: u64 = (cfg.ram_max_mb as u64)
            .checked_mul(1024 * 1024)
            .ok_or_else(|| KvArenaError::InvalidConfig("kv-ram-max-mb overflow".into()))?;

        // 1. Compute per-class budgets, slot counts, reserve slots, and total backing size.
        struct ClassPlan {
            class: KvSlabClass,
            slot_count: u32,
            reserve_slots: u32,
            configured_reserve_slots: u32,
            total_arena_bytes: u64,
        }

        let mut plans: Vec<ClassPlan> = Vec::with_capacity(3);
        let mut sum_arena_bytes: u64 = 0;

        for class in KvSlabClass::ALL {
            let weight = u64::from(cfg.class_weights[class.as_u8() as usize]);
            if weight == 0 {
                continue;
            }
            let class_budget_bytes = ((u128::from(total_ram_bytes) * u128::from(weight))
                / u128::from(weight_sum)) as u64;
            let stride = class.slot_stride();
            let slot_count = (class_budget_bytes.saturating_sub(ARENA_SUPERBLOCK_BYTES) / stride)
                .min(u64::from(u32::MAX)) as u32;
            let raw_reserve = if cfg.promotion_reserve_pct == 0 {
                0
            } else {
                let raw = (u64::from(slot_count) * u64::from(cfg.promotion_reserve_pct)) / 100;
                raw.max(2) as u32
            };
            let reserve_slots = if cfg.nvme_active { raw_reserve } else { 0 };

            let min_slots = 4u32.saturating_add(reserve_slots);
            if slot_count < min_slots {
                return Err(KvArenaError::InvalidConfig(format!(
                    "class {:?} has slot_count={} < 4 + reserve_slots({}) for budget {} bytes",
                    class, slot_count, reserve_slots, class_budget_bytes
                )));
            }
            let configured_reserve_slots = raw_reserve;

            let total_arena_bytes = ARENA_SUPERBLOCK_BYTES
                .checked_add(u64::from(slot_count) * stride)
                .ok_or_else(|| KvArenaError::InvalidConfig("arena byte size overflow".into()))?;
            sum_arena_bytes = sum_arena_bytes
                .checked_add(total_arena_bytes)
                .ok_or_else(|| KvArenaError::InvalidConfig("total arena bytes overflow".into()))?;
            plans.push(ClassPlan {
                class,
                slot_count,
                reserve_slots,
                configured_reserve_slots,
                total_arena_bytes,
            });
        }

        // 2. Create / verify isolated `0700` server-owned subdirectory (O_NOFOLLOW / lstat).
        let euid = current_euid();
        let arena_dir = cfg
            .shm_dir
            .join(format!("kachedb_kv_{euid}_{}", cfg.instance_id));
        ensure_secure_dir_0700(&arena_dir, euid)?;
        let arena_dir = arena_dir
            .canonicalize()
            .map_err(|source| KvArenaError::OsIo {
                op: "canonicalize",
                path: arena_dir.display().to_string(),
                source,
            })?;

        // 3. Acquire exclusive `.server.lock` (`O_NOFOLLOW`, `0600`, `flock(LOCK_EX | LOCK_NB)`).
        let lock_path = arena_dir.join(".server.lock");
        let lock_fd = acquire_server_lock(&lock_path, euid)?;
        // SAFETY: acquire_server_lock transfers ownership of the locked descriptor.
        let lock_fd = unsafe { OwnedFd::from_raw_fd(lock_fd) };

        // 4. Unlink stale `.arena` files belonging to previous dead server PIDs (never ftruncate!).
        cleanup_stale_arenas(&arena_dir);

        // 5. Pre-flight capacity probe: available >= ceil(1.05 * sum(total_arena_bytes)).
        let required_with_headroom = ((u128::from(sum_arena_bytes) * 105).div_ceil(100)) as u64;
        let available = capacity_probe(&cfg.shm_dir).map_err(|source| KvArenaError::OsIo {
            op: "statvfs",
            path: cfg.shm_dir.display().to_string(),
            source,
        })?;
        if available < required_with_headroom {
            return Err(KvArenaError::InsufficientShmSpace {
                dir: cfg.shm_dir.display().to_string(),
                required: required_with_headroom,
                available,
            });
        }

        // 6. Mint fresh strictly-monotonic `boot_epoch_id` and create per-class arenas.
        let boot_epoch_id = mint_boot_epoch_id();
        let mut arenas: [Option<ShmArena>; 3] = [None, None, None];

        for plan in plans {
            let file_name = format!(
                "kachedb_kv_{}_{}_{}.arena",
                cfg.instance_id,
                boot_epoch_id,
                plan.class.as_u8()
            );
            let file_path = arena_dir.join(file_name);
            match create_arena_file(
                &cfg.instance_id,
                boot_epoch_id,
                plan.class,
                &file_path,
                plan.slot_count,
                plan.reserve_slots,
                plan.configured_reserve_slots,
                plan.total_arena_bytes,
                euid,
            ) {
                Ok(arena) => {
                    arenas[plan.class.as_u8() as usize] = Some(arena);
                }
                Err(err) => {
                    // Locals drop created arenas before releasing the instance lock.
                    return Err(err);
                }
            }
        }

        log::info!(
            "KV SHM arenas ready: instance_id={} boot_epoch_id={} dir={} total_bytes={}",
            cfg.instance_id,
            boot_epoch_id,
            arena_dir.display(),
            sum_arena_bytes
        );

        Ok(Self {
            instance_id: cfg.instance_id,
            boot_epoch_id,
            arena_dir,
            _lock_fd: lock_fd,
            arenas,
        })
    }

    #[inline]
    pub fn instance_id(&self) -> &str {
        &self.instance_id
    }

    #[inline]
    pub fn boot_epoch_id(&self) -> u64 {
        self.boot_epoch_id
    }

    #[inline]
    pub fn arena_dir(&self) -> &Path {
        &self.arena_dir
    }

    #[inline]
    pub fn arena(&self, arena_id: u16) -> Option<&ShmArena> {
        self.arenas.get(arena_id as usize).and_then(Option::as_ref)
    }

    #[inline]
    pub fn arena_by_class(&self, class: KvSlabClass) -> Option<&ShmArena> {
        self.arenas[class.as_u8() as usize].as_ref()
    }

    /// Returns wire descriptors for all enabled arenas in ascending `arena_id` order.
    pub fn descriptors(&self) -> Vec<ArenaDescriptor> {
        self.arenas
            .iter()
            .filter_map(|opt| opt.as_ref().map(ShmArena::descriptor))
            .collect()
    }

    /// Verifies that every enabled class arena has `slot_count >= 4 + configured_reserve_slots`
    /// before activating Tier 3 NVMe reserve slots (`§3.5`).
    pub fn validate_nvme_reserve_capacity(&self) -> Result<(), KvArenaError> {
        for arena in self.arenas.iter().flatten() {
            let alloc = arena.allocator.lock();
            let req = 4u32.saturating_add(alloc.configured_reserve_slots());
            if alloc.slot_count() < req {
                return Err(KvArenaError::InvalidConfig(format!(
                    "class {:?} has slot_count={} < 4 + configured_reserve_slots({})",
                    arena.slab_class,
                    alloc.slot_count(),
                    alloc.configured_reserve_slots()
                )));
            }
        }
        Ok(())
    }

    /// Dynamically updates effective `reserve_slots` across all enabled classes when Tier 3 NVMe
    /// activates (`KVADMIN NVME REOPEN`) or degrades (`disabled_degraded` / `runtime_degraded`).
    pub fn set_nvme_active(&self, active: bool) {
        for arena in self.arenas.iter().flatten() {
            let mut alloc = arena.allocator.lock();
            if active && alloc.slot_count() < 4u32.saturating_add(alloc.configured_reserve_slots())
            {
                alloc.set_nvme_active(false);
            } else {
                alloc.set_nvme_active(active);
            }
        }
    }

    /// Returns available free slots in each class's promotion reserve (`min(free_slots, reserve_slots)`, §3.8).
    pub fn per_class_reserve_free_slots(&self) -> [u32; 3] {
        let mut out = [0u32; 3];
        for (idx, opt) in self.arenas.iter().enumerate() {
            if let Some(arena) = opt {
                out[idx] = arena.allocator.lock().promotion_reserve_free_slots();
            }
        }
        out
    }

    /// Returns `(used_slots, slot_count, free_slots, reserve_slots)` per slab class.
    pub fn class_slot_snapshots(&self) -> [(u32, u32, u32, u32); 3] {
        let mut out = [(0u32, 0u32, 0u32, 0u32); 3];
        for (idx, opt) in self.arenas.iter().enumerate() {
            if let Some(arena) = opt {
                let alloc = arena.allocator.lock();
                out[idx] = (
                    alloc.used_slots(),
                    alloc.slot_count(),
                    alloc.free_slots(),
                    alloc.reserve_slots(),
                );
            }
        }
        out
    }

    /// Returns total free slots in the promotion reserve across all enabled classes.
    pub fn total_reserve_free_slots(&self) -> u64 {
        self.arenas
            .iter()
            .filter_map(Option::as_ref)
            .map(|a| u64::from(a.allocator.lock().promotion_reserve_free_slots()))
            .sum()
    }

    /// Verifies a slot's `Kvb1Header` + `32 KiB`-chunked CRC32 without forming `&[u8]`
    /// over shared writable memory.
    ///
    /// # Safety
    /// The caller must hold the slot against reuse and concurrent writes for the
    /// entire verification. See [`ShmArena::verify_slot_kvb1`].
    pub unsafe fn verify_slot_kvb1(
        &self,
        arena_id: u16,
        slot_index: u32,
        expected_generation: u64,
    ) -> Result<Kvb1Header, KvArenaError> {
        let arena = self
            .arena(arena_id)
            .ok_or(KvArenaError::ArenaNotEnabled(arena_id))?;
        // SAFETY: the caller provides the slot access guarantee.
        unsafe { arena.verify_slot_kvb1(slot_index, expected_generation) }
    }
}

impl Drop for KvShmArenaManager {
    fn drop(&mut self) {
        // Drop arenas first while still holding `.server.lock`.
        for slot in &mut self.arenas {
            *slot = None;
        }
        // The owned descriptor releases the lock after the arenas are unlinked.
    }
}

fn validate_instance_id(instance_id: &str) -> Result<(), KvArenaError> {
    if instance_id.is_empty()
        || instance_id.len() > 128
        || instance_id == "."
        || instance_id == ".."
        || !instance_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(KvArenaError::InvalidConfig(format!(
            "invalid instance_id '{instance_id}'"
        )));
    }
    Ok(())
}

fn current_euid() -> u32 {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() }
}

fn mint_boot_epoch_id() -> u64 {
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let candidate = now_ns.max(1);
    let mut prev = LAST_BOOT_EPOCH.load(Ordering::Relaxed);
    loop {
        let next = if candidate > prev {
            candidate
        } else {
            prev.saturating_add(1)
        };
        match LAST_BOOT_EPOCH.compare_exchange_weak(prev, next, Ordering::SeqCst, Ordering::Relaxed)
        {
            Ok(_) => return next,
            Err(observed) => prev = observed,
        }
    }
}

fn path_to_cstring(path: &Path) -> Result<CString, KvArenaError> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        KvArenaError::InvalidConfig(format!("path contains NUL byte: {}", path.display()))
    })
}

/// Default host `statvfs` capacity probe returning available unprivileged bytes.
pub fn probe_statvfs_available_bytes(dir: &Path) -> io::Result<u64> {
    let c_path = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    // SAFETY: `libc::statvfs` is a plain C struct where an all-zero bit pattern is valid prior to syscall initialization.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c_path` is a valid NUL-terminated path and `st` is valid writable memory.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let frsize = if st.f_frsize > 0 {
        st.f_frsize as u64
    } else {
        st.f_bsize as u64
    };
    Ok((st.f_bavail as u64).saturating_mul(frsize))
}

fn ensure_secure_dir_0700(dir: &Path, expected_uid: u32) -> Result<(), KvArenaError> {
    let c_dir = path_to_cstring(dir)?;
    // SAFETY: `c_dir` is a valid NUL-terminated path; `mkdir` fails harmlessly with EEXIST if present.
    let rc = unsafe { libc::mkdir(c_dir.as_ptr(), 0o700) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::AlreadyExists {
            return Err(KvArenaError::OsIo {
                op: "mkdir",
                path: dir.display().to_string(),
                source: err,
            });
        }
    }

    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `lstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `lstat` inspects the directory entry itself without following symlinks.
    if unsafe { libc::lstat(c_dir.as_ptr(), &mut st) } != 0 {
        return Err(KvArenaError::OsIo {
            op: "lstat",
            path: dir.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }

    let file_type = st.st_mode & libc::S_IFMT;
    if file_type != libc::S_IFDIR {
        return Err(KvArenaError::UnsafePermissions {
            path: dir.display().to_string(),
            reason: "target is not a real directory (symlink or non-directory rejected)".into(),
        });
    }
    if st.st_uid != expected_uid {
        return Err(KvArenaError::UnsafePermissions {
            path: dir.display().to_string(),
            reason: format!(
                "owner UID {} does not match server EUID {}",
                st.st_uid, expected_uid
            ),
        });
    }
    let perms = st.st_mode & 0o777;
    if perms != 0o700 {
        // Attempt to tighten if newly created under permissive umask; re-verify.
        // SAFETY: `c_dir` was verified via `lstat` as a directory owned by `expected_uid`.
        if unsafe { libc::chmod(c_dir.as_ptr(), 0o700) } != 0 {
            return Err(KvArenaError::UnsafePermissions {
                path: dir.display().to_string(),
                reason: format!("mode {:o} != 0700 and chmod failed", perms),
            });
        }
        // Re-verify mode after chmod.
        // SAFETY: `c_dir` is a valid path and `st` is writable.
        if unsafe { libc::lstat(c_dir.as_ptr(), &mut st) } != 0
            || (st.st_mode & libc::S_IFMT) != libc::S_IFDIR
            || (st.st_mode & 0o777) != 0o700
        {
            return Err(KvArenaError::UnsafePermissions {
                path: dir.display().to_string(),
                reason: "failed to verify mode 0700 after chmod".into(),
            });
        }
    }
    Ok(())
}

fn acquire_server_lock(lock_path: &Path, expected_uid: u32) -> Result<RawFd, KvArenaError> {
    let c_path = path_to_cstring(lock_path)?;
    let flags = libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    // SAFETY: `c_path` is a valid NUL-terminated path and mode is passed for `O_CREAT`.
    let fd = unsafe { libc::open(c_path.as_ptr(), flags, 0o600 as libc::c_uint) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ELOOP) {
            return Err(KvArenaError::UnsafePermissions {
                path: lock_path.display().to_string(),
                reason: "symlink refused for .server.lock".into(),
            });
        }
        return Err(KvArenaError::OsIo {
            op: "open(.server.lock)",
            path: lock_path.display().to_string(),
            source: err,
        });
    }

    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is an open file descriptor and `st` is writable.
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on error before returning.
        unsafe { libc::close(fd) };
        return Err(KvArenaError::OsIo {
            op: "fstat(.server.lock)",
            path: lock_path.display().to_string(),
            source: err,
        });
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG || st.st_uid != expected_uid {
        // SAFETY: `fd` is owned and closed on error.
        unsafe { libc::close(fd) };
        return Err(KvArenaError::UnsafePermissions {
            path: lock_path.display().to_string(),
            reason: ".server.lock must be a regular file owned by server EUID".into(),
        });
    }

    // SAFETY: `fd` is open; non-blocking exclusive flock guarantees single live instance.
    if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on flock failure.
        unsafe { libc::close(fd) };
        if err.kind() == io::ErrorKind::WouldBlock {
            return Err(KvArenaError::InstanceLocked(
                lock_path.display().to_string(),
            ));
        }
        return Err(KvArenaError::OsIo {
            op: "flock(.server.lock)",
            path: lock_path.display().to_string(),
            source: err,
        });
    }

    // Record owning PID in `.server.lock` for operational diagnostics.
    let pid_bytes = format!("{}\n", std::process::id()).into_bytes();
    // SAFETY: `fd` is locked exclusively and writable.
    unsafe {
        libc::ftruncate(fd, 0);
        libc::lseek(fd, 0, libc::SEEK_SET);
        libc::write(fd, pid_bytes.as_ptr().cast(), pid_bytes.len());
        libc::fchmod(fd, 0o600);
    }

    Ok(fd)
}

fn cleanup_stale_arenas(arena_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(arena_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("arena") {
            // Unlink only — never open or ftruncate existing arena inodes (`BR1.2`).
            if let Err(err) = std::fs::remove_file(&path) {
                log::warn!("Failed to unlink stale KV arena {}: {err}", path.display());
            } else {
                log::info!(
                    "Unlinked stale KV arena from dead server: {}",
                    path.display()
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_arena_file(
    instance_id: &str,
    boot_epoch_id: u64,
    slab_class: KvSlabClass,
    file_path: &Path,
    slot_count: u32,
    reserve_slots: u32,
    configured_reserve_slots: u32,
    total_arena_bytes: u64,
    expected_uid: u32,
) -> Result<ShmArena, KvArenaError> {
    let c_path = path_to_cstring(file_path)?;
    let flags = libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    // SAFETY: `O_CREAT | O_EXCL | O_NOFOLLOW` guarantees a brand-new inode (never opens or truncates an existing inode).
    let fd = unsafe { libc::open(c_path.as_ptr(), flags, 0o600 as libc::c_uint) };
    if fd < 0 {
        return Err(KvArenaError::OsIo {
            op: "open(O_CREAT|O_EXCL)",
            path: file_path.display().to_string(),
            source: io::Error::last_os_error(),
        });
    }

    // Explicitly tighten permissions to 0600 regardless of process umask.
    // SAFETY: `fd` is freshly created above.
    if unsafe { libc::fchmod(fd, 0o600) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on `fchmod` failure.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        return Err(KvArenaError::OsIo {
            op: "fchmod(0600)",
            path: file_path.display().to_string(),
            source: err,
        });
    }

    // Pre-allocate backing pages before serving requests (`BR1.1`).
    if let Err(err) = preallocate_arena_fd(fd, total_arena_bytes) {
        // SAFETY: `fd` is owned by this function and closed once on preallocation failure.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        return Err(KvArenaError::OsIo {
            op: "preallocate",
            path: file_path.display().to_string(),
            source: err,
        });
    }

    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is open and `st` is writable.
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on `fstat` failure.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        return Err(KvArenaError::OsIo {
            op: "fstat(arena)",
            path: file_path.display().to_string(),
            source: err,
        });
    }
    if st.st_uid != expected_uid {
        // SAFETY: `fd` is owned by this function and closed once on UID mismatch.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        return Err(KvArenaError::UnsafePermissions {
            path: file_path.display().to_string(),
            reason: "arena inode UID mismatch".into(),
        });
    }

    let mapped_len = usize::try_from(total_arena_bytes).map_err(|_| {
        // SAFETY: `fd` is owned by this function and closed once on size overflow.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        KvArenaError::InvalidConfig("arena exceeds usize address space".into())
    })?;

    // SAFETY: `fd` is backed by `total_arena_bytes` bytes; mapping RW MAP_SHARED.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            mapped_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on `mmap` failure.
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(file_path);
        return Err(KvArenaError::OsIo {
            op: "mmap",
            path: file_path.display().to_string(),
            source: err,
        });
    }

    let base_ptr = ptr.cast::<u8>();

    // On non-Linux (macOS), fault in every 4 KiB page so backing storage is committed upfront.
    #[cfg(not(target_os = "linux"))]
    {
        let mut off = 0usize;
        while off < mapped_len {
            // SAFETY: `off < mapped_len` within the newly created RW mapping.
            unsafe {
                std::ptr::write_volatile(base_ptr.add(off), 0u8);
            }
            off += 4096;
        }
    }

    // Write the 4 KiB superblock metadata header at offset `0..64`.
    let mut sb = [0u8; 64];
    sb[0..8].copy_from_slice(&ARENA_SUPERBLOCK_MAGIC);
    sb[8..12].copy_from_slice(&1u32.to_le_bytes()); // superblock version 1
    sb[12..14].copy_from_slice(&slab_class.arena_id().to_le_bytes());
    sb[14] = slab_class.as_u8();
    sb[16..24].copy_from_slice(&boot_epoch_id.to_le_bytes());
    sb[24..32].copy_from_slice(&ARENA_SUPERBLOCK_BYTES.to_le_bytes());
    sb[32..40].copy_from_slice(&slab_class.slot_stride().to_le_bytes());
    sb[40..44].copy_from_slice(&slot_count.to_le_bytes());
    sb[44..48].copy_from_slice(&reserve_slots.to_le_bytes());
    sb[48..56].copy_from_slice(&total_arena_bytes.to_le_bytes());
    // SAFETY: `mapped_len >= 4096 >= 64` and `base_ptr` is uniquely owned before publishing.
    unsafe {
        std::ptr::copy_nonoverlapping(sb.as_ptr(), base_ptr, sb.len());
    }

    let arena_id = slab_class.arena_id();
    let allocator = ClassSlotAllocator::new(
        boot_epoch_id,
        arena_id,
        slab_class,
        slot_count,
        reserve_slots,
        configured_reserve_slots,
    );

    Ok(ShmArena {
        arena_key: (boot_epoch_id, arena_id),
        instance_id: instance_id.to_string(),
        boot_epoch_id,
        arena_id,
        slab_class,
        file_path: file_path.to_path_buf(),
        inode_number: st.st_ino as u64,
        slots_base_offset: ARENA_SUPERBLOCK_BYTES,
        slot_stride: slab_class.slot_stride(),
        slot_count,
        total_arena_bytes,
        allocator: Mutex::new(allocator),
        base_ptr,
        mapped_len,
        fd,
    })
}

fn preallocate_arena_fd(fd: RawFd, total_bytes: u64) -> io::Result<()> {
    let len = libc::off_t::try_from(total_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "arena size exceeds off_t"))?;
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `fd` is a freshly created regular file descriptor (`O_CREAT | O_EXCL`).
        let rc = unsafe { libc::posix_fallocate(fd, 0, len) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: `fd` is a brand-new inode created via `O_CREAT | O_EXCL` (never an existing inode).
        if unsafe { libc::ftruncate(fd, len) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kachedb_proto_tensor::{KvLayout, KvTensorDType};
    use std::os::unix::fs::symlink;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempShmRoot(PathBuf);

    impl TempShmRoot {
        fn new(tag: &str) -> Self {
            let n = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "kdb_u1_shm_{}_{}_{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp shm root");
            Self(dir)
        }
    }

    impl Drop for TempShmRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn base_cfg(shm_dir: &Path, instance_id: &str) -> KvShmArenaConfig {
        KvShmArenaConfig {
            instance_id: instance_id.to_string(),
            shm_dir: shm_dir.to_path_buf(),
            ram_max_mb: 20,
            class_weights: [25, 25, 50],
            high_watermark: 80,
            low_watermark: 65,
            promotion_reserve_pct: 10,
            nvme_active: false,
        }
    }

    #[test]
    fn creates_per_class_arenas_with_superblock_and_0600_perms() {
        let root = TempShmRoot::new("create");
        let mgr = KvShmArenaManager::create(base_cfg(&root.0, "inst0")).expect("create arenas");
        let descs = mgr.descriptors();
        assert_eq!(descs.len(), 3);
        for d in &descs {
            assert_eq!(d.slots_base_offset, 4096);
            assert_eq!(d.header_bytes, 128);
            assert_eq!(d.payload_offset, 4096);
            assert_eq!(
                d.total_arena_bytes,
                4096 + u64::from(d.slot_count) * d.slot_stride
            );
            assert!(d.slot_count >= 4);
            let meta = std::fs::metadata(&d.shm_path).expect("arena file exists");
            assert_eq!(meta.len(), d.total_arena_bytes);
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn rejects_slot_count_below_four_plus_reserve() {
        let root = TempShmRoot::new("small");
        let mut cfg = base_cfg(&root.0, "small");
        cfg.ram_max_mb = 4; // 4 MiB for 2MB class -> only 1 slot (< 4)
        cfg.class_weights = [0, 0, 100];
        let err = KvShmArenaManager::create(cfg).err().expect("must reject");
        assert!(matches!(err, KvArenaError::InvalidConfig(_)));
    }

    #[test]
    fn fails_fast_when_statvfs_below_105_percent() {
        let root = TempShmRoot::new("statvfs");
        let cfg = base_cfg(&root.0, "cap");
        let err = KvShmArenaManager::create_with_capacity_probe(cfg, |_| Ok(1024))
            .err()
            .expect("must fail fast on low space");
        assert!(matches!(err, KvArenaError::InsufficientShmSpace { .. }));
    }

    #[test]
    fn rejects_symlinked_arena_subdir_and_server_lock_collision() {
        let root = TempShmRoot::new("symlink");
        let euid = current_euid();
        let arena_dir = root.0.join(format!("kachedb_kv_{euid}_sym"));
        let target = root.0.join("real_target");
        std::fs::create_dir_all(&target).unwrap();
        symlink(&target, &arena_dir).unwrap();

        let err = KvShmArenaManager::create(base_cfg(&root.0, "sym"))
            .err()
            .expect("symlink must be rejected");
        assert!(matches!(err, KvArenaError::UnsafePermissions { .. }));

        // Live server lock prevents duplicate daemon on same instance_id
        let _mgr1 = KvShmArenaManager::create(base_cfg(&root.0, "dup")).expect("first succeeds");
        let err2 = KvShmArenaManager::create(base_cfg(&root.0, "dup"))
            .err()
            .expect("second must fail with InstanceLocked");
        assert!(matches!(err2, KvArenaError::InstanceLocked(_)));
    }

    #[test]
    fn unlinks_stale_arena_files_without_truncating_existing_inode() {
        let root = TempShmRoot::new("stale");
        let euid = current_euid();
        let arena_dir = root.0.join(format!("kachedb_kv_{euid}_stale1"));
        ensure_secure_dir_0700(&arena_dir, euid).unwrap();
        let stale_path = arena_dir.join("kachedb_kv_stale1_12345_0.arena");
        std::fs::write(&stale_path, vec![0xABu8; 8192]).unwrap();
        // Keep an open FD to prove the existing inode is NEVER truncated when unlinked.
        let open_stale = std::fs::File::open(&stale_path).unwrap();

        let _mgr =
            KvShmArenaManager::create_with_capacity_probe(base_cfg(&root.0, "stale1"), |_| {
                // Model a mount that has enough capacity only after stale names are removed.
                Ok(if stale_path.exists() {
                    0
                } else {
                    24 * 1024 * 1024
                })
            })
            .expect("restart with reclaimed capacity");
        assert!(
            !stale_path.exists(),
            "stale arena filename should be unlinked"
        );
        assert_eq!(
            open_stale.metadata().unwrap().len(),
            8192,
            "existing inode size must remain intact (never ftruncated)"
        );
    }

    #[test]
    fn monotonic_generation_and_reserve_aware_kvalloc_vs_promotion() {
        let root = TempShmRoot::new("reserve");
        let mut cfg = base_cfg(&root.0, "res");
        cfg.ram_max_mb = 1; // 1 MiB for Kv64KB => 15 slots
        cfg.class_weights = [100, 0, 0];
        cfg.nvme_active = true;
        cfg.promotion_reserve_pct = 20; // floor(15 * 20 / 100) = 3 reserve slots

        let mgr = KvShmArenaManager::create(cfg).expect("create");
        let arena = mgr.arena_by_class(KvSlabClass::Kv64KB).expect("64KB arena");
        assert_eq!(arena.slot_count, 15);
        assert_eq!(arena.reserve_slots(), 3);

        let mut alloc = arena.allocator.lock();
        // Requesting 13 leaves 2 < 3 reserve -> must reject atomically
        assert!(matches!(
            alloc.alloc_for_kvalloc(13),
            Err(KvArenaError::RamExhausted { .. })
        ));
        assert_eq!(alloc.free_slots(), 15);

        // Requesting 12 leaves exactly 3 == reserve -> succeeds!
        let batch = alloc.alloc_for_kvalloc(12).expect("12 slots succeed");
        assert_eq!(batch.len(), 12);
        assert_eq!(alloc.free_slots(), 3);
        assert_eq!(alloc.kvalloc_available_slots(), 0);

        // Another KVALLOC(1) must fail while promotion succeeds down to 1!
        assert!(matches!(
            alloc.alloc_for_kvalloc(1),
            Err(KvArenaError::RamExhausted { .. })
        ));
        let (promo_idx, promo_gen) = alloc.alloc_for_promotion().expect("promotion uses reserve");
        assert_eq!(promo_gen, 1);
        assert_eq!(alloc.free_slots(), 2);

        // Freeing and reallocating increments generation monotonically
        assert!(alloc.free_slot(promo_idx).unwrap());
        let (re_idx, re_gen) = alloc.alloc_for_promotion().expect("re-alloc");
        assert_eq!(re_idx, promo_idx);
        assert_eq!(re_gen, 2);
    }

    #[test]
    fn verifies_kvb1_header_and_crc_from_shared_slot_safely() {
        let root = TempShmRoot::new("kvb1");
        let mut cfg = base_cfg(&root.0, "kvb1");
        cfg.ram_max_mb = 1;
        cfg.class_weights = [100, 0, 0];
        let mgr = KvShmArenaManager::create(cfg).expect("create");
        let arena = mgr.arena_by_class(KvSlabClass::Kv64KB).expect("arena");
        let (slot_idx, slot_gen) = arena.allocator.lock().alloc_for_kvalloc(1).unwrap()[0];

        let payload = vec![0x3Cu8; 16];
        let hdr = Kvb1Header::new_with_payload(
            [0x22u8; 32],
            KvTensorDType::FP16,
            KvLayout::VllmV1,
            0,
            1,
            0,
            1,
            2,
            1,
            2,
            mgr.boot_epoch_id(),
            slot_gen,
            &payload,
        )
        .unwrap();
        // SAFETY: The test alone owns and accesses this allocated slot.
        unsafe {
            arena.write_slot_frame(slot_idx, &hdr, &payload).unwrap();
            let verified = mgr
                .verify_slot_kvb1(arena.arena_id, slot_idx, slot_gen)
                .expect("slot verifies");
            assert_eq!(verified, hdr);
            assert!(
                mgr.verify_slot_kvb1(arena.arena_id, slot_idx, slot_gen + 1)
                    .is_err()
            );
        }
    }

    #[test]
    fn rejects_invalid_watermarks_and_zero_weights() {
        let root = TempShmRoot::new("badcfg");
        let mut cfg = base_cfg(&root.0, "bad1");
        cfg.low_watermark = 80;
        cfg.high_watermark = 80;
        assert!(matches!(
            KvShmArenaManager::create(cfg),
            Err(KvArenaError::InvalidConfig(_))
        ));

        let mut cfg2 = base_cfg(&root.0, "bad2");
        cfg2.class_weights = [0, 0, 0];
        assert!(matches!(
            KvShmArenaManager::create(cfg2),
            Err(KvArenaError::InvalidConfig(_))
        ));
    }
}
