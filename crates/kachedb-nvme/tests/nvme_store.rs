//! Unit 2 (`kachedb-nvme`) Milestone 1 contract, alignment, fault-injection,
//! deadlock-freedom, and reopen-serialization tests (`C-04`, §3.4, §5).

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::time::{Duration, Instant};

use kachedb_nvme::{
    AlignedBuffer, AlignedRamSliceMut, AlignedRamSliceRef, FaultInjector, InjectedFault,
    IoDirection, NvmeBackendKind, NvmeConfig, NvmeError, NvmeIoErrorKind, NvmeReopenError,
    NvmeSlotPhase, NvmeStore, NvmeSubmitError, disk_slot_stride,
};
use kachedb_proto_tensor::{KVB1_HEADER_BYTES, KvLayout, KvTensorDType, Kvb1Header};
use kachedb_shm::{KvSlabClass, SLOT_PAYLOAD_OFFSET};

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("kachedb_nvme_test_{pid}_{id}_{tag}"));
        let _ = fs::remove_dir_all(&path);
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Computes exact `max_disk_bytes` needed for `slots_per_class` slots in each of `[Kv64KB, Kv256KB, Kv2MB]`
/// using proportional weights so `plan_epoch_segments` yields `slots_per_class` per class.
fn small_store_config(dir: &Path) -> NvmeConfig {
    // 256 KiB + 1 MiB + 8 MiB ~= 16 MiB comfortably fits >= 2 slots per class at up to 16 KiB align.
    NvmeConfig {
        nvme_dir: dir.to_path_buf(),
        max_disk_bytes: 32 * 1024 * 1024,
        class_weights: [15, 35, 50],
        io_threads: 2,
        direct_io: true,
        error_threshold: 4,
        queue_depth: 64,
        max_inflight_bytes: 32 * 1024 * 1024,
        prefer_io_uring: true,
        ..NvmeConfig::default()
    }
}

fn geometry_for_payload(payload_len: usize) -> (KvTensorDType, u16, u16, u16, u16) {
    assert!(
        payload_len >= 2 && payload_len.is_multiple_of(2),
        "KVB1 K+V payload must be a positive even byte length"
    );
    let half = payload_len / 2; // 2 (K+V) * num_layers * block_size * num_heads * head_dim * 1B
    let mut rem = half;
    let mut num_layers = 1usize;
    while rem > u16::MAX as usize && rem.is_multiple_of(2) {
        rem /= 2;
        num_layers *= 2;
    }
    let mut block_size = 1usize;
    while rem > u16::MAX as usize && rem.is_multiple_of(2) {
        rem /= 2;
        block_size *= 2;
    }
    assert!(
        num_layers <= u16::MAX as usize
            && block_size <= u16::MAX as usize
            && rem <= u16::MAX as usize,
        "cannot factor payload_len={payload_len}"
    );
    (
        KvTensorDType::INT8,
        num_layers as u16,
        block_size as u16,
        1,
        rem as u16,
    )
}

fn make_ram_slot(
    class: KvSlabClass,
    boot_epoch_id: u64,
    ram_gen: u64,
    key_digest: [u8; 32],
    payload: &[u8],
) -> (AlignedBuffer, Kvb1Header) {
    let slot_len = class.slot_stride() as usize;
    assert!(SLOT_PAYLOAD_OFFSET + payload.len() <= slot_len);
    let (dtype, num_layers, block_size, num_heads, head_dim) = geometry_for_payload(payload.len());
    let mut buf = AlignedBuffer::new_zeroed(slot_len, 4096).expect("alloc ram slot");
    buf[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload.len()].copy_from_slice(payload);
    let hdr = Kvb1Header::new_with_payload(
        key_digest,
        dtype,
        KvLayout::VllmV1,
        0,
        1,
        0,
        num_layers,
        block_size,
        num_heads,
        head_dim,
        boot_epoch_id,
        ram_gen,
        payload,
    )
    .expect("build kvb1 header");
    buf[..KVB1_HEADER_BYTES].copy_from_slice(&hdr.encode());
    (buf, hdr)
}

fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    cond()
}

#[test]
fn test_slot_geometry_and_class_boundary_round_trips() {
    // Verify exact §3.4 disk_slot_stride formula across 4 KiB, 8 KiB, and 16 KiB alignments.
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv64KB, 4096).unwrap(),
        68 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv64KB, 8192).unwrap(),
        72 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv64KB, 16384).unwrap(),
        80 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv256KB, 4096).unwrap(),
        260 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv256KB, 8192).unwrap(),
        264 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv256KB, 16384).unwrap(),
        272 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv2MB, 4096).unwrap(),
        2052 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv2MB, 8192).unwrap(),
        2056 * 1024
    );
    assert_eq!(
        disk_slot_stride(KvSlabClass::Kv2MB, 16384).unwrap(),
        2064 * 1024
    );

    let dir = TestDir::new("boundary_roundtrip");
    let boot_epoch = 0xCAFE_BABE_0001u64;
    let store = NvmeStore::open(small_store_config(dir.path()), boot_epoch);
    let snap = store.metrics_snapshot();
    assert!(snap.kv_nvme_active_backend.is_active());
    assert_eq!(snap.kv_nvme_backend_gen, 1);

    let cases: &[(KvSlabClass, usize)] = &[
        (KvSlabClass::Kv64KB, 16),
        (KvSlabClass::Kv64KB, 65_536),
        (KvSlabClass::Kv256KB, 262_144),
        (KvSlabClass::Kv2MB, 2_097_152),
    ];

    for (idx, &(class, payload_len)) in cases.iter().enumerate() {
        let mut digest = [0u8; 32];
        digest[0] = (idx as u8).wrapping_add(1);
        digest[31] = 0xA5;

        let payload: Vec<u8> = (0..payload_len)
            .map(|i| ((i.wrapping_mul(31) ^ (idx * 17)) & 0xFF) as u8)
            .collect();
        let ram_src_gen = 100 + idx as u64;
        let (src_buf, _src_hdr) = make_ram_slot(class, boot_epoch, ram_src_gen, digest, &payload);
        let original_src_header = src_buf[..KVB1_HEADER_BYTES].to_vec();

        let mut nvme_handle = store
            .allocate_slot(class, payload_len as u32)
            .expect("allocate nvme slot");
        assert_ne!(nvme_handle.generation(), ram_src_gen);

        let ram_src_ref = unsafe {
            AlignedRamSliceRef::from_raw_parts(
                src_buf.as_ptr(),
                src_buf.len(),
                ram_src_gen,
                digest,
                payload_len as u32,
            )
            .expect("ram src ref")
        };

        let (spill_tx, spill_rx) = mpsc::channel();
        store
            .submit_spill(
                idx as u64 + 1,
                ram_src_ref,
                &nvme_handle,
                Box::new(move |res| {
                    let _ = spill_tx.send(res);
                }),
            )
            .expect("submit spill");
        let spill_comp = spill_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("spill completion timeout")
            .expect("spill ok");
        assert_eq!(spill_comp.backend_gen, 1);
        nvme_handle.set_crc32(spill_comp.nvme_crc32);

        // Source RAM header MUST remain completely untouched byte-for-byte.
        assert_eq!(
            &src_buf[..KVB1_HEADER_BYTES],
            original_src_header.as_slice()
        );

        // Promote into a brand-new RAM slot with a distinct `ram_dst_gen`.
        let mut dst_buf =
            AlignedBuffer::new_zeroed(class.slot_stride() as usize, 4096).expect("dst buf");
        let ram_dst_gen = 900 + idx as u64;
        let ram_dst_mut = unsafe {
            AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest)
                .expect("ram dst mut")
        };

        let (prom_tx, prom_rx) = mpsc::channel();
        store
            .submit_promote(
                1000 + idx as u64,
                &nvme_handle,
                ram_dst_mut,
                ram_dst_gen,
                Box::new(move |res| {
                    let _ = prom_tx.send(res);
                }),
            )
            .expect("submit promote");
        let prom_comp = prom_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("promote completion timeout")
            .expect("promote ok");

        assert_eq!(prom_comp.backend_gen, 1);
        assert_eq!(prom_comp.ram_header.generation, ram_dst_gen);
        assert_eq!(prom_comp.ram_header.key_digest, digest);
        assert_eq!(prom_comp.ram_header.payload_bytes, payload_len as u32);

        let decoded =
            Kvb1Header::decode(&dst_buf[..KVB1_HEADER_BYTES]).expect("decode ram dst hdr");
        assert_eq!(decoded.generation, ram_dst_gen);
        decoded
            .verify_payload_crc(
                &dst_buf[..KVB1_HEADER_BYTES],
                &dst_buf[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload_len],
            )
            .expect("ram dst crc valid");
        assert_eq!(
            &dst_buf[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload_len],
            payload.as_slice()
        );
    }

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_alignment_8k_16k_over_64k_and_einval_fallback() {
    // 1. 8 KiB and 16 KiB file_align overrides (offset-aware RAM +4096 <-> NVMe +file_align).
    for align in [8192usize, 16384usize] {
        let dir = TestDir::new(&format!("align_{align}"));
        let mut cfg = small_store_config(dir.path());
        cfg.file_align_override = Some(align);
        cfg.mem_align_override = Some(align);
        let boot_epoch = 42;
        let store = NvmeStore::open(cfg, boot_epoch);
        let ep = store.active_epoch().expect("active epoch");
        assert_eq!(ep.file_align, align);
        assert_eq!(ep.mem_align, align);
        assert_eq!(
            ep.segment(KvSlabClass::Kv64KB).unwrap().disk_slot_stride,
            disk_slot_stride(KvSlabClass::Kv64KB, align).unwrap()
        );

        let digest = [0x33u8; 32];
        let payload = vec![0x7Au8; 12_344];
        let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 7, digest, &payload);
        let handle = store
            .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
            .expect("alloc");
        let ram_src = unsafe {
            AlignedRamSliceRef::from_raw_parts(
                src_buf.as_ptr(),
                src_buf.len(),
                7,
                digest,
                payload.len() as u32,
            )
            .unwrap()
        };
        let (tx, rx) = mpsc::channel();
        store
            .submit_spill(
                1,
                ram_src,
                &handle,
                Box::new(move |r| {
                    let _ = tx.send(r);
                }),
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

        let mut dst_buf =
            AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
        let ram_dst = unsafe {
            AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
        };
        let (tx2, rx2) = mpsc::channel();
        store
            .submit_promote(
                2,
                &handle,
                ram_dst,
                88,
                Box::new(move |r| {
                    let _ = tx2.send(r);
                }),
            )
            .unwrap();
        let comp = rx2.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(comp.ram_header.generation, 88);
        assert_eq!(
            &dst_buf[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload.len()],
            payload.as_slice()
        );
        drop(handle);
        drop(ep);
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 2. `> 64 KiB` (128 KiB) file_align falls back to `PreadBuffered` with `file_align == 4096`.
    {
        let dir = TestDir::new("align_128k_fallback");
        let mut cfg = small_store_config(dir.path());
        cfg.file_align_override = Some(131_072);
        let store = NvmeStore::open(cfg, 77);
        let ep = store.active_epoch().expect("active epoch");
        assert_eq!(ep.backend_kind, NvmeBackendKind::PreadBuffered);
        assert_eq!(ep.file_align, 4096);
        drop(ep);
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 3. `EINVAL` from direct-I/O probe falls back cleanly to `PreadBuffered`.
    {
        let dir = TestDir::new("einval_fallback");
        let mut cfg = small_store_config(dir.path());
        cfg.force_direct_einval = true;
        let store = NvmeStore::open(cfg, 78);
        let ep = store.active_epoch().expect("active epoch");
        assert_eq!(ep.backend_kind, NvmeBackendKind::PreadBuffered);
        assert_eq!(ep.file_align, 4096);
        drop(ep);
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 4. macOS default selects `PreadNocache` (`F_NOCACHE`).
    #[cfg(target_os = "macos")]
    {
        let dir = TestDir::new("macos_nocache");
        let store = NvmeStore::open(small_store_config(dir.path()), 79);
        assert_eq!(
            store.metrics_snapshot().kv_nvme_active_backend,
            NvmeBackendKind::PreadNocache
        );
        store.shutdown_drain(Duration::from_secs(5));
    }
}

#[test]
fn test_corruption_short_io_and_device_errors_trip_circuit_breaker() {
    let dir = TestDir::new("fault_injection");
    let fault_mode = Arc::new(Mutex::new(InjectedFault::None));
    let fm = Arc::clone(&fault_mode);
    let injector: FaultInjector = Arc::new(move |io_dir, _gen, _seg, _off, _len| {
        let f = *fm.lock().unwrap();
        match (io_dir, f) {
            (IoDirection::Read, InjectedFault::CorruptByteAt(pos)) => {
                InjectedFault::CorruptByteAt(pos)
            }
            (IoDirection::Write, InjectedFault::CorruptByteAt(_)) => InjectedFault::None,
            (_, other) => other,
        }
    });

    let mut cfg = small_store_config(dir.path());
    cfg.error_threshold = 4;
    cfg.fault_injector = Some(injector);
    let boot_epoch = 555;
    let store = NvmeStore::open(cfg, boot_epoch);

    let digest = [0x11u8; 32];
    let payload = vec![0x5Au8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 10, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();

    // First spill succeeds cleanly so we have valid on-disk bytes.
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            10,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };
    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &handle,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    // Fault 1: silent bit-flip in payload (`CorruptByteAt(4096 + 10)`) -> CRC mismatch.
    *fault_mode.lock().unwrap() = InjectedFault::CorruptByteAt(4096 + 10);
    let mut dst_buf =
        AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
    let ram_dst = unsafe {
        AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
    };
    let (tx, rx) = mpsc::channel();
    store
        .submit_promote(
            2,
            &handle,
            ram_dst,
            20,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    let err1 = rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(err1.kind, NvmeIoErrorKind::CorruptData);
    assert_eq!(store.metrics_snapshot().kv_nvme_crc_errors, 1);

    // Fault 2: short read transfer (`ShortTransfer(128)`).
    *fault_mode.lock().unwrap() = InjectedFault::ShortTransfer(128);
    let ram_dst = unsafe {
        AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
    };
    let (tx, rx) = mpsc::channel();
    store
        .submit_promote(
            3,
            &handle,
            ram_dst,
            21,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    let err2 = rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(err2.kind, NvmeIoErrorKind::ShortIo);

    // Fault 3: EIO on write (requires a fresh Reserved slot handle).
    *fault_mode.lock().unwrap() = InjectedFault::OsError(libc::EIO);
    let handle_w1 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            4,
            ram_src,
            &handle_w1,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    let err3 = rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(err3.kind, NvmeIoErrorKind::DeviceIo);
    assert_eq!(err3.raw_os_error, Some(libc::EIO));
    assert_eq!(handle_w1.slot_phase(), Some(NvmeSlotPhase::Failed));

    // Fault 4: ENOSPC on write -> hits `error_threshold == 4` and trips circuit breaker!
    *fault_mode.lock().unwrap() = InjectedFault::OsError(libc::ENOSPC);
    let handle_w2 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            5,
            ram_src,
            &handle_w2,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    let err4 = rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(err4.raw_os_error, Some(libc::ENOSPC));

    let snap = store.metrics_snapshot();
    assert_eq!(
        snap.kv_nvme_active_backend,
        NvmeBackendKind::RuntimeDegraded
    );
    assert!(store.active_epoch().is_none());
    assert_eq!(snap.kv_nvme_runtime_io_errors, 4);
    assert_eq!(snap.kv_nvme_read_errors, 2);
    assert_eq!(snap.kv_nvme_write_errors, 2);
    assert_eq!(snap.kv_nvme_crc_errors, 1);

    // Further submissions fail synchronously with `Degraded` and increment degraded rejections.
    let res = store.submit_spill(6, ram_src, &handle, Box::new(|_| {}));
    assert_eq!(res, Err(NvmeSubmitError::Degraded));
    assert_eq!(store.metrics_snapshot().kv_degraded_mode_rejections, 1);

    drop(handle_w2);
    drop(handle_w1);
    drop(handle);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_queue_full_and_inflight_byte_cap_never_trip_circuit_breaker() {
    let dir = TestDir::new("backpressure_isolation");
    let worker_entered = Arc::new(Barrier::new(2));
    let worker_release = Arc::new(Barrier::new(2));
    let hook_armed = Arc::new(AtomicBool::new(true));

    let entered_c = Arc::clone(&worker_entered);
    let release_c = Arc::clone(&worker_release);
    let armed_c = Arc::clone(&hook_armed);

    let mut cfg = small_store_config(dir.path());
    cfg.io_threads = 1;
    cfg.queue_depth = 1;
    cfg.error_threshold = 2;
    cfg.max_inflight_bytes = 68 * 1024 * 2; // allows 2 Kv64KB transfers max
    cfg.post_io_hook = Some(Arc::new(move |_op_id| {
        if armed_c.swap(false, Ordering::AcqRel) {
            entered_c.wait();
            release_c.wait();
        }
    }));

    let boot_epoch = 888;
    let store = NvmeStore::open(cfg, boot_epoch);
    let digest = [0x44u8; 32];
    let payload = vec![0x99u8; 65_536];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    // Job 1 occupies the single worker thread (held at barrier).
    let (tx1, rx1) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &handle,
            Box::new(move |r| {
                let _ = tx1.send(r);
            }),
        )
        .unwrap();
    worker_entered.wait();

    // Job 2 fills the bounded queue (capacity 1) AND saturates `max_inflight_bytes` (2 * 68 KiB).
    let handle2 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx2, rx2) = mpsc::channel();
    store
        .submit_spill(
            2,
            ram_src,
            &handle2,
            Box::new(move |r| {
                let _ = tx2.send(r);
            }),
        )
        .unwrap();

    // Jobs 3..8 MUST be rejected by `InflightBytesExceeded` (rolling back `Writing -> Reserved` cleanly
    // and never tripping breaker!).
    let handle3 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    for id in 3..=8 {
        let err = store
            .submit_spill(id, ram_src, &handle3, Box::new(|_| {}))
            .unwrap_err();
        assert_eq!(err, NvmeSubmitError::InflightBytesExceeded);
        assert_eq!(handle3.slot_phase(), Some(NvmeSlotPhase::Reserved));
    }

    // Release worker so jobs 1 and 2 finish cleanly.
    worker_release.wait();
    rx1.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    rx2.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    // Verify QueueFull path explicitly with larger byte cap.
    let dir2 = TestDir::new("queue_full_isolation");
    let entered2 = Arc::new(Barrier::new(2));
    let release2 = Arc::new(Barrier::new(2));
    let armed2 = Arc::new(AtomicBool::new(true));
    let e2 = Arc::clone(&entered2);
    let r2 = Arc::clone(&release2);
    let a2 = Arc::clone(&armed2);
    let mut cfg2 = small_store_config(dir2.path());
    cfg2.io_threads = 1;
    cfg2.queue_depth = 1;
    cfg2.error_threshold = 2;
    cfg2.max_inflight_bytes = 64 * 1024 * 1024;
    cfg2.post_io_hook = Some(Arc::new(move |_| {
        if a2.swap(false, Ordering::AcqRel) {
            e2.wait();
            r2.wait();
        }
    }));
    let store2 = NvmeStore::open(cfg2, boot_epoch);
    let h2_a = store2
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let h2_b = store2
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let h2_c = store2
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (t1, x1) = mpsc::channel();
    store2
        .submit_spill(
            1,
            ram_src,
            &h2_a,
            Box::new(move |r| {
                let _ = t1.send(r);
            }),
        )
        .unwrap();
    entered2.wait();
    let (t2, x2) = mpsc::channel();
    store2
        .submit_spill(
            2,
            ram_src,
            &h2_b,
            Box::new(move |r| {
                let _ = t2.send(r);
            }),
        )
        .unwrap();
    for id in 3..=8 {
        let err = store2
            .submit_spill(id, ram_src, &h2_c, Box::new(|_| {}))
            .unwrap_err();
        assert_eq!(err, NvmeSubmitError::QueueFull);
        assert_eq!(h2_c.slot_phase(), Some(NvmeSlotPhase::Reserved));
    }
    release2.wait();
    x1.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    x2.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    // Circuit breaker MUST remain completely healthy in both stores!
    assert!(store.active_epoch().is_some());
    assert_eq!(store.metrics_snapshot().kv_spill_queue_rejections, 6);
    assert_eq!(store.metrics_snapshot().kv_nvme_runtime_io_errors, 0);

    assert!(store2.active_epoch().is_some());
    assert_eq!(store2.metrics_snapshot().kv_spill_queue_rejections, 6);
    assert_eq!(store2.metrics_snapshot().kv_nvme_runtime_io_errors, 0);

    drop(handle3);
    drop(handle2);
    drop(handle);
    drop(h2_c);
    drop(h2_b);
    drop(h2_a);
    store.shutdown_drain(Duration::from_secs(5));
    store2.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_directory_safety_lock_contention_statvfs_and_stale_cleanup() {
    // 1. Existing `0755` directory MUST be rejected WITHOUT calling `chmod`.
    {
        let dir = TestDir::new("unsafe_0755");
        fs::create_dir_all(dir.path()).unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();

        let store = NvmeStore::open(small_store_config(dir.path()), 1);
        assert!(store.active_epoch().is_none());
        assert_eq!(
            store.metrics_snapshot().kv_nvme_active_backend,
            NvmeBackendKind::DisabledDegraded
        );
        let mode_after = fs::symlink_metadata(dir.path()).unwrap().mode() & 0o7777;
        assert_eq!(mode_after, 0o755, "must NEVER chmod existing directory");
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 2. Symlink directory MUST be rejected.
    {
        let target = TestDir::new("symlink_target");
        let link = TestDir::new("symlink_dir");
        fs::create_dir_all(target.path()).unwrap();
        fs::set_permissions(target.path(), fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink(target.path(), link.path()).unwrap();

        let store = NvmeStore::open(small_store_config(link.path()), 2);
        assert!(store.active_epoch().is_none());
        assert_eq!(
            store.metrics_snapshot().kv_nvme_active_backend,
            NvmeBackendKind::DisabledDegraded
        );
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 3. Duplicate lock contention degrades second instance without disrupting first.
    {
        let dir = TestDir::new("lock_contention");
        let store1 = NvmeStore::open(small_store_config(dir.path()), 3);
        assert!(store1.active_epoch().is_some());

        let store2 = NvmeStore::open(small_store_config(dir.path()), 4);
        assert!(store2.active_epoch().is_none());
        assert_eq!(
            store2.metrics_snapshot().kv_nvme_active_backend,
            NvmeBackendKind::DisabledDegraded
        );

        assert!(store1.active_epoch().is_some());
        store2.shutdown_drain(Duration::from_secs(5));
        store1.shutdown_drain(Duration::from_secs(5));
    }

    // 4. Insufficient `statvfs` degrades on boot; `reopen` recovers once space is available.
    {
        let dir = TestDir::new("statvfs_shortfall");
        let store =
            NvmeStore::open_with_capacity_probe(small_store_config(dir.path()), 5, |_| Ok(1024));
        assert!(store.active_epoch().is_none());
        assert_eq!(
            store.metrics_snapshot().kv_nvme_active_backend,
            NvmeBackendKind::DisabledDegraded
        );

        let new_gen = store
            .reopen_with_capacity_probe(|_| Ok(1024 * 1024 * 1024))
            .expect("reopen succeeds once space available");
        assert_eq!(new_gen, 1);
        assert!(store.active_epoch().is_some());
        store.shutdown_drain(Duration::from_secs(5));
    }

    // 5. Stale `kachedb_nvme_*.seg` files from prior crash are cleaned up on fresh startup.
    {
        let dir = TestDir::new("stale_cleanup");
        fs::create_dir_all(dir.path()).unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let stale_path = dir.path().join("kachedb_nvme_99999_1_0.seg");
        fs::write(&stale_path, b"stale").unwrap();
        assert!(stale_path.exists());

        let store = NvmeStore::open(small_store_config(dir.path()), 6);
        assert!(store.active_epoch().is_some());
        assert!(
            !stale_path.exists(),
            "stale segment must be removed on boot"
        );
        store.shutdown_drain(Duration::from_secs(5));
    }
}

#[test]
fn test_mid_flight_trip_between_spill_io_and_publication() {
    let dir = TestDir::new("mid_flight_trip");
    let store_cell: Arc<Mutex<Option<Arc<NvmeStore>>>> = Arc::new(Mutex::new(None));
    let sc = Arc::clone(&store_cell);

    let mut cfg = small_store_config(dir.path());
    cfg.post_io_hook = Some(Arc::new(move |_| {
        // Trip circuit breaker AFTER disk write completes, BEFORE completion callback runs!
        if let Some(ref st) = *sc.lock().unwrap() {
            st.trip_circuit_breaker();
        }
    }));

    let boot_epoch = 707;
    let store = Arc::new(NvmeStore::open(cfg, boot_epoch));
    *store_cell.lock().unwrap() = Some(Arc::clone(&store));

    let digest = [0x66u8; 32];
    let payload = vec![0xABu8; 8192];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 15, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            15,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    let store_cb = Arc::clone(&store);
    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &handle,
            Box::new(move |res| {
                let comp = res.expect("disk write itself succeeded");
                // U3 publication pattern: verify `active_gen() == Some(comp.backend_gen)` under read lock.
                let can_publish = {
                    let st = store_cb.backend_state().read();
                    st.active_gen() == Some(comp.backend_gen)
                };
                let _ = tx.send(can_publish);
            }),
        )
        .unwrap();

    let published = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        !published,
        "publication MUST be aborted when backend tripped between disk write and publication"
    );
    assert_eq!(
        store.metrics_snapshot().kv_nvme_active_backend,
        NvmeBackendKind::RuntimeDegraded
    );

    *store_cell.lock().unwrap() = None;
    drop(handle);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_final_handle_retirement_deadlock_free_and_reaper_reclaim() {
    let dir = TestDir::new("final_handle_reap");
    let store = NvmeStore::open(small_store_config(dir.path()), 909);

    let ep1 = store.active_epoch().unwrap();
    let seg_paths = ep1.segment_paths();
    let expected_bytes = ep1.allocated_disk_bytes;
    assert!(!seg_paths.is_empty());
    for p in &seg_paths {
        assert!(p.exists());
    }
    drop(ep1);

    // Allocate one handle that will become the FINAL strong Arc<NvmeBackendEpoch> after trip.
    let mut obsolete_handle = Some(
        store
            .allocate_slot(KvSlabClass::Kv64KB, 4096)
            .expect("allocate handle"),
    );

    assert!(store.trip_circuit_breaker());
    let snap = store.metrics_snapshot();
    assert_eq!(snap.kv_nvme_reserved_disk_bytes, expected_bytes);
    assert_eq!(snap.kv_nvme_draining_disk_bytes, expected_bytes);

    // Simulate U3 promotion path detaching the obsolete handle while holding `backend_state.read()`,
    // then dropping the lock BEFORE dropping the detached handle (and verify zero deadlock!).
    let detached = {
        let _guard = store.backend_state().read();
        obsolete_handle.take()
    };
    drop(detached);

    // `epoch_reaper` must close FDs, unlink all `.seg` files, and release reserved disk bytes.
    let reclaimed = wait_until(Duration::from_secs(3), || {
        let s = store.metrics_snapshot();
        s.kv_nvme_reserved_disk_bytes == 0
            && s.kv_nvme_draining_disk_bytes == 0
            && seg_paths.iter().all(|p| !p.exists())
    });
    assert!(
        reclaimed,
        "epoch_reaper must unlink segments and release reserved_disk_bytes to 0"
    );

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_full_size_reopen_concurrent_race_and_rollback() {
    let dir = TestDir::new("full_reopen_race");
    let hook_mode = Arc::new(Mutex::new(0u8)); // 0=pass, 1=fail, 2=barrier
    let hook_barrier_entered = Arc::new(Barrier::new(2));
    let hook_barrier_release = Arc::new(Barrier::new(2));

    let hm = Arc::clone(&hook_mode);
    let be = Arc::clone(&hook_barrier_entered);
    let br = Arc::clone(&hook_barrier_release);

    // Choose `max_disk_bytes` such that 1 epoch uses > 50% of cap (cannot fit 2 epochs concurrently).
    let mut cfg = small_store_config(dir.path());
    cfg.max_disk_bytes = 20 * 1024 * 1024;
    cfg.reopen_hook = Some(Arc::new(move |_next_gen| {
        let mode = *hm.lock().unwrap();
        match mode {
            1 => Err("injected reopen failure".to_string()),
            2 => {
                be.wait();
                br.wait();
                Ok(())
            }
            _ => Ok(()),
        }
    }));

    let boot_epoch = 1234;
    let store = Arc::new(NvmeStore::open(cfg, boot_epoch));
    let ep1_bytes = store.active_epoch().unwrap().allocated_disk_bytes;
    assert!(
        ep1_bytes * 2 > 20 * 1024 * 1024,
        "epoch 1 ({ep1_bytes} B) must exceed 50% of max_disk_bytes so draining blocks reopen"
    );

    // 1. Hold obsolete handle, trip epoch 1 -> `reopen()` MUST fail with DrainingCapacityExceeded.
    let obsolete = store.allocate_slot(KvSlabClass::Kv64KB, 4096).unwrap();
    assert!(store.trip_circuit_breaker());
    match store.reopen() {
        Err(NvmeReopenError::DrainingCapacityExceeded {
            reserved,
            requested,
            limit,
        }) => {
            assert_eq!(reserved, ep1_bytes);
            assert_eq!(requested, ep1_bytes);
            assert_eq!(limit, 20 * 1024 * 1024);
        }
        other => panic!("expected DrainingCapacityExceeded, got {other:?}"),
    }

    // 2. Drop final handle -> wait for `epoch_reaper` -> `reopen()` succeeds cleanly with gen=2!
    drop(obsolete);
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));
    let gen2 = store.reopen().expect("full-size reopen after drain");
    assert_eq!(gen2, 2);
    assert_eq!(store.metrics_snapshot().kv_nvme_backend_gen, 2);

    // Reopen while already active MUST return `AlreadyActive`.
    assert_eq!(store.reopen(), Err(NvmeReopenError::AlreadyActive));

    // 3. Trip epoch 2, drain, inject reopen failure -> reservation & `reopen_in_progress` roll back cleanly!
    assert!(store.trip_circuit_breaker());
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));
    *hook_mode.lock().unwrap() = 1;
    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);
    assert!(!store.backend_state().read().reopen_in_progress);

    // 4. Simultaneous concurrent `reopen()` race -> one succeeds, the other gets `ReopenInProgress`!
    *hook_mode.lock().unwrap() = 2;
    let s1 = Arc::clone(&store);
    let t1 = std::thread::spawn(move || s1.reopen());

    // Wait until t1 has reserved bytes and entered `reopen_hook` outside `backend_state.write()`.
    hook_barrier_entered.wait();

    // Concurrent second reopen MUST immediately fail with `ReopenInProgress`.
    assert_eq!(store.reopen(), Err(NvmeReopenError::ReopenInProgress));

    // Release t1 -> succeeds cleanly with strictly monotonic gen (4).
    hook_barrier_release.wait();
    let gen_after_race = t1.join().unwrap().expect("winner reopen succeeds");
    assert!(gen_after_race >= 4);
    assert!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes <= 20 * 1024 * 1024);
    assert!(store.active_epoch().is_some());

    // Verify spill + promote works on the newly reopened epoch!
    let digest = [0xEEu8; 32];
    let payload = vec![0xCDu8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 50, digest, &payload);
    let h = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            50,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };
    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &h,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    let comp = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(comp.backend_gen, gen_after_race);

    drop(h);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_graceful_shutdown_drain_unlinks_segments() {
    let dir = TestDir::new("shutdown_drain");
    let store = NvmeStore::open(small_store_config(dir.path()), 2026);
    let seg_paths = store.active_epoch().unwrap().segment_paths();
    assert!(!seg_paths.is_empty());

    let digest = [0x91u8; 32];
    let payload = vec![0x42u8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, 2026, 1, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };
    let completed = Arc::new(AtomicBool::new(false));
    let c = Arc::clone(&completed);
    store
        .submit_spill(
            1,
            ram_src,
            &handle,
            Box::new(move |r| {
                assert!(r.is_ok());
                c.store(true, Ordering::Release);
            }),
        )
        .unwrap();

    // Release our external handle after spill drains, then verify shutdown unlinks all `.seg` files.
    drop(handle);
    store.shutdown_drain(Duration::from_secs(5));
    assert!(completed.load(Ordering::Acquire));
    for p in &seg_paths {
        assert!(
            !p.exists(),
            "segment {} must be unlinked on shutdown",
            p.display()
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn test_linux_o_direct_or_io_uring_backend_selected() {
    for prefer_uring in [true, false] {
        let dir = TestDir::new(if prefer_uring {
            "linux_dio_uring"
        } else {
            "linux_dio_pread"
        });
        let mut cfg = small_store_config(dir.path());
        cfg.prefer_io_uring = prefer_uring;
        let boot_epoch = if prefer_uring { 3030 } else { 3031 };
        let store = NvmeStore::open(cfg, boot_epoch);
        let backend = store.metrics_snapshot().kv_nvme_active_backend;
        assert!(
            matches!(
                backend,
                NvmeBackendKind::IoUringDirect
                    | NvmeBackendKind::PreadDirect
                    | NvmeBackendKind::PreadBuffered
            ),
            "unexpected Linux backend: {backend:?}"
        );
        match (prefer_uring, backend) {
            (_, NvmeBackendKind::PreadBuffered) => {
                eprintln!(
                    "[SKIPPED DIRECT I/O ON LINUX] {} fell back to PreadBuffered (filesystem rejected O_DIRECT with EINVAL, e.g. tmpfs/overlayfs); verifying full transfer on active backend.",
                    dir.path().display()
                );
            }
            (true, NvmeBackendKind::PreadDirect) => {
                eprintln!(
                    "[SKIPPED IO_URING ON LINUX] io_uring ring creation unavailable (seccomp/kernel policy); verified live O_DIRECT transfer via PreadDirect."
                );
            }
            _ => {}
        }

        let epoch = store.active_epoch().unwrap();
        let fd = epoch.segment(KvSlabClass::Kv64KB).unwrap().raw_fd();
        // SAFETY: The epoch owns the live file descriptor, and F_GETFL takes no third argument.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert_ne!(flags, -1);
        assert_eq!(
            flags & libc::O_DIRECT != 0,
            backend != NvmeBackendKind::PreadBuffered
        );
        drop(epoch);

        // Exercise a real spill -> promote transfer on the selected Linux backend!
        let digest = [0x7Cu8; 32];
        let payload = vec![0xA3u8; 8192];
        let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
        let handle = store
            .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
            .unwrap();
        let ram_src = unsafe {
            AlignedRamSliceRef::from_raw_parts(
                src_buf.as_ptr(),
                src_buf.len(),
                1,
                digest,
                payload.len() as u32,
            )
            .unwrap()
        };
        let (tx, rx) = mpsc::channel();
        store
            .submit_spill(
                1,
                ram_src,
                &handle,
                Box::new(move |r| {
                    let _ = tx.send(r);
                }),
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

        let mut dst_buf =
            AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
        let ram_dst = unsafe {
            AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
        };
        let (ptx, prx) = mpsc::channel();
        store
            .submit_promote(
                2,
                &handle,
                ram_dst,
                9,
                Box::new(move |r| {
                    let _ = ptx.send(r);
                }),
            )
            .unwrap();
        prx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            &dst_buf[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload.len()],
            payload.as_slice()
        );

        drop(handle);
        store.shutdown_drain(Duration::from_secs(5));
    }
}

#[cfg(not(target_os = "linux"))]
#[test]
fn test_macos_platform_skip_notice_for_linux_io_uring() {
    eprintln!(
        "[SKIPPED ON MACOS] Linux-only io_uring + O_DIRECT kernel path is compile-gated for target_os = \"linux\"; \
         macOS F_NOCACHE, EINVAL fallback, 8 KiB / 16 KiB / >64 KiB alignment, and fault-injection tests executed natively."
    );
}

#[test]
fn test_slot_state_machine_rejects_duplicate_spill_and_unready_promote() {
    let dir = TestDir::new("slot_state_machine");
    let pause_entered = Arc::new(Barrier::new(2));
    let pause_release = Arc::new(Barrier::new(2));
    let pause_armed = Arc::new(AtomicBool::new(true));

    let pe = Arc::clone(&pause_entered);
    let pr = Arc::clone(&pause_release);
    let pa = Arc::clone(&pause_armed);

    let mut cfg = small_store_config(dir.path());
    cfg.fault_injector = Some(Arc::new(move |io_dir, _gen, _seg, _off, _len| {
        if io_dir == IoDirection::Write && pa.swap(false, Ordering::AcqRel) {
            pe.wait();
            pr.wait();
        }
        InjectedFault::None
    }));

    let boot_epoch = 4100;
    let store = NvmeStore::open(cfg, boot_epoch);

    let digest = [0x21u8; 32];
    let payload = vec![0xBCu8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    assert_eq!(handle.slot_phase(), Some(NvmeSlotPhase::Reserved));

    let mut dst_buf =
        AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
    let ram_dst = unsafe {
        AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
    };

    // 1. Promoting a `Reserved` (unwritten) slot MUST be rejected synchronously!
    let err = store
        .submit_promote(1, &handle, ram_dst, 2, Box::new(|_| {}))
        .unwrap_err();
    assert!(matches!(err, NvmeSubmitError::InvalidSlotState(_)));

    // 2. Submit spill -> transitions to `Writing` and pauses inside worker before `pwrite`.
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };
    let (spill_tx, spill_rx) = mpsc::channel();
    store
        .submit_spill(
            2,
            ram_src,
            &handle,
            Box::new(move |r| {
                let _ = spill_tx.send(r);
            }),
        )
        .unwrap();
    assert_eq!(handle.slot_phase(), Some(NvmeSlotPhase::Writing));
    pause_entered.wait();

    // 3. While `Writing`, both duplicate `submit_spill` AND `submit_promote` MUST fail!
    assert!(matches!(
        store.submit_spill(3, ram_src, &handle, Box::new(|_| {})),
        Err(NvmeSubmitError::InvalidSlotState(_))
    ));
    assert!(matches!(
        store.submit_promote(4, &handle, ram_dst, 2, Box::new(|_| {})),
        Err(NvmeSubmitError::InvalidSlotState(_))
    ));

    // 4. Release write -> transitions to `Ready`; duplicate `submit_spill` STILL rejected,
    //    while `submit_promote` succeeds and records `kv_promote_e2e_us_p50/p95/p99`!
    pause_release.wait();
    let spill_comp = spill_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert_eq!(
        handle.slot_phase(),
        Some(NvmeSlotPhase::Ready {
            crc32: spill_comp.nvme_crc32,
            active_promotes: 0,
        })
    );
    assert!(matches!(
        store.submit_spill(5, ram_src, &handle, Box::new(|_| {})),
        Err(NvmeSubmitError::InvalidSlotState(_))
    ));

    let started = Instant::now() - Duration::from_micros(250);
    let (prom_tx, prom_rx) = mpsc::channel();
    store
        .submit_promote_with_start_time(
            6,
            started,
            &handle,
            ram_dst,
            99,
            Box::new(move |r| {
                let _ = prom_tx.send(r);
            }),
        )
        .unwrap();
    let prom_comp = prom_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(prom_comp.e2e_us >= 250);
    let snap = store.metrics_snapshot();
    assert!(snap.kv_promote_e2e_us_p50 >= 250);
    assert!(snap.kv_promote_e2e_us_p99 >= snap.kv_promote_e2e_us_p50);

    drop(handle);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_drop_handle_during_inflight_spill_defers_slot_reuse_without_overwrite() {
    let dir = TestDir::new("drop_inflight_no_overwrite");
    let write_entered = Arc::new(Barrier::new(2));
    let write_release = Arc::new(Barrier::new(2));
    let pause_first = Arc::new(AtomicBool::new(true));

    let we = Arc::clone(&write_entered);
    let wr = Arc::clone(&write_release);
    let pf = Arc::clone(&pause_first);

    // Configure ONLY `Kv64KB` enabled with budget for EXACTLY 1 slot (`68 KiB` stride -> `80 KiB` budget).
    let cfg = NvmeConfig {
        nvme_dir: dir.path().to_path_buf(),
        max_disk_bytes: 80 * 1024,
        class_weights: [100, 0, 0],
        io_threads: 1,
        direct_io: true,
        error_threshold: 8,
        queue_depth: 16,
        max_inflight_bytes: 16 * 1024 * 1024,
        fault_injector: Some(Arc::new(move |io_dir, _gen, _seg, _off, _len| {
            if io_dir == IoDirection::Write && pf.swap(false, Ordering::AcqRel) {
                we.wait();
                wr.wait();
            }
            InjectedFault::None
        })),
        ..NvmeConfig::default()
    };

    let boot_epoch = 4200;
    let store = NvmeStore::open(cfg, boot_epoch);
    assert_eq!(
        store
            .active_epoch()
            .unwrap()
            .segment(KvSlabClass::Kv64KB)
            .unwrap()
            .slot_count,
        1
    );

    let digest_a = [0xAAu8; 32];
    let payload_a = vec![0x11u8; 4096];
    let (src_a, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 10, digest_a, &payload_a);
    let handle_a = store
        .allocate_slot(KvSlabClass::Kv64KB, payload_a.len() as u32)
        .unwrap();
    let ram_src_a = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_a.as_ptr(),
            src_a.len(),
            10,
            digest_a,
            payload_a.len() as u32,
        )
        .unwrap()
    };

    let (tx_a, rx_a) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src_a,
            &handle_a,
            Box::new(move |r| {
                let _ = tx_a.send(r);
            }),
        )
        .unwrap();

    // Worker 1 is now paused right BEFORE `pwrite` on slot 0.
    write_entered.wait();

    // Drop `handle_a` while worker 1 is still mid-flight!
    drop(handle_a);

    // Slot 0 MUST NOT be returned to `free_list` while worker 1 still owns the in-flight write!
    assert!(matches!(
        store.allocate_slot(KvSlabClass::Kv64KB, 4096),
        Err(NvmeError::ClassExhausted(_))
    ));

    // Release worker 1 -> finishes `pwrite`, `finish_spill` sees `!handle_alive` and returns slot 0 to `free_list`.
    write_release.wait();
    rx_a.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    // Now allocate slot 0 for Block B, spill & promote Block B, and prove zero stale overwrite!
    let digest_b = [0xBBu8; 32];
    let payload_b = vec![0x77u8; 4096];
    let (src_b, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 20, digest_b, &payload_b);
    let handle_b = store
        .allocate_slot(KvSlabClass::Kv64KB, payload_b.len() as u32)
        .expect("slot 0 reclaimed cleanly after worker 1 completed");
    assert_eq!(handle_b.slot_index(), 0);

    let ram_src_b = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_b.as_ptr(),
            src_b.len(),
            20,
            digest_b,
            payload_b.len() as u32,
        )
        .unwrap()
    };
    let (tx_b, rx_b) = mpsc::channel();
    store
        .submit_spill(
            2,
            ram_src_b,
            &handle_b,
            Box::new(move |r| {
                let _ = tx_b.send(r);
            }),
        )
        .unwrap();
    rx_b.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    let mut dst_b =
        AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
    let ram_dst_b = unsafe {
        AlignedRamSliceMut::from_raw_parts(dst_b.as_mut_ptr(), dst_b.len(), digest_b).unwrap()
    };
    let (ptx, prx) = mpsc::channel();
    store
        .submit_promote(
            3,
            &handle_b,
            ram_dst_b,
            30,
            Box::new(move |r| {
                let _ = ptx.send(r);
            }),
        )
        .unwrap();
    prx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(
        &dst_b[SLOT_PAYLOAD_OFFSET..SLOT_PAYLOAD_OFFSET + payload_b.len()],
        payload_b.as_slice()
    );

    drop(handle_b);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_dio_setup_failure_unlinks_created_segment_file() {
    let dir = TestDir::new("dio_setup_cleanup");
    let mut cfg = small_store_config(dir.path());
    cfg.force_dio_setup_error = true;

    let store = NvmeStore::open(cfg, 4300);
    assert!(store.active_epoch().is_none());
    assert_eq!(
        store.metrics_snapshot().kv_nvme_active_backend,
        NvmeBackendKind::DisabledDegraded
    );
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);

    // Failed `reopen()` must also leave ZERO `.seg` files behind!
    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);

    let leftover_segs: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".seg"))
        .collect();
    assert!(
        leftover_segs.is_empty(),
        "failed configure_direct_io must unlink every created .seg file, found {leftover_segs:?}"
    );

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_transient_unlink_failures_retried_and_reclaimed_for_reopen() {
    let dir = TestDir::new("transient_unlink_retry");
    let unlink_attempts = Arc::new(AtomicUsize::new(0));
    let ua = Arc::clone(&unlink_attempts);

    let mut cfg = small_store_config(dir.path());
    cfg.max_disk_bytes = 20 * 1024 * 1024;
    // Fail first 7 unlink calls (> REAPER_RETRY_MAX == 5!), then allow real `remove_file`.
    cfg.unlink_hook = Some(Arc::new(move |path| {
        let n = ua.fetch_add(1, Ordering::AcqRel);
        if n < 7 {
            Err(std::io::Error::from_raw_os_error(libc::EIO))
        } else {
            fs::remove_file(path)
        }
    }));

    let store = NvmeStore::open(cfg, 4400);
    let seg_paths = store.active_epoch().unwrap().segment_paths();
    assert!(store.trip_circuit_breaker());

    // Wait for background reaper / pending retry sweep to overcome the first 7 transient EIOs.
    assert!(
        wait_until(Duration::from_secs(5), || {
            store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
                && seg_paths.iter().all(|p| !p.exists())
        }),
        "epoch_reaper must retain and retry failed unlink paths until reserved_disk_bytes returns to 0"
    );
    assert!(unlink_attempts.load(Ordering::Acquire) >= 8);

    // Full-capacity `reopen()` now succeeds cleanly!
    let gen2 = store
        .reopen()
        .expect("reopen succeeds after transient unlink recovery");
    assert_eq!(gen2, 2);
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_concurrent_reopen_after_degraded_boot_returns_reopen_in_progress() {
    let dir = TestDir::new("degraded_boot_concurrent_reopen");
    fs::create_dir_all(dir.path()).unwrap();
    // Start with unsafe `0755` so boot enters `DisabledDegraded` with `lock_fd == None`.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let e_c = Arc::clone(&entered);
    let r_c = Arc::clone(&release);

    let mut cfg = small_store_config(dir.path());
    cfg.reopen_hook = Some(Arc::new(move |_| {
        e_c.wait();
        r_c.wait();
        Ok(())
    }));

    let store = Arc::new(NvmeStore::open(cfg, 4500));
    assert!(store.active_epoch().is_none());

    // Operator fixes directory permissions to `0700`, then two clients send `KVADMIN NVME REOPEN`.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();

    let s1 = Arc::clone(&store);
    let t1 = std::thread::spawn(move || s1.reopen());
    entered.wait();

    // Second concurrent `reopen()` MUST return `ReopenInProgress` (never `Io` / `flock` error!).
    assert_eq!(store.reopen(), Err(NvmeReopenError::ReopenInProgress));

    release.wait();
    let gen1 = t1.join().unwrap().expect("winner reopen succeeds");
    assert_eq!(gen1, 1);
    assert!(store.active_epoch().is_some());

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_reopen_racing_shutdown_drain_aborts_cleanly_and_unlinks_segments() {
    // Test BOTH points where `shutdown_drain()` can race `reopen()`:
    // Case A: `shutdown_drain()` starts while `reopen()` is paused in `reopen_hook`.
    // Case B: `shutdown_drain()` starts while `reopen()` is inside `build_epoch_on_disk`
    //         (simulated via `capacity_probe` barrier right before/during segment creation!).
    let dir = TestDir::new("reopen_shutdown_race");
    let store = Arc::new(NvmeStore::open(small_store_config(dir.path()), 4600));
    assert!(store.trip_circuit_breaker());
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));

    let probe_entered = Arc::new(Barrier::new(2));
    let probe_release = Arc::new(Barrier::new(2));
    let pe = Arc::clone(&probe_entered);
    let pr = Arc::clone(&probe_release);

    let s_reopen = Arc::clone(&store);
    let reopen_thread = std::thread::spawn(move || {
        // Note: `capacity_probe` runs INSIDE `build_epoch_on_disk` AFTER `reaper_tx` was already cloned!
        s_reopen.reopen_with_capacity_probe(move |_| {
            pe.wait();
            pr.wait();
            Ok(1024 * 1024 * 1024)
        })
    });

    // Wait until `reopen()` has already cloned `reaper_tx` and entered `build_epoch_on_disk`.
    probe_entered.wait();

    let s_shutdown = Arc::clone(&store);
    let shutdown_thread = std::thread::spawn(move || {
        s_shutdown.shutdown_drain(Duration::from_secs(5));
    });

    // Give `shutdown_drain()` a moment to set `shutting_down = true` and wait on `reopen_in_progress`.
    std::thread::sleep(Duration::from_millis(25));
    probe_release.wait();

    let reopen_res = reopen_thread.join().unwrap();
    shutdown_thread.join().unwrap();

    assert_eq!(reopen_res, Err(NvmeReopenError::Shutdown));
    assert!(
        store.active_epoch().is_none(),
        "shut-down store MUST NOT retain an active_epoch from a racing reopen()"
    );
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);

    let leftover_segs: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".seg"))
        .collect();
    assert!(
        leftover_segs.is_empty(),
        "racing reopen() on shutdown must unlink all newly created .seg files, found {leftover_segs:?}"
    );
}

#[test]
fn test_runtime_dir_permission_widening_blocks_reopen_until_restored() {
    let dir = TestDir::new("runtime_dir_chmod_reverify");
    let store = NvmeStore::open(small_store_config(dir.path()), 4700);
    assert!(store.trip_circuit_breaker());
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));

    // Simulate accidental `chmod 0755` on `kv-nvme-dir` while the daemon is already running.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();

    // `reopen()` MUST re-verify `0700` even though `resolved_dir` and `lock_fd` were cached at boot!
    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    assert_eq!(
        fs::symlink_metadata(dir.path()).unwrap().mode() & 0o7777,
        0o755,
        "failed reopen must never silently chmod existing directory"
    );

    // Restore `0700` -> `reopen()` now succeeds cleanly!
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let gen2 = store
        .reopen()
        .expect("reopen succeeds once 0700 is restored");
    assert_eq!(gen2, 2);

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_reopen_checks_cached_lock_permissions() {
    let dir = TestDir::new("lock_mode");
    let store =
        NvmeStore::open_with_capacity_probe(small_store_config(dir.path()), 4701, |_| Ok(0));
    assert!(store.active_epoch().is_none());
    let lock = dir.path().join(".kachedb-nvme.lock");
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o644)).unwrap();

    let err = store.reopen().unwrap_err();
    assert!(matches!(err, NvmeReopenError::Io(msg) if msg.contains("mode 0600")));
    assert_eq!(fs::symlink_metadata(&lock).unwrap().mode() & 0o7777, 0o644);

    fs::set_permissions(&lock, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(store.reopen().unwrap(), 1);
}

#[test]
fn test_shutdown_drain_honors_deadline_when_worker_stalls() {
    let dir = TestDir::new("shutdown_stalled_worker_deadline");
    let worker_entered = Arc::new(Barrier::new(2));
    let worker_release = Arc::new(Barrier::new(2));
    let we = Arc::clone(&worker_entered);
    let wr = Arc::clone(&worker_release);

    let mut cfg = small_store_config(dir.path());
    cfg.io_threads = 1;
    cfg.fault_injector = Some(Arc::new(move |io_dir, _gen, _seg, _off, _len| {
        if io_dir == IoDirection::Write {
            we.wait();
            wr.wait();
        }
        InjectedFault::None
    }));

    let boot_epoch = 5100;
    let store = NvmeStore::open(cfg, boot_epoch);
    let digest = [0x31u8; 32];
    let payload = vec![0x44u8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let handle = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    let (tx, rx) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &handle,
            Box::new(move |r| {
                let _ = tx.send(r);
            }),
        )
        .unwrap();
    worker_entered.wait();
    drop(handle);

    // `shutdown_drain(80ms)` MUST return promptly near its deadline instead of hanging forever!
    let t0 = Instant::now();
    store.shutdown_drain(Duration::from_millis(80));
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "shutdown_drain hung past deadline: elapsed={elapsed:?}"
    );

    // Unblock stalled worker; `src_buf` + `epoch` stayed valid until completion!
    worker_release.wait();
    rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));
}

#[test]
fn test_reopen_resets_breaker_before_epoch_publication_with_threshold_one() {
    let dir = TestDir::new("breaker_reset_before_publish");
    let mut cfg = small_store_config(dir.path());
    cfg.error_threshold = 1;
    cfg.fault_injector = Some(Arc::new(|_, _, _, _, _| InjectedFault::OsError(libc::EIO)));

    let boot_epoch = 5200;
    let store = NvmeStore::open(cfg, boot_epoch);
    let digest = [0x52u8; 32];
    let payload = vec![0x66u8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    // Error #1 on epoch 1 immediately trips epoch 1 (`error_threshold == 1`).
    let h1 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx1, rx1) = mpsc::channel();
    store
        .submit_spill(
            1,
            ram_src,
            &h1,
            Box::new(move |r| {
                let _ = tx1.send(r);
            }),
        )
        .unwrap();
    assert!(rx1.recv_timeout(Duration::from_secs(5)).unwrap().is_err());
    drop(h1);
    assert!(store.active_epoch().is_none());

    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));
    let gen2 = store.reopen().expect("reopen epoch 2");
    assert_eq!(gen2, 2);

    // Very first failing op on epoch 2 MUST also trip epoch 2 (proving breaker was armed before publish).
    let h2 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx2, rx2) = mpsc::channel();
    store
        .submit_spill(
            2,
            ram_src,
            &h2,
            Box::new(move |r| {
                let _ = tx2.send(r);
            }),
        )
        .unwrap();
    assert!(rx2.recv_timeout(Duration::from_secs(5)).unwrap().is_err());
    drop(h2);
    assert!(
        store.active_epoch().is_none(),
        "first EIO on reopened epoch with threshold=1 must trip immediately"
    );

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_failed_segment_provisioning_retains_charge_when_unlink_fails() {
    let dir = TestDir::new("partial_prov_unlink_charge");
    let fail_unlinks = Arc::new(AtomicBool::new(false));
    let fu = Arc::clone(&fail_unlinks);

    let mut cfg = small_store_config(dir.path());
    cfg.max_disk_bytes = 20 * 1024 * 1024;
    cfg.unlink_hook = Some(Arc::new(move |path| {
        if fu.load(Ordering::Acquire) {
            Err(std::io::Error::from_raw_os_error(libc::EIO))
        } else {
            fs::remove_file(path)
        }
    }));

    let boot_epoch = 5300;
    let store = NvmeStore::open(cfg, boot_epoch);
    assert!(store.trip_circuit_breaker());
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));

    // Pre-create a colliding `kachedb_nvme_<boot>_2_1.seg` file so `reopen()` (gen=2) creates
    // Segment 0 (`2_0.seg`) successfully and fails Segment 1 (`2_1.seg`) with `EEXIST`, while
    // `unlink_hook` fails to unlink `2_0.seg`!
    let blocker = dir
        .path()
        .join(format!("kachedb_nvme_{boot_epoch}_2_1.seg"));
    fs::write(&blocker, b"collision").unwrap();
    fail_unlinks.store(true, Ordering::Release);

    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    fs::remove_file(&blocker).unwrap();

    // Segment 0 (`2_0.seg`) failed to unlink -> its bytes MUST remain charged!
    let stranded_charge = store.metrics_snapshot().kv_nvme_reserved_disk_bytes;
    assert!(
        stranded_charge > 0,
        "failed segment cleanup must keep leftover segment charged until removed"
    );

    // Allow `unlink_hook` to succeed -> `epoch_reaper` reclaims `stranded_charge` back to 0!
    fail_unlinks.store(false, Ordering::Release);
    assert!(wait_until(Duration::from_secs(3), || {
        store.metrics_snapshot().kv_nvme_reserved_disk_bytes == 0
    }));

    // Subsequent `reopen()` (gen=3) now succeeds cleanly within cap!
    let gen3 = store
        .reopen()
        .expect("reopen gen 3 after reaper reclaims stranded segment");
    assert_eq!(gen3, 3);

    store.shutdown_drain(Duration::from_secs(5));
}

#[cfg(target_os = "macos")]
#[test]
fn test_macos_preallocate_failure_surfaces_and_degrades() {
    let dir = TestDir::new("macos_f_preallocate_enospc");
    let mut cfg = small_store_config(dir.path());
    // 1 PiB segment exceeds any real APFS volume while staying < i64::MAX; bypass statvfs check
    // so `preallocate_file` exercises `fcntl(F_PREALLOCATE)` failure handling directly!
    cfg.max_disk_bytes = 1u64 << 50;
    cfg.class_weights = [100, 0, 0];

    let store = NvmeStore::open_with_capacity_probe(cfg, 5400, |_| Ok(u64::MAX));
    assert!(
        store.active_epoch().is_none(),
        "failed macOS F_PREALLOCATE must degrade instead of creating sparse file via ftruncate"
    );
    assert_eq!(
        store.metrics_snapshot().kv_nvme_active_backend,
        NvmeBackendKind::DisabledDegraded
    );
    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_cross_store_slot_handle_rejected() {
    let dir_a = TestDir::new("cross_store_a");
    let dir_b = TestDir::new("cross_store_b");
    let boot_epoch = 5500;
    let store_a = NvmeStore::open(small_store_config(dir_a.path()), boot_epoch);
    let store_b = NvmeStore::open(small_store_config(dir_b.path()), boot_epoch);

    // Both stores are at `backend_gen == 1`!
    assert_eq!(store_a.metrics_snapshot().kv_nvme_backend_gen, 1);
    assert_eq!(store_b.metrics_snapshot().kv_nvme_backend_gen, 1);

    let digest = [0x71u8; 32];
    let payload = vec![0x22u8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let handle_a = store_a
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    // `store_b` MUST reject `handle_a` with `InvalidArgument`!
    let err_spill = store_b
        .submit_spill(1, ram_src, &handle_a, Box::new(|_| {}))
        .unwrap_err();
    assert!(matches!(err_spill, NvmeSubmitError::InvalidArgument(_)));

    let mut dst_buf =
        AlignedBuffer::new_zeroed(KvSlabClass::Kv64KB.slot_stride() as usize, 4096).unwrap();
    let ram_dst = unsafe {
        AlignedRamSliceMut::from_raw_parts(dst_buf.as_mut_ptr(), dst_buf.len(), digest).unwrap()
    };
    let err_prom = store_b
        .submit_promote(2, &handle_a, ram_dst, 5, Box::new(|_| {}))
        .unwrap_err();
    assert!(matches!(err_prom, NvmeSubmitError::InvalidArgument(_)));

    drop(handle_a);
    store_a.shutdown_drain(Duration::from_secs(5));
    store_b.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_worker_spawn_failure_keeps_store_degraded_without_segments() {
    let dir = TestDir::new("worker_spawn_failure");
    let mut cfg = small_store_config(dir.path());
    cfg.force_worker_spawn_failure = true;

    let store = NvmeStore::open(cfg, 5600);
    assert!(store.active_epoch().is_none());
    assert_eq!(
        store.metrics_snapshot().kv_nvme_active_backend,
        NvmeBackendKind::DisabledDegraded
    );
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);
    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    assert!(
        !dir.path().exists(),
        "must not create nvme_dir or segments without workers"
    );

    store.shutdown_drain(Duration::from_secs(5));
}

#[test]
fn test_io_worker_spawn_failure_disconnects_reaper_before_join() {
    let dir = TestDir::new("io_worker_spawn_failure");
    let mut cfg = small_store_config(dir.path());
    cfg.force_io_worker_spawn_failure = true;
    let (tx, rx) = mpsc::channel();
    let startup = std::thread::spawn(move || {
        let store = NvmeStore::open(cfg, 5601);
        tx.send(store.metrics_snapshot().kv_nvme_active_backend)
            .unwrap();
    });

    assert_eq!(
        rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        NvmeBackendKind::DisabledDegraded
    );
    startup.join().unwrap();
    assert!(!dir.path().exists());
}

#[test]
fn test_reopen_rejects_replacement_directory_with_same_path() {
    let dir = TestDir::new("replace_nvme_dir");
    let retired = TestDir::new("retired_nvme_dir");
    let cfg = small_store_config(dir.path());
    let store = NvmeStore::open_with_capacity_probe(cfg.clone(), 5602, |_| Ok(0));
    assert!(store.active_epoch().is_none());
    fs::rename(dir.path(), retired.path()).unwrap();

    let replacement = NvmeStore::open(cfg, 5603);
    let epoch = replacement.active_epoch().unwrap();
    let paths = epoch.segment_paths();
    assert!(matches!(store.reopen(), Err(NvmeReopenError::Io(_))));
    assert_eq!(store.metrics_snapshot().kv_nvme_reserved_disk_bytes, 0);
    assert!(paths.iter().all(|path| path.exists()));
}

#[test]
fn test_callback_panic_does_not_kill_io_worker_or_leak_inflight() {
    let dir = TestDir::new("callback_panic_isolated");
    let mut cfg = small_store_config(dir.path());
    cfg.io_threads = 1;

    let boot_epoch = 5700;
    let store = NvmeStore::open(cfg, boot_epoch);
    let digest = [0x88u8; 32];
    let payload = vec![0x3Cu8; 4096];
    let (src_buf, _) = make_ram_slot(KvSlabClass::Kv64KB, boot_epoch, 1, digest, &payload);
    let ram_src = unsafe {
        AlignedRamSliceRef::from_raw_parts(
            src_buf.as_ptr(),
            src_buf.len(),
            1,
            digest,
            payload.len() as u32,
        )
        .unwrap()
    };

    // Job 1 panics inside its completion callback on the ONLY worker thread!
    let h1 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    store
        .submit_spill(
            1,
            ram_src,
            &h1,
            Box::new(|_| {
                panic!("simulated completion callback panic");
            }),
        )
        .unwrap();

    // Job 2 MUST still execute and complete cleanly on the surviving worker, with zero leaked inflight!
    let h2 = store
        .allocate_slot(KvSlabClass::Kv64KB, payload.len() as u32)
        .unwrap();
    let (tx2, rx2) = mpsc::channel();
    store
        .submit_spill(
            2,
            ram_src,
            &h2,
            Box::new(move |r| {
                let _ = tx2.send(r);
            }),
        )
        .unwrap();
    rx2.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();

    // `accounting_guard` drops right after `on_complete` returns on the worker thread.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let snap = store.metrics_snapshot();
        if snap.kv_inflight_spill_ops == 0 && snap.kv_inflight_spill_bytes == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "inflight spill accounting did not drain after callback: ops={} bytes={}",
            snap.kv_inflight_spill_ops,
            snap.kv_inflight_spill_bytes
        );
        std::thread::yield_now();
    }

    drop(h2);
    drop(h1);
    store.shutdown_drain(Duration::from_secs(5));
}
