//! Milestone 2 (`U3`) integration & concurrency tests for `KvCacheOrchestrator` Tier 2 ↔ Tier 3
//! state machine, Clock-LRU cursor eviction, internal-node decoupling, reserve refill,
//! mid-spill cancellation, stale ticket finalization, and obsolete-epoch detachment (`C-04`, §4, §5).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use kachedb_kv::{
    AllocSlotReply, CommitGroupSpec, KvBlockTierStatus, KvCacheOrchestrator, KvError,
    KvOrchestratorConfig, PeerCreds, compute_v1_radix_scope_key,
};
use kachedb_nvme::{NvmeConfig, NvmeStore, PostIoHook};
use kachedb_proto_tensor::{
    EngineScheme, ExecConfigInput, GroupBlockKey, KvLayout, KvTensorDType, Kvb1Header,
    LogicalBlockKey, SglangOpaqueKey, compute_layer_group_range,
};
use kachedb_shm::{KvShmArenaConfig, KvShmArenaManager, KvSlabClass};

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TieredTestEnv {
    root: PathBuf,
    _mgr: Arc<KvShmArenaManager>,
    _nvme: Option<Arc<NvmeStore>>,
    orch: Arc<KvCacheOrchestrator>,
}

impl Drop for TieredTestEnv {
    fn drop(&mut self) {
        self.orch.shutdown(Duration::from_secs(3));
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fresh_root(tag: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("kdb_u3_{}_{}_{}", std::process::id(), tag, id));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test root");
    dir
}

fn peer(pid: u32) -> PeerCreds {
    PeerCreds {
        uid: 1000,
        gid: 1000,
        pid,
    }
}

fn make_v1_key(pos: u64, parent: [u8; 32], tokens: Vec<u32>, num_layers: u16) -> LogicalBlockKey {
    let ec = ExecConfigInput {
        rope_type: "llama3".into(),
        rope_base: 500_000.0,
        rope_factors: vec![1],
        sliding_window: 0,
        softcap: 0.0,
        attn_variant: 1,
        pos_emb_scheme: 1,
        kv_scale_mode: 0,
        static_scales: vec![],
    };
    LogicalBlockKey {
        namespace: "default".into(),
        engine_scheme: EngineScheme::VllmFixedBlock,
        model_id: "llama-3.1-8b".into(),
        weights_revision: "sha-main".into(),
        adapter_id: String::new(),
        adapter_revision: String::new(),
        exec_config_digest: ec.digest().expect("exec digest"),
        multimodal_hash: [0u8; 32],
        dtype: KvTensorDType::FP16,
        kv_layout: KvLayout::VllmV1,
        num_layers,
        num_heads: 1,
        head_dim: 2,
        block_size: 2,
        tp_rank: 0,
        tp_world_size: 1,
        pp_rank: 0,
        pp_world_size: 1,
        position_start: pos,
        parent_logical_digest: parent,
        tokens,
    }
}

fn make_v2_key(tag: &str) -> SglangOpaqueKey {
    SglangOpaqueKey {
        namespace: "default".into(),
        model_id: "llama-3.1-8b".into(),
        weights_revision: "sha-main".into(),
        adapter_id: String::new(),
        adapter_revision: String::new(),
        exec_config_digest: [0x42u8; 32],
        dtype: KvTensorDType::FP16,
        kv_layout: KvLayout::SglangHiCache,
        num_layers: 1,
        num_heads: 1,
        head_dim: 2,
        page_size: 2,
        tp_rank: 0,
        tp_world_size: 1,
        pp_rank: 0,
        pp_world_size: 1,
        sglang_page_hash: tag.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_group_slot(
    mgr: &KvShmArenaManager,
    alloc: &AllocSlotReply,
    logical_digest: [u8; 32],
    group_id: u16,
    expected_groups: u16,
    num_layers: u16,
    layout: KvLayout,
    fill_byte: u8,
) -> (CommitGroupSpec, Vec<u8>) {
    let (layer_start, layer_cnt) =
        compute_layer_group_range(num_layers, expected_groups, group_id).expect("group range");
    let group_digest = GroupBlockKey::digest(logical_digest, group_id, expected_groups);
    let payload_len = Kvb1Header::checked_payload_bytes(layer_cnt, 1, 2, 2, KvTensorDType::FP16)
        .expect("bytes") as usize;
    let payload: Vec<u8> = (0..payload_len)
        .map(|i| fill_byte.wrapping_add(i as u8))
        .collect();
    let hdr = Kvb1Header::new_with_payload(
        group_digest,
        KvTensorDType::FP16,
        layout,
        group_id,
        expected_groups,
        layer_start,
        layer_cnt,
        2,
        1,
        2,
        alloc.boot_epoch_id,
        alloc.generation,
        &payload,
    )
    .expect("valid header");
    // SAFETY: Exclusively owned write lease slot during test setup.
    unsafe {
        mgr.arena(alloc.arena_id)
            .expect("arena")
            .write_slot_frame(alloc.slot_idx, &hdr, &payload)
            .expect("write slot");
    }
    (
        CommitGroupSpec {
            write_lease_id: alloc.lease_id,
            layer_group_id: group_id,
            payload_bytes: hdr.payload_bytes,
            crc32: hdr.crc32,
        },
        payload,
    )
}

fn wait_until<F: FnMut() -> bool>(timeout: Duration, mut cond: F) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if cond() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(cond(), "condition did not converge within {timeout:?}");
}

fn pressure_env(tag: &str, metadata_max_bytes: u64, nvme_active: bool) -> TieredTestEnv {
    pressure_env_with_hook(tag, metadata_max_bytes, nvme_active, None)
}

fn pressure_env_with_hook(
    tag: &str,
    metadata_max_bytes: u64,
    nvme_active: bool,
    post_io_hook: Option<PostIoHook>,
) -> TieredTestEnv {
    let root = fresh_root(tag);
    let shm_dir = root.join("shm");
    std::fs::create_dir(&shm_dir).unwrap();
    let mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: tag.into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 95,
            low_watermark: 85,
            promotion_reserve_pct: 10,
            nvme_active,
        })
        .unwrap(),
    );
    let nvme = nvme_active.then(|| {
        Arc::new(NvmeStore::open(
            NvmeConfig {
                nvme_dir: root.join("nvme"),
                max_disk_bytes: 8 * 1024 * 1024,
                class_weights: [100, 0, 0],
                direct_io: false,
                post_io_hook,
                ..NvmeConfig::default()
            },
            mgr.boot_epoch_id(),
        ))
    });
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&mgr),
        nvme.clone(),
        KvOrchestratorConfig {
            metadata_max_bytes,
            high_watermark: 95,
            low_watermark: 85,
            ..KvOrchestratorConfig::default()
        },
    ));
    orch.kv_hello(peer(911), 1, "pressure", "default").unwrap();
    TieredTestEnv {
        root,
        _mgr: mgr,
        _nvme: nvme,
        orch,
    }
}

fn commit_pressure_block(
    env: &TieredTestEnv,
    key: &LogicalBlockKey,
    op: u64,
    groups: u16,
) -> [u8; 32] {
    let digest = key.digest().unwrap();
    let alloc = env
        .orch
        .kv_alloc(peer(911), "pressure", op, "default", 0, groups as usize)
        .unwrap();
    let specs: Vec<_> = alloc
        .iter()
        .enumerate()
        .map(|(id, alloc)| {
            write_group_slot(
                &env._mgr,
                alloc,
                digest,
                id as u16,
                groups,
                key.num_layers,
                KvLayout::VllmV1,
                8,
            )
            .0
        })
        .collect();
    env.orch
        .kv_commit(
            peer(911),
            "pressure",
            op + 1,
            "default",
            1,
            digest,
            groups,
            &key.encode_canonical().unwrap(),
            &specs,
        )
        .unwrap();
    digest
}

#[test]
fn allocation_shortfall_spills_even_below_the_high_watermark() {
    let env = pressure_env("alloc-pressure", 1024 * 1024, true);
    let arena = env._mgr.arena(0).unwrap();
    let capacity = arena.allocator.lock().kvalloc_available_slots();
    for id in 0..capacity {
        let key = make_v1_key(0, [0; 32], vec![id, id + 100], 1);
        commit_pressure_block(&env, &key, 2 * u64::from(id) + 1, 1);
    }
    let op = 2 * u64::from(capacity) + 1;
    assert_eq!(env.orch.metrics_snapshot().kv_spills_total, 0);
    assert!(matches!(
        env.orch
            .kv_alloc(peer(911), "pressure", op, "default", 0, 2),
        Err(KvError::RamExhausted),
    ));
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().kvalloc_available_slots() >= 2
    });
    let leases = env
        .orch
        .kv_alloc(peer(911), "pressure", op, "default", 0, 2)
        .unwrap();
    assert_eq!(leases.len(), 2);
    let allocator = arena.allocator.lock();
    assert!(allocator.free_slots() >= allocator.reserve_slots());
}

#[test]
fn multi_group_prefetch_shortfall_makes_room_for_a_retry() {
    let env = pressure_env("prefetch-pressure", 1024 * 1024, true);
    let arena = env._mgr.arena(0).unwrap();
    let capacity = arena.allocator.lock().kvalloc_available_slots();
    let key = make_v1_key(0, [0; 32], vec![1, 2], 3);
    let digest = commit_pressure_block(&env, &key, 1, 3);
    assert_eq!(env.orch.submit_spills_for_class(KvSlabClass::Kv64KB, 3), 3);
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().kvalloc_available_slots() == capacity
    });
    for id in 0..capacity {
        let key = make_v1_key(0, [0; 32], vec![id + 10, id + 100], 1);
        commit_pressure_block(&env, &key, 2 * u64::from(id) + 3, 1);
    }
    assert_eq!(arena.allocator.lock().free_slots(), 2);
    let prefetch = || {
        env.orch
            .kv_prefetch(peer(911), "pressure", "default", &[digest])
            .unwrap()
    };
    assert_eq!(prefetch().rejected, 1);
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().free_slots() >= 3
    });
    assert_eq!(prefetch().queued, 1);
    wait_until(Duration::from_secs(3), || {
        env.orch.kv_status("default", &[digest]).unwrap() == [KvBlockTierStatus::Ram]
    });
}

#[test]
fn same_scope_sibling_fits_at_its_exact_metadata_cap() {
    let left = make_v1_key(0, [0; 32], vec![1, 2], 1);
    let right = make_v1_key(0, [0; 32], vec![3, 4], 1);
    let baseline = pressure_env("metadata-baseline", 1024 * 1024, false);
    commit_pressure_block(&baseline, &left, 1, 1);
    commit_pressure_block(&baseline, &right, 3, 1);
    let exact = baseline.orch.metrics_snapshot().kv_metadata_bytes;

    let tight = pressure_env("metadata-exact", exact, false);
    commit_pressure_block(&tight, &left, 1, 1);
    commit_pressure_block(&tight, &right, 3, 1);
    assert_eq!(tight.orch.metrics_snapshot().kv_metadata_bytes, exact);
}

#[test]
fn retained_radix_snapshot_and_entry_keep_their_metadata_charged() {
    let env = pressure_env("metadata-snapshot", 1024 * 1024, false);
    let key = make_v1_key(0, [0; 32], vec![1, 2], 1);
    let scope = compute_v1_radix_scope_key(&key);
    commit_pressure_block(&env, &key, 1, 1);
    let initial = env.orch.metrics_snapshot().kv_metadata_bytes;
    let snapshot = env
        .orch
        .radix_lookup_ready_prefix("default", scope, 1, &key.tokens, 2);
    let retained_entry = Arc::clone(&snapshot.manifests[0].entries[0]);
    commit_pressure_block(&env, &key, 3, 1);

    let with_snapshot = env.orch.metrics_snapshot();
    assert!(with_snapshot.kv_metadata_bytes > initial);
    assert_eq!(with_snapshot.kv_tier2_blocks, 1);
    drop(snapshot);
    assert_eq!(
        env.orch.metrics_snapshot().kv_metadata_bytes,
        with_snapshot.kv_metadata_bytes
    );
    drop(retained_entry);
    assert_eq!(env.orch.metrics_snapshot().kv_metadata_bytes, initial);
}

#[test]
fn spill_status_prefetch_promote_and_lease_bit_exact_roundtrip() {
    let root = fresh_root("roundtrip");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "rt0".into(),
            shm_dir,
            ram_max_mb: 1, // 15 Kv64KB slots, reserve = 2
            class_weights: [100, 0, 0],
            high_watermark: 80,
            low_watermark: 65,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 8 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 2,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(101);
    let hello = orch.kv_hello(p, 1, "w1", "default").unwrap();
    assert_eq!(hello.kv_mode, "nvme");

    // Commit a 2-group Mode B V1 block (`expected_groups = 2`, `num_layers = 2`).
    let allocs = orch.kv_alloc(p, "w1", 1, "default", 0, 2).unwrap();
    let initial_gens = [allocs[0].generation, allocs[1].generation];
    let k0 = make_v1_key(0, [0u8; 32], vec![11, 22], 2);
    let m0 = k0.encode_canonical().unwrap();
    let d0 = k0.digest().unwrap();
    let (g0, p0) = write_group_slot(&arena_mgr, &allocs[0], d0, 0, 2, 2, KvLayout::VllmV1, 0xA1);
    let (g1, p1) = write_group_slot(&arena_mgr, &allocs[1], d0, 1, 2, 2, KvLayout::VllmV1, 0xB2);
    orch.kv_commit(p, "w1", 2, "default", 1, d0, 2, &m0, &[g0, g1])
        .unwrap();

    assert_eq!(
        orch.kv_status("default", &[d0]).unwrap(),
        vec![KvBlockTierStatus::Ram]
    );

    // Clear clock_ref (first scan pass) and spill both groups to Tier 3 NVMe.
    let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 2);
    wait_until(Duration::from_secs(3), || {
        let snap = orch.metrics_snapshot();
        snap.kv_tier3_blocks == 2
            && snap.kv_tier2_blocks == 0
            && orch.kv_status("default", &[d0]).unwrap() == vec![KvBlockTierStatus::Nvme]
    });
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 2);
    assert_eq!(orch.metrics_snapshot().kv_tier2_blocks, 0);

    // KVLEASE must stop at non-RAM block (`contiguous_ready_blocks == 0`).
    let miss_lease = orch
        .kv_lease(p, "w1", 3, "default", 1, [0u8; 32], 0, &[d0])
        .unwrap();
    assert_eq!(miss_lease.contiguous_ready_blocks, 0);

    // KVPREFETCH promotes all groups of `d0` asynchronously back into Tier 2 RAM!
    let pf = orch
        .kv_prefetch(p, "w1", "default", &[d0, [0xFFu8; 32]])
        .unwrap();
    assert_eq!(pf.queued, 1);
    assert_eq!(pf.missing, 1);

    wait_until(Duration::from_secs(3), || {
        let snap = orch.metrics_snapshot();
        snap.kv_promotions_total == 2
            && snap.kv_tier3_blocks == 0
            && orch.kv_status("default", &[d0]).unwrap() == vec![KvBlockTierStatus::Ram]
    });
    assert_eq!(orch.metrics_snapshot().kv_promotions_total, 2);
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 0);

    // KVLEASE now succeeds with distinct rewritten RAM generations and bit-exact payloads!
    let hit = orch
        .kv_lease(p, "w1", 4, "default", 1, [0u8; 32], 0, &[d0])
        .unwrap();
    assert_eq!(hit.contiguous_ready_blocks, 1);
    assert_eq!(hit.blocks[0].groups.len(), 2);
    assert_eq!(orch.metrics_snapshot().kv_promotions_leased_total, 2);

    let arena = arena_mgr.arena(0).unwrap();
    for (idx, expected_payload) in [p0, p1].iter().enumerate() {
        let grp = &hit.blocks[0].groups[idx];
        assert!(
            grp.generation > initial_gens[idx] || grp.slot_idx != allocs[idx].slot_idx,
            "promoted slot must have fresh monotonic RAM header"
        );
        // SAFETY: Read lease pins the slot in `PublishedRam`.
        let verified_hdr = unsafe {
            arena_mgr
                .verify_slot_kvb1(grp.arena_id, grp.slot_idx, grp.generation)
                .expect("promoted KVB1 header + CRC32 must verify")
        };
        assert_eq!(verified_hdr.crc32, grp.crc32);
        let base_ptr = arena.slot_base_ptr(grp.slot_idx).unwrap();
        let mut actual = vec![0u8; expected_payload.len()];
        // SAFETY: Read lease pins `[base_ptr + 4096 .. + expected_payload.len()]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                base_ptr.add(4096),
                actual.as_mut_ptr(),
                expected_payload.len(),
            );
        }
        assert_eq!(&actual, expected_payload);
    }

    let r_ids: Vec<u64> = hit.blocks[0]
        .groups
        .iter()
        .map(|g| g.read_lease_id)
        .collect();
    assert_eq!(orch.kv_release(p, "w1", "default", &r_ids).unwrap(), 2);

    // Verify `# KVCache` info section contains all key metrics.
    let info = orch.info_kvcache_section();
    assert!(info.starts_with("# KVCache\r\n"));
    assert!(info.contains("kv_mode:nvme\r\n"));
    assert!(info.contains("kv_spills_total:2\r\n"));
    assert!(info.contains("kv_promotions_total:2\r\n"));
    assert!(info.contains("kv_promotions_leased_total:2\r\n"));

    // Leave a V1 radix-linked manifest on disk through shutdown.
    orch.submit_spills_for_class(KvSlabClass::Kv64KB, 2);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[d0]).unwrap() == vec![KvBlockTierStatus::Nvme]
    });
    let paths = nvme_store.active_epoch().unwrap().segment_paths();
    assert!(!paths.is_empty() && paths.iter().all(|path| path.exists()));
    orch.shutdown(Duration::from_secs(3));
    assert_eq!(
        nvme_store.backend_state().read().nvme_reserved_disk_bytes,
        0
    );
    assert!(paths.iter().all(|path| !path.exists()));
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 0);
}

#[test]
fn rejected_spill_frame_stays_pinned_until_its_read_lease_releases() {
    let root = fresh_root("invalid-spill");
    let shm_dir = root.join("shm");
    std::fs::create_dir(&shm_dir).unwrap();
    let mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "invalid".into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 80,
            low_watermark: 65,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let (io_done, io_done_rx) = std::sync::mpsc::channel();
    let (resume, resume_rx) = std::sync::mpsc::channel();
    let resume_rx = std::sync::Mutex::new(resume_rx);
    let nvme = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir: root.join("nvme"),
            max_disk_bytes: 8 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 1,
            direct_io: false,
            post_io_hook: Some(Arc::new(move |_| {
                let _ = io_done.send(());
                let _ = resume_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(3));
            })),
            ..NvmeConfig::default()
        },
        mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&mgr),
        Some(Arc::clone(&nvme)),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&mgr),
        _nvme: Some(nvme),
        orch: Arc::clone(&orch),
    };
    let p = peer(122);
    orch.kv_hello(p, 1, "w1", "default").unwrap();
    let alloc = orch.kv_alloc(p, "w1", 1, "default", 0, 1).unwrap();
    let key = make_v2_key("invalid-spill-page");
    let digest = key.digest().unwrap();
    let (group, payload) = write_group_slot(
        &mgr,
        &alloc[0],
        digest,
        0,
        1,
        1,
        KvLayout::SglangHiCache,
        42,
    );
    orch.kv_commit(
        p,
        "w1",
        2,
        "default",
        2,
        digest,
        1,
        &key.encode_canonical().unwrap(),
        &[group],
    )
    .unwrap();

    let arena = mgr.arena(alloc[0].arena_id).unwrap();
    let base = arena.slot_base_ptr(alloc[0].slot_idx).unwrap();
    // SAFETY: The only published slot is below the watermark. No caller or I/O worker
    // reads it until the test requests a spill. Change one byte to simulate a CRC mismatch.
    unsafe { base.add(4096).write(payload[0] ^ 1) };
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    io_done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let read = orch
        .kv_lease(p, "w1", 3, "default", 2, [0; 32], 0, &[digest])
        .unwrap();
    assert_eq!(read.contiguous_ready_blocks, 1);
    resume.send(()).unwrap();

    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[digest]).unwrap() == vec![KvBlockTierStatus::Miss]
    });
    let retry = orch
        .kv_lease(p, "w1", 4, "default", 2, [0; 32], 0, &[digest])
        .unwrap();
    assert_eq!(retry.contiguous_ready_blocks, 0);
    assert_eq!(
        orch.kv_prefetch(p, "w1", "default", &[digest])
            .unwrap()
            .missing,
        1
    );
    assert_eq!(arena.allocator.lock().used_slots(), 1);
    let lease_id = read.blocks[0].groups[0].read_lease_id;
    assert_eq!(orch.kv_release(p, "w1", "default", &[lease_id]).unwrap(), 1);
    assert_eq!(arena.allocator.lock().used_slots(), 0);
}

#[test]
fn mid_spill_kvlease_cancels_spill_and_stale_ticket_races_with_last_kvrelease() {
    let root = fresh_root("midspill");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let entered_io = Arc::new(Barrier::new(2));
    let release_io = Arc::new(Barrier::new(2));
    let pause_enabled = Arc::new(AtomicBool::new(true));

    let entered_c = Arc::clone(&entered_io);
    let release_c = Arc::clone(&release_io);
    let pause_c = Arc::clone(&pause_enabled);

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "ms0".into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 80,
            low_watermark: 65,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let total_slots = arena_mgr.arena(0).unwrap().slot_count;

    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 8 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 1,
            direct_io: false,
            post_io_hook: Some(Arc::new(move |_op_id| {
                if pause_c.load(Ordering::Acquire) {
                    entered_c.wait();
                    release_c.wait();
                }
            })),
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(102);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    let a0 = orch.kv_alloc(p, "w1", 1, "default", 0, 1).unwrap();
    let k0 = make_v2_key("mid-spill-page");
    let m0 = k0.encode_canonical().unwrap();
    let d0 = k0.digest().unwrap();
    let (g0, _) = write_group_slot(
        &arena_mgr,
        &a0[0],
        d0,
        0,
        1,
        1,
        KvLayout::SglangHiCache,
        0x33,
    );
    orch.kv_commit(p, "w1", 2, "default", 2, d0, 1, &m0, &[g0])
        .unwrap();

    // Trigger spill -> worker pauses inside `post_io_hook` while `d0` is in `Spilling`.
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    entered_io.wait();

    // Mid-spill `KVSTATUS` still reports `RAM`, and `KVLEASE` hits immediately & marks `cancelled = true`!
    assert_eq!(
        orch.kv_status("default", &[d0]).unwrap(),
        vec![KvBlockTierStatus::Ram]
    );
    let leased = orch
        .kv_lease(p, "w1", 3, "default", 2, [0u8; 32], 0, &[d0])
        .unwrap();
    assert_eq!(leased.contiguous_ready_blocks, 1);
    let read_id = leased.blocks[0].groups[0].read_lease_id;

    // Now ALSO supersede `d0` with a new commit while BOTH the read lease AND the stale spill ticket are active!
    let a1 = orch.kv_alloc(p, "w1", 4, "default", 0, 1).unwrap();
    let (g1, _) = write_group_slot(
        &arena_mgr,
        &a1[0],
        d0,
        0,
        1,
        1,
        KvLayout::SglangHiCache,
        0x44,
    );
    orch.kv_commit(p, "w1", 5, "default", 2, d0, 1, &m0, &[g1])
        .unwrap();

    // Race the stale spill completion (`release_io.wait()`) concurrently with the last `KVRELEASE`!
    pause_enabled.store(false, Ordering::Release);
    std::thread::scope(|s| {
        let orch_rel = Arc::clone(&orch);
        let rel_thread =
            s.spawn(move || orch_rel.kv_release(p, "w1", "default", &[read_id]).unwrap());
        release_io.wait();
        assert_eq!(rel_thread.join().unwrap(), 1);
    });

    // Wait for `complete_spill` callback to finish and assert single-owner accounting:
    // Exactly 1 live block (`g1`) remains in Tier 2 RAM, 0 in Tier 3 NVMe, `spills_cancelled_total == 1`,
    // and `free_slots == total_slots - 1` (superseded slot freed ONCE, never double-freed or leaked!).
    wait_until(Duration::from_secs(3), || {
        orch.metrics_snapshot().kv_spills_cancelled_total == 1
            && arena_mgr.arena(0).unwrap().allocator.lock().free_slots() == total_slots - 1
    });
    assert_eq!(orch.metrics_snapshot().kv_tier2_blocks, 1);
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 0);
}

#[test]
fn promotion_queue_rejection_rolls_back_to_nvme_without_leaking_ram_slot() {
    let root = fresh_root("qfull");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let block_reads = Arc::new(AtomicBool::new(false));
    let entered_c = Arc::clone(&entered);
    let release_c = Arc::clone(&release);
    let block_c = Arc::clone(&block_reads);

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "qf0".into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 95,
            low_watermark: 80,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let total_slots = arena_mgr.arena(0).unwrap().slot_count;

    // 1 I/O worker + queue_depth = 1 => 1 paused op in worker + 1 queued op fills channel; 3rd rejects with QueueFull!
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 8 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 1,
            queue_depth: 1,
            direct_io: false,
            post_io_hook: Some(Arc::new(move |_| {
                if block_c.swap(false, Ordering::AcqRel) {
                    entered_c.wait();
                    release_c.wait();
                }
            })),
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 95,
            low_watermark: 80,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(103);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    // Commit 3 V2 blocks and spill all 3 to Tier 3 NVMe.
    let mut digests = Vec::new();
    let mut op = 1u64;
    for i in 0..3 {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let k = make_v2_key(&format!("qf-{i}"));
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(
            &arena_mgr,
            &a[0],
            d,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            i as u8,
        );
        orch.kv_commit(p, "w1", op, "default", 2, d, 1, &m, &[g])
            .unwrap();
        op += 1;
        digests.push(d);
    }
    wait_until(Duration::from_secs(3), || {
        let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 3);
        orch.kv_status("default", &digests).unwrap()
            == vec![
                KvBlockTierStatus::Nvme,
                KvBlockTierStatus::Nvme,
                KvBlockTierStatus::Nvme,
            ]
    });

    // Pause the 1st promotion inside the single I/O worker, enqueue 2nd into `queue_depth = 1`,
    // and assert 3rd `KVPREFETCH` gets `QueueFull` -> rolls back `Promoting -> Nvme` with 0 leaked RAM!
    block_reads.store(true, Ordering::Release);
    let pf1 = orch.kv_prefetch(p, "w1", "default", &[digests[0]]).unwrap();
    assert_eq!(pf1.queued, 1);
    entered.wait();

    let pf2 = orch.kv_prefetch(p, "w1", "default", &[digests[1]]).unwrap();
    assert_eq!(pf2.queued, 1);

    let pf3 = orch.kv_prefetch(p, "w1", "default", &[digests[2]]).unwrap();
    assert_eq!(pf3.rejected, 1);
    assert_eq!(
        orch.kv_status("default", &[digests[2]]).unwrap(),
        vec![KvBlockTierStatus::Nvme],
        "rejected promotion must roll back to Nvme (not stuck in Promoting)"
    );
    assert!(orch.metrics_snapshot().kv_promote_queue_rejections >= 1);

    // Unblock worker so pf1 & pf2 finish; verify exact free RAM slots (`total_slots - 2` for the 2 promoted blocks).
    release.wait();
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &digests).unwrap()
            == vec![
                KvBlockTierStatus::Ram,
                KvBlockTierStatus::Ram,
                KvBlockTierStatus::Nvme,
            ]
    });
    assert_eq!(
        arena_mgr.arena(0).unwrap().allocator.lock().free_slots(),
        total_slots - 2
    );
}

#[test]
fn obsolete_nvme_handle_final_arc_detached_by_kvprefetch_and_100pct_reopen_succeeds() {
    let root = fresh_root("obsolete_prefetch");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "obs0".into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 95,
            low_watermark: 80,
            promotion_reserve_pct: 20, // reserve = 3 when NVMe active, 0 when degraded
            nvme_active: true,
        })
        .unwrap(),
    );

    // Tightly cap `max_disk_bytes` at 1 MiB so ONLY ONE epoch (100% of cap) fits on disk at a time!
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 1,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 95,
            low_watermark: 80,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(104);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    let a0 = orch.kv_alloc(p, "w1", 1, "default", 0, 1).unwrap();
    let k0 = make_v2_key("obs-final-arc");
    let m0 = k0.encode_canonical().unwrap();
    let d0 = k0.digest().unwrap();
    let (g0, _) = write_group_slot(
        &arena_mgr,
        &a0[0],
        d0,
        0,
        1,
        1,
        KvLayout::SglangHiCache,
        0x7E,
    );
    orch.kv_commit(p, "w1", 2, "default", 2, d0, 1, &m0, &[g0])
        .unwrap();

    let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[d0]).unwrap() == vec![KvBlockTierStatus::Nvme]
    });

    // Trip circuit breaker directly on `nvme_store` WITHOUT waking background retirement sweep yet,
    // so `d0`'s `BlockEntry` holds the FINAL strong `Arc<NvmeBackendEpoch>`!
    assert!(nvme_store.trip_circuit_breaker());
    assert_eq!(orch.current_kv_mode(), "runtime_degraded");

    // Because `d0` still pins epoch 1's disk reservation (100% of cap), `KVADMIN NVME REOPEN`
    // MUST reject with `NvmeDrainingCapacityExceeded`!
    assert_eq!(
        orch.kv_admin_nvme_reopen().unwrap_err(),
        KvError::NvmeDrainingCapacityExceeded
    );

    // Now invoke `kv_prefetch` on `d0`! It acquires `backend_state.read()`, detaches the obsolete
    // `NvmeSlotHandle` (the final `Arc<NvmeBackendEpoch>`), and drops it OUTSIDE `backend_state.read()`
    // with ZERO self-deadlock, handing close+unlink to `epoch_reaper`!
    let pf = orch.kv_prefetch(p, "w1", "default", &[d0]).unwrap();
    assert_eq!(pf.missing, 1);
    assert!(orch.metrics_snapshot().kv_nvme_old_epoch_detached >= 1);

    // Wait for `epoch_reaper` to finish close+unlink and release `draining_disk_bytes` -> 0.
    wait_until(Duration::from_secs(3), || {
        orch.metrics_snapshot().kv_nvme_draining_disk_bytes == 0
    });

    // Full-size (100% of cap) `KVADMIN NVME REOPEN` now succeeds immediately!
    let gen2 = orch.kv_admin_nvme_reopen().unwrap();
    assert_eq!(gen2, 2);
    assert_eq!(orch.current_kv_mode(), "nvme");
    assert_eq!(
        arena_mgr.arena(0).unwrap().allocator.lock().reserve_slots(),
        3
    );
    assert_eq!(
        orch.kv_admin_nvme_reopen().unwrap_err(),
        KvError::NvmeAlreadyActive
    );
}

#[test]
fn full_nvme_class_of_internal_radix_nodes_with_ram_descendants_evicts_cleanly() {
    let root = fresh_root("internal_evict");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "ie0".into(),
            shm_dir,
            ram_max_mb: 1,
            class_weights: [100, 0, 0],
            high_watermark: 95,
            low_watermark: 80,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );

    // Provision a tiny NVMe segment (~2 Kv64KB slots: 2 * 68 KiB + header ~= 200 KiB).
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 200 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 1,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 95,
            low_watermark: 80,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(105);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    // Build V1 chain: root (pos 0, [1,2]) -> mid (pos 2, [3,4]) -> leaf_a (pos 4, [5,6]) & divergent leaf_b (pos 4, [5,99]).
    let k_root = make_v1_key(0, [0u8; 32], vec![1, 2], 1);
    let d_root = k_root.digest().unwrap();
    let scope = compute_v1_radix_scope_key(&k_root);

    let k_mid = make_v1_key(2, d_root, vec![3, 4], 1);
    let d_mid = k_mid.digest().unwrap();

    let k_leaf_a = make_v1_key(4, d_mid, vec![5, 6], 1);
    let d_leaf_a = k_leaf_a.digest().unwrap();

    let k_leaf_b = make_v1_key(4, d_mid, vec![5, 99], 1); // shares first token `5` with `leaf_a`!
    let d_leaf_b = k_leaf_b.digest().unwrap();

    let mut op = 1u64;
    for (idx, k) in [&k_root, &k_mid, &k_leaf_a, &k_leaf_b].iter().enumerate() {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::VllmV1, idx as u8);
        orch.kv_commit(p, "w1", op, "default", 1, d, 1, &m, &[g])
            .unwrap();
        op += 1;
    }

    // Both divergent siblings resolve cleanly in `radix_lookup_ready_prefix`!
    assert_eq!(
        orch.radix_lookup_ready_prefix("default", scope, 1, &[1, 2, 3, 4, 5, 6], 2)
            .matched_tokens,
        6
    );
    assert_eq!(
        orch.radix_lookup_ready_prefix("default", scope, 1, &[1, 2, 3, 4, 5, 99], 2)
            .matched_tokens,
        6
    );

    // Pin the two RAM leaf descendants (`leaf_a`, `leaf_b`) so ONLY internal nodes (`root`, `mid`) can spill!
    let l_a = orch
        .kv_lease(p, "w1", op, "default", 1, d_mid, 4, &[d_leaf_a])
        .unwrap();
    op += 1;
    let l_b = orch
        .kv_lease(p, "w1", op, "default", 1, d_mid, 4, &[d_leaf_b])
        .unwrap();
    op += 1;
    assert_eq!(l_a.contiguous_ready_blocks, 1);
    assert_eq!(l_b.contiguous_ready_blocks, 1);

    // Spill `root` and `mid` (internal nodes!) to fill 100% of the 2-slot NVMe segment.
    let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 2);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[d_root, d_mid]).unwrap()
            == vec![KvBlockTierStatus::Nvme, KvBlockTierStatus::Nvme]
    });

    // Prefix lookup MUST stop at `0` because `root` is no longer in RAM (even though `leaf_a` is in RAM!).
    assert_eq!(
        orch.radix_lookup_ready_prefix("default", scope, 1, &[1, 2, 3, 4, 5, 6], 2)
            .matched_tokens,
        0
    );

    // Now commit another independent root block `k_extra` and spill it into the FULL NVMe class
    // whose ONLY NVMe residents (`root`, `mid`) are internal nodes with live RAM descendants!
    let k_extra = make_v1_key(0, [0u8; 32], vec![77, 88], 1);
    let d_extra = k_extra.digest().unwrap();
    let a_ex = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
    op += 1;
    let (g_ex, _) = write_group_slot(
        &arena_mgr,
        &a_ex[0],
        d_extra,
        0,
        1,
        1,
        KvLayout::VllmV1,
        0xEE,
    );
    orch.kv_commit(
        p,
        "w1",
        op,
        "default",
        1,
        d_extra,
        1,
        &k_extra.encode_canonical().unwrap(),
        &[g_ex],
    )
    .unwrap();
    op += 1;

    let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[d_extra]).unwrap() == vec![KvBlockTierStatus::Nvme]
    });
    assert!(
        orch.metrics_snapshot().kv_evictions_nvme_total >= 1,
        "internal radix node in full NVMe class must evict to Empty despite live RAM descendants"
    );

    // Re-commit `root` and promote/re-commit `mid` -> repopulates `Empty` topology node in place!
    for k in [&k_root, &k_mid] {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::VllmV1, 0x99);
        orch.kv_commit(
            p,
            "w1",
            op,
            "default",
            1,
            d,
            1,
            &k.encode_canonical().unwrap(),
            &[g],
        )
        .unwrap();
        op += 1;
    }
    assert_eq!(
        orch.radix_lookup_ready_prefix("default", scope, 1, &[1, 2, 3, 4, 5, 99], 2)
            .matched_tokens,
        6
    );
}

#[test]
fn clock_lru_cursor_advances_past_64_plus_pinned_heads_and_ram_only_eviction() {
    let root = fresh_root("pinned64");
    let shm_dir = root.join("shm");
    std::fs::create_dir_all(&shm_dir).unwrap();

    // 7 MiB for Kv64KB (stride 68 KiB) => 105 slots!
    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "p64".into(),
            shm_dir,
            ram_max_mb: 7,
            class_weights: [100, 0, 0],
            high_watermark: 80,
            low_watermark: 65,
            promotion_reserve_pct: 10,
            nvme_active: false,
        })
        .unwrap(),
    );
    let slot_count = arena_mgr.arena(0).unwrap().slot_count as usize;
    assert!(slot_count >= 100);

    let orch = Arc::new(KvCacheOrchestrator::new(
        Arc::clone(&arena_mgr),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: None,
        orch: Arc::clone(&orch),
    };

    let p = peer(106);
    assert_eq!(
        orch.kv_hello(p, 1, "w1", "default").unwrap().kv_mode,
        "ram_only"
    );

    let mut op = 1u64;
    // Commit `slot_count` blocks, pinning the first 70 (`> 64` CLOCK_SCAN_BATCH_K!) with read leases!
    for i in 0..slot_count {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let k = make_v2_key(&format!("blk-{i}"));
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::SglangHiCache, 0x11);
        orch.kv_commit(p, "w1", op, "default", 2, d, 1, &m, &[g])
            .unwrap();
        op += 1;

        if i < 70 {
            let leased = orch
                .kv_lease(p, "w1", op, "default", 2, [0u8; 32], 0, &[d])
                .unwrap();
            op += 1;
            assert_eq!(leased.contiguous_ready_blocks, 1);
        }
    }
    assert_eq!(arena_mgr.arena(0).unwrap().allocator.lock().free_slots(), 0);

    // Request 5 new slots: cursor-advancing Clock-LRU MUST advance past all 70 pinned head entries
    // and evict 5 unpinned tail entries!
    let reclaimed_alloc = orch.kv_alloc(p, "w1", op, "default", 0, 5).unwrap();
    op += 1;
    assert_eq!(reclaimed_alloc.len(), 5);
    assert_eq!(orch.metrics_snapshot().kv_evictions_ram_total, 5);
    assert!(orch.metrics_snapshot().kv_evict_noprogress_pinned >= 1);

    // Exhaust all remaining unpinned slots with write leases and assert `RamExhausted` once 100% held!
    let rem_unpinned = slot_count - 70 - 5;
    if rem_unpinned > 0 {
        let _ = orch
            .kv_alloc(p, "w1", op, "default", 0, rem_unpinned)
            .unwrap();
        op += 1;
    }
    assert_eq!(
        orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap_err(),
        KvError::RamExhausted
    );
    assert!(orch.metrics_snapshot().kv_offload_admission_drops >= 1);
}

#[test]
fn promotion_reserve_active_refill_restores_reserve_free_slots() {
    let root = fresh_root("refill");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "rf0".into(),
            shm_dir,
            ram_max_mb: 1, // 15 slots, reserve = 3 (20%)
            class_weights: [100, 0, 0],
            high_watermark: 95,
            low_watermark: 85,
            promotion_reserve_pct: 20,
            nvme_active: true,
        })
        .unwrap(),
    );
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 8 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 2,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 95,
            low_watermark: 85,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(107);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    let slot_count = arena_mgr.arena(0).unwrap().slot_count as usize; // 15
    let reserve = arena_mgr.arena(0).unwrap().allocator.lock().reserve_slots() as usize; // 3
    let working_cap = slot_count - reserve; // 12

    // Commit `working_cap` blocks, spill 2 of them to NVMe, then fill the freed 2 working slots with new commits
    // so `free_slots == reserve` (3) and 2 blocks sit on NVMe!
    let mut op = 1u64;
    let mut spilled_digests = Vec::new();
    for i in 0..working_cap {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let k = make_v2_key(&format!("rf-{i}"));
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::SglangHiCache, 0x22);
        orch.kv_commit(p, "w1", op, "default", 2, d, 1, &m, &[g])
            .unwrap();
        op += 1;
        if i < 2 {
            spilled_digests.push(d);
        }
    }
    let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 2);
    wait_until(Duration::from_secs(3), || {
        orch.metrics_snapshot().kv_tier3_blocks == 2
    });

    for i in 0..2 {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let k = make_v2_key(&format!("rf-fill-{i}"));
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::SglangHiCache, 0x33);
        orch.kv_commit(p, "w1", op, "default", 2, d, 1, &m, &[g])
            .unwrap();
        op += 1;
    }
    assert_eq!(
        orch.metrics_snapshot().kv_tier2_reserve_free_slots_by_class[0],
        reserve as u32
    );

    // Promote the 2 NVMe blocks into the promotion reserve -> coordinator MUST automatically
    // refill the promotion reserve back to `reserve` (`3`) by spilling 2 cold RAM blocks!
    let pf = orch
        .kv_prefetch(p, "w1", "default", &spilled_digests)
        .unwrap();
    assert_eq!(pf.queued, 2);

    wait_until(Duration::from_secs(3), || {
        let _ = orch.run_maintenance_tick();
        orch.metrics_snapshot().kv_promotions_total == 2
            && orch.metrics_snapshot().kv_tier2_reserve_free_slots_by_class[0] == reserve as u32
    });
}

#[test]
fn old_epoch_retirement_sweeps_over_130_same_shard_entries_and_reopens_without_spin() {
    let root = fresh_root("p0_sweep135");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    // 10 MiB RAM => 150 slots in Kv64KB; 10 MiB NVMe => 100% single-epoch capacity!
    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "sw135".into(),
            shm_dir,
            ram_max_mb: 10,
            class_weights: [100, 0, 0],
            high_watermark: 99,
            low_watermark: 90,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 10 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 2,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 99,
            low_watermark: 90,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(201);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    // Generate 135 distinct keys that ALL land in shard 0 (`digest[0] & 63 == 0`)!
    let mut same_shard_keys = Vec::with_capacity(135);
    let mut nonce = 0u64;
    while same_shard_keys.len() < 135 {
        let k = make_v2_key(&format!("s0-{nonce}"));
        nonce += 1;
        let d = k.digest().unwrap();
        if (d[0] & 63) == 0 {
            same_shard_keys.push((k, d));
        }
    }

    let mut op = 1u64;
    for (i, (k, d)) in same_shard_keys.iter().enumerate() {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let m = k.encode_canonical().unwrap();
        let (g, _) = write_group_slot(
            &arena_mgr,
            &a[0],
            *d,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            0x41,
        );
        orch.kv_commit(p, "w1", op, "default", 2, *d, 1, &m, &[g])
            .unwrap();
        op += 1;

        // Spill periodically so RAM never runs out while accumulating 135 NVMe blocks in shard 0.
        if (i + 1) % 30 == 0 || i + 1 == 135 {
            wait_until(Duration::from_secs(5), || {
                let _ = orch.submit_spills_for_class(KvSlabClass::Kv64KB, 35);
                orch.metrics_snapshot().kv_tier3_blocks as usize == i + 1
            });
        }
    }
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 135);

    // Trip NVMe -> `draining_disk_bytes > 0` across >128 entries in shard 0!
    nvme_store.trip_circuit_breaker();
    orch.run_maintenance_tick();

    // Wait for bounded retirement sweeps + `epoch_reaper` to detach all 135 entries and reclaim 100% disk!
    wait_until(Duration::from_secs(5), || {
        let _ = orch.run_maintenance_tick();
        let snap = orch.metrics_snapshot();
        snap.kv_nvme_old_epoch_detached == 135 && snap.kv_nvme_draining_disk_bytes == 0
    });

    // Once drained, `run_maintenance_tick()` MUST return `false` (zero CPU spin) and full-cap reopen succeeds!
    assert!(!orch.run_maintenance_tick());
    let new_gen = orch
        .kv_admin_nvme_reopen()
        .expect("100%-cap reopen succeeds");
    assert!(new_gen >= 2);
}

#[test]
fn watermark_spiller_stops_at_low_watermark_without_wiping_tier2_ram() {
    let root = fresh_root("p1_low_wm");
    let shm_dir = root.join("shm");
    let nvme_dir = root.join("nvme");
    std::fs::create_dir_all(&shm_dir).unwrap();

    // 2 MiB RAM => 30 slots in Kv64KB (`reserve = 3`, `high = 80%` => 24, `low = 50%` => 15).
    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "wm30".into(),
            shm_dir,
            ram_max_mb: 2,
            class_weights: [100, 0, 0],
            high_watermark: 80,
            low_watermark: 50,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let slot_count = arena_mgr.arena(0).unwrap().slot_count; // 30
    let target_low = (u64::from(slot_count) * 50) / 100; // 15
    let high_slots = ((u64::from(slot_count) * 80) / 100) as usize; // 24

    let nvme_store = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir,
            max_disk_bytes: 16 * 1024 * 1024,
            class_weights: [100, 0, 0],
            io_threads: 2,
            direct_io: false,
            ..NvmeConfig::default()
        },
        arena_mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&arena_mgr),
        Some(Arc::clone(&nvme_store)),
        KvOrchestratorConfig {
            high_watermark: 80,
            low_watermark: 50,
            ..KvOrchestratorConfig::default()
        },
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: Some(Arc::clone(&nvme_store)),
        orch: Arc::clone(&orch),
    };

    let p = peer(202);
    orch.kv_hello(p, 1, "w1", "default").unwrap();

    // Commit exactly `high_slots` (24) blocks to trigger watermark spilling!
    let mut op = 1u64;
    for i in 0..high_slots {
        let a = orch.kv_alloc(p, "w1", op, "default", 0, 1).unwrap();
        op += 1;
        let k = make_v2_key(&format!("wm-{i}"));
        let m = k.encode_canonical().unwrap();
        let d = k.digest().unwrap();
        let (g, _) = write_group_slot(&arena_mgr, &a[0], d, 0, 1, 1, KvLayout::SglangHiCache, 0x55);
        orch.kv_commit(p, "w1", op, "default", 2, d, 1, &m, &[g])
            .unwrap();
        op += 1;
    }

    // Wait for background spiller to drain down to `target_low` (`15`), then verify it DOES NOT
    // continue wiping Tier 2 RAM down to `0` across subsequent coordinator ticks!
    wait_until(Duration::from_secs(5), || {
        let snap = orch.metrics_snapshot();
        snap.kv_inflight_spill_ops == 0 && snap.kv_tier2_blocks <= target_low
    });
    std::thread::sleep(Duration::from_millis(120));
    let snap = orch.metrics_snapshot();
    assert_eq!(
        snap.kv_tier2_blocks, target_low,
        "Expected Tier 2 RAM to settle at low_watermark ({target_low}), got {}",
        snap.kv_tier2_blocks
    );
    assert_eq!(snap.kv_tier3_blocks, (high_slots as u64) - target_low);
}

#[test]
fn concurrent_parent_child_commits_and_multimodal_scope_isolation() {
    let root = fresh_root("p0_radix_race");
    let shm_dir = root.join("shm");
    std::fs::create_dir_all(&shm_dir).unwrap();

    let arena_mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "rx0".into(),
            shm_dir,
            ram_max_mb: 16,
            class_weights: [100, 0, 0],
            high_watermark: 90,
            low_watermark: 75,
            promotion_reserve_pct: 0,
            nvme_active: false,
        })
        .unwrap(),
    );
    let orch = Arc::new(KvCacheOrchestrator::new(
        Arc::clone(&arena_mgr),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&arena_mgr),
        _nvme: None,
        orch: Arc::clone(&orch),
    };

    let p1 = peer(301);
    let p2 = peer(302);
    orch.kv_hello(p1, 1, "w-parent", "default").unwrap();
    orch.kv_hello(p2, 1, "w-child", "default").unwrap();

    // 1. Verify distinct `multimodal_hash` values never collide in `KvRadixIndex`!
    let mut mm_a = make_v1_key(0, [0u8; 32], vec![77, 78], 1);
    mm_a.multimodal_hash = [0xAAu8; 32];
    let mut mm_b = make_v1_key(0, [0u8; 32], vec![77, 78], 1);
    mm_b.multimodal_hash = [0xBBu8; 32];
    assert_ne!(
        compute_v1_radix_scope_key(&mm_a),
        compute_v1_radix_scope_key(&mm_b)
    );

    // 2. Concurrent parent + child commits across 32 chains: child waits until parent commit
    // succeeds (or retries `ParentMismatch` while parent is not yet in `shard_map`), and once
    // committed, `radix_lookup_ready_prefix` MUST always find all 4 tokens (`[t0, t1, t2, t3]`)!
    let mut next_child_op = 1u64;
    for round in 0..32u32 {
        let base_tok = 10_000 + round * 4;
        let k0 = make_v1_key(0, [0u8; 32], vec![base_tok, base_tok + 1], 1);
        let d0 = k0.digest().unwrap();
        let m0 = k0.encode_canonical().unwrap();
        let scope = compute_v1_radix_scope_key(&k0);

        let k1 = make_v1_key(2, d0, vec![base_tok + 2, base_tok + 3], 1);
        let d1 = k1.digest().unwrap();
        let m1 = k1.encode_canonical().unwrap();

        let op_p = u64::from(round) * 2 + 1;
        let op_c_alloc = next_child_op;
        next_child_op += 1;
        let a0 = orch
            .kv_alloc(p1, "w-parent", op_p, "default", 0, 1)
            .unwrap();
        let a1 = orch
            .kv_alloc(p2, "w-child", op_c_alloc, "default", 0, 1)
            .unwrap();
        let (g0, _) = write_group_slot(&arena_mgr, &a0[0], d0, 0, 1, 1, KvLayout::VllmV1, 0x11);
        let (g1, _) = write_group_slot(&arena_mgr, &a1[0], d1, 0, 1, 1, KvLayout::VllmV1, 0x22);

        let barrier = Arc::new(Barrier::new(2));
        let orch_p = Arc::clone(&orch);
        let bar_p = Arc::clone(&barrier);
        let parent_done = Arc::new(AtomicBool::new(false));
        let done_p = Arc::clone(&parent_done);

        let th_p = std::thread::spawn(move || {
            bar_p.wait();
            orch_p
                .kv_commit(p1, "w-parent", op_p + 1, "default", 1, d0, 1, &m0, &[g0])
                .unwrap();
            done_p.store(true, Ordering::Release);
        });

        let orch_c = Arc::clone(&orch);
        let start_sub_op = next_child_op;
        let th_c = std::thread::spawn(move || {
            barrier.wait();
            let mut sub_op = start_sub_op;
            let mut attempts = 0usize;
            loop {
                let parent_was_done = parent_done.load(Ordering::Acquire);
                match orch_c.kv_commit(p2, "w-child", sub_op, "default", 1, d1, 1, &m1, &[g1]) {
                    Ok(_) => return sub_op + 1,
                    Err(KvError::ParentMismatch) if !parent_was_done => {
                        sub_op += 1;
                        attempts += 1;
                        assert!(attempts < 10_000);
                        std::thread::yield_now();
                    }
                    Err(other) => panic!("unexpected child commit error: {other:?}"),
                }
            }
        });

        th_p.join().unwrap();
        next_child_op = th_c.join().unwrap();

        let query = [base_tok, base_tok + 1, base_tok + 2, base_tok + 3];
        let matched = orch.radix_lookup_ready_prefix("default", scope, 1, &query, 2);
        assert_eq!(matched.matched_tokens, 4);
        assert_eq!(matched.digests, vec![d0, d1]);
    }
}

#[test]
fn namespace_invalidation_during_spill_and_promote_drains_old_slots() {
    use std::sync::mpsc::sync_channel;

    let paused = Arc::new(AtomicBool::new(true));
    let (entered, started) = sync_channel(1);
    let (resume, proceed) = sync_channel(1);
    let proceed = parking_lot::Mutex::new(proceed);
    let hook: PostIoHook = {
        let paused = Arc::clone(&paused);
        Arc::new(move |_| {
            if paused.swap(false, Ordering::AcqRel) {
                entered.send(()).unwrap();
                proceed.lock().recv_timeout(Duration::from_secs(5)).unwrap();
            }
        })
    };
    let env = pressure_env_with_hook("ns-tier-cutover", 1024 * 1024, true, Some(hook));
    let orch = &env.orch;
    let p = peer(911);
    let arena = env._mgr.arena(0).unwrap();
    let capacity = arena.allocator.lock().free_slots();
    let nvme = env._nvme.as_ref().unwrap();
    let boot = orch.kv_namespace_info("default").unwrap().boot_token;

    let old = make_v1_key(0, [0; 32], vec![1, 2], 1);
    let old_digest = commit_pressure_block(&env, &old, 1, 1);
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    orch.kv_namespace_invalidate(p, "default", &boot, 1, "mid-spill")
        .unwrap();
    assert_eq!(
        orch.kv_status("default", &[old_digest]).unwrap(),
        [KvBlockTierStatus::Miss]
    );
    assert_eq!(arena.allocator.lock().free_slots(), capacity - 1);
    resume.send(()).unwrap();
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().free_slots() == capacity
    });
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 0);

    // Rewarm the exact same key, spill it, then cut over while promotion
    // owns both a source slot in the old NVMe epoch and a RAM destination.
    assert_eq!(commit_pressure_block(&env, &old, 3, 1), old_digest);
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[old_digest]).unwrap() == [KvBlockTierStatus::Nvme]
    });
    paused.store(true, Ordering::Release);
    assert_eq!(
        orch.kv_prefetch(p, "pressure", "default", &[old_digest])
            .unwrap()
            .queued,
        1
    );
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let old_epoch = nvme.active_epoch().unwrap().backend_gen;
    assert!(nvme.trip_circuit_breaker());
    orch.kv_namespace_invalidate(p, "default", &boot, 2, "mid-promote")
        .unwrap();
    assert_eq!(
        orch.kv_status("default", &[old_digest]).unwrap(),
        [KvBlockTierStatus::Miss]
    );
    assert_eq!(arena.allocator.lock().free_slots(), capacity - 1);
    resume.send(()).unwrap();
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().free_slots() == capacity
            && nvme.metrics_snapshot().kv_nvme_draining_disk_bytes == 0
    });
    assert!(orch.kv_admin_nvme_reopen().unwrap() > old_epoch);
    assert_eq!(orch.kv_namespace_info("default").unwrap().generation, 3);
    assert_eq!(orch.metrics_snapshot().kv_tier3_blocks, 0);
    assert_eq!(orch.metrics_snapshot().kv_tier2_blocks, 0);
    assert_eq!(orch.metrics_snapshot().kv_active_leases, 0);
}

#[test]
fn namespace_retirement_leaves_foreign_ram_and_nvme_warm() {
    let env = pressure_env("ns-tier-isolation", 1024 * 1024, true);
    let orch = &env.orch;
    let a = peer(911);
    let b = peer(912);
    let arena = env._mgr.arena(0).unwrap();
    let total = arena.allocator.lock().free_slots();
    orch.kv_hello(b, 1, "foreign", "foreign").unwrap();

    let mut foreign = make_v2_key("foreign-page");
    foreign.namespace = "foreign".into();
    let other_digest = foreign.digest().unwrap();
    let slots = orch.kv_alloc(b, "foreign", 1, "foreign", 0, 1).unwrap();
    let group = write_group_slot(
        &env._mgr,
        &slots[0],
        other_digest,
        0,
        1,
        1,
        KvLayout::SglangHiCache,
        7,
    )
    .0;
    orch.kv_commit(
        b,
        "foreign",
        2,
        "foreign",
        2,
        other_digest,
        1,
        &foreign.encode_canonical().unwrap(),
        &[group],
    )
    .unwrap();
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("foreign", &[other_digest]).unwrap() == [KvBlockTierStatus::Nvme]
    });

    let target = make_v1_key(0, [0; 32], vec![5, 6], 1);
    let disk = commit_pressure_block(&env, &target, 1, 1);
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1), 1);
    wait_until(Duration::from_secs(3), || {
        orch.kv_status("default", &[disk]).unwrap() == [KvBlockTierStatus::Nvme]
    });
    let ram = commit_pressure_block(&env, &make_v1_key(0, [0; 32], vec![8, 9], 1), 3, 1);
    let info = orch.kv_namespace_info("default").unwrap();
    assert_eq!(info.manifest_count, 2);
    orch.kv_namespace_invalidate(a, "default", &info.boot_token, 1, "isolate")
        .unwrap();
    assert_eq!(
        orch.kv_status("default", &[disk, ram]).unwrap(),
        [KvBlockTierStatus::Miss; 2]
    );
    assert_eq!(
        orch.kv_status("foreign", &[other_digest]).unwrap(),
        [KvBlockTierStatus::Nvme]
    );
    assert_eq!(commit_pressure_block(&env, &target, 5, 1), disk);
    wait_until(Duration::from_secs(3), || {
        let metrics = orch.metrics_snapshot();
        metrics.kv_tier3_blocks == 1 && arena.allocator.lock().free_slots() == total - 1
    });
    assert_eq!(
        orch.kv_status("default", &[disk, ram]).unwrap(),
        [KvBlockTierStatus::Ram, KvBlockTierStatus::Miss]
    );
    assert_eq!(
        orch.kv_status("foreign", &[other_digest]).unwrap(),
        [KvBlockTierStatus::Nvme]
    );
    assert_eq!(orch.kv_namespace_info("foreign").unwrap().manifest_count, 1);
}

#[test]
fn seeded_namespace_model_matches_visibility_lease_lifetime_and_tier_changes() {
    let env = pressure_env("ns-model", 1024 * 1024, true);
    let orch = &env.orch;
    let worker = peer(911);
    let nvme = env._nvme.as_ref().unwrap();
    let arena = env._mgr.arena(0).unwrap();
    let total = arena.allocator.lock().free_slots();
    let key = make_v1_key(0, [0; 32], vec![1, 2], 1);
    let digest = key.digest().unwrap();
    let meta = key.encode_canonical().unwrap();
    let boot = orch.kv_namespace_info("default").unwrap().boot_token;

    let mut generation = 1;
    let mut visible = KvBlockTierStatus::Miss;
    let mut write = None;
    let mut read: Option<kachedb_kv::ReadGroupLeaseReply> = None;

    for seed in [0x4056, 0xCA5E, 0xD1CE] {
        let mut rng: u64 = seed;
        for step in 0..180 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let event = (rng >> 32) % 7;
            let op = seed * 1000 + step * 2;
            let trace =
                format!("seed {seed:#x}, step {step}, event {event}, generation {generation}");
            match event {
                0 if write.is_none() => {
                    let alloc = orch
                        .kv_alloc(worker, "pressure", op, "default", 0, 1)
                        .unwrap();
                    let spec = write_group_slot(
                        &env._mgr,
                        &alloc[0],
                        digest,
                        0,
                        1,
                        1,
                        KvLayout::VllmV1,
                        step as u8,
                    )
                    .0;
                    write = Some((generation, spec));
                }
                1 if write.is_some() => {
                    let (issued, spec) = write.take().unwrap();
                    let result = orch.kv_commit(
                        worker,
                        "pressure",
                        op,
                        "default",
                        1,
                        digest,
                        1,
                        &meta,
                        &[spec],
                    );
                    if issued == generation {
                        assert!(result.is_ok(), "{trace}: {result:?}");
                        visible = KvBlockTierStatus::Ram;
                    } else {
                        assert_eq!(result, Err(KvError::NamespaceChanged), "{trace}");
                        assert_eq!(
                            orch.kv_abort(
                                worker,
                                "pressure",
                                "default",
                                true,
                                &[spec.write_lease_id]
                            ),
                            Ok(1),
                            "{trace}"
                        );
                    }
                }
                2 if read.is_none() => {
                    let lease = orch
                        .kv_lease(worker, "pressure", op, "default", 1, [0; 32], 0, &[digest])
                        .unwrap();
                    assert_eq!(
                        lease.contiguous_ready_blocks,
                        usize::from(visible == KvBlockTierStatus::Ram),
                        "{trace}"
                    );
                    read = lease.blocks.first().map(|block| block.groups[0].clone());
                }
                2 => {
                    let lease = read.take().unwrap();
                    assert_eq!(
                        orch.kv_release(worker, "pressure", "default", &[lease.read_lease_id]),
                        Ok(1),
                        "{trace}"
                    );
                }
                3 => {
                    let result = orch
                        .kv_namespace_invalidate(
                            worker,
                            "default",
                            &boot,
                            generation,
                            "seeded-cutoff",
                        )
                        .unwrap();
                    generation += 1;
                    assert_eq!(result.new_generation, generation, "{trace}");
                    visible = KvBlockTierStatus::Miss;
                }
                4 if visible == KvBlockTierStatus::Ram => {
                    if orch.submit_spills_for_class(KvSlabClass::Kv64KB, 1) != 0 {
                        visible = KvBlockTierStatus::Nvme;
                        wait_until(Duration::from_secs(3), || {
                            orch.kv_status("default", &[digest]).unwrap() == [visible]
                        });
                    }
                }
                5 if visible == KvBlockTierStatus::Nvme => {
                    assert_eq!(
                        orch.kv_prefetch(worker, "pressure", "default", &[digest])
                            .unwrap()
                            .queued,
                        1,
                        "{trace}"
                    );
                    visible = KvBlockTierStatus::Ram;
                    wait_until(Duration::from_secs(3), || {
                        orch.kv_status("default", &[digest]).unwrap() == [visible]
                    });
                }
                6 if step % 12 == 0 => {
                    assert!(nvme.trip_circuit_breaker(), "{trace}");
                    if visible == KvBlockTierStatus::Nvme {
                        visible = KvBlockTierStatus::Miss;
                    }
                    wait_until(Duration::from_secs(3), || {
                        nvme.metrics_snapshot().kv_nvme_draining_disk_bytes == 0
                    });
                    orch.kv_admin_nvme_reopen().unwrap();
                }
                _ => {}
            }
            assert_eq!(
                orch.kv_status("default", &[digest]).unwrap(),
                [visible],
                "{trace}"
            );
            assert_eq!(
                orch.kv_namespace_info("default").unwrap().generation,
                generation,
                "{trace}"
            );
            assert_eq!(
                orch.metrics_snapshot().kv_active_leases,
                u64::from(read.is_some()) + u64::from(write.is_some()),
                "{trace}"
            );
            if let Some(hold) = &read {
                // SAFETY: The retained read lease still pins this slot.
                let header = unsafe {
                    env._mgr
                        .verify_slot_kvb1(hold.arena_id, hold.slot_idx, hold.generation)
                }
                .unwrap();
                assert_eq!(header.crc32, hold.crc32, "{trace}");
            }
        }
    }

    if let Some(hold) = read {
        assert_eq!(
            orch.kv_release(worker, "pressure", "default", &[hold.read_lease_id]),
            Ok(1)
        );
    }
    if let Some((_, spec)) = write {
        assert_eq!(
            orch.kv_abort(worker, "pressure", "default", true, &[spec.write_lease_id]),
            Ok(1)
        );
    }
    orch.kv_namespace_invalidate(worker, "default", &boot, generation, "final-cutoff")
        .unwrap();
    wait_until(Duration::from_secs(3), || {
        arena.allocator.lock().free_slots() == total && orch.metrics_snapshot().kv_tier3_blocks == 0
    });
    assert_eq!(orch.metrics_snapshot().kv_active_leases, 0);
}

#[test]
fn spill_pressure_reclaims_retired_ram_before_spilling_foreign_blocks() {
    let root = fresh_root("ns-spill-priority");
    let shm_dir = root.join("shm");
    std::fs::create_dir(&shm_dir).unwrap();
    let mgr = Arc::new(
        KvShmArenaManager::create(KvShmArenaConfig {
            instance_id: "ns-spill-priority".into(),
            shm_dir,
            ram_max_mb: 4,
            class_weights: [25, 75, 0],
            high_watermark: 95,
            low_watermark: 85,
            promotion_reserve_pct: 10,
            nvme_active: true,
        })
        .unwrap(),
    );
    let nvme = Arc::new(NvmeStore::open(
        NvmeConfig {
            nvme_dir: root.join("nvme"),
            max_disk_bytes: 16 * 1024 * 1024,
            class_weights: [25, 75, 0],
            direct_io: false,
            ..NvmeConfig::default()
        },
        mgr.boot_epoch_id(),
    ));
    let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
        Arc::clone(&mgr),
        Some(Arc::clone(&nvme)),
        KvOrchestratorConfig::default(),
    ));
    let _env = TieredTestEnv {
        root,
        _mgr: Arc::clone(&mgr),
        _nvme: Some(nvme),
        orch: Arc::clone(&orch),
    };

    let worker = peer(911);
    orch.kv_hello(worker, 1, "target", "default").unwrap();
    orch.kv_hello(worker, 1, "foreign", "foreign").unwrap();
    let mut foreign = make_v1_key(0, [0; 32], vec![5, 6], 1);
    foreign.namespace = "foreign".into();
    let first = make_v1_key(0, [0; 32], vec![1, 2], 1);
    let second = make_v1_key(0, [0; 32], vec![3, 4], 1);
    let publish = |session, class, op, key: &LogicalBlockKey| {
        let digest = key.digest().unwrap();
        let slot = orch
            .kv_alloc(worker, session, op, &key.namespace, class, 1)
            .unwrap();
        let group = write_group_slot(&mgr, &slot[0], digest, 0, 1, 1, KvLayout::VllmV1, 7).0;
        orch.kv_commit(
            worker,
            session,
            op + 1,
            &key.namespace,
            1,
            digest,
            1,
            &key.encode_canonical().unwrap(),
            &[group],
        )
        .unwrap();
        digest
    };
    publish("target", 0, 1, &first);
    publish("target", 1, 3, &second);
    let foreign_digest = publish("foreign", 1, 1, &foreign);
    let ns = orch.kv_namespace_info("default").unwrap();
    let prefix = orch.radix_lookup_ready_prefix(
        "default",
        compute_v1_radix_scope_key(&first),
        first.engine_scheme as u8,
        &[1, 2],
        2,
    );
    let first_entry = &prefix.manifests[0].entries[0];
    // Pause background retirement in a different class from the one under pressure.
    let pause = first_entry.state.lock();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                orch.kv_namespace_invalidate(worker, "default", &ns.boot_token, 1, "priority")
                    .unwrap()
            })
            .join()
            .unwrap();
    });
    let arena = mgr.arena_by_class(KvSlabClass::Kv256KB).unwrap();
    let before = arena.allocator.lock().free_slots();
    assert_eq!(orch.submit_spills_for_class(KvSlabClass::Kv256KB, 1), 0);
    assert_eq!(arena.allocator.lock().free_slots(), before + 1);
    assert_eq!(
        orch.kv_status("foreign", &[foreign_digest]).unwrap(),
        [KvBlockTierStatus::Ram]
    );
    drop(pause);
}
