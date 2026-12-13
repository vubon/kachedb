# Changelog

All notable changes to **KacheDB** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [v0.7.1] — 2026-12-14

### 🔒 Security
- Upgraded `rustls` from `0.23.43` to `0.23.49` (raising the workspace floor to `0.23.46`, `ring` + `std` features only), resolving Dependabot alerts `#1` (`GHSA-2mjx-qc3c-rqvc`), `#2` (`GHSA-h2v8-394m-p7vv`), `#3` (`GHSA-c8m5-c952-6cm4`), and `#4` (`GHSA-w44r-93j7-qv28`).
- Migrated `kachedb-net` TLS server and mTLS client-verifier builders to explicit `*_with_provider(...)` APIs for `rustls 0.23.49` compatibility.

## [v0.7.0] — 2026-12-13

### ⚠️ Upgrade & Compatibility Notes
- **Snapshot Format V8 (`KDB\x08`):** KV entry deadlines are now stored in `u64` milliseconds (`KDB\x08`). Existing `V5`–`V7` snapshots hydrate cleanly on startup (converting legacy second-resolution deadlines to milliseconds), **but** once a `v0.7.0` server saves a `KDB\x08` snapshot it cannot be downgraded to `v0.6.0`.

### 🚀 Lease-Safe KV-Cache Namespace Invalidation
- **Versioned Namespace Registry & O(1) Cutoff (`kachedb-kv`, `kachedb-radix`):**
  - Added per-namespace boot-local generation registry (`kv-max-namespaces 1024`, configurable via `kachedb.conf` and `--kv-max-namespaces`), OS CSPRNG `<arena_epoch>.<32-hex>` boot token (fails closed on missing entropy), generation-qualified manifest keys and v1 radix scopes (`generation_radix_scope`), and a complete 10-row lock-order table in `crates/kachedb-kv/src/namespace.rs`.
  - Preserved in-flight read leases, `KVHANDOFF`, replay, and `KVRECOVER` across invalidation while fencing stale/mixed-generation `KVCOMMIT` writes with `ERR kv_namespace_changed`.
  - Added zero-dilution O(1) cutover into a fair per-namespace `RetirementQueue` with bounded 64-step ticks, incremental `prune_retired_path`, retired-first Clock-LRU & spill-pressure priority, 10 new `kv_namespace_*` metrics, and structured `event=kv_namespace_invalidate` audit logging.
- **Control Plane & CLI (`kachedb-proto-resp`, `kachedb-net`, `kachedb-cli`, `kachedb-server`):**
  - Added `KVADMIN NAMESPACE INFO <ns>` and `KVADMIN NAMESPACE INVALIDATE <ns> <boot_token> <generation> <request_id>` on a dedicated `namespace_ops` channel (exempt from `MAX_PENDING_MUTATIONS`), TCP isolation (`ERR kv_tcp_forbidden`), and `kv_namespace_invalidation:1` capability advertisement in `KVSTATS`/`INFO kvcache`.
  - Added `kachedb-cli kv namespace info|invalidate --unix-socket <path> <ns>` with interactive confirmation, `--yes`, explicit precondition flags, and distinct exit codes.

### 🛡️ Core Engine Hardening
- Upgraded KV TTL deadlines to `u64` milliseconds across `kachedb-core`, `kachedb-hash`, `kachedb-net`, and `kachedb-server`.
- Reclaimed expired flat-vector slots during AOF replay (`replay_vector_write`) while preserving logged absolute deadlines.
- Sampled per-command `now_ms` inside pipelined execution and reported elapsed process uptime seconds in `INFO server`.
- Coordinated release counterpart: `kachedb-py v0.6.0`.

## [v0.6.0] — 2026-12-10

### 🚀 Hierarchical KV-Cache Offloader (GPU VRAM → CPU RAM → NVMe SSD)

- **Opt-In Cross-Process Tier 2 Shared Payload Arenas (`kachedb-shm`, `kachedb-proto-tensor`):**
  - Added strict opt-in `kv-cache-enabled no` default (removing legacy unused startup `_shm_channel` allocation so 64 MiB `/dev/shm` containers and `kachedb-mcp`/`kachedb-proxy` incur zero `/dev/shm` overhead).
  - Implemented per-boot unique-inode 4 KiB-aligned `/dev/shm` arenas (`O_CREAT | O_EXCL`, mode `0600`, `statvfs` 1.05× capacity pre-flight, `posix_fallocate` / pre-touch, zero `ftruncate()` on live inodes) with superblock-inclusive per-class budgets (`Kv64KB`, `Kv256KB`, `Kv2MB`).
  - Froze 128-byte little-endian `KVB1` framing with IEEE 802.3 CRC32 and strict Rust ↔ Python dtype parity (`FP32`, `FP16`, `BF16`, `FP8E4M3`, `FP8E5M2`, `INT8`, rejecting `INT4` and unknown dtypes).
  - Implemented canonical BLAKE3 key schemes (`LogicalBlockKeyV1` `KVL1`, `SglangOpaqueKeyV1` `KVS2`, `GroupBlockKeyV1` `KVG1`) with Mode A/B contiguous layer-group validation.
- **Tier 3 Volatile NVMe Warm Block Store (`kachedb-nvme`):**
  - Added `crates/kachedb-nvme` (`kv-nvme-enabled no` default) with exclusive `flock`, Linux `statx(STATX_DIOALIGN)` independent memory/offset alignment probing (`io_uring_direct` → `pread_direct` → `pread_buffered` + `POSIX_FADV_DONTNEED`), and macOS `pread`/`pwrite` + `F_NOCACHE`.
  - Implemented offset-aware tier transfers with fresh target-tier `KVB1` generation/CRC32 rewrites (never mutating live RAM headers), weak-tracked draining epochs + lock-free `Drop` → `epoch_reaper` close/unlink accounting release, device I/O circuit breaker (`disabled_degraded` / `runtime_degraded`), and atomic serialized `KVADMIN NVME REOPEN`.
- **Single-Owner Tier Coordinator, Full-Key Radix & Control Plane (`kachedb-kv`, `kachedb-radix`, `kachedb-proto-resp`, `kachedb-net`, `kachedb-server`):**
  - Replaced legacy `chunk[0]`-only lookup in `kachedb-radix` with full canonical `(engine_scheme, tokens)` edge indexing, variable-chunk splitting, RCU `EpochTree` snapshots, and `Empty` topology-node repopulation.
  - Added `crates/kachedb-kv` enforcing the 6-level lock hierarchy, single-owner `BlockEntry`/`IoOpTicket` residency, per-lease `(lease_id, holder_session_id)` holds, OS peer-auth Unix sockets (`SO_PEERCRED` / `LOCAL_PEERPID`+`getpeereid`), Linux `pidfd` `POLLIN` / macOS lockfile liveness, CUDA `Quarantined` protection, atomic pre-mutation `op_table` idempotency (`InFlight`/`Completed`, overflow-safe `saturating_sub` window, `KVRECOVER`/`KVRELEASE_OP`), watermark & reserve-refill spilling, Clock-LRU eviction, and synchronous `kv-metadata-max-mb` admission.
  - Added full RESP KV command suite (`KVHELLO`, `KVALLOC`, `KVCOMMIT`, `KVABORT`, `KVLEASE`, `KVHANDOFF`, `KVRELEASE`, `KVRECOVER`, `KVRELEASE_OP`, `KVGOODBYE`, `KVPREFETCH`, `KVSTATUS`, `KVSTATS`, `INFO kvcache`, `KVADMIN NVME REOPEN`) while preserving `INFO server` `kachedb_version:` verbatim.

### 🛡️ Backward Compatibility (`C-08`)
- Verified `kachedb-mcp` (`KacheClient`, `INFO server`, `MSET`, `--no-shm`) and `kachedb-proxy` (TCP RESP `GET`, `SET`, `VADD`, `VSEARCH`) compatibility with zero `/dev/shm` files created under default `kv-cache-enabled no`.
- Coordinated release counterpart: `kachedb-py v0.5.0`.

## [v0.5.0] — 2026-11-21

### ⚠️ Upgrade & Compatibility Notes
- **Upgrading from `v0.4.0` (`KDB\x05`):** Snapshots where all KV entries carry full key names load automatically and upgrade to Snapshot Format V7 (`KDB\x07`) on the next save.
- **Upgrading from `v0.3.x` or older (`KDB\x02`–`KDB\x04`):** Legacy snapshots containing KV entries (`kv_count > 0`) are **intentionally rejected at startup (`SnapshotError::MissingKeyBytes`)** because pre-`v0.4.0` snapshots persisted only one-way 64-bit hash digests without original key bytes. To enforce full key identity and eliminate silent hash-collision aliasing, migrate from a complete source or back up and start fresh *(vector-only V2–V4 snapshots with `0` KV entries still load directly)*.
- **Legacy Snapshot + Non-Empty AOF:** Pairing an uncheckpointed legacy snapshot with a non-empty AOF whose recovery base cannot be proven now fails fast with a migration error instead of risking silent state divergence.
- **Strict Protocol Bounds:** Client commands exceeding 64 MiB total frame size, 2 MiB per bulk argument, or 65,536 arguments are now rejected upfront.

### 🛡️ Production Hardening, Bounded Durability & Crash Recovery (ADR 6)

- **Coordinated AOF Background Rewrite Engine (`BGREWRITEAOF`):**
  - Implemented live, concurrent append-only log compaction via `BGREWRITEAOF` without stalling foreground client command processing.
  - Snapshot base capture under unified commit fence (`durability::with_commit_fence`) freezing KV entries, expiration deadlines, and vector graphs (HNSW and Flat).
  - Bounded in-memory delta buffer (64 MiB / 65,536 journal records) tracking mutating client operations during snapshot capture; cleanly cancels background rewrite if delta capacity exhausts.
  - Writer thread atomic cutover: flushes delta records, fsyncs replacement file, performs atomic rename over active journal, swaps file descriptors retaining write locks, and synchronizes parent directory (`sync_directory`).
  - Standalone log recovery through `scan_base` and streaming `ChecksummedReader` validating IEEE 802.3 CRC32 checksums before hydrating in-memory state.

- **Full Key Byte Identity & Snapshot Formats V6 / V7 (`KDB\x06` / `KDB\x07`):**
  - Enforced full byte-for-byte equality verification (`entry.key() == key`) during SwissTable probing, eliminating false-positive key hits across colliding hash fingerprints.
  - Slot-scoped overflow storage (`slot_overflow_keys`) mapping unique slot indices to heap-allocated key bytes for keys exceeding 40 bytes, preventing hash collisions from overwriting neighboring entries.
  - Snapshot Formats V6 (`KDB\x06`) & V7 (`KDB\x07`): Persists explicit key lengths and full key bytes for every KV entry alongside journal checkpoints and HNSW vector graphs (`KDB\x07` is the canonical active format). Automatically upgrades named V5 snapshots while rejecting anonymous V2–V4 KV entries (`MissingKeyBytes`) to prevent silent key aliasing.

- **Bounded Connection Ingress & Frame Parser Caps:**
  - Enforced strict 64 MiB ingress buffer capacity limits across epoll, io_uring, and TLS plaintext byte streams, proactively mitigating memory-exhaustion denial of service.
  - Introduced `CommandFrameDecoder` enforcing upfront protocol constraints: 64 MiB total command frame length, 2 MiB bulk argument cap, and 65,536 maximum argument count.
  - All parser pointer offsets and size computations use checked integer arithmetic (`checked_add`, `checked_mul`) preventing integer overflow exploits.
  - Frame boundary parser reset prevents deserialization state leakage across pipelined commands; isolated historical AOF replay via `parse_command_frame_for_replay`.

- **Atomic Two-Phase MSET (`MSET`):**
  - Implemented strict two-phase commit (2PC) reservation and write execution across SwissTable shards.
  - Pre-allocates and reserves slots before mutation; rolls back cleanly upon arena exhaustion or validation failure, guaranteeing all-or-nothing atomicity with zero partial writes.

- **Bounded Durability Queue & Safe Checkpoint Recovery:**
  - Dedicated background AOF writer thread consuming mutations over a bounded, lock-free ring channel.
  - Graceful server shutdown barrier draining pending write records prior to process exit.
  - Crash recovery guarantees: replays strictly the log suffix past the proven checkpoint sequence number, validating IEEE 802.3 CRC32 record checksums.

- **Slot Lifetime Synchronization & Cross-Worker Deallocation:**
  - Expiration re-check in `advance_expired_entries` ensures live keys updated concurrently are never evicted prematurely.
  - Cross-worker deallocation inboxes prevent memory leaks and slot corruption during cross-thread frees.
  - Bounded timing wheel bucket sweeps prevent latency spikes during large forward clock jumps.

## [v0.4.0] — 2026-11-08

### 🔍 Keyspace Cursor & Pattern Scanning (`SCAN`, `HSCAN`)
- **Stateless Bit-Reversed Cursor Over SwissTable Shards:**
  - Implemented `SCAN <cursor> [MATCH pattern] [COUNT count] [TYPE type]` across 256 independent SwissTable shards.
  - Implemented home-bucket bit-reversed iteration (`next_bit_reversed_cursor`) over probe chains originating at `h1(key_hash, cap) == home_bucket`, mathematically guaranteeing zero skipped keys across open-addressing table growth (`grow`), shrink-on-delete (`shrink`), and tombstone back-shift compaction (`compact_one_group`).
  - Bit-packed 53-bit cursor `((local_cursor << 8) | shard_idx)` guarantees lossless roundtrips in JavaScript/JSON runtimes (`< Number.MAX_SAFE_INTEGER`).
  - Amortized shard lock acquisition: batches up to 256 home buckets per read lock acquisition, with bounded per-call step (`MAX_BUCKETS_PER_STEP = 4096`).
  - Empty database fast-path: checks `shard.is_empty()` across all 256 shards in $\mathcal{O}(1)$ and returns cursor `"0"` in a single network round-trip.
- **Single-Pass Hash Scanning (`HSCAN`):**
  - Implemented `HSCAN <key> <cursor> [MATCH pattern] [COUNT count]` reading bounded in-slot Megaslab frames ($\le 4\text{ KB}$, $\le 128$ field-value pairs) in a single pass.
- **40-Byte Inline SSO & Zero-Bloat Key Storage:**
  - Replaced 42 bytes of unused padding in `HashEntry` (`_pad: [u8; 42]`) with `key_len: u16` and `inline_key: [u8; 40]`.
  - Preserved exact 64-byte L1 CPU cache-line alignment (`size_of::<HashEntry>() == 64`) and `size_of::<TableEntry>() <= 24`, resulting in **0 bytes** of memory bloat per slot across all 256 shards.
  - Keys $\le 40$ bytes are stored 100% inline with zero heap allocations on the write hot-path.
  - Keys $> 40$ bytes store their 40-byte prefix inline in L1 cache and full key bytes in shard-local `SwissTable::overflow_keys: HashMap<u64, Box<[u8]>>`, leaving Megaslab value slots 100% unmodified.
- **Zero-Allocation Glob Pattern Matching Engine:**
  - Fast iterative byte-level glob matcher supporting wildcards (`*`, `?`), character classes (`[abc]`, `[a-z]`), negation (`[^abc]`, `[!abc]`), and escape sequences (`\x`).
  - Single-star backtrack anchor preventing exponential ReDoS backtrack vulnerabilities (CVE-2022-36021).
  - `CompiledPattern` literal-prefix fast-path evaluates and rejects non-matching keys directly from the 40-byte L1 prefix before ever accessing `overflow_keys`.
- **Snapshot Format V5 (`KDB\x05`):**
  - Introduced Snapshot V5 format persisting `[key_len: u16][key_bytes]` alongside each KV payload.
  - Full backward compatibility: seamlessly loads legacy V2, V3, and V4 snapshots without keys (`key_len = 0`), logging a warning and lazily upgrading them on write (`SET`, `HSET`, `EXPIRE`, `PERSIST`) or AOF recovery.
  - Added `anonymous_keys:<count>` metric to `INFO` command.
- **Protocol Error Handling & Wire Framing Decoupling:**
  - Added `parse_command_frame` to cleanly decouple wire transport framing from command argument validation.
  - Semantic command errors (`InvalidCursor`, `SyntaxError`, `WrongArgumentCount`, `PatternTooLong`) consume the frame, return `-ERR ...\r\n` to the client, and keep the TCP connection alive.
- **Compaction & AOF Rewrite Integrity:**
  - Fixed `BGREWRITEAOF` in `kachedb-server` to serialize `VALUE_TYPE_HASH` entries using `HashSlotFrame::encode_pairs` as `AofOp::HSet` (rather than string `Set`), and emit follow-up `AofOp::Expire` frames when `expire_at > 0`.
- **CLI & Benchmarking Tools:**
  - Updated `kachedb-cli snapshot-info` forensic inspector to recognize and validate `KDB\x05` plaintext and encrypted snapshots.
  - Added `--command SCAN` support to the native `kachedb-bench` harness.
- **Python Client SDK (`kachedb`):**
  - Added native `scan()` and `hscan()` methods with `MATCH`, `COUNT`, and `TYPE` filtering to `KacheClient`.
  - Added Pythonic generators `scan_iter()` and `hscan_iter()` for seamless multi-page iteration.
  - Added unit test suite covering mock wire payloads and live client round-trips against KacheDB daemon.

---

## [v0.3.2] — 2026-11-07

### 🐛 Bug Fixes & Persistence Reliability
- **Zero KV Data Loss on Container Restarts (`dump.kdb`):**
  - Fixed a shutdown ordering bug where worker threads dropped their thread-local `SlabPool` arenas upon exiting their event loop before the snapshot worker could capture state. Dropping pools unregistered `MegaslabArena`s from `GLOBAL_ARENAS`, causing `resolve_slot_ptr()` to return `None` and overwriting `dump.kdb` with 0 KV keys.
  - Introduced `ShutdownBarrier` in `kachedb-net`, ensuring worker threads pause after halting network event loops while keeping their memory pools fully allocated and registered.
  - The main server thread now deterministically halts connection dispatch, signals background workers, performs the final shutdown snapshot, and only then releases the worker threads for orderly memory reclamation.
- **Cross-Process Deterministic Key Hashing (`kachedb-hash`):**
  - Switched `hash_key` in `SwissTable` from per-process randomized `AHasher::default()` (which uses random seeds per process launch) to `xxhash_rust::xxh3::xxh3_64`.
  - Guarantees that key hashes saved in `dump.kdb` remain 100% deterministic and reachable across server and container restarts across all architectures.
  - Added deterministic hash stability tests in `crates/kachedb-hash`.
- **Dynamic Version Metadata:**
  - Updated `HELLO`, `INFO`, and daemon startup logs to dynamically resolve from compile-time `env!("CARGO_PKG_VERSION")`.

---

## [v0.3.1] — 2026-10-05

### 🐍 Python SDK Redis Hash Methods & Array Parsing
- **Redis Hash Commands in `KacheClient` (`bindings/python`):**
  - Added native hash methods: `hset` (with single-pair and dict mapping support), `hget`, `hdel`, `hexists`, `hlen`, and `hgetall`.
  - Implemented recursive RESP array (`*`) decoding in `_read_response()`.
  - Added mock socket unit tests and live hash roundtrip tests in `test_client.py`.

### ⚙️ CI & CLI Enhancements
- **Toolchain Determinism:** Pinned workspace and CI Rust toolchain to `1.97.1` via `rust-toolchain.toml` and GitHub Actions workflows.
- **One-Shot CLI Execution:** Added `kachedb-cli -p <PORT> <COMMAND> [ARGS...]` for one-shot command execution and Docker healthchecks.

---

## [v0.3.0] — 2026-10-04

### 📦 Redis Hash Primitives (`HSET`, `HGET`, `HDEL`, `HEXISTS`, `HLEN`, `HGETALL`)
- **Strict $\mathcal{O}(1)$ In-Slot Open-Addressing Directory:**
  - Implemented in-slot open-addressing directory packed directly inside pre-allocated 64-byte aligned Megaslab slots, eliminating pointer fragmentation and cache misses.
  - Achieved sub-25 ns point lookups (`HGET`, `HEXISTS`) resolving within a single L1 CPU cache line.
  - Zero heap allocation on the hot path for requests with $\le 8$ field-value pairs (`SmallVec` stack buffer).
- **Megaslab App-Cache Slot Isolation:**
  - Hashes strictly reside in `AppSmall` (128 B), `AppMedium` (512 B), or `AppLarge` (4 KB) slots, completely isolated from tensor slab pools.
  - Automatic slot resizing and pair relocation as fields grow, capped at 4096 bytes per hash key.
- **Strict Type Guards & SwissTable Type Tag:**
  - Added `value_type` tag (`VALUE_TYPE_HASH = 1`, `VALUE_TYPE_STRING = 0`) to `HashEntry` SwissTable metadata.
  - Added type guards across all string commands (`GET`, `APPEND`, `STRLEN`, `INCR`, `DECR`, `INCRBY`, `DECRBY`) returning `-WRONGTYPE Operation against a key holding the wrong kind of value`.
  - Updated `TYPE` command to return `hash`, `string`, `vector`, or `none`. `MGET` returns `nil` for non-string keys.
- **ACID Persistence & Snapshot Format V4 (`KDB\x04`):**
  - **AOF Logging:** Hash mutations logged as logical pairs with opcodes `0x07` (`HSet`) and `0x08` (`HDel`), ensuring deterministic append-only journal replay.
  - **Snapshot Format V4:** Introduced `KDB\x04` format with typed record headers (`RecordType = 0x01` for Hash) supporting both plaintext and hardware-accelerated encrypted snapshots (AES-256-GCM / ChaCha20-Poly1305) with seamless backward-compatibility for legacy `KDB\x02` and `KDB\x03` formats.

### 🛠️ Architecture & Tooling Modularization
- **Modularization of `kachedb-net/src/connection/`:**
  - Refactored monolithic 3,300-line `connection.rs` into domain-specific command handler submodules: `strings.rs`, `hashes.rs`, `vectors.rs`, `expiry.rs`, `admin.rs`, `mod.rs`, and isolated `tests.rs`.
- **Modularization of `kachedb-cli`:**
  - Restructured CLI into dedicated submodules: `repl.rs` (interactive terminal, quoted tokenizer, pretty-printer), `snapshot.rs` (forensic inspector supporting V2, V3, and V4 snapshots with CRC32 verification), `bench.rs` (pipelined throughput benchmark), and `main.rs` (clean CLI argument parsing).
  - Documented Hash, Admin, and Vector Index commands in interactive `help` reference card.
- **Benchmarking Engine (`kachedb-bench` & `run_benchmark.sh`):**
  - Expanded native `kachedb-bench` harness with `--command hset`, `hget`, and `hmix` operations, pipelining, and high-resolution latency histograms.
  - Updated `docker/run_benchmark.sh` with automated versioned report generation (`benchmark_comparison_results_<version>_hash.md`).

---

## [v0.2.0] — 2026-09-27

### 🔐 Snapshot Encryption-at-Rest (`dump.kdb`)
- **Hardware-Accelerated Streaming AEAD Encryption:**
  - Implemented zero-overhead snapshot encryption using **AES-256-GCM** (AES-NI / ARMv8 Crypto Extensions) and **ChaCha20-Poly1305** streaming AEAD fallback.
  - Zero hot-path overhead: in-memory SwissTable lookups and SIMD vector dot products operate on plaintext in memory; encryption and decryption stream through 64 KiB buffers out-of-band during background snapshot disk writes and boot hydration.
  - Per-chunk 96-bit nonces ($Nonce_i = MasterNonce \oplus i$) and index-bound AAD ($AAD = i$) prevent chunk reordering, substitution, or truncation.
- **Wire Format `KDB\x03` & Seamless Backward Compatibility:**
  - Added `KDB\x03` wire format containing 32-byte HKDF salt, 12-byte master nonce, encrypted 64 KiB chunks, and EOF sentinel `0u32` before the IEEE 802.3 CRC32 trailer.
  - Automatically loads unencrypted legacy `KDB\x02` and unencrypted `KDB\x03` snapshots with zero key prompts or configuration.
- **Key Ingestion & Zeroization:**
  - Supports 32-byte raw binary master key files (`snapshot-encryption-key-file`), 64-character hex keys, or passphrases derived with HKDF-SHA256 (`snapshot-encryption-key`).
  - Volatile memory zeroization upon drop (`std::ptr::write_volatile`).
- **Offline Snapshot Diagnostics (`kachedb-cli`):**
  - Added `kachedb-cli snapshot-info <FILE.kdb>` subcommand to inspect format version, timestamp, encryption status, cipher suite, salt, master nonce, and verify full CRC32 checksum integrity.

### 🧠 Hybrid Context Engine & Vector Upgrades
- **64-Bit Tag Bitmask Pre-Filtering:**
  - High-speed bitwise pre-filtering skipping irrelevant vectors before SIMD dot product computation.
- **Hierarchical Document Chunking & Parent Pointers:**
  - Added `parent_key` linkage in vector entries to seamlessly retrieve full parent context documents from SwissTable.
- **Automatic Multi-Core Auto-Parallelism:**
  - Setting `workers 0` in `kachedb.conf` automatically detects available physical/logical CPU cores.
- **Antigravity IDE Integration Guide:**
  - Added comprehensive guide and production-tested `.agents/AGENTS.md` rule template (`docs/guides/agentic-ide-integration.md`) for configuring KacheDB as an autonomous persistent memory layer for Antigravity IDE coding agents.

---

## [v0.1.0] — 2026-09-08 (Official Production Stable Release)

### 🚀 Production Stabilization & Single-Node Core Lock
- **Canonical Configuration File & CLI Flags (`kachedb.conf`):**
  - Introduced canonical configuration template `kachedb.conf` documenting production defaults for network, memory pools, persistence, and TLS.
  - Implemented `-c` / `--config <path>` flag support in `kachedb-server` with clean CLI override precedence.
- **Connection Limiting & Quota Management (`maxclients`):**
  - Added global atomic client tracking and limit enforcement (`maxclients`, default: 10,000).
  - Automatically rejects over-capacity connections with `-ERR max number of clients reached\r\n` and immediate graceful disconnect.
- **Extended Redis Command Compatibility (`DBSIZE`, `TYPE`, `FLUSHDB`, `FLUSHALL`):**
  - Added `DBSIZE`: returns exact count of active keys across all 256 shards in $O(1)$.
  - Added `TYPE <key>`: returns `+string\r\n` or `+none\r\n` matching Redis specifications.
  - Added `FLUSHDB` and `FLUSHALL`: clears in-memory tables and instantly recycles slab blocks back into core memory pools without memory leaks.
- **Hyper-Optimized Distroless Docker Image (37.5 MB disk / ~12 MB download):**
  - Transitioned runtime image to `gcr.io/distroless/cc-debian12:nonroot` with automatic binary debug symbol stripping (`strip`).
  - Core KacheDB binaries total only **3.2 MB**; full uncompressed runtime slashed from 108 MB down to **37.5 MB** ($2.9\times$ reduction, ~12 MB compressed transfer).
- **Production Systemd Service Unit (`docker/kachedb.service`):**
  - Added hardened systemd unit file with security sandboxing (`ProtectSystem=strict`, `ProtectHome=true`, `LimitNOFILE=65535`).
- **mdBook Official Documentation Site:**
  - Configured mdBook documentation build with multi-version dropdown switcher (`v0.1.0 (Stable)` and `latest`) deployed to `https://vubon.github.io/kachedb/`.
  - Added automated GitHub Actions documentation deployment workflow (`.github/workflows/docs.yml`).

---

## [v0.1.0-beta.3] — 2026-09-06

### 🏆 Milestone Benchmark Victory: Lowest Memory Footprint & 3.56M QPS
- **Uncontested #1 Across Memory and Speed (`docs/benchmarks/benchmark_comparison_results.md`):**
  - **Lowest Peak RSS:** **`871.4 MiB`** — Lower memory footprint than Redis (`1,001 MiB`), Valkey (`932 MiB`), and Dragonfly (`1.05 GiB`).
  - **Peak GET (Reads):** **`3,563,603 QPS`** ($3.69\times$ Redis, $3.45\times$ Valkey, $1.55\times$ Dragonfly).
  - **Peak SET (Writes):** **`3,217,341 QPS`** ($3.48\times$ Redis, $3.25\times$ Valkey, $1.57\times$ Dragonfly).
  - **Mixed 80/20 QPS:** **`3,524,141 QPS`** ($3.75\times$ Redis, $3.65\times$ Valkey, $1.75\times$ Dragonfly).
  - **P50 Tail Latency:** **`0.703 ms`** ($4.62\times$ faster than Redis $3.25\text{ ms}$, $1.86\times$ faster than Dragonfly $1.31\text{ ms}$).
  - **P99 Tail Latency:** **`3.535 ms`** (Lowest tail latency of all tested engines).

### 🧹 Megaslab Adaptive Compaction & Memory Optimization (`crates/kachedb-core`)
- **Continuous Megaslab Page Deflation:**
  - Implemented `madvise(MADV_DONTNEED)` on free slab pages in the megaslab allocator to immediately yield physical pages back to the operating system kernel without unmapping virtual address space.
  - Background compaction routine reclaims unused slab frames and defragments active slots.
- **Hot-Path SET Optimization & Multi-Arena Recycling:**
  - Removed hot-path `SystemTime::now()` syscalls from pool allocation paths.
  - Implemented cross-arena round-robin recycling (`recycle_slot()`) avoiding pipeline stalls under stringent memory constraints.
  - Eliminated mutex locking on hot mutation paths with atomic fast-path flags.

### 📐 HNSW Vector Indexing & 8-Bit Scalar Quantization (`crates/kachedb-vector`)
- **Hierarchical Navigable Small World (HNSW) Index:**
  - Implemented multi-layer HNSW graph exploration supporting sub-millisecond approximate nearest neighbor (ANN) search over massive vector datasets.
  - Configurable graph connectivity parameters `M` and `ef_construction` via `VINDEX CREATE <index> TYPE HNSW`.
- **SQ8 Scalar Quantization:**
  - Added 8-bit scalar quantization compressing 32-bit floating-point embeddings by $4\times$ (75% memory footprint reduction) with minimal recall degradation.
  - Hardware-accelerated integer dot products leveraging AVX2 and NEON SIMD instructions.

### 💾 Append-Only File (AOF) Persistence Engine (`crates/kachedb-core` & `crates/kachedb-net`)
- **Streaming Binary Journaling (`.kaof`):**
  - Continuous binary append log recording all state mutations (`SET`, `DEL`, `EXPIRE`, `VADD`, `VDEL`).
  - Framing with 32-bit CRC32 integrity checksums per transaction record.
  - Configurable sync policies: `always`, `everysec`, and `no`.
- **Startup Crash Recovery & Replay:**
  - High-throughput parallel log replayer parsing `.kaof` records at server startup to reconstruct state.
- **Online Zero-Downtime Compaction (`BGREWRITEAOF`):**
  - Non-blocking background compaction snapshotting current in-memory keyspace into a fresh minimal journal file.

### 🔒 TLS 1.3 Encryption & Password Authentication Hardening (`crates/kachedb-net`)
- **Native TLS 1.3 Wire Security:**
  - Direct TLS termination powered by `rustls 0.23` with ALPN `resp/2` negotiation.
  - Optional Mutual TLS (mTLS) client certificate verification (`--ssl-cert`, `--ssl-key`, `--ssl-ca`).
- **Timing-Safe Password Authentication:**
  - Constant-time password hashing and verification resisting side-channel timing attacks via `AUTH <password>`.

---

## [v0.1.0-beta.2] — 2026-09-02

### ⚡ Batch Vector Operations & AI Ecosystem Integration
- **Zero-Copy Bulk Vector Operations (`crates/kachedb-proto-resp` & `crates/kachedb-net`):**
  - Added `VADD_BATCH` for bulk ingestion of embedding vectors and JSON payloads in a single round-trip.
  - Added `VSEARCH_BATCH` for parallel multi-query similarity searches across shared index graphs.
- **Benchmarking & Tooling Enhancements (`crates/kachedb-bench`):**
  - Added `-P/--pipeline` and `-t/--command` CLI flags.
  - Pre-allocated zero-heap RESP frame builder for saturating multi-gigabit pipelines.
- **OpenAI Reverse Proxy Integration Guide:**
  - Added comprehensive integration guide and reference architecture for OpenAI semantic caching proxy.

---

## [v0.1.0-beta.1] — 2026-08-30

### ⏱️ Full Redis TTL Lifecycle & Active Timing Wheel Expiry Engine
- **RESP Key Expiration & TTL Lifecycle Primitives (`crates/kachedb-proto-resp` & `crates/kachedb-hash`):**
  - Implemented standard RESP2/RESP3 commands: `EXPIRE`, `PEXPIRE`, `EXPIREAT`, `PEXPIREAT`, `TTL`, `PTTL`, and `PERSIST`.
  - In-place TTL metadata updates in 64-byte `TableEntry` with zero heap reallocations and no Megaslab slot moves.
- **Active Background Timing Wheel Memory Reclamation (`crates/kachedb-core` & `crates/kachedb-net`):**
  - Integrated the hierarchical $\mathcal{O}(1)$ 3,600-bucket `HashedTimingWheel` directly into the worker event loop tick.
  - Active 1-second interval eviction of expired keys with atomic removal from the `ShardedSwissTable` and immediate slot deallocation back to the `SlabPool` free-list.
- **Extended Redis Commands (`crates/kachedb-proto-resp` & `crates/kachedb-net`):**
  - Added zero-allocation implementations of `MSET`, `INCR`, `DECR`, `INCRBY`, `DECRBY`, `APPEND`, and `STRLEN`.
- **Observability & Modern Client Introspection:**
  - Implemented `INFO` (`server`, `memory`, `stats`, `keyspace`, `vectorengine`), `COMMAND` / `COMMAND DOCS`, `HELLO 2/3`, and `CLIENT SETNAME/GETNAME/ID/LIST`.
- **Multi-Architecture Container Release:**
  - Configured multi-arch `linux/amd64` and `linux/arm64` container builds publishing to GitHub Container Registry (`ghcr.io/vubon/kachedb`).

---

## [v0.1.0-alpha.4] — 2026-08-28

### 🧠 In-Memory SIMD Vector Search & Semantic Cache Engine
- **Hardware-Accelerated SIMD Vector Math Kernel (`crates/kachedb-vector`):**
  - **ARM NEON Kernel (`aarch64`):** 128-bit `vfmaq_f32` with 4-way loop unrolling (16 floats per iteration) delivering $< 120\text{ ns}$ dot products.
  - **x86_64 AVX2 / FMA Kernel:** 256-bit `_mm256_fmadd_ps` with 4-way loop unrolling (32 floats per iteration) delivering $> 40\text{ GB/s}$ throughput.
  - **Runtime CPUID Probing:** Dynamic feature detection on x86_64 (`is_x86_feature_detected!`) with auto-vectorized portable scalar fallback.
  - **Math Routines:** $L_2$ vector pre-normalization (`l2_normalize`), normalized Cosine Similarity (`cosine_similarity_normalized`), and Euclidean distance.
- **In-Memory `VectorIndex` & `VectorIndexRegistry`:**
  - Contiguous float storage arena with 64-byte alignment for maximum CPU L1/L2 cache locality.
  - Multi-tenant named index isolation (`VectorIndexRegistry`).
  - Active TTL expiration and lazy background reclaiming for temporary session vectors.
  - Thread-safe concurrency with reader-writer locks (`parking_lot::RwLock`).
- **RESP Vector Command Suite (`crates/kachedb-proto-resp` & `crates/kachedb-net`):**
  - Added zero-allocation parsing and execution for:
    - `VADD <index> <id> <dim> <vector_bytes> [PAYLOAD <payload>] [EX <seconds>]`
    - `VSEARCH <index> <query_bytes> [TOPK <k>] [THRESHOLD <min_sim>]`
    - `VDEL <index> <id>`
    - `VSTATS <index>`
- **Benchmarks & Test Suite:** Added Criterion micro-benchmarks (`benches/simd_vector.rs`) and unit tests across math kernels, index registry, and RESP wire execution (109/109 workspace tests passing).

---

## [v0.1.0-alpha.3] — 2026-08-24

### 🏆 Scorecard Clean Sweep (Clean #1 Across All Metrics)
- **GET (Reads):** Reached **`2,912,997 QPS`** (+64.1% over Dragonfly 1.78M, +205% over Valkey 953k, +264% over Redis 800k).
- **Mixed (80/20):** Reached **`2,127,839 QPS`** (+31.0% over Dragonfly 1.62M, +135% over Valkey 902k, +147% over Redis 859k).
- **SET (Writes):** Maintained **`2,896,299 QPS`** (+48% over Dragonfly 1.96M, +241% over Valkey 849k, +262% over Redis 800k).
- **P50 Tail Latency:** **`0.911 ms`** ($1.58\times$ lower than Dragonfly 1.44 ms, $3.44\times$ lower than Valkey 3.14 ms, $3.76\times$ lower than Redis 3.42 ms).
- **P99 Tail Latency:** **`4.319 ms`** ($1.65\times$ lower than Dragonfly 7.14 ms, $1.73\times$ lower than Valkey 7.49 ms).

### ⚡ Architectural & Memory Scaling Breakthroughs
- **Connection-Aware Accept-Dispatch Architecture (`kachedb-net`):**
  - Eliminated Linux `SO_REUSEPORT` 4-tuple localhost connection skew by introducing a dedicated `AcceptDispatcher` thread.
  - Round-robin distributes client sockets to worker threads via bounded `crossbeam-channel` rings.
  - Saturated all 4 CPU cores evenly at 90.5%+ utilization across all workloads.
- **Dynamic 16 MB Swiss Table with Auto-Shrinking (`kachedb-hash`):**
  - Reduced initial `ShardedSwissTable` memory from **1.07 GiB** down to **16 MB** (1,024 slots per shard).
  - **Auto-Grow:** Independent micro-shards double capacity when load factor exceeds **87.5%**.
  - **Auto-Shrink:** Independent micro-shards halve capacity when load factor drops below **12.5%** down to minimum floor, actively releasing memory back to the OS.
- **Lazy Megaslab Arena Allocation (`kachedb-core`):**
  - Removed pre-warmed slab allocations from `SlabPool::new()` — arenas grow lazily on first allocation per class.
  - Peak RAM reduced by **61%** (from 3.85 GiB $\rightarrow$ **1.507 GiB**).
- **Configurable Memory Sizing (`kachedb-server`, `docker/`):**
  - Configured `--pool-mb 256` default baseline matching Redis and Dragonfly 1.0 GB memory footprints.

---

## [v0.1.0-alpha.2] — 2026-08-23

### 🚀 Landmark Performance Breakthroughs
- **Dethroned Redis, Valkey, and DragonflyDB on Throughput:**
  - **SET (Writes):** Reached **`2,945,079 QPS`** (+58% over Dragonfly, +220% over Valkey, +247% over Redis).
  - **GET (Reads):** Reached **`2,776,102 QPS`** (+38% over Dragonfly, +179% over Valkey, +236% over Redis).
  - **Mixed (80/20):** Reached **`2,676,994 QPS`** (+29% over Dragonfly, +190% over Valkey, +216% over Redis).
- **Sub-Millisecond Tail Latency:**
  - **P50 Latency:** Achieved **`0.855 ms`** ($1.67\times$ faster than Dragonfly $1.431\text{ ms}$, $4.17\times$ faster than Redis $3.567\text{ ms}$).
  - **P99 Latency:** **`4.543 ms`** across concurrent pipelined connections.

### ⚡ Architectural & Engine Optimizations
- **Zero-Allocation Flat SwissTable (`kachedb-hash`):**
  - Converted `SwissTable` from `Vec<Option<Box<HashEntry>>>` to a contiguous, pre-allocated `Vec<HashEntry>`.
  - Completely eliminated runtime `malloc` lock contention during multi-threaded `SET` operations.
- **$O(1)$ Active Arena Fast Path & FIFO Ring Recycling (`kachedb-core`):**
  - Implemented direct $O(1)$ active arena caching (`active_arena: [Option<usize>; 6]`) and reverse lookup table (`slab_id_to_arena`).
  - Added continuous FIFO slot reuse cursor (`allocate_or_recycle()`) preventing memory exhaustion pipeline stalls.
- **Full-Duplex TCP Pipeline & `TCP_NODELAY` (`kachedb-net`, `kachedb-server`):**
  - Enabled `TCP_NODELAY` across all accepted client sockets, eliminating 40ms Nagle algorithm latency delays.
  - Streamlined socket event loop with non-blocking level-triggered socket buffer flushes.
  - Added zero-copy in-place slice feeding and response buffer recycling.

### 🧪 Benchmarks & Quality Infrastructure
- **Comprehensive Multi-Engine Benchmark Suite (`docker/`):**
  - Added automated Docker-isolated test harness comparing Redis 7.4, Valkey 8.0, DragonflyDB, and KacheDB under identical resource constraints (4 CPUs, 4 GB RAM).
  - Generates reproducible comparative Markdown scorecards.
- **Developer Rules & Pre-Commit Gates (`AGENTS.md`):**
  - Codified mandatory pre-commit verification gates: `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, and `cargo test --workspace`.

---

## [v0.1.0-alpha.1] — 2026-08-22

### 🌟 Initial Release
- **Dual-Engine In-Memory Storage:**
  - Standard KV cache supporting RESP2 / RESP3 binary protocol (`PING`, `SET`, `GET`, `MGET`, `DEL`, `EXISTS`, `QUIT`).
  - LLM KV-cache engine with Shared-Prefix Radix Tree, copy-on-write epochs, and zero-copy POSIX SHM IPC (`/dev/shm`).
- **SIMD Swiss Table & S3-FIFO Eviction:**
  - SIMD control byte probe groups with 7-bit H2 fingerprints.
  - S3-FIFO cache eviction (Small, Main, and Ghost rings).
- **Megaslab Arena Allocator:**
  - 2 MB power-of-two slab classes with cache-line-aligned slot layouts and zero runtime fragmentation.
- **Thread-Per-Core Network Engine:**
  - Shared-nothing worker threads pinned to CPU cores with `SO_REUSEPORT` listeners.
- **CLI & Benchmark Tools:**
  - `kachedb-cli` terminal client with interactive REPL.
  - `kachedb-bench` high-throughput load generator.
