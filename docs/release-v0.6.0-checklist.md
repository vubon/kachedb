# Coordinated Release Checklist — `kachedb v0.6.0` & `kachedb-py v0.5.0`

> **Human-in-the-loop gate:** Do **NOT** create git tags, publish crates/PyPI packages,
> or push release artifacts until all automated CI gates AND dedicated Linux NVIDIA
> CUDA 12.9.1 host benchmarks (Gate 1 & Gate 2) are checked off below.

---

## 1. Pre-Release Code & Automated CI Verification (CPU / macOS & Linux)

- [ ] **Rust workspace formatting & lint (`kachedb`):**
  - `cargo fmt --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] **Rust test suite (`kachedb`):**
  - `cargo test --workspace` (including `crates/kachedb-server/tests/kv_compat.rs`, `kachedb-nvme`, `kachedb-kv`, `kachedb-shm`, `kachedb-radix`, `kachedb-proto-tensor`)
  - Verify Linux CI exercises `io_uring_direct` / `O_DIRECT` and `pidfd_open` `POLLIN` tests (no unexpected skips on Linux).
- [ ] **Python SDK formatting, lint, strict typing & tests (`kachedb-py`):**
  - `ruff format --check src/ tests/ benchmarks/`
  - `ruff check src/ tests/ benchmarks/`
  - `mypy --strict src/kachedb/ benchmarks/`
  - Full unit suite + live cross-process KV suite (`test_kv_skeleton.py`, `test_kv_tiered.py`, `test_vllm_v1.py`, `test_sglang_hicache.py`, `test_release_compat_u6.py`)
- [ ] **Ecosystem backward compatibility (`C-08`):**
  - `kachedb-mcp` test suite passes (`pytest tests/`) against `kachedb-py v0.5.0` & `kachedb v0.6.0`.
  - `kachedb-proxy` test suite passes (`cargo test`).
  - `kachedb/bindings/python` remains deprecated with zero active feature diffs since `v0.5.0`.
  - Default `kv-cache-enabled no` + `--no-shm` creates 0 `/dev/shm` files and preserves `INFO server` `kachedb_version:0.6.0`.

---

## 2. Dedicated Linux NVIDIA CUDA 12.9.1 Host Validation (Required Before Tagging)

- [ ] **Build & pin isolated `linux/amd64` container images:**
  - vLLM `0.11.1` (`torch==2.9.0`, `CUDA 12.9.1`, wake-up patch):
    ```bash
    docker build --platform linux/amd64 -f docker/vllm-0.11.1/Dockerfile \
      --iidfile /tmp/kachedb-vllm-image-id -t kachedb-vllm:0.11.1 .
    ```
  - Stock SGLang `0.5.3.post1` (`torch==2.8.0`, `CUDA 12.9.1`, zero patches):
    ```bash
    docker build --platform linux/amd64 -f docker/sglang-0.5.3.post1/Dockerfile \
      --iidfile /tmp/kachedb-sglang-image-id -t kachedb-sglang:0.5.3.post1 .
    ```
  - Record immutable image digests:
    - `kachedb-vllm:0.11.1`: `sha256:<pending-gpu-host>`
    - `kachedb-sglang:0.5.3.post1`: `sha256:<pending-gpu-host>`
- [ ] **Live CUDA DMA round-trip & engine smoke tests:**
  - `KACHEDB_SERVER_BIN=/path/to/kachedb-server pytest -v -rs tests/test_vllm_v1.py -k live_cuda_round_trip` (both `direct-shm` and `pinned-staging` pass)
  - Verify idle delayed-save wake-up reclaims GPU blocks in 1 zero-token step on patched vLLM `0.11.1`.
  - Verify stock SGLang `0.5.3.post1` dynamic `StorageBackendFactory` registration transfers `>= 2` pages with `page_size > 1`, partial eviction `[tensor_0, None]`, and cold-RAM NVMe promotion.
- [ ] **Milestone 4 Benchmarks (`meta-llama/Llama-3.1-8B-Instruct`, pinned HF SHA, 5-min warmup + 3×10-min runs):**
  - Record pinned HF commit SHA: `<pending-gpu-host>`
  - Record GPU & NVMe hardware model: `<pending-gpu-host>`
  - Run `python3 -m benchmarks.kv_offload evaluate ...` across Suites A (`16K`), B (`32K–64K`), and C (`128K <= 131,072` tokens) for both vLLM and SGLang:
    - [ ] **Gate 1 PASS:** Same-impl `kachedb_ram_only` vs. `kachedb_ram_nvme` (verified `active_spills_total > 0`) → Decode TPOT `p99` delta `< 2%` (noise `< 0.5%`).
    - [ ] **Gate 2 PASS:** `kachedb_ram_nvme` vs. `(1) vram_only`, `(2) kachedb_ram_only`, and `(3) native_ram_only` → `>= 40%` Tier-3-cohort TTFT `p95` reduction against all three baselines + greedy output equivalence.

---

## 3. Coordinated Release Execution (Manual Operator Sign-Off Only)

1. Finalize release dates in `kachedb/CHANGELOG.md` (`[v0.6.0]`) and `kachedb-py/CHANGELOG.md` (`[0.5.0]`).
2. Merge `feat/kv-cache-offloader` PRs in `kachedb` first, then update `KACHEDB_SERVER_REF` in `kachedb-py` CI and merge `kachedb-py`.
3. Tag & publish `kachedb` `v0.6.0` (`git tag -a v0.6.0 -m "Release v0.6.0"`).
4. Build and verify `kachedb-py` sdist/wheel (`python -m build`), smoke-test `pip install` in clean `numpy`-only venv, then tag `v0.5.0` and publish to PyPI.
