//! Canonical BLAKE3 key derivations (`KVEC1`, `KVL1`, `KVS2`, `KVG1`) and deterministic
//! Mode A/B layer-group partition math (`C-01`, `BR2.1`, `BR2.2`, `BR2.3`).

use crate::descriptor::KvTensorDType;
use crate::kvb1::{KvLayout, ProtoTensorError};

/// Domain separation prefixes (`C-01`).
pub const DOMAIN_EXEC_CONFIG: &[u8; 5] = b"KVEC1";
pub const DOMAIN_LOGICAL_V1: &[u8; 4] = b"KVL1";
pub const DOMAIN_SGLANG_V2: &[u8; 4] = b"KVS2";
pub const DOMAIN_GROUP_V1: &[u8; 4] = b"KVG1";

/// Engine block-keying scheme discriminant (`C-01`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineScheme {
    VllmFixedBlock = 1,
    SglangOpaque = 2,
    Canonical16Tok = 3,
}

impl EngineScheme {
    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for EngineScheme {
    type Error = ProtoTensorError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::VllmFixedBlock),
            2 => Ok(Self::SglangOpaque),
            3 => Ok(Self::Canonical16Tok),
            other => Err(ProtoTensorError::UnsupportedEngineScheme(other)),
        }
    }
}

/// Execution configuration inputs hashed under domain `KVEC1` to produce `exec_config_digest`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecConfigInput {
    pub rope_type: String,
    pub rope_base: f64,
    pub rope_factors: Vec<u32>,
    pub sliding_window: u32,
    pub softcap: f32,
    pub attn_variant: u8,
    pub pos_emb_scheme: u8,
    pub kv_scale_mode: u8,
    /// Ordered per-layer static `(k_scale, v_scale)` FP8 scale vector.
    pub static_scales: Vec<(f32, f32)>,
}

impl ExecConfigInput {
    /// Encodes the canonical pre-hash bytes for `exec_config_digest`.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProtoTensorError> {
        let mut buf = Vec::with_capacity(64 + self.rope_type.len() + self.static_scales.len() * 8);
        write_str(&mut buf, &self.rope_type)?;
        buf.extend_from_slice(&self.rope_base.to_bits().to_le_bytes());
        write_u32_slice(&mut buf, &self.rope_factors)?;
        buf.extend_from_slice(&self.sliding_window.to_le_bytes());
        buf.extend_from_slice(&self.softcap.to_bits().to_le_bytes());
        buf.push(self.attn_variant);
        buf.push(self.pos_emb_scheme);
        buf.push(self.kv_scale_mode);
        let scale_len = u16::try_from(self.static_scales.len()).map_err(|_| {
            ProtoTensorError::InvalidCanonicalKey("static_scales length exceeds u16::MAX".into())
        })?;
        buf.extend_from_slice(&scale_len.to_le_bytes());
        for &(k_scale, v_scale) in &self.static_scales {
            buf.extend_from_slice(&k_scale.to_bits().to_le_bytes());
            buf.extend_from_slice(&v_scale.to_bits().to_le_bytes());
        }
        Ok(buf)
    }

    /// Computes `BLAKE3(b"KVEC1" || canonical_bytes)`.
    pub fn digest(&self) -> Result<[u8; 32], ProtoTensorError> {
        let body = self.encode_canonical()?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_EXEC_CONFIG);
        hasher.update(&body);
        Ok(*hasher.finalize().as_bytes())
    }
}

/// Canonical version-1 logical KV block identity (`BLAKE3("KVL1" || canonical_bytes)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalBlockKey {
    pub namespace: String,
    pub engine_scheme: EngineScheme,
    pub model_id: String,
    pub weights_revision: String,
    pub adapter_id: String,
    pub adapter_revision: String,
    pub exec_config_digest: [u8; 32],
    pub multimodal_hash: [u8; 32],
    pub dtype: KvTensorDType,
    pub kv_layout: KvLayout,
    pub num_layers: u16,
    pub num_heads: u16,
    pub head_dim: u16,
    pub block_size: u16,
    pub tp_rank: u16,
    pub tp_world_size: u16,
    pub pp_rank: u16,
    pub pp_world_size: u16,
    pub position_start: u64,
    pub parent_logical_digest: [u8; 32],
    pub tokens: Vec<u32>,
}

impl LogicalBlockKey {
    /// Validates `BR2.1` structural invariants on this logical block key.
    pub fn validate(&self) -> Result<(), ProtoTensorError> {
        validate_namespace(&self.namespace)?;
        if !matches!(
            self.engine_scheme,
            EngineScheme::VllmFixedBlock | EngineScheme::Canonical16Tok
        ) {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "LogicalBlockKeyV1 engine_scheme must be VllmFixedBlock (1) or Canonical16Tok (3)"
                    .into(),
            ));
        }
        if !matches!(
            self.kv_layout,
            KvLayout::Nhd | KvLayout::Hnd | KvLayout::VllmV1
        ) {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "LogicalBlockKeyV1 kv_layout must be NHD, HND, or vLLM_v1".into(),
            ));
        }
        if self.num_layers == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.block_size == 0
            || self.tp_world_size == 0
            || self.pp_world_size == 0
            || self.tp_rank >= self.tp_world_size
            || self.pp_rank >= self.pp_world_size
        {
            return Err(ProtoTensorError::InvalidGeometry(
                "invalid geometry or parallelism rank in LogicalBlockKeyV1",
            ));
        }
        let is_zero_parent = self.parent_logical_digest == [0u8; 32];
        if (self.position_start == 0) != is_zero_parent {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "position_start == 0 iff parent_logical_digest is all zeros".into(),
            ));
        }
        if self.tokens.is_empty() || self.tokens.len() > usize::from(self.block_size) {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "1 <= len(tokens) <= block_size violated".into(),
            ));
        }
        Ok(())
    }

    /// Encodes the canonical pre-hash `manifest_meta_bytes` payload for `key_version = 1`.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProtoTensorError> {
        self.validate()?;
        let mut buf = Vec::with_capacity(256);
        buf.push(1u8); // key_version = 1
        write_str(&mut buf, &self.namespace)?;
        buf.push(self.engine_scheme.as_u8());
        write_str(&mut buf, &self.model_id)?;
        write_str(&mut buf, &self.weights_revision)?;
        write_str(&mut buf, &self.adapter_id)?;
        write_str(&mut buf, &self.adapter_revision)?;
        buf.extend_from_slice(&self.exec_config_digest);
        buf.extend_from_slice(&self.multimodal_hash);
        buf.push(self.dtype.as_u8());
        buf.push(self.kv_layout.as_u8());
        buf.extend_from_slice(&self.num_layers.to_le_bytes());
        buf.extend_from_slice(&self.num_heads.to_le_bytes());
        buf.extend_from_slice(&self.head_dim.to_le_bytes());
        buf.extend_from_slice(&self.block_size.to_le_bytes());
        buf.extend_from_slice(&self.tp_rank.to_le_bytes());
        buf.extend_from_slice(&self.tp_world_size.to_le_bytes());
        buf.extend_from_slice(&self.pp_rank.to_le_bytes());
        buf.extend_from_slice(&self.pp_world_size.to_le_bytes());
        buf.extend_from_slice(&self.position_start.to_le_bytes());
        buf.extend_from_slice(&self.parent_logical_digest);
        write_u32_slice(&mut buf, &self.tokens)?;
        Ok(buf)
    }

    /// Decodes canonical pre-hash `manifest_meta_bytes` for `key_version = 1`.
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProtoTensorError> {
        let mut cur = Cursor::new(bytes);
        let key_version = cur.read_u8()?;
        if key_version != 1 {
            return Err(ProtoTensorError::InvalidCanonicalKey(format!(
                "expected key_version 1, got {key_version}"
            )));
        }
        let namespace = cur.read_str()?;
        let engine_scheme = EngineScheme::try_from(cur.read_u8()?)?;
        let model_id = cur.read_str()?;
        let weights_revision = cur.read_str()?;
        let adapter_id = cur.read_str()?;
        let adapter_revision = cur.read_str()?;
        let exec_config_digest = cur.read_bytes32()?;
        let multimodal_hash = cur.read_bytes32()?;
        let dtype = KvTensorDType::try_from(cur.read_u8()?)?;
        let kv_layout = KvLayout::try_from(cur.read_u8()?)?;
        let num_layers = cur.read_u16()?;
        let num_heads = cur.read_u16()?;
        let head_dim = cur.read_u16()?;
        let block_size = cur.read_u16()?;
        let tp_rank = cur.read_u16()?;
        let tp_world_size = cur.read_u16()?;
        let pp_rank = cur.read_u16()?;
        let pp_world_size = cur.read_u16()?;
        let position_start = cur.read_u64()?;
        let parent_logical_digest = cur.read_bytes32()?;
        let tokens = cur.read_u32_slice()?;
        cur.ensure_eof()?;

        let key = Self {
            namespace,
            engine_scheme,
            model_id,
            weights_revision,
            adapter_id,
            adapter_revision,
            exec_config_digest,
            multimodal_hash,
            dtype,
            kv_layout,
            num_layers,
            num_heads,
            head_dim,
            block_size,
            tp_rank,
            tp_world_size,
            pp_rank,
            pp_world_size,
            position_start,
            parent_logical_digest,
            tokens,
        };
        key.validate()?;
        Ok(key)
    }

    /// Computes `BLAKE3(b"KVL1" || canonical_bytes)`.
    pub fn digest(&self) -> Result<[u8; 32], ProtoTensorError> {
        let canonical = self.encode_canonical()?;
        Ok(Self::digest_from_canonical(&canonical))
    }

    /// Computes `BLAKE3(b"KVL1" || raw_canonical_bytes)`.
    pub fn digest_from_canonical(raw_canonical: &[u8]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_LOGICAL_V1);
        hasher.update(raw_canonical);
        *hasher.finalize().as_bytes()
    }

    /// Returns `true` when `other` shares the identical identity, execution config,
    /// geometry, and TP/PP rank tuple required for `BR2.1` parent-chain adjacency.
    pub fn same_config_and_rank(&self, other: &Self) -> bool {
        self.namespace == other.namespace
            && self.engine_scheme == other.engine_scheme
            && self.model_id == other.model_id
            && self.weights_revision == other.weights_revision
            && self.adapter_id == other.adapter_id
            && self.adapter_revision == other.adapter_revision
            && self.exec_config_digest == other.exec_config_digest
            && self.dtype == other.dtype
            && self.kv_layout == other.kv_layout
            && self.num_layers == other.num_layers
            && self.num_heads == other.num_heads
            && self.head_dim == other.head_dim
            && self.block_size == other.block_size
            && self.tp_rank == other.tp_rank
            && self.tp_world_size == other.tp_world_size
            && self.pp_rank == other.pp_rank
            && self.pp_world_size == other.pp_world_size
    }
}

/// Canonical version-2 opaque page identity for SGLang HiCache (`BLAKE3("KVS2" || canonical_bytes)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SglangOpaqueKey {
    pub namespace: String,
    pub model_id: String,
    pub weights_revision: String,
    pub adapter_id: String,
    pub adapter_revision: String,
    pub exec_config_digest: [u8; 32],
    pub dtype: KvTensorDType,
    pub kv_layout: KvLayout,
    pub num_layers: u16,
    pub num_heads: u16,
    pub head_dim: u16,
    pub page_size: u16,
    pub tp_rank: u16,
    pub tp_world_size: u16,
    pub pp_rank: u16,
    pub pp_world_size: u16,
    pub sglang_page_hash: String,
}

impl SglangOpaqueKey {
    pub fn validate(&self) -> Result<(), ProtoTensorError> {
        validate_namespace(&self.namespace)?;
        if self.kv_layout != KvLayout::SglangHiCache {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "SglangOpaqueKeyV1 kv_layout must be SglangHiCache (4)".into(),
            ));
        }
        if self.num_layers == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.page_size == 0
            || self.tp_world_size == 0
            || self.pp_world_size == 0
            || self.tp_rank >= self.tp_world_size
            || self.pp_rank >= self.pp_world_size
        {
            return Err(ProtoTensorError::InvalidGeometry(
                "invalid geometry or parallelism rank in SglangOpaqueKeyV1",
            ));
        }
        if self.sglang_page_hash.is_empty() {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "sglang_page_hash must be non-empty".into(),
            ));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProtoTensorError> {
        self.validate()?;
        let mut buf = Vec::with_capacity(192);
        buf.push(2u8); // key_version = 2
        write_str(&mut buf, &self.namespace)?;
        buf.push(EngineScheme::SglangOpaque.as_u8()); // engine_scheme = 2
        write_str(&mut buf, &self.model_id)?;
        write_str(&mut buf, &self.weights_revision)?;
        write_str(&mut buf, &self.adapter_id)?;
        write_str(&mut buf, &self.adapter_revision)?;
        buf.extend_from_slice(&self.exec_config_digest);
        buf.push(self.dtype.as_u8());
        buf.push(self.kv_layout.as_u8());
        buf.extend_from_slice(&self.num_layers.to_le_bytes());
        buf.extend_from_slice(&self.num_heads.to_le_bytes());
        buf.extend_from_slice(&self.head_dim.to_le_bytes());
        buf.extend_from_slice(&self.page_size.to_le_bytes());
        buf.extend_from_slice(&self.tp_rank.to_le_bytes());
        buf.extend_from_slice(&self.tp_world_size.to_le_bytes());
        buf.extend_from_slice(&self.pp_rank.to_le_bytes());
        buf.extend_from_slice(&self.pp_world_size.to_le_bytes());
        write_str(&mut buf, &self.sglang_page_hash)?;
        Ok(buf)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProtoTensorError> {
        let mut cur = Cursor::new(bytes);
        let key_version = cur.read_u8()?;
        if key_version != 2 {
            return Err(ProtoTensorError::InvalidCanonicalKey(format!(
                "expected key_version 2, got {key_version}"
            )));
        }
        let namespace = cur.read_str()?;
        let engine_scheme = EngineScheme::try_from(cur.read_u8()?)?;
        if engine_scheme != EngineScheme::SglangOpaque {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "SglangOpaqueKeyV1 engine_scheme must be 2".into(),
            ));
        }
        let model_id = cur.read_str()?;
        let weights_revision = cur.read_str()?;
        let adapter_id = cur.read_str()?;
        let adapter_revision = cur.read_str()?;
        let exec_config_digest = cur.read_bytes32()?;
        let dtype = KvTensorDType::try_from(cur.read_u8()?)?;
        let kv_layout = KvLayout::try_from(cur.read_u8()?)?;
        let num_layers = cur.read_u16()?;
        let num_heads = cur.read_u16()?;
        let head_dim = cur.read_u16()?;
        let page_size = cur.read_u16()?;
        let tp_rank = cur.read_u16()?;
        let tp_world_size = cur.read_u16()?;
        let pp_rank = cur.read_u16()?;
        let pp_world_size = cur.read_u16()?;
        let sglang_page_hash = cur.read_str()?;
        cur.ensure_eof()?;

        let key = Self {
            namespace,
            model_id,
            weights_revision,
            adapter_id,
            adapter_revision,
            exec_config_digest,
            dtype,
            kv_layout,
            num_layers,
            num_heads,
            head_dim,
            page_size,
            tp_rank,
            tp_world_size,
            pp_rank,
            pp_world_size,
            sglang_page_hash,
        };
        key.validate()?;
        Ok(key)
    }

    /// Computes `BLAKE3(b"KVS2" || canonical_bytes)`.
    pub fn digest(&self) -> Result<[u8; 32], ProtoTensorError> {
        let canonical = self.encode_canonical()?;
        Ok(Self::digest_from_canonical(&canonical))
    }

    /// Computes `BLAKE3(b"KVS2" || raw_canonical_bytes)`.
    pub fn digest_from_canonical(raw_canonical: &[u8]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_SGLANG_V2);
        hasher.update(raw_canonical);
        *hasher.finalize().as_bytes()
    }
}

/// Deterministic Mode A / Mode B layer partition formula (`C-01`, `BR2.3`).
///
/// Returns `(layer_start, num_layers_in_group)` for group `layer_group_id` out of
/// `expected_groups` over `num_layers` total layers.
pub fn compute_layer_group_range(
    num_layers: u16,
    expected_groups: u16,
    layer_group_id: u16,
) -> Result<(u16, u16), ProtoTensorError> {
    if num_layers == 0 || expected_groups == 0 || expected_groups > num_layers {
        return Err(ProtoTensorError::InvalidGeometry(
            "require 1 <= expected_groups <= num_layers",
        ));
    }
    if layer_group_id >= expected_groups {
        return Err(ProtoTensorError::InvalidGeometry(
            "layer_group_id must be < expected_groups",
        ));
    }
    let base = num_layers / expected_groups;
    let rem = num_layers % expected_groups;
    let layer_start = layer_group_id * base + layer_group_id.min(rem);
    let layer_count = base + u16::from(layer_group_id < rem);
    Ok((layer_start, layer_count))
}

/// Physical per-layer-group digest (`BLAKE3("KVG1" || logical_or_opaque_digest || g_le16 || G_le16)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupBlockKey {
    pub group_key_digest: [u8; 32],
    pub logical_or_opaque_digest: [u8; 32],
    pub layer_group_id: u16,
    pub expected_groups: u16,
    pub layer_start: u16,
    pub num_layers_in_group: u16,
}

impl GroupBlockKey {
    /// Derives `GroupBlockKey` and its deterministic layer range for `(layer_group_id, expected_groups)`.
    pub fn derive(
        logical_or_opaque_digest: [u8; 32],
        layer_group_id: u16,
        expected_groups: u16,
        num_layers: u16,
    ) -> Result<Self, ProtoTensorError> {
        let (layer_start, num_layers_in_group) =
            compute_layer_group_range(num_layers, expected_groups, layer_group_id)?;
        let group_key_digest =
            Self::digest(logical_or_opaque_digest, layer_group_id, expected_groups);
        Ok(Self {
            group_key_digest,
            logical_or_opaque_digest,
            layer_group_id,
            expected_groups,
            layer_start,
            num_layers_in_group,
        })
    }

    /// Computes `BLAKE3(b"KVG1" || logical_or_opaque_digest || g_le16 || G_le16)`.
    pub fn digest(
        logical_or_opaque_digest: [u8; 32],
        layer_group_id: u16,
        expected_groups: u16,
    ) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_GROUP_V1);
        hasher.update(&logical_or_opaque_digest);
        hasher.update(&layer_group_id.to_le_bytes());
        hasher.update(&expected_groups.to_le_bytes());
        *hasher.finalize().as_bytes()
    }
}

/// Validates a KV namespace (`1..=256` bytes, no ASCII whitespace or NUL).
pub fn validate_namespace(ns: &str) -> Result<(), ProtoTensorError> {
    if ns.is_empty() || ns.len() > 256 || ns.bytes().any(|b| b == 0 || b.is_ascii_whitespace()) {
        return Err(ProtoTensorError::InvalidCanonicalKey(
            "namespace must be 1..=256 bytes without whitespace or NUL".into(),
        ));
    }
    Ok(())
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> Result<(), ProtoTensorError> {
    let len = u16::try_from(s.len()).map_err(|_| {
        ProtoTensorError::InvalidCanonicalKey("string exceeds u16::MAX bytes".into())
    })?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn write_u32_slice(buf: &mut Vec<u8>, vals: &[u32]) -> Result<(), ProtoTensorError> {
    let len = u16::try_from(vals.len()).map_err(|_| {
        ProtoTensorError::InvalidCanonicalKey("u32 slice length exceeds u16::MAX".into())
    })?;
    buf.extend_from_slice(&len.to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ProtoTensorError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            ProtoTensorError::InvalidCanonicalKey("cursor offset overflow".into())
        })?;
        if end > self.bytes.len() {
            return Err(ProtoTensorError::InvalidCanonicalKey(
                "unexpected EOF decoding canonical key".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ProtoTensorError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, ProtoTensorError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, ProtoTensorError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, ProtoTensorError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_bytes32(&mut self) -> Result<[u8; 32], ProtoTensorError> {
        let b = self.take(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn read_str(&mut self) -> Result<String, ProtoTensorError> {
        let len = usize::from(self.read_u16()?);
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .map_err(|_| ProtoTensorError::InvalidCanonicalKey("invalid UTF-8 string".into()))
    }

    fn read_u32_slice(&mut self) -> Result<Vec<u32>, ProtoTensorError> {
        let len = usize::from(self.read_u16()?);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_u32()?);
        }
        Ok(out)
    }

    fn ensure_eof(&self) -> Result<(), ProtoTensorError> {
        if self.pos != self.bytes.len() {
            return Err(ProtoTensorError::InvalidCanonicalKey(format!(
                "trailing {} bytes in canonical key",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }
}
