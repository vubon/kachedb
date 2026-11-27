//! Frozen 128-byte little-endian `KVB1` binary slot header and IEEE 802.3 CRC32 verification (`C-01`).

use thiserror::Error;

use crate::descriptor::KvTensorDType;

/// Magic bytes at offset `0..4` of every `KVB1` header.
pub const KVB1_MAGIC: [u8; 4] = *b"KVB1";
/// Frozen header size in bytes (`128`).
pub const KVB1_HEADER_BYTES: usize = 128;
/// Maximum supported single-slot payload size (2 MiB, `Kv2MB` class).
pub const KVB1_MAX_PAYLOAD_BYTES: u32 = 2 * 1024 * 1024;
/// Stack chunk size used when hashing cross-process `MAP_SHARED` slot payloads.
const CRC_CHUNK_BYTES: usize = 32 * 1024;

/// Typed error enumeration for `KVB1` framing, strict dtypes, and canonical keys.
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum ProtoTensorError {
    #[error("unsupported tensor dtype discriminant: {0}")]
    UnsupportedDType(u8),
    #[error("unsupported KV layout discriminant: {0}")]
    UnsupportedLayout(u8),
    #[error("unsupported engine scheme discriminant: {0}")]
    UnsupportedEngineScheme(u8),
    #[error("invalid KVB1 magic bytes: {0:?}")]
    InvalidMagic([u8; 4]),
    #[error("invalid KVB1 header length: expected {expected}, got {actual}")]
    InvalidHeaderLength { expected: usize, actual: usize },
    #[error("invalid KVB1 header_bytes field: {0}")]
    InvalidHeaderBytesField(u16),
    #[error("invalid KVB1 flags: expected 0, got {0}")]
    InvalidFlags(u16),
    #[error("non-zero reserved bytes at offset {offset}")]
    NonZeroReserved { offset: usize },
    #[error("invalid KVB1 geometry: {0}")]
    InvalidGeometry(&'static str),
    #[error("payload_bytes mismatch: expected {expected}, got {actual}")]
    PayloadSizeMismatch { expected: u32, actual: u32 },
    #[error("payload_bytes {payload_bytes} exceeds class maximum {max_payload}")]
    PayloadExceedsClassMax {
        payload_bytes: u32,
        max_payload: u32,
    },
    #[error("CRC32 mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("boot_epoch_id or slot generation mismatch")]
    EpochOrGenerationMismatch,
    #[error("invalid canonical key encoding: {0}")]
    InvalidCanonicalKey(String),
}

/// Canonical KV tensor memory layout discriminant (`C-01`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvLayout {
    /// `[num_tokens, num_heads, head_dim]`
    Nhd = 1,
    /// `[num_heads, num_tokens, head_dim]`
    Hnd = 2,
    /// vLLM v1 paged block layout
    VllmV1 = 3,
    /// SGLang HiCache page layout
    SglangHiCache = 4,
}

impl KvLayout {
    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for KvLayout {
    type Error = ProtoTensorError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Nhd),
            2 => Ok(Self::Hnd),
            3 => Ok(Self::VllmV1),
            4 => Ok(Self::SglangHiCache),
            other => Err(ProtoTensorError::UnsupportedLayout(other)),
        }
    }
}

/// Frozen 128-byte little-endian `KVB1` binary header stored at offset `0` of every slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kvb1Header {
    pub key_digest: [u8; 32],
    pub dtype: KvTensorDType,
    pub kv_layout: KvLayout,
    pub layer_group_id: u16,
    pub expected_groups: u16,
    pub layer_start: u16,
    pub num_layers_in_group: u16,
    pub block_size: u16,
    pub num_heads: u16,
    pub head_dim: u16,
    pub payload_bytes: u32,
    pub boot_epoch_id: u64,
    pub generation: u64,
    pub crc32: u32,
}

impl Kvb1Header {
    /// Computes checked `2 * num_layers_in_group * num_heads * block_size * head_dim * elem_bytes`.
    pub fn checked_payload_bytes(
        num_layers_in_group: u16,
        num_heads: u16,
        block_size: u16,
        head_dim: u16,
        dtype: KvTensorDType,
    ) -> Result<u32, ProtoTensorError> {
        if num_layers_in_group == 0 || num_heads == 0 || block_size == 0 || head_dim == 0 {
            return Err(ProtoTensorError::InvalidGeometry(
                "layer/head/block_size/head_dim dimensions must be >= 1",
            ));
        }
        let total = 2u64
            .checked_mul(u64::from(num_layers_in_group))
            .and_then(|v| v.checked_mul(u64::from(num_heads)))
            .and_then(|v| v.checked_mul(u64::from(block_size)))
            .and_then(|v| v.checked_mul(u64::from(head_dim)))
            .and_then(|v| v.checked_mul(dtype.element_size_bytes() as u64))
            .ok_or(ProtoTensorError::InvalidGeometry(
                "payload_bytes arithmetic overflow",
            ))?;
        let total_u32 = u32::try_from(total)
            .map_err(|_| ProtoTensorError::InvalidGeometry("payload_bytes exceeds u32::MAX"))?;
        if total_u32 > KVB1_MAX_PAYLOAD_BYTES {
            return Err(ProtoTensorError::PayloadExceedsClassMax {
                payload_bytes: total_u32,
                max_payload: KVB1_MAX_PAYLOAD_BYTES,
            });
        }
        Ok(total_u32)
    }

    /// Constructs a validated `Kvb1Header` and computes the IEEE 802.3 CRC32 over
    /// `header[0..124] || payload[0..payload_bytes]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_payload(
        key_digest: [u8; 32],
        dtype: KvTensorDType,
        kv_layout: KvLayout,
        layer_group_id: u16,
        expected_groups: u16,
        layer_start: u16,
        num_layers_in_group: u16,
        block_size: u16,
        num_heads: u16,
        head_dim: u16,
        boot_epoch_id: u64,
        generation: u64,
        payload: &[u8],
    ) -> Result<Self, ProtoTensorError> {
        if expected_groups == 0 || layer_group_id >= expected_groups {
            return Err(ProtoTensorError::InvalidGeometry(
                "require expected_groups >= 1 and layer_group_id < expected_groups",
            ));
        }
        let expected_payload = Self::checked_payload_bytes(
            num_layers_in_group,
            num_heads,
            block_size,
            head_dim,
            dtype,
        )?;
        let actual_len =
            u32::try_from(payload.len()).map_err(|_| ProtoTensorError::PayloadExceedsClassMax {
                payload_bytes: u32::MAX,
                max_payload: KVB1_MAX_PAYLOAD_BYTES,
            })?;
        if actual_len != expected_payload {
            return Err(ProtoTensorError::PayloadSizeMismatch {
                expected: expected_payload,
                actual: actual_len,
            });
        }

        let mut hdr = Self {
            key_digest,
            dtype,
            kv_layout,
            layer_group_id,
            expected_groups,
            layer_start,
            num_layers_in_group,
            block_size,
            num_heads,
            head_dim,
            payload_bytes: expected_payload,
            boot_epoch_id,
            generation,
            crc32: 0,
        };
        let raw = hdr.encode();
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&raw[..124]);
        hasher.update(payload);
        hdr.crc32 = hasher.finalize();
        Ok(hdr)
    }

    /// Serializes this `Kvb1Header` into the frozen 128-byte little-endian layout.
    pub fn encode(&self) -> [u8; KVB1_HEADER_BYTES] {
        let mut out = [0u8; KVB1_HEADER_BYTES];
        out[0..4].copy_from_slice(&KVB1_MAGIC);
        out[4..6].copy_from_slice(&(KVB1_HEADER_BYTES as u16).to_le_bytes());
        out[6..8].copy_from_slice(&0u16.to_le_bytes());
        out[8..40].copy_from_slice(&self.key_digest);
        out[40] = self.dtype.as_u8();
        out[41] = self.kv_layout.as_u8();
        out[42..44].copy_from_slice(&self.layer_group_id.to_le_bytes());
        out[44..46].copy_from_slice(&self.expected_groups.to_le_bytes());
        out[46..48].copy_from_slice(&self.layer_start.to_le_bytes());
        out[48..50].copy_from_slice(&self.num_layers_in_group.to_le_bytes());
        out[50..52].copy_from_slice(&self.block_size.to_le_bytes());
        out[52..54].copy_from_slice(&self.num_heads.to_le_bytes());
        out[54..56].copy_from_slice(&self.head_dim.to_le_bytes());
        out[56..60].copy_from_slice(&self.payload_bytes.to_le_bytes());
        // 60..64: reserved_u32 = 0
        out[64..72].copy_from_slice(&self.boot_epoch_id.to_le_bytes());
        out[72..80].copy_from_slice(&self.generation.to_le_bytes());
        // 80..124: reserved_44b = [0u8; 44]
        out[124..128].copy_from_slice(&self.crc32.to_le_bytes());
        out
    }

    /// Decodes and validates a 128-byte `KVB1` header using checked slice bounds only.
    pub fn decode(buf: &[u8]) -> Result<Self, ProtoTensorError> {
        if buf.len() < KVB1_HEADER_BYTES {
            return Err(ProtoTensorError::InvalidHeaderLength {
                expected: KVB1_HEADER_BYTES,
                actual: buf.len(),
            });
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != KVB1_MAGIC {
            return Err(ProtoTensorError::InvalidMagic(magic));
        }
        let header_bytes = u16::from_le_bytes([buf[4], buf[5]]);
        if header_bytes != KVB1_HEADER_BYTES as u16 {
            return Err(ProtoTensorError::InvalidHeaderBytesField(header_bytes));
        }
        let flags = u16::from_le_bytes([buf[6], buf[7]]);
        if flags != 0 {
            return Err(ProtoTensorError::InvalidFlags(flags));
        }

        let mut key_digest = [0u8; 32];
        key_digest.copy_from_slice(&buf[8..40]);

        let dtype = KvTensorDType::try_from(buf[40])?;
        let kv_layout = KvLayout::try_from(buf[41])?;
        let layer_group_id = u16::from_le_bytes([buf[42], buf[43]]);
        let expected_groups = u16::from_le_bytes([buf[44], buf[45]]);
        let layer_start = u16::from_le_bytes([buf[46], buf[47]]);
        let num_layers_in_group = u16::from_le_bytes([buf[48], buf[49]]);
        let block_size = u16::from_le_bytes([buf[50], buf[51]]);
        let num_heads = u16::from_le_bytes([buf[52], buf[53]]);
        let head_dim = u16::from_le_bytes([buf[54], buf[55]]);
        let payload_bytes = u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]);
        let reserved_u32 = u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
        let boot_epoch_id = u64::from_le_bytes([
            buf[64], buf[65], buf[66], buf[67], buf[68], buf[69], buf[70], buf[71],
        ]);
        let generation = u64::from_le_bytes([
            buf[72], buf[73], buf[74], buf[75], buf[76], buf[77], buf[78], buf[79],
        ]);
        let crc32 = u32::from_le_bytes([buf[124], buf[125], buf[126], buf[127]]);

        if reserved_u32 != 0 {
            return Err(ProtoTensorError::NonZeroReserved { offset: 60 });
        }
        if let Some(pos) = buf[80..124].iter().position(|&b| b != 0) {
            return Err(ProtoTensorError::NonZeroReserved { offset: 80 + pos });
        }
        if expected_groups == 0 || layer_group_id >= expected_groups {
            return Err(ProtoTensorError::InvalidGeometry(
                "require expected_groups >= 1 and layer_group_id < expected_groups",
            ));
        }

        let computed = Self::checked_payload_bytes(
            num_layers_in_group,
            num_heads,
            block_size,
            head_dim,
            dtype,
        )?;
        if payload_bytes != computed {
            return Err(ProtoTensorError::PayloadSizeMismatch {
                expected: computed,
                actual: payload_bytes,
            });
        }

        Ok(Self {
            key_digest,
            dtype,
            kv_layout,
            layer_group_id,
            expected_groups,
            layer_start,
            num_layers_in_group,
            block_size,
            num_heads,
            head_dim,
            payload_bytes,
            boot_epoch_id,
            generation,
            crc32,
        })
    }

    /// Verifies the full IEEE 802.3 CRC32 over `header_bytes[0..124] || payload[0..payload_bytes]`.
    pub fn verify_payload_crc(
        &self,
        header_bytes: &[u8],
        payload: &[u8],
    ) -> Result<(), ProtoTensorError> {
        if header_bytes.len() < KVB1_HEADER_BYTES {
            return Err(ProtoTensorError::InvalidHeaderLength {
                expected: KVB1_HEADER_BYTES,
                actual: header_bytes.len(),
            });
        }
        let expected_len = self.payload_bytes as usize;
        if payload.len() < expected_len {
            return Err(ProtoTensorError::PayloadSizeMismatch {
                expected: self.payload_bytes,
                actual: u32::try_from(payload.len()).unwrap_or(u32::MAX),
            });
        }
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&header_bytes[..124]);
        hasher.update(&payload[..expected_len]);
        let actual = hasher.finalize();
        if actual != self.crc32 {
            return Err(ProtoTensorError::CrcMismatch {
                expected: self.crc32,
                actual,
            });
        }
        Ok(())
    }

    /// Copies the 128-byte header and payload chunks from a cross-process `MAP_SHARED`
    /// slot base pointer onto private stack buffers using `ptr::copy_nonoverlapping`,
    /// never constructing `&[u8]` references directly over shared writable memory.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `[slot_base, slot_base + payload_offset + max_payload)`
    /// lies within a live, readable memory mapping for the duration of this call.
    pub unsafe fn verify_raw_slot_and_decode(
        slot_base: *const u8,
        payload_offset: usize,
        max_payload: u32,
        expected_boot_epoch: u64,
        expected_generation: u64,
    ) -> Result<Self, ProtoTensorError> {
        let mut hdr_buf = [0u8; KVB1_HEADER_BYTES];
        // SAFETY: Caller guarantees `[slot_base, slot_base + payload_offset + max_payload)`
        // is mapped and readable; `hdr_buf` is a private stack buffer of 128 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(slot_base, hdr_buf.as_mut_ptr(), KVB1_HEADER_BYTES);
        }

        let hdr = Self::decode(&hdr_buf)?;
        if hdr.boot_epoch_id != expected_boot_epoch || hdr.generation != expected_generation {
            return Err(ProtoTensorError::EpochOrGenerationMismatch);
        }
        if hdr.payload_bytes > max_payload {
            return Err(ProtoTensorError::PayloadExceedsClassMax {
                payload_bytes: hdr.payload_bytes,
                max_payload,
            });
        }

        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&hdr_buf[..124]);

        let mut chunk = [0u8; CRC_CHUNK_BYTES];
        let total = hdr.payload_bytes as usize;
        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(CRC_CHUNK_BYTES);
            // SAFETY: `offset + n <= hdr.payload_bytes <= max_payload`, so
            // `slot_base + payload_offset + offset` through `+ n` is within the mapped slot.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slot_base.add(payload_offset + offset),
                    chunk.as_mut_ptr(),
                    n,
                );
            }
            hasher.update(&chunk[..n]);
            offset += n;
        }

        let actual = hasher.finalize();
        if actual != hdr.crc32 {
            return Err(ProtoTensorError::CrcMismatch {
                expected: hdr.crc32,
                actual,
            });
        }
        Ok(hdr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_slot_chunked_crc_verification() {
        // Test payload > 32 KiB (64 KiB) to exercise multi-chunk copy loop.
        let payload = vec![0x5Au8; 65_536];
        let hdr = Kvb1Header::new_with_payload(
            [0x11u8; 32],
            KvTensorDType::FP16,
            KvLayout::VllmV1,
            0,
            1,
            0,
            1,
            16,
            16,
            64,
            99,
            42,
            &payload,
        )
        .expect("build header");
        let mut slot = vec![0u8; 4096 + 65_536];
        slot[..128].copy_from_slice(&hdr.encode());
        slot[4096..4096 + 65_536].copy_from_slice(&payload);

        // SAFETY: `slot` has length 4096 + 65536 and lives for the entire call.
        let verified =
            unsafe { Kvb1Header::verify_raw_slot_and_decode(slot.as_ptr(), 4096, 65_536, 99, 42) }
                .expect("chunked CRC verifies");
        assert_eq!(verified, hdr);

        // Wrong generation rejected
        let err =
            unsafe { Kvb1Header::verify_raw_slot_and_decode(slot.as_ptr(), 4096, 65_536, 99, 43) }
                .unwrap_err();
        assert_eq!(err, ProtoTensorError::EpochOrGenerationMismatch);
    }
}
