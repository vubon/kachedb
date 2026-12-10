//! `kachedb-proto-tensor` — Tensor block descriptors, `KVB1` framing, and canonical KV keys.
//!
//! Defines both:
//! 1. Legacy 64-byte [`TensorBlockDescriptor`] helper exports (backward compatibility).
//! 2. Frozen 128-byte little-endian [`Kvb1Header`] binary framing (`C-01`), strict
//!    [`KvTensorDType`] (`1..=6`, rejecting `INT4`/unknown), and canonical BLAKE3 key
//!    derivations (`KVEC1`, `KVL1`, `KVS2`, `KVG1`).

pub mod descriptor;
pub mod keys;
pub mod kvb1;

pub use descriptor::{KvTensorDType, TENSOR_DESCRIPTOR_MAGIC, TensorBlockDescriptor, TensorDType};
pub use keys::{
    DOMAIN_EXEC_CONFIG, DOMAIN_GROUP_V1, DOMAIN_LOGICAL_V1, DOMAIN_SGLANG_V2, EngineScheme,
    ExecConfigInput, GroupBlockKey, LogicalBlockKey, SglangOpaqueKey, compute_layer_group_range,
    validate_namespace,
};
pub use kvb1::{
    KVB1_HEADER_BYTES, KVB1_MAGIC, KVB1_MAX_PAYLOAD_BYTES, KvLayout, Kvb1Header, ProtoTensorError,
};
