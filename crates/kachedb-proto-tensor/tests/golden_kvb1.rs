//! Cross-language golden `KVB1` binary and canonical key contract tests (`C-01`).

use std::collections::HashMap;

use kachedb_proto_tensor::{
    EngineScheme, ExecConfigInput, GroupBlockKey, KVB1_HEADER_BYTES, KvLayout, KvTensorDType,
    Kvb1Header, LogicalBlockKey, ProtoTensorError, SglangOpaqueKey, compute_layer_group_range,
};

const FIXTURE_TEXT: &str = include_str!("fixtures/kvb1_golden.txt");

fn load_fixtures() -> HashMap<String, Vec<u8>> {
    let mut map = HashMap::new();
    for line in FIXTURE_TEXT.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (key, hex_val) = trimmed
            .split_once('=')
            .expect("fixture line must have KEY=HEX");
        map.insert(key.to_string(), decode_hex(hex_val));
    }
    map
}

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex byte"))
        .collect()
}

fn to_32(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    out
}

#[test]
fn golden_canonical_keys_and_layer_partition_parity() {
    let fx = load_fixtures();

    let ec = ExecConfigInput {
        rope_type: "llama3".to_string(),
        rope_base: 500_000.0,
        rope_factors: vec![1, 8],
        sliding_window: 0,
        softcap: 0.0,
        attn_variant: 1,
        pos_emb_scheme: 1,
        kv_scale_mode: 1,
        static_scales: vec![(1.0_f32, 1.0_f32), (0.5_f32, 0.25_f32)],
    };
    let ec_digest = ec.digest().expect("valid exec config");
    assert_eq!(ec_digest.as_slice(), fx["EC_DIGEST"].as_slice());

    let l1 = LogicalBlockKey {
        namespace: "default".to_string(),
        engine_scheme: EngineScheme::VllmFixedBlock,
        model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
        weights_revision: "rev-abc123".to_string(),
        adapter_id: String::new(),
        adapter_revision: String::new(),
        exec_config_digest: ec_digest,
        multimodal_hash: [0u8; 32],
        dtype: KvTensorDType::BF16,
        kv_layout: KvLayout::VllmV1,
        num_layers: 32,
        num_heads: 8,
        head_dim: 128,
        block_size: 16,
        tp_rank: 0,
        tp_world_size: 1,
        pp_rank: 0,
        pp_world_size: 1,
        position_start: 0,
        parent_logical_digest: [0u8; 32],
        tokens: vec![128_000, 9_906, 11, 1_917],
    };
    let l1_bytes = l1.encode_canonical().expect("encode KVL1");
    let l1_decoded = LogicalBlockKey::decode_canonical(&l1_bytes).expect("decode KVL1");
    assert_eq!(l1_decoded, l1);
    let l1_digest = l1.digest().expect("KVL1 digest");
    assert_eq!(l1_digest.as_slice(), fx["KVL1_DIGEST"].as_slice());

    let s2 = SglangOpaqueKey {
        namespace: "default".to_string(),
        model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
        weights_revision: "rev-abc123".to_string(),
        adapter_id: String::new(),
        adapter_revision: String::new(),
        exec_config_digest: ec_digest,
        dtype: KvTensorDType::BF16,
        kv_layout: KvLayout::SglangHiCache,
        num_layers: 32,
        num_heads: 8,
        head_dim: 128,
        page_size: 16,
        tp_rank: 0,
        tp_world_size: 1,
        pp_rank: 0,
        pp_world_size: 1,
        sglang_page_hash: "sglang-page-hash-0001".to_string(),
    };
    let s2_bytes = s2.encode_canonical().expect("encode KVS2");
    let s2_decoded = SglangOpaqueKey::decode_canonical(&s2_bytes).expect("decode KVS2");
    assert_eq!(s2_decoded, s2);
    let s2_digest = s2.digest().expect("KVS2 digest");
    assert_eq!(s2_digest.as_slice(), fx["KVS2_DIGEST"].as_slice());

    // Mode A (1 group covering all 32 layers)
    let (start_a, count_a) = compute_layer_group_range(32, 1, 0).expect("mode A");
    assert_eq!((start_a, count_a), (0, 32));
    let g_a = GroupBlockKey::derive(l1_digest, 0, 1, 32).expect("group A");
    assert_eq!(
        g_a.group_key_digest.as_slice(),
        fx["KVG1_MODE_A"].as_slice()
    );

    // Mode B uneven split: 32 layers across 3 groups -> [0..11), [11..22), [22..32)
    let expected_ranges = [(0u16, 11u16), (11, 11), (22, 10)];
    let expected_keys = ["KVG1_MODE_B0", "KVG1_MODE_B1", "KVG1_MODE_B2"];
    for (g_id, ((exp_start, exp_cnt), fx_key)) in
        expected_ranges.iter().zip(expected_keys.iter()).enumerate()
    {
        let gk = GroupBlockKey::derive(l1_digest, g_id as u16, 3, 32).expect("mode B");
        assert_eq!(
            (gk.layer_start, gk.num_layers_in_group),
            (*exp_start, *exp_cnt)
        );
        assert_eq!(gk.group_key_digest.as_slice(), fx[*fx_key].as_slice());
    }
}

#[test]
fn golden_kvb1_valid_frames_fp16_bf16_fp8e4m3() {
    let fx = load_fixtures();
    let key_digest = to_32(&fx["KVG1_MODE_A"]);
    let p16 = &fx["PAYLOAD_16B"];
    let p8 = &fx["PAYLOAD_8B"];

    let cases = [
        (
            "FP16_HDR",
            KvTensorDType::FP16,
            KvLayout::Nhd,
            p16.as_slice(),
        ),
        (
            "BF16_HDR",
            KvTensorDType::BF16,
            KvLayout::VllmV1,
            p16.as_slice(),
        ),
        (
            "FP8E4M3_HDR",
            KvTensorDType::FP8E4M3,
            KvLayout::SglangHiCache,
            p8.as_slice(),
        ),
    ];

    for (name, dtype, layout, payload) in cases {
        let hdr = Kvb1Header::new_with_payload(
            key_digest,
            dtype,
            layout,
            0,
            1,
            0,
            1,
            2,
            1,
            2,
            1_700_000_000_001,
            7,
            payload,
        )
        .expect("construct Kvb1Header");
        let encoded = hdr.encode();
        assert_eq!(encoded.len(), KVB1_HEADER_BYTES);
        assert_eq!(
            encoded.as_slice(),
            fx[name].as_slice(),
            "mismatch for {name}"
        );

        let decoded = Kvb1Header::decode(&encoded).expect("decode Kvb1Header");
        assert_eq!(decoded, hdr);
        decoded
            .verify_payload_crc(&encoded, payload)
            .expect("CRC must verify");
    }
}

#[test]
fn golden_kvb1_fault_vectors_rejected() {
    let fx = load_fixtures();
    let p16 = &fx["PAYLOAD_16B"];

    // 1. Corrupted payload byte -> CrcMismatch
    let fp16_hdr_bytes = &fx["FP16_HDR"];
    let fp16_hdr = Kvb1Header::decode(fp16_hdr_bytes).expect("valid header");
    let mut bad_payload = p16.clone();
    bad_payload[3] ^= 0xFF;
    let err = fp16_hdr
        .verify_payload_crc(fp16_hdr_bytes, &bad_payload)
        .unwrap_err();
    assert!(matches!(err, ProtoTensorError::CrcMismatch { .. }));

    // 2. Non-zero reserved_u32 (offset 60..64)
    let err = Kvb1Header::decode(&fx["RES4_HDR"]).unwrap_err();
    assert!(matches!(err, ProtoTensorError::NonZeroReserved { .. }));

    // 3. Non-zero reserved_44b (offset 80..124)
    let err = Kvb1Header::decode(&fx["RES44_HDR"]).unwrap_err();
    assert!(matches!(err, ProtoTensorError::NonZeroReserved { .. }));

    // 4. Rejected dtype discriminants (0 and 7 / INT4)
    let err0 = Kvb1Header::decode(&fx["BAD_DT0_HDR"]).unwrap_err();
    assert!(matches!(err0, ProtoTensorError::UnsupportedDType(0)));
    let err7 = Kvb1Header::decode(&fx["BAD_DT7_HDR"]).unwrap_err();
    assert!(matches!(err7, ProtoTensorError::UnsupportedDType(7)));
    assert!(KvTensorDType::try_from(0u8).is_err());
    assert!(KvTensorDType::try_from(7u8).is_err());
}
