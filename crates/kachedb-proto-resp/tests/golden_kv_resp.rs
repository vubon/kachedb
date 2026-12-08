//! Golden parser-checked RESP wire fixture tests for Milestone 0 KV commands (`C-03`).

use kachedb_proto_resp::{
    Command, Frame, KvCommitGroupArg, RespError, parse_command_frame, parse_frame,
};

#[test]
fn golden_kvhello_request_and_reply_wire_fixture() {
    let req = b"*4\r\n$7\r\nKVHELLO\r\n$1\r\n1\r\n$12\r\nwkr-001-uuid\r\n$7\r\ndefault\r\n";
    let (res, consumed) = parse_command_frame(req)
        .expect("valid wire frame")
        .expect("complete frame");
    assert_eq!(consumed, req.len());
    let cmd = res.expect("valid KVHELLO command");
    assert_eq!(
        cmd,
        Command::KvHello {
            proto_ver: 1,
            session_id: b"wkr-001-uuid",
            namespace: b"default",
        }
    );

    let reply = b"*5\r\n:1\r\n$20\r\n17324019201928374651\r\n$4\r\nnvme\r\n:30000\r\n*1\r\n*9\r\n:2\r\n:2\r\n$50\r\n/dev/shm/kachedb_kv_0_17324019201928374651_2.arena\r\n:34426851328\r\n:4096\r\n:2101248\r\n:16384\r\n:128\r\n:4096\r\n";
    let (frame, reply_consumed) = parse_frame(reply)
        .expect("valid reply")
        .expect("complete reply");
    assert_eq!(reply_consumed, reply.len());
    match frame {
        Frame::Array(elems) => {
            assert_eq!(elems.len(), 5);
            assert_eq!(*elems[0], Frame::Integer(1));
            assert_eq!(*elems[1], Frame::BulkString(b"17324019201928374651"));
            assert_eq!(*elems[2], Frame::BulkString(b"nvme"));
            assert_eq!(*elems[3], Frame::Integer(30_000));
            match elems[4].as_ref() {
                Frame::Array(arenas) => {
                    assert_eq!(arenas.len(), 1);
                    match arenas[0].as_ref() {
                        Frame::Array(info) => {
                            assert_eq!(info.len(), 9);
                            assert_eq!(*info[0], Frame::Integer(2));
                            assert_eq!(*info[3], Frame::Integer(34_426_851_328));
                        }
                        other => panic!("expected arena array, got {other:?}"),
                    }
                }
                other => panic!("expected arenas array, got {other:?}"),
            }
        }
        other => panic!("expected top-level array, got {other:?}"),
    }
}

#[test]
fn golden_kvalloc_request_reply_and_batch_bound() {
    let req = b"*6\r\n$7\r\nKVALLOC\r\n$12\r\nwkr-001-uuid\r\n$2\r\n42\r\n$7\r\ndefault\r\n$1\r\n2\r\n$1\r\n1\r\n";
    let (res, consumed) = parse_command_frame(req)
        .expect("valid wire")
        .expect("complete");
    assert_eq!(consumed, req.len());
    assert_eq!(
        res.expect("valid KVALLOC"),
        Command::KvAlloc {
            session_id: b"wkr-001-uuid",
            client_op_id: 42,
            namespace: b"default",
            size_class: 2,
            count: 1,
        }
    );

    // Count > 256 must fail with BatchLimitExceeded (-ERR kv_batch_limit_exceeded)
    let over_cap = b"*6\r\n$7\r\nKVALLOC\r\n$12\r\nwkr-001-uuid\r\n$2\r\n43\r\n$7\r\ndefault\r\n$1\r\n2\r\n$3\r\n257\r\n";
    let (err_res, _) = parse_command_frame(over_cap)
        .expect("valid wire")
        .expect("complete");
    let err = err_res.unwrap_err();
    assert_eq!(err.to_resp_error_msg(), "ERR kv_batch_limit_exceeded");

    // Verify golden reply parses cleanly
    let reply = b"*1\r\n*6\r\n$20\r\n17324019201928374651\r\n:2\r\n:14\r\n$1\r\n1\r\n$18\r\n900123456789012345\r\n:30000\r\n";
    let (frame, reply_consumed) = parse_frame(reply).expect("valid reply").expect("complete");
    assert_eq!(reply_consumed, reply.len());
    assert!(matches!(frame, Frame::Array(a) if a.len() == 1));
}

#[test]
fn golden_kvcommit_kvlease_kvhandoff_parsing() {
    let digest = [0xABu8; 32];
    let mut commit_req = Vec::new();
    let args: Vec<&[u8]> = vec![
        b"KVCOMMIT",
        b"wkr-1",
        b"10",
        b"default",
        b"1",
        &digest,
        b"1",
        b"meta-bytes",
        b"1",
        b"9001",
        b"0",
        b"16",
        b"2275139039",
    ];
    kachedb_proto_resp::encode_array_header(&mut commit_req, args.len());
    for a in args {
        kachedb_proto_resp::encode_bulk_string(&mut commit_req, a);
    }
    let (res, consumed) = parse_command_frame(&commit_req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, commit_req.len());
    match res.expect("valid KVCOMMIT") {
        Command::KvCommit {
            session_id,
            client_op_id,
            namespace,
            key_version,
            logical_key_digest,
            expected_groups,
            manifest_meta_bytes,
            groups,
        } => {
            assert_eq!(session_id, b"wkr-1");
            assert_eq!(client_op_id, 10);
            assert_eq!(namespace, b"default");
            assert_eq!(key_version, 1);
            assert_eq!(logical_key_digest, digest);
            assert_eq!(expected_groups, 1);
            assert_eq!(manifest_meta_bytes, b"meta-bytes");
            assert_eq!(
                groups.as_slice(),
                &[KvCommitGroupArg {
                    write_lease_id: 9001,
                    layer_group_id: 0,
                    payload_bytes: 16,
                    crc32: 2_275_139_039,
                }]
            );
        }
        other => panic!("unexpected {other:?}"),
    }

    // KVLEASE
    let zero_prev = [0u8; 32];
    let mut lease_req = Vec::new();
    let lease_args: Vec<&[u8]> = vec![
        b"KVLEASE", b"wkr-1", b"11", b"default", b"2", &zero_prev, b"0", &digest,
    ];
    kachedb_proto_resp::encode_array_header(&mut lease_req, lease_args.len());
    for a in lease_args {
        kachedb_proto_resp::encode_bulk_string(&mut lease_req, a);
    }
    let (res, _) = parse_command_frame(&lease_req)
        .expect("wire ok")
        .expect("complete");
    assert!(matches!(
        res.expect("valid KVLEASE"),
        Command::KvLease {
            key_version: 2,
            expected_start_pos: 0,
            ..
        }
    ));

    // KVHANDOFF
    let handoff_req = b"*6\r\n$9\r\nKVHANDOFF\r\n$5\r\nwkr-2\r\n$2\r\n12\r\n$7\r\ndefault\r\n$5\r\nwkr-1\r\n$4\r\n9001\r\n";
    let (res, _) = parse_command_frame(handoff_req)
        .expect("wire ok")
        .expect("complete");
    assert!(matches!(
        res.expect("valid KVHANDOFF"),
        Command::KvHandoff {
            to_worker_session_id: b"wkr-2",
            client_op_id: 12,
            from_session_id: b"wkr-1",
            ..
        }
    ));
}

#[test]
fn golden_kvrecover_request_and_all_five_canonical_reply_states() {
    let req = b"*3\r\n$9\r\nKVRECOVER\r\n$12\r\nwkr-001-uuid\r\n$2\r\n42\r\n";
    let (res, consumed) = parse_command_frame(req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, req.len());
    assert_eq!(
        res.expect("valid KVRECOVER"),
        Command::KvRecover {
            session_id: b"wkr-001-uuid",
            client_op_id: 42,
        }
    );

    let replies: [(&str, &[u8]); 5] = [
        (
            "active",
            b"*2\r\n$6\r\nactive\r\n*1\r\n*6\r\n$20\r\n17324019201928374651\r\n:2\r\n:14\r\n$1\r\n1\r\n$18\r\n900123456789012345\r\n:30000\r\n",
        ),
        ("committed", b"*2\r\n$9\r\ncommitted\r\n*1\r\n$1\r\n7\r\n"),
        ("in_progress", b"*2\r\n$11\r\nin_progress\r\n$-1\r\n"),
        ("handed_off", b"*2\r\n$10\r\nhanded_off\r\n$-1\r\n"),
        ("expired", b"*2\r\n$7\r\nexpired\r\n$-1\r\n"),
    ];

    for (state, wire) in replies {
        let (frame, len) = parse_frame(wire)
            .expect("valid reply")
            .expect("complete reply");
        assert_eq!(len, wire.len());
        match frame {
            Frame::Array(elems) => {
                assert_eq!(elems.len(), 2);
                assert_eq!(*elems[0], Frame::BulkString(state.as_bytes()));
            }
            other => panic!("expected 2-element array for {state}, got {other:?}"),
        }
    }

    // Verify RespError custom message formatting works for KV error codes
    let err = RespError::KvProtocolError("kv_batch_limit_exceeded".to_string());
    assert_eq!(err.to_resp_error_msg(), "ERR kv_batch_limit_exceeded");
}

#[test]
fn golden_kvprefetch_kvstatus_kvstats_kvadmin_wire_fixtures() {
    let d1 = [0x11u8; 32];
    let d2 = [0x22u8; 32];

    // 1. KVPREFETCH <session_id> <ns> <d1> <d2> -> [queued, already_ram, deduped, missing, rejected]
    let mut prefetch_req = Vec::new();
    let prefetch_args: [&[u8]; 5] = [b"KVPREFETCH", b"wkr-001", b"default", &d1, &d2];
    kachedb_proto_resp::encode_array_header(&mut prefetch_req, prefetch_args.len());
    for a in prefetch_args {
        kachedb_proto_resp::encode_bulk_string(&mut prefetch_req, a);
    }
    let (res, consumed) = parse_command_frame(&prefetch_req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, prefetch_req.len());
    let cmd = res.expect("valid KVPREFETCH");
    assert!(cmd.is_kv_unix_only());
    assert_eq!(
        cmd,
        Command::KvPrefetch {
            session_id: b"wkr-001",
            namespace: b"default",
            logical_key_digests: vec![d1, d2],
        }
    );

    let prefetch_reply = b"*5\r\n:1\r\n:1\r\n:0\r\n:0\r\n:0\r\n";
    let (pf_frame, pf_len) = parse_frame(prefetch_reply).unwrap().unwrap();
    assert_eq!(pf_len, prefetch_reply.len());
    assert!(matches!(pf_frame, Frame::Array(a) if a.len() == 5));

    // 2. KVSTATUS <ns> <d1> <d2> -> ["NVME", "RAM"]
    let mut status_req = Vec::new();
    let status_args: [&[u8]; 4] = [b"KVSTATUS", b"default", &d1, &d2];
    kachedb_proto_resp::encode_array_header(&mut status_req, status_args.len());
    for a in status_args {
        kachedb_proto_resp::encode_bulk_string(&mut status_req, a);
    }
    let (res, consumed) = parse_command_frame(&status_req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, status_req.len());
    let status_cmd = res.expect("valid KVSTATUS");
    assert!(status_cmd.is_kv_unix_only());
    assert_eq!(
        status_cmd,
        Command::KvStatus {
            namespace: b"default",
            logical_key_digests: vec![d1, d2],
        }
    );

    let status_reply = b"*2\r\n$4\r\nNVME\r\n$3\r\nRAM\r\n";
    let (st_frame, st_len) = parse_frame(status_reply).unwrap().unwrap();
    assert_eq!(st_len, status_reply.len());
    assert!(matches!(st_frame, Frame::Array(a) if a.len() == 2));

    // 3. KVSTATS -> allowed on TCP (!is_kv_unix_only)
    let stats_req = b"*1\r\n$7\r\nKVSTATS\r\n";
    let (res, consumed) = parse_command_frame(stats_req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, stats_req.len());
    let stats_cmd = res.expect("valid KVSTATS");
    assert_eq!(stats_cmd, Command::KvStats);
    assert!(!stats_cmd.is_kv_unix_only());

    // 4. KVADMIN NVME REOPEN -> Unix-only
    let reopen_req = b"*3\r\n$7\r\nKVADMIN\r\n$4\r\nNVME\r\n$6\r\nREOPEN\r\n";
    let (res, consumed) = parse_command_frame(reopen_req)
        .expect("wire ok")
        .expect("complete");
    assert_eq!(consumed, reopen_req.len());
    let reopen_cmd = res.expect("valid KVADMIN NVME REOPEN");
    assert_eq!(reopen_cmd, Command::KvAdminNvmeReopen);
    assert!(reopen_cmd.is_kv_unix_only());

    // Batch limit enforcement (> 256 digests) on KVPREFETCH and KVSTATUS
    let mut over_status = Vec::new();
    kachedb_proto_resp::encode_array_header(&mut over_status, 2 + 257);
    kachedb_proto_resp::encode_bulk_string(&mut over_status, b"KVSTATUS");
    kachedb_proto_resp::encode_bulk_string(&mut over_status, b"default");
    for _ in 0..257 {
        kachedb_proto_resp::encode_bulk_string(&mut over_status, &d1);
    }
    let (over_res, _) = parse_command_frame(&over_status).unwrap().unwrap();
    assert_eq!(
        over_res.unwrap_err().to_resp_error_msg(),
        "ERR kv_batch_limit_exceeded"
    );

    // 5. CLI 64-char ASCII hex digest & inline Unix command parsing (§3.6)
    let inline_hex =
        b"KVSTATUS default 1111111111111111111111111111111111111111111111111111111111111111\r\n";
    let (hex_res, hex_consumed) = parse_command_frame(inline_hex).unwrap().unwrap();
    assert_eq!(hex_consumed, inline_hex.len());
    assert_eq!(
        hex_res.unwrap(),
        Command::KvStatus {
            namespace: b"default",
            logical_key_digests: vec![d1],
        }
    );
}
