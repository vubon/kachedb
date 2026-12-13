//! `kachedb-proto-resp` — Redis command representations and decoder.

use crate::error::RespError;
use crate::frame::Frame;
use smallvec::SmallVec;

/// Maximum keys or slots permitted in one KV control command (`C-03`).
pub const MAX_KV_BATCH_ITEMS: usize = 256;

/// Per-group commit tuple decoded from `KVCOMMIT` (`C-03`).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct KvCommitGroupArg {
    pub write_lease_id: u64,
    pub layer_group_id: u16,
    pub payload_bytes: u32,
    pub crc32: u32,
}

/// A single vector item in a `VADD_BATCH` command.
#[derive(Debug, PartialEq, Clone)]
pub struct BatchVectorItem<'a> {
    pub id: &'a [u8],
    pub vector_bytes: &'a [u8],
    pub payload: Option<&'a [u8]>,
    pub ttl_sec: Option<u32>,
}

/// Strongly typed Redis commands that borrow their argument bytes.
#[derive(Debug, PartialEq, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Command<'a> {
    /// `PING [message]`
    Ping { message: Option<&'a [u8]> },
    /// `GET <key>`
    Get { key: &'a [u8] },
    /// `SET <key> <value> [EX seconds | PX milliseconds]`
    Set {
        key: &'a [u8],
        value: &'a [u8],
        ttl_ms: Option<u64>,
    },
    /// `MGET <key1> <key2> ...`
    MGet { keys: SmallVec<[&'a [u8]; 8]> },
    /// `DEL <key1> <key2> ...`
    Del { keys: SmallVec<[&'a [u8]; 8]> },
    /// `EXISTS <key1> <key2> ...`
    Exists { keys: SmallVec<[&'a [u8]; 8]> },
    /// `VADD <index> <id> <dim> <vector_bytes> [PAYLOAD <payload>] [EX <seconds>] [TAGS <bitmask:u64>] [PARENT <parent_key>]`
    VAdd {
        index: &'a [u8],
        id: &'a [u8],
        dim: usize,
        vector_bytes: &'a [u8],
        payload: Option<&'a [u8]>,
        ttl_sec: Option<u32>,
        /// 64-bit tag bitmask for pre-filtering. 0 = untagged.
        tag_mask: u64,
        /// Optional parent document key (present when this is a hierarchical chunk).
        parent_key: Option<&'a [u8]>,
    },
    /// `VSEARCH <index> <query_vector_bytes> [TOPK <k>] [THRESHOLD <min_similarity>] [FILTER <bitmask:u64>]`
    VSearch {
        index: &'a [u8],
        query_bytes: &'a [u8],
        top_k: usize,
        threshold: f32,
        /// Only evaluate vectors whose tag_mask contains all bits in filter_mask. 0 = no filter.
        filter_mask: u64,
    },
    /// `VADD_BATCH <index> <id1> <vec1_bytes> <payload1> <id2> <vec2_bytes> <payload2> ...`
    VAddBatch {
        index: &'a [u8],
        items: SmallVec<[BatchVectorItem<'a>; 8]>,
    },
    /// `VSEARCH_BATCH <index> <query1_bytes> <query2_bytes> ... [TOPK <k>] [THRESHOLD <min_similarity>]`
    VSearchBatch {
        index: &'a [u8],
        queries: SmallVec<[&'a [u8]; 8]>,
        top_k: usize,
        threshold: f32,
    },
    /// `VDEL <index> <id>`
    VDel { index: &'a [u8], id: &'a [u8] },
    /// `VSTATS <index>`
    VStats { index: &'a [u8] },
    /// `EXPIRE <key> <seconds>`
    Expire { key: &'a [u8], seconds: i64 },
    /// `PEXPIRE <key> <milliseconds>`
    PExpire { key: &'a [u8], milliseconds: i64 },
    /// `EXPIREAT <key> <timestamp_sec>`
    ExpireAt { key: &'a [u8], timestamp: i64 },
    /// `PEXPIREAT <key> <timestamp_ms>`
    PExpireAt { key: &'a [u8], timestamp_ms: i64 },
    /// `TTL <key>`
    Ttl { key: &'a [u8] },
    /// `PTTL <key>`
    PTtl { key: &'a [u8] },
    /// `PERSIST <key>`
    Persist { key: &'a [u8] },
    /// `MSET <key1> <value1> <key2> <value2> ...`
    MSet {
        pairs: SmallVec<[(&'a [u8], &'a [u8]); 8]>,
    },
    /// `INCR <key>`
    Incr { key: &'a [u8] },
    /// `DECR <key>`
    Decr { key: &'a [u8] },
    /// `INCRBY <key> <delta>`
    IncrBy { key: &'a [u8], delta: i64 },
    /// `DECRBY <key> <delta>`
    DecrBy { key: &'a [u8], delta: i64 },
    /// `APPEND <key> <value>`
    Append { key: &'a [u8], value: &'a [u8] },
    /// `STRLEN <key>`
    Strlen { key: &'a [u8] },
    /// `HELLO [protover [AUTH username password] [SETNAME name]]`
    Hello {
        protover: Option<i64>,
        auth: Option<(&'a [u8], &'a [u8])>,
        setname: Option<&'a [u8]>,
    },
    /// `CLIENT <subcommand> [args...]`
    Client { subcommand: ClientSubcommand<'a> },
    /// `INFO [section]`
    Info { section: Option<&'a [u8]> },
    /// `COMMAND ...` (client capability discovery)
    CommandDoc,
    /// `VINDEX CREATE <name> DIM <dim> [M <m>] [EF_CONSTRUCTION <ef_c>] [EF_SEARCH <ef_s>] [METRIC <COSINE|L2|IP>] [QUANTIZATION <NONE|SQ8>]`
    VIndexCreate {
        name: &'a [u8],
        dim: usize,
        m: Option<usize>,
        ef_construction: Option<usize>,
        ef_search: Option<usize>,
        metric: Option<&'a [u8]>,
        quantization: Option<&'a [u8]>,
    },
    /// `VINDEX DROP <name>`
    VIndexDrop { name: &'a [u8] },
    /// `VINDEX INFO <name>`
    VIndexInfo { name: &'a [u8] },
    /// `BGREWRITEAOF`
    BgRewriteAof,
    /// `AUTH [username] <password>`
    Auth {
        username: Option<&'a [u8]>,
        password: &'a [u8],
    },
    /// `DBSIZE`
    DBSize,
    /// `TYPE <key>`
    Type { key: &'a [u8] },
    /// `HSET <key> <field> <value> [<field> <value> ...]`
    HSet {
        key: &'a [u8],
        pairs: SmallVec<[(&'a [u8], &'a [u8]); 8]>,
    },
    /// `HGET <key> <field>`
    HGet { key: &'a [u8], field: &'a [u8] },
    /// `HDEL <key> <field> [<field> ...]`
    HDel {
        key: &'a [u8],
        fields: SmallVec<[&'a [u8]; 8]>,
    },
    /// `HEXISTS <key> <field>`
    HExists { key: &'a [u8], field: &'a [u8] },
    /// `HLEN <key>`
    HLen { key: &'a [u8] },
    /// `HGETALL <key>`
    HGetAll { key: &'a [u8] },
    /// `SCAN <cursor> [MATCH <pattern>] [COUNT <count>] [TYPE <type>]`
    Scan {
        cursor: u64,
        pattern: Option<&'a [u8]>,
        count: Option<usize>,
        type_filter: Option<&'a [u8]>,
    },
    /// `HSCAN <key> <cursor> [MATCH <pattern>] [COUNT <count>]`
    HScan {
        key: &'a [u8],
        cursor: u64,
        pattern: Option<&'a [u8]>,
        count: Option<usize>,
    },
    /// `KVHELLO <proto_ver> <session_id> <ns>`
    KvHello {
        proto_ver: u8,
        session_id: &'a [u8],
        namespace: &'a [u8],
    },
    /// `KVALLOC <session_id> <client_op_id> <ns> <size_class> <count>`
    KvAlloc {
        session_id: &'a [u8],
        client_op_id: u64,
        namespace: &'a [u8],
        size_class: u8,
        count: usize,
    },
    /// `KVCOMMIT <session_id> <client_op_id> <ns> <key_version> <logical_key_digest> <expected_groups> <manifest_meta_bytes> <group_count> [<write_lease_id> <layer_group_id> <payload_bytes> <crc32> ...]`
    KvCommit {
        session_id: &'a [u8],
        client_op_id: u64,
        namespace: &'a [u8],
        key_version: u8,
        logical_key_digest: [u8; 32],
        expected_groups: u16,
        manifest_meta_bytes: &'a [u8],
        groups: Vec<KvCommitGroupArg>,
    },
    /// `KVABORT <session_id> <ns> <quiesced_flag> <write_lease_id...>`
    KvAbort {
        session_id: &'a [u8],
        namespace: &'a [u8],
        quiesced: bool,
        write_lease_ids: Vec<u64>,
    },
    /// `KVLEASE <session_id> <client_op_id> <ns> <key_version> <expected_prev_digest> <expected_start_pos> <logical_key_digest...>`
    KvLease {
        session_id: &'a [u8],
        client_op_id: u64,
        namespace: &'a [u8],
        key_version: u8,
        expected_prev_digest: [u8; 32],
        expected_start_pos: u64,
        logical_key_digests: Vec<[u8; 32]>,
    },
    /// `KVHANDOFF <to_worker_session_id> <client_op_id> <ns> <from_session_id> <read_lease_id...>`
    KvHandoff {
        to_worker_session_id: &'a [u8],
        client_op_id: u64,
        namespace: &'a [u8],
        from_session_id: &'a [u8],
        read_lease_ids: Vec<u64>,
    },
    /// `KVRELEASE <session_id> <ns> <read_lease_id...>`
    KvRelease {
        session_id: &'a [u8],
        namespace: &'a [u8],
        read_lease_ids: Vec<u64>,
    },
    /// `KVRECOVER <session_id> <client_op_id>`
    KvRecover {
        session_id: &'a [u8],
        client_op_id: u64,
    },
    /// `KVRELEASE_OP <session_id> <client_op_id> <quiesced_flag>`
    KvReleaseOp {
        session_id: &'a [u8],
        client_op_id: u64,
        quiesced: bool,
    },
    /// `KVGOODBYE <session_id>` retires an idle session.
    KvGoodbye { session_id: &'a [u8] },
    /// `KVPREFETCH <session_id> <ns> <logical_key_digest...>`
    KvPrefetch {
        session_id: &'a [u8],
        namespace: &'a [u8],
        logical_key_digests: Vec<[u8; 32]>,
    },
    /// `KVSTATUS <ns> <logical_key_digest...>`
    KvStatus {
        namespace: &'a [u8],
        logical_key_digests: Vec<[u8; 32]>,
    },
    /// `KVSTATS` (read-only `# KVCache` observability allowed over both Unix and TCP).
    KvStats,
    /// `KVADMIN NVME REOPEN` (serialized Tier 3 reopen over OS-authenticated Unix socket).
    KvAdminNvmeReopen,
    /// `KVADMIN NAMESPACE INFO <namespace>`.
    KvNamespaceInfo {
        /// The coordinator validates these bytes as a registered namespace.
        namespace: &'a [u8],
    },
    /// `KVADMIN NAMESPACE INVALIDATE <namespace> <boot_token> <generation> <request_id>`.
    KvNamespaceInvalidate {
        namespace: &'a [u8],
        boot_token: &'a [u8],
        expected_generation: u64,
        request_id: &'a [u8],
    },
    /// Inline Unix-only KV verb fallback recognized for TCP isolation (`BR1.3`).
    KvReservedVerb { verb: &'a [u8] },
    /// `FLUSHDB`
    FlushDb,
    /// `FLUSHALL`
    FlushAll,
    /// `QUIT`
    Quit,
    /// Unrecognized command
    Unknown { name: &'a [u8] },
}

/// Subcommand for `CLIENT <subcommand>`.
#[derive(Debug, PartialEq, Clone)]
pub enum ClientSubcommand<'a> {
    SetName(&'a [u8]),
    GetName,
    Id,
    List,
    Unrecognized(&'a [u8]),
}

/// Return type for [`parse_command_frame`]:
/// - `Ok(None)` if more TCP bytes are required to complete the wire frame.
/// - `Ok(Some((Ok(cmd), consumed)))` if the wire frame and command arguments are valid.
/// - `Ok(Some((Err(cmd_err), consumed)))` if the wire frame (`consumed` bytes) was cleanly
///   delimited, but command-level validation failed (e.g. `InvalidCursor`, `SyntaxError`,
///   `WrongArgumentCount`, `PatternTooLong`), allowing the server to reply `-ERR ...` and keep
///   the TCP socket open.
/// - `Err(wire_err)` if the RESP wire stream itself is corrupted (`InvalidTypeMarker`, `MissingCrlf`, etc.).
pub type ParsedCommandFrame<'a> =
    Result<Option<(Result<Command<'a>, RespError>, usize)>, RespError>;

/// Parses one wire command and preserves the offsets of command-level errors.
pub fn parse_command_frame(src: &[u8]) -> ParsedCommandFrame<'_> {
    super::command_frame::CommandFrameDecoder::new().parse(src)
}

pub(super) fn decode_inline(line: &[u8], consumed: usize) -> ParsedCommandFrame<'_> {
    if line.eq_ignore_ascii_case(b"PING") {
        Ok(Some((Ok(Command::Ping { message: None }), consumed)))
    } else if line.eq_ignore_ascii_case(b"QUIT") {
        Ok(Some((Ok(Command::Quit), consumed)))
    } else if line.eq_ignore_ascii_case(b"DBSIZE") {
        Ok(Some((Ok(Command::DBSize), consumed)))
    } else if line.eq_ignore_ascii_case(b"FLUSHDB") {
        Ok(Some((Ok(Command::FlushDb), consumed)))
    } else if line.eq_ignore_ascii_case(b"FLUSHALL") {
        Ok(Some((Ok(Command::FlushAll), consumed)))
    } else if line.eq_ignore_ascii_case(b"KVSTATS") {
        Ok(Some((Ok(Command::KvStats), consumed)))
    } else {
        let mut parts = line
            .split(|&b| b == b' ' || b == b'\t')
            .filter(|p| !p.is_empty());
        if let Some(cmd_name) = parts.next() {
            if cmd_name.eq_ignore_ascii_case(b"PING") {
                let msg = parts.next();
                Ok(Some((Ok(Command::Ping { message: msg }), consumed)))
            } else if cmd_name.eq_ignore_ascii_case(b"GET") {
                if let Some(key) = parts.next() {
                    Ok(Some((Ok(Command::Get { key }), consumed)))
                } else {
                    Ok(Some((
                        Err(RespError::WrongArgumentCount {
                            command: "GET".into(),
                        }),
                        consumed,
                    )))
                }
            } else if cmd_name.eq_ignore_ascii_case(b"SET") {
                if let (Some(key), Some(value)) = (parts.next(), parts.next()) {
                    Ok(Some((
                        Ok(Command::Set {
                            key,
                            value,
                            ttl_ms: None,
                        }),
                        consumed,
                    )))
                } else {
                    Ok(Some((
                        Err(RespError::WrongArgumentCount {
                            command: "SET".into(),
                        }),
                        consumed,
                    )))
                }
            } else if cmd_name.eq_ignore_ascii_case(b"DBSIZE") {
                Ok(Some((Ok(Command::DBSize), consumed)))
            } else if cmd_name.eq_ignore_ascii_case(b"TYPE") {
                if let Some(key) = parts.next() {
                    Ok(Some((Ok(Command::Type { key }), consumed)))
                } else {
                    Ok(Some((
                        Err(RespError::WrongArgumentCount {
                            command: "TYPE".into(),
                        }),
                        consumed,
                    )))
                }
            } else if cmd_name.eq_ignore_ascii_case(b"FLUSHDB") {
                Ok(Some((Ok(Command::FlushDb), consumed)))
            } else if cmd_name.eq_ignore_ascii_case(b"FLUSHALL") {
                Ok(Some((Ok(Command::FlushAll), consumed)))
            } else if cmd_name.eq_ignore_ascii_case(b"BGREWRITEAOF") {
                Ok(Some((
                    decode_bgrewriteaof(parts.next().is_some()),
                    consumed,
                )))
            } else if cmd_name.eq_ignore_ascii_case(b"KVSTATS") {
                if parts.next().is_none() {
                    Ok(Some((Ok(Command::KvStats), consumed)))
                } else {
                    Ok(Some((
                        Err(RespError::WrongArgumentCount {
                            command: "KVSTATS".into(),
                        }),
                        consumed,
                    )))
                }
            } else if is_kv_unix_only_verb(cmd_name) {
                let mut raw_args: SmallVec<[&[u8]; 16]> = SmallVec::new();
                raw_args.push(cmd_name);
                for p in parts {
                    raw_args.push(p);
                }
                match parse_kv_command_raw(&raw_args) {
                    Some(res) => Ok(Some((res, consumed))),
                    None => Ok(Some((
                        Ok(Command::KvReservedVerb { verb: cmd_name }),
                        consumed,
                    ))),
                }
            } else {
                Ok(Some((Ok(Command::Unknown { name: cmd_name }), consumed)))
            }
        } else {
            Err(RespError::EmptyCommand)
        }
    }
}

/// Returns `true` if `cmd_name` (case-insensitive ASCII) is any shared-memory KV control verb
/// forbidden on TCP (`BR1.3`).
pub fn is_kv_unix_only_verb(cmd_name: &[u8]) -> bool {
    cmd_name.eq_ignore_ascii_case(b"KVHELLO")
        || cmd_name.eq_ignore_ascii_case(b"KVALLOC")
        || cmd_name.eq_ignore_ascii_case(b"KVCOMMIT")
        || cmd_name.eq_ignore_ascii_case(b"KVABORT")
        || cmd_name.eq_ignore_ascii_case(b"KVLEASE")
        || cmd_name.eq_ignore_ascii_case(b"KVHANDOFF")
        || cmd_name.eq_ignore_ascii_case(b"KVRELEASE")
        || cmd_name.eq_ignore_ascii_case(b"KVRECOVER")
        || cmd_name.eq_ignore_ascii_case(b"KVRELEASE_OP")
        || cmd_name.eq_ignore_ascii_case(b"KVGOODBYE")
        || cmd_name.eq_ignore_ascii_case(b"KVPREFETCH")
        || cmd_name.eq_ignore_ascii_case(b"KVSTATUS")
        || cmd_name.eq_ignore_ascii_case(b"KVADMIN")
}

/// Inspects a complete raw RESP or inline wire frame and returns `true` if its command verb
/// is a Unix-only KV control verb (`BR1.3`). Used on TCP to return `-ERR kv_tcp_forbidden`
/// even when command-level argument validation failed (e.g. malformed `KVALLOC foo`).
pub fn raw_frame_is_kv_unix_only(frame: &[u8]) -> bool {
    if frame.starts_with(b"*") {
        let Some(first_eol) = frame.windows(2).position(|w| w == b"\r\n") else {
            return false;
        };
        let rest = &frame[first_eol + 2..];
        if let Some(after_dollar) = rest.strip_prefix(b"$") {
            let Some(len_eol) = after_dollar.windows(2).position(|w| w == b"\r\n") else {
                return false;
            };
            let Ok(len_str) = std::str::from_utf8(&after_dollar[..len_eol]) else {
                return false;
            };
            let Ok(len) = len_str.parse::<usize>() else {
                return false;
            };
            let data_start = len_eol + 2;
            return after_dollar
                .get(data_start..data_start.saturating_add(len))
                .is_some_and(is_kv_unix_only_verb);
        }
        if let Some(after_plus) = rest.strip_prefix(b"+") {
            let Some(eol) = after_plus.windows(2).position(|w| w == b"\r\n") else {
                return false;
            };
            return is_kv_unix_only_verb(&after_plus[..eol]);
        }
        false
    } else {
        let line_end = frame
            .iter()
            .position(|&b| b == b'\r' || b == b'\n')
            .unwrap_or(frame.len());
        frame[..line_end]
            .split(|&b| b == b' ' || b == b'\t')
            .find(|p| !p.is_empty())
            .is_some_and(is_kv_unix_only_verb)
    }
}

fn parse_kv_u64(raw: &[u8]) -> Result<u64, RespError> {
    let s = std::str::from_utf8(raw).map_err(|_| RespError::InvalidInteger)?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(RespError::InvalidInteger);
    }
    s.parse::<u64>().map_err(|_| RespError::InvalidInteger)
}

fn parse_kv_u32(raw: &[u8]) -> Result<u32, RespError> {
    let v = parse_kv_u64(raw)?;
    u32::try_from(v).map_err(|_| RespError::InvalidInteger)
}

fn parse_kv_u16(raw: &[u8]) -> Result<u16, RespError> {
    let v = parse_kv_u64(raw)?;
    u16::try_from(v).map_err(|_| RespError::InvalidInteger)
}

fn parse_kv_u8(raw: &[u8]) -> Result<u8, RespError> {
    let v = parse_kv_u64(raw)?;
    u8::try_from(v).map_err(|_| RespError::InvalidInteger)
}

fn parse_kv_flag(raw: &[u8]) -> Result<bool, RespError> {
    match raw {
        b"0" => Ok(false),
        b"1" => Ok(true),
        _ => Err(RespError::SyntaxError),
    }
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parses a 32-byte binary digest OR a 64-character ASCII hex digest (`§3.6`).
fn parse_kv_digest32(raw: &[u8]) -> Result<[u8; 32], RespError> {
    if raw.len() == 32 {
        let mut out = [0u8; 32];
        out.copy_from_slice(raw);
        return Ok(out);
    }
    if raw.len() == 64 {
        let mut out = [0u8; 32];
        for (i, pair) in raw.chunks_exact(2).enumerate() {
            let (Some(hi), Some(lo)) = (decode_hex_nibble(pair[0]), decode_hex_nibble(pair[1]))
            else {
                return Err(RespError::KvProtocolError("kv_invalid_key".into()));
            };
            out[i] = (hi << 4) | lo;
        }
        return Ok(out);
    }
    Err(RespError::KvProtocolError("kv_invalid_key".into()))
}

fn parse_kv_command_raw<'a>(args: &[&'a [u8]]) -> Option<Result<Command<'a>, RespError>> {
    let cmd_name = args[0];
    if cmd_name.eq_ignore_ascii_case(b"KVHELLO") {
        return Some((|| {
            if args.len() != 4 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVHELLO".into(),
                });
            }
            let proto_ver = parse_kv_u8(args[1])?;
            Ok(Command::KvHello {
                proto_ver,
                session_id: args[2],
                namespace: args[3],
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVALLOC") {
        return Some((|| {
            if args.len() != 6 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVALLOC".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            let size_class = parse_kv_u8(args[4])?;
            let count_u64 = parse_kv_u64(args[5])?;
            let count = usize::try_from(count_u64)
                .map_err(|_| RespError::KvProtocolError("kv_batch_limit_exceeded".into()))?;
            if count == 0 || count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            Ok(Command::KvAlloc {
                session_id: args[1],
                client_op_id,
                namespace: args[3],
                size_class,
                count,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVCOMMIT") {
        return Some((|| {
            if args.len() < 9 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVCOMMIT".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            let key_version = parse_kv_u8(args[4])?;
            let logical_key_digest = parse_kv_digest32(args[5])?;
            let expected_groups = parse_kv_u16(args[6])?;
            let manifest_meta_bytes = args[7];
            let group_count = usize::try_from(parse_kv_u64(args[8])?)
                .map_err(|_| RespError::KvProtocolError("kv_batch_limit_exceeded".into()))?;
            if group_count == 0 || group_count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let expected_args = 9 + group_count * 4;
            if args.len() != expected_args {
                return Err(RespError::WrongArgumentCount {
                    command: "KVCOMMIT".into(),
                });
            }
            let mut groups = Vec::with_capacity(group_count);
            for i in 0..group_count {
                let base = 9 + i * 4;
                groups.push(KvCommitGroupArg {
                    write_lease_id: parse_kv_u64(args[base])?,
                    layer_group_id: parse_kv_u16(args[base + 1])?,
                    payload_bytes: parse_kv_u32(args[base + 2])?,
                    crc32: parse_kv_u32(args[base + 3])?,
                });
            }
            Ok(Command::KvCommit {
                session_id: args[1],
                client_op_id,
                namespace: args[3],
                key_version,
                logical_key_digest,
                expected_groups,
                manifest_meta_bytes,
                groups,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVABORT") {
        return Some((|| {
            if args.len() < 5 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVABORT".into(),
                });
            }
            let quiesced = parse_kv_flag(args[3])?;
            let count = args.len() - 4;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut write_lease_ids = Vec::with_capacity(count);
            for &raw in &args[4..] {
                write_lease_ids.push(parse_kv_u64(raw)?);
            }
            Ok(Command::KvAbort {
                session_id: args[1],
                namespace: args[2],
                quiesced,
                write_lease_ids,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVLEASE") {
        return Some((|| {
            if args.len() < 8 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVLEASE".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            let key_version = parse_kv_u8(args[4])?;
            let expected_prev_digest = parse_kv_digest32(args[5])?;
            let expected_start_pos = parse_kv_u64(args[6])?;
            let count = args.len() - 7;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut logical_key_digests = Vec::with_capacity(count);
            for &raw in &args[7..] {
                logical_key_digests.push(parse_kv_digest32(raw)?);
            }
            Ok(Command::KvLease {
                session_id: args[1],
                client_op_id,
                namespace: args[3],
                key_version,
                expected_prev_digest,
                expected_start_pos,
                logical_key_digests,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVHANDOFF") {
        return Some((|| {
            if args.len() < 6 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVHANDOFF".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            let count = args.len() - 5;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut read_lease_ids = Vec::with_capacity(count);
            for &raw in &args[5..] {
                read_lease_ids.push(parse_kv_u64(raw)?);
            }
            Ok(Command::KvHandoff {
                to_worker_session_id: args[1],
                client_op_id,
                namespace: args[3],
                from_session_id: args[4],
                read_lease_ids,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVRELEASE") {
        return Some((|| {
            if args.len() < 4 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVRELEASE".into(),
                });
            }
            let count = args.len() - 3;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut read_lease_ids = Vec::with_capacity(count);
            for &raw in &args[3..] {
                read_lease_ids.push(parse_kv_u64(raw)?);
            }
            Ok(Command::KvRelease {
                session_id: args[1],
                namespace: args[2],
                read_lease_ids,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVRECOVER") {
        return Some((|| {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVRECOVER".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            Ok(Command::KvRecover {
                session_id: args[1],
                client_op_id,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVRELEASE_OP") {
        return Some((|| {
            if args.len() != 4 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVRELEASE_OP".into(),
                });
            }
            let client_op_id = parse_kv_u64(args[2])?;
            let quiesced = parse_kv_flag(args[3])?;
            Ok(Command::KvReleaseOp {
                session_id: args[1],
                client_op_id,
                quiesced,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVGOODBYE") {
        return Some(if args.len() == 2 {
            Ok(Command::KvGoodbye {
                session_id: args[1],
            })
        } else {
            Err(RespError::WrongArgumentCount {
                command: "KVGOODBYE".into(),
            })
        });
    }
    if cmd_name.eq_ignore_ascii_case(b"KVPREFETCH") {
        return Some((|| {
            if args.len() < 4 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVPREFETCH".into(),
                });
            }
            let count = args.len() - 3;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut logical_key_digests = Vec::with_capacity(count);
            for &raw in &args[3..] {
                logical_key_digests.push(parse_kv_digest32(raw)?);
            }
            Ok(Command::KvPrefetch {
                session_id: args[1],
                namespace: args[2],
                logical_key_digests,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVSTATUS") {
        return Some((|| {
            if args.len() < 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "KVSTATUS".into(),
                });
            }
            let count = args.len() - 2;
            if count > MAX_KV_BATCH_ITEMS {
                return Err(RespError::KvProtocolError("kv_batch_limit_exceeded".into()));
            }
            let mut logical_key_digests = Vec::with_capacity(count);
            for &raw in &args[2..] {
                logical_key_digests.push(parse_kv_digest32(raw)?);
            }
            Ok(Command::KvStatus {
                namespace: args[1],
                logical_key_digests,
            })
        })());
    }
    if cmd_name.eq_ignore_ascii_case(b"KVSTATS") {
        return Some(if args.len() == 1 {
            Ok(Command::KvStats)
        } else {
            Err(RespError::WrongArgumentCount {
                command: "KVSTATS".into(),
            })
        });
    }
    if cmd_name.eq_ignore_ascii_case(b"KVADMIN") {
        return Some((|| {
            let wrong_count = || RespError::WrongArgumentCount {
                command: "KVADMIN".into(),
            };
            let [_, area, action, rest @ ..] = args else {
                return Err(wrong_count());
            };
            if area.eq_ignore_ascii_case(b"NVME") && action.eq_ignore_ascii_case(b"REOPEN") {
                if !rest.is_empty() {
                    return Err(wrong_count());
                }
                Ok(Command::KvAdminNvmeReopen)
            } else if area.eq_ignore_ascii_case(b"NAMESPACE")
                && action.eq_ignore_ascii_case(b"INFO")
            {
                let [namespace] = rest else {
                    return Err(wrong_count());
                };
                if namespace.len() > 256 {
                    return Err(RespError::KvProtocolError("kv_invalid_key".into()));
                }
                Ok(Command::KvNamespaceInfo { namespace })
            } else if area.eq_ignore_ascii_case(b"NAMESPACE")
                && action.eq_ignore_ascii_case(b"INVALIDATE")
            {
                let [namespace, boot_token, generation, request_id] = rest else {
                    return Err(wrong_count());
                };
                // Reject oversized operands before the Unix listener copies the frame
                // into the mutation queue. A boot token has at most 20+1+32 bytes.
                if namespace.len() > 256 || boot_token.len() > 53 || request_id.len() > 128 {
                    return Err(RespError::KvProtocolError("kv_invalid_key".into()));
                }
                if generation.len() > 20 {
                    return Err(RespError::InvalidInteger);
                }
                Ok(Command::KvNamespaceInvalidate {
                    namespace,
                    boot_token,
                    expected_generation: parse_kv_u64(generation)?,
                    request_id,
                })
            } else {
                Err(RespError::SyntaxError)
            }
        })());
    }
    None
}

fn decode_bgrewriteaof<'a>(has_arguments: bool) -> Result<Command<'a>, RespError> {
    if has_arguments {
        return Err(RespError::WrongArgumentCount {
            command: "BGREWRITEAOF".into(),
        });
    }
    Ok(Command::BgRewriteAof)
}

/// Parses one Redis wire command, borrowing argument data from the input slice.
pub fn parse_command<'a>(src: &'a [u8]) -> Result<Option<(Command<'a>, usize)>, RespError> {
    match parse_command_frame(src)? {
        Some((Ok(cmd), consumed)) => Ok(Some((cmd, consumed))),
        Some((Err(e), _)) => Err(e),
        None => Ok(None),
    }
}

impl<'a> Command<'a> {
    /// Decodes a flat list of borrowed argument byte slices into a structured [`Command`].
    ///
    /// Small argument lists use inline storage.
    pub fn from_raw_args(args: SmallVec<[&'a [u8]; 8]>) -> Result<Self, RespError> {
        if args.is_empty() {
            return Err(RespError::EmptyCommand);
        }

        let cmd_name = args[0];

        if cmd_name.eq_ignore_ascii_case(b"GET") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "GET".into(),
                });
            }
            Ok(Command::Get { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"SET") {
            if args.len() < 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "SET".into(),
                });
            }
            let key = args[1];
            let value = args[2];

            let mut ttl_ms = None;
            let mut i = 3;
            while i < args.len() {
                let opt = args[i];
                if opt.eq_ignore_ascii_case(b"EX") && i + 1 < args.len() {
                    let sec = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<u64>()
                        .unwrap_or(0);
                    if sec > 0 {
                        ttl_ms = Some(sec.saturating_mul(1000));
                    }
                    i += 2;
                    continue;
                } else if opt.eq_ignore_ascii_case(b"PX") && i + 1 < args.len() {
                    let ms = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<u64>()
                        .unwrap_or(0);
                    if ms > 0 {
                        ttl_ms = Some(ms);
                    }
                    i += 2;
                    continue;
                }
                i += 1;
            }

            Ok(Command::Set { key, value, ttl_ms })
        } else if cmd_name.eq_ignore_ascii_case(b"PING") {
            let message = if args.len() > 1 { Some(args[1]) } else { None };
            Ok(Command::Ping { message })
        } else if cmd_name.eq_ignore_ascii_case(b"MGET") {
            if args.len() < 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "MGET".into(),
                });
            }
            let mut keys = SmallVec::with_capacity(args.len() - 1);
            for &arg in &args[1..] {
                keys.push(arg);
            }
            Ok(Command::MGet { keys })
        } else if cmd_name.eq_ignore_ascii_case(b"DEL") {
            if args.len() < 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "DEL".into(),
                });
            }
            let mut keys = SmallVec::with_capacity(args.len() - 1);
            for &arg in &args[1..] {
                keys.push(arg);
            }
            Ok(Command::Del { keys })
        } else if cmd_name.eq_ignore_ascii_case(b"EXISTS") {
            if args.len() < 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "EXISTS".into(),
                });
            }
            let mut keys = SmallVec::with_capacity(args.len() - 1);
            for &arg in &args[1..] {
                keys.push(arg);
            }
            Ok(Command::Exists { keys })
        } else if cmd_name.eq_ignore_ascii_case(b"VADD") {
            if args.len() < 5 {
                return Err(RespError::WrongArgumentCount {
                    command: "VADD".into(),
                });
            }
            let index = args[1];
            let id = args[2];
            let dim_str = std::str::from_utf8(args[3]).map_err(|_| RespError::InvalidInteger)?;
            let dim = dim_str
                .parse::<usize>()
                .map_err(|_| RespError::InvalidInteger)?;
            let vector_bytes = args[4];

            let mut payload = None;
            let mut ttl_sec = None;
            let mut tag_mask: u64 = 0;
            let mut parent_key = None;
            let mut i = 5;
            while i < args.len() {
                let opt = args[i];
                if opt.eq_ignore_ascii_case(b"PAYLOAD") && i + 1 < args.len() {
                    payload = Some(args[i + 1]);
                    i += 2;
                } else if opt.eq_ignore_ascii_case(b"EX") && i + 1 < args.len() {
                    let sec = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<u32>()
                        .unwrap_or(0);
                    if sec > 0 {
                        ttl_sec = Some(sec);
                    }
                    i += 2;
                } else if opt.eq_ignore_ascii_case(b"TAGS") && i + 1 < args.len() {
                    tag_mask = std::str::from_utf8(args[i + 1])
                        .unwrap_or("0")
                        .parse::<u64>()
                        .unwrap_or(0);
                    i += 2;
                } else if opt.eq_ignore_ascii_case(b"PARENT") && i + 1 < args.len() {
                    parent_key = Some(args[i + 1]);
                    i += 2;
                } else {
                    i += 1;
                }
            }

            Ok(Command::VAdd {
                index,
                id,
                dim,
                vector_bytes,
                payload,
                ttl_sec,
                tag_mask,
                parent_key,
            })
        } else if cmd_name.eq_ignore_ascii_case(b"VSEARCH") {
            if args.len() < 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "VSEARCH".into(),
                });
            }
            let index = args[1];
            let query_bytes = args[2];
            let mut top_k = 1usize;
            let mut threshold = 0.0f32;
            let mut filter_mask: u64 = 0;

            let mut i = 3;
            while i < args.len() {
                let opt = args[i];
                if opt.eq_ignore_ascii_case(b"TOPK") && i + 1 < args.len() {
                    top_k = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<usize>()
                        .unwrap_or(1)
                        .max(1);
                    i += 2;
                } else if opt.eq_ignore_ascii_case(b"THRESHOLD") && i + 1 < args.len() {
                    threshold = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<f32>()
                        .unwrap_or(0.0);
                    i += 2;
                } else if opt.eq_ignore_ascii_case(b"FILTER") && i + 1 < args.len() {
                    filter_mask = std::str::from_utf8(args[i + 1])
                        .unwrap_or("0")
                        .parse::<u64>()
                        .unwrap_or(0);
                    i += 2;
                } else {
                    i += 1;
                }
            }

            Ok(Command::VSearch {
                index,
                query_bytes,
                top_k,
                threshold,
                filter_mask,
            })
        } else if cmd_name.eq_ignore_ascii_case(b"VADD_BATCH") {
            if args.len() < 5 {
                return Err(RespError::WrongArgumentCount {
                    command: "VADD_BATCH".into(),
                });
            }
            let index = args[1];
            let mut items = SmallVec::new();
            let mut i = 2;
            while i + 2 < args.len() {
                let id = args[i];
                let vector_bytes = args[i + 1];
                let payload_raw = args[i + 2];
                let payload =
                    if payload_raw.is_empty() || payload_raw == b"-" || payload_raw == b"nil" {
                        None
                    } else {
                        Some(payload_raw)
                    };
                i += 3;
                let mut ttl_sec = None;
                if i + 1 < args.len() && args[i].eq_ignore_ascii_case(b"EX") {
                    ttl_sec = std::str::from_utf8(args[i + 1])
                        .ok()
                        .and_then(|s| s.parse::<u32>().ok());
                    i += 2;
                }
                items.push(BatchVectorItem {
                    id,
                    vector_bytes,
                    payload,
                    ttl_sec,
                });
            }
            Ok(Command::VAddBatch { index, items })
        } else if cmd_name.eq_ignore_ascii_case(b"VSEARCH_BATCH") {
            if args.len() < 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "VSEARCH_BATCH".into(),
                });
            }
            let index = args[1];
            let mut queries = SmallVec::new();
            let mut top_k = 1usize;
            let mut threshold = 0.0f32;
            let mut i = 2;
            while i < args.len() {
                let arg = args[i];
                if arg.eq_ignore_ascii_case(b"TOPK") && i + 1 < args.len() {
                    top_k = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<usize>()
                        .unwrap_or(1)
                        .max(1);
                    i += 2;
                } else if arg.eq_ignore_ascii_case(b"THRESHOLD") && i + 1 < args.len() {
                    threshold = std::str::from_utf8(args[i + 1])
                        .unwrap_or("")
                        .parse::<f32>()
                        .unwrap_or(0.0);
                    i += 2;
                } else {
                    queries.push(arg);
                    i += 1;
                }
            }
            Ok(Command::VSearchBatch {
                index,
                queries,
                top_k,
                threshold,
            })
        } else if cmd_name.eq_ignore_ascii_case(b"VDEL") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "VDEL".into(),
                });
            }
            Ok(Command::VDel {
                index: args[1],
                id: args[2],
            })
        } else if cmd_name.eq_ignore_ascii_case(b"VSTATS") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "VSTATS".into(),
                });
            }
            Ok(Command::VStats { index: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"VINDEX") {
            if args.len() < 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "VINDEX".into(),
                });
            }
            let sub = args[1];
            if sub.eq_ignore_ascii_case(b"CREATE") {
                if args.len() < 4 {
                    return Err(RespError::WrongArgumentCount {
                        command: "VINDEX CREATE".into(),
                    });
                }
                let name = args[2];
                let mut dim = None;
                let mut m = None;
                let mut ef_construction = None;
                let mut ef_search = None;
                let mut metric = None;
                let mut quantization = None;
                let mut i = 3;
                while i < args.len() {
                    let opt = args[i];
                    if opt.eq_ignore_ascii_case(b"DIM") && i + 1 < args.len() {
                        dim = std::str::from_utf8(args[i + 1])
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok());
                        i += 2;
                    } else if opt.eq_ignore_ascii_case(b"M") && i + 1 < args.len() {
                        m = std::str::from_utf8(args[i + 1])
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok());
                        i += 2;
                    } else if opt.eq_ignore_ascii_case(b"EF_CONSTRUCTION") && i + 1 < args.len() {
                        ef_construction = std::str::from_utf8(args[i + 1])
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok());
                        i += 2;
                    } else if opt.eq_ignore_ascii_case(b"EF_SEARCH") && i + 1 < args.len() {
                        ef_search = std::str::from_utf8(args[i + 1])
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok());
                        i += 2;
                    } else if opt.eq_ignore_ascii_case(b"METRIC") && i + 1 < args.len() {
                        metric = Some(args[i + 1]);
                        i += 2;
                    } else if (opt.eq_ignore_ascii_case(b"QUANTIZATION")
                        || opt.eq_ignore_ascii_case(b"QUANT"))
                        && i + 1 < args.len()
                    {
                        quantization = Some(args[i + 1]);
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                let dim = dim.ok_or_else(|| RespError::WrongArgumentCount {
                    command: "VINDEX CREATE requires DIM <dimension>".into(),
                })?;
                Ok(Command::VIndexCreate {
                    name,
                    dim,
                    m,
                    ef_construction,
                    ef_search,
                    metric,
                    quantization,
                })
            } else if sub.eq_ignore_ascii_case(b"DROP") {
                if args.len() != 3 {
                    return Err(RespError::WrongArgumentCount {
                        command: "VINDEX DROP".into(),
                    });
                }
                Ok(Command::VIndexDrop { name: args[2] })
            } else if sub.eq_ignore_ascii_case(b"INFO") {
                if args.len() != 3 {
                    return Err(RespError::WrongArgumentCount {
                        command: "VINDEX INFO".into(),
                    });
                }
                Ok(Command::VIndexInfo { name: args[2] })
            } else {
                Ok(Command::Unknown { name: cmd_name })
            }
        } else if cmd_name.eq_ignore_ascii_case(b"BGREWRITEAOF") {
            decode_bgrewriteaof(args.len() > 1)
        } else if cmd_name.eq_ignore_ascii_case(b"AUTH") {
            if args.len() == 2 {
                Ok(Command::Auth {
                    username: None,
                    password: args[1],
                })
            } else if args.len() >= 3 {
                Ok(Command::Auth {
                    username: Some(args[1]),
                    password: args[2],
                })
            } else {
                Err(RespError::WrongArgumentCount {
                    command: "AUTH".into(),
                })
            }
        } else if cmd_name.eq_ignore_ascii_case(b"EXPIRE") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "EXPIRE".into(),
                });
            }
            let key = args[1];
            let sec_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let seconds = sec_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::Expire { key, seconds })
        } else if cmd_name.eq_ignore_ascii_case(b"PEXPIRE") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "PEXPIRE".into(),
                });
            }
            let key = args[1];
            let ms_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let milliseconds = ms_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::PExpire { key, milliseconds })
        } else if cmd_name.eq_ignore_ascii_case(b"EXPIREAT") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "EXPIREAT".into(),
                });
            }
            let key = args[1];
            let ts_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let timestamp = ts_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::ExpireAt { key, timestamp })
        } else if cmd_name.eq_ignore_ascii_case(b"PEXPIREAT") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "PEXPIREAT".into(),
                });
            }
            let key = args[1];
            let ts_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let timestamp_ms = ts_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::PExpireAt { key, timestamp_ms })
        } else if cmd_name.eq_ignore_ascii_case(b"TTL") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "TTL".into(),
                });
            }
            Ok(Command::Ttl { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"PTTL") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "PTTL".into(),
                });
            }
            Ok(Command::PTtl { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"PERSIST") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "PERSIST".into(),
                });
            }
            Ok(Command::Persist { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"MSET") {
            if args.len() < 3 || !(args.len() - 1).is_multiple_of(2) {
                return Err(RespError::WrongArgumentCount {
                    command: "MSET".into(),
                });
            }
            let pair_count = (args.len() - 1) / 2;
            let mut pairs = SmallVec::with_capacity(pair_count.min(8));
            let mut i = 1;
            while i < args.len() {
                pairs.push((args[i], args[i + 1]));
                i += 2;
            }
            Ok(Command::MSet { pairs })
        } else if cmd_name.eq_ignore_ascii_case(b"INCR") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "INCR".into(),
                });
            }
            Ok(Command::Incr { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"DECR") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "DECR".into(),
                });
            }
            Ok(Command::Decr { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"INCRBY") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "INCRBY".into(),
                });
            }
            let key = args[1];
            let delta_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let delta = delta_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::IncrBy { key, delta })
        } else if cmd_name.eq_ignore_ascii_case(b"DECRBY") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "DECRBY".into(),
                });
            }
            let key = args[1];
            let delta_str = std::str::from_utf8(args[2]).map_err(|_| RespError::InvalidInteger)?;
            let delta = delta_str
                .parse::<i64>()
                .map_err(|_| RespError::InvalidInteger)?;
            Ok(Command::DecrBy { key, delta })
        } else if cmd_name.eq_ignore_ascii_case(b"APPEND") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "APPEND".into(),
                });
            }
            Ok(Command::Append {
                key: args[1],
                value: args[2],
            })
        } else if cmd_name.eq_ignore_ascii_case(b"STRLEN") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "STRLEN".into(),
                });
            }
            Ok(Command::Strlen { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"HELLO") {
            let mut protover = None;
            let mut auth = None;
            let mut setname = None;
            let mut idx = 1;

            if let Some(ver) = args
                .get(idx)
                .and_then(|a| std::str::from_utf8(a).ok())
                .and_then(|s| s.parse::<i64>().ok())
            {
                protover = Some(ver);
                idx += 1;
            }

            while idx < args.len() {
                if args[idx].eq_ignore_ascii_case(b"AUTH") {
                    if idx + 2 < args.len() {
                        auth = Some((args[idx + 1], args[idx + 2]));
                        idx += 3;
                    } else {
                        return Err(RespError::WrongArgumentCount {
                            command: "HELLO AUTH".into(),
                        });
                    }
                } else if args[idx].eq_ignore_ascii_case(b"SETNAME") {
                    if idx + 1 < args.len() {
                        setname = Some(args[idx + 1]);
                        idx += 2;
                    } else {
                        return Err(RespError::WrongArgumentCount {
                            command: "HELLO SETNAME".into(),
                        });
                    }
                } else {
                    idx += 1;
                }
            }

            Ok(Command::Hello {
                protover,
                auth,
                setname,
            })
        } else if cmd_name.eq_ignore_ascii_case(b"CLIENT") {
            if args.len() < 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "CLIENT".into(),
                });
            }
            let sub = args[1];
            if sub.eq_ignore_ascii_case(b"SETNAME") {
                if args.len() != 3 {
                    return Err(RespError::WrongArgumentCount {
                        command: "CLIENT SETNAME".into(),
                    });
                }
                Ok(Command::Client {
                    subcommand: ClientSubcommand::SetName(args[2]),
                })
            } else if sub.eq_ignore_ascii_case(b"GETNAME") {
                Ok(Command::Client {
                    subcommand: ClientSubcommand::GetName,
                })
            } else if sub.eq_ignore_ascii_case(b"ID") {
                Ok(Command::Client {
                    subcommand: ClientSubcommand::Id,
                })
            } else if sub.eq_ignore_ascii_case(b"LIST") {
                Ok(Command::Client {
                    subcommand: ClientSubcommand::List,
                })
            } else {
                Ok(Command::Client {
                    subcommand: ClientSubcommand::Unrecognized(sub),
                })
            }
        } else if cmd_name.eq_ignore_ascii_case(b"INFO") {
            let section = if args.len() >= 2 { Some(args[1]) } else { None };
            Ok(Command::Info { section })
        } else if cmd_name.eq_ignore_ascii_case(b"DBSIZE") {
            Ok(Command::DBSize)
        } else if cmd_name.eq_ignore_ascii_case(b"TYPE") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "TYPE".into(),
                });
            }
            Ok(Command::Type { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"HSET") {
            if args.len() < 4 || !(args.len() - 2).is_multiple_of(2) {
                return Err(RespError::WrongArgumentCount {
                    command: "HSET".into(),
                });
            }
            let key = args[1];
            let pair_count = (args.len() - 2) / 2;
            let mut pairs = SmallVec::with_capacity(pair_count.min(8));
            for &[field, val] in args[2..].as_chunks::<2>().0 {
                if field.len() > 4096 || val.len() > 4096 {
                    return Err(RespError::FrameTooLarge {
                        size: field.len().max(val.len()),
                    });
                }
                pairs.push((field, val));
            }
            Ok(Command::HSet { key, pairs })
        } else if cmd_name.eq_ignore_ascii_case(b"HGET") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "HGET".into(),
                });
            }
            Ok(Command::HGet {
                key: args[1],
                field: args[2],
            })
        } else if cmd_name.eq_ignore_ascii_case(b"HDEL") {
            if args.len() < 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "HDEL".into(),
                });
            }
            let key = args[1];
            let mut fields = SmallVec::with_capacity((args.len() - 2).min(8));
            for &arg in &args[2..] {
                fields.push(arg);
            }
            Ok(Command::HDel { key, fields })
        } else if cmd_name.eq_ignore_ascii_case(b"HEXISTS") {
            if args.len() != 3 {
                return Err(RespError::WrongArgumentCount {
                    command: "HEXISTS".into(),
                });
            }
            Ok(Command::HExists {
                key: args[1],
                field: args[2],
            })
        } else if cmd_name.eq_ignore_ascii_case(b"HLEN") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "HLEN".into(),
                });
            }
            Ok(Command::HLen { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"HGETALL") {
            if args.len() != 2 {
                return Err(RespError::WrongArgumentCount {
                    command: "HGETALL".into(),
                });
            }
            Ok(Command::HGetAll { key: args[1] })
        } else if cmd_name.eq_ignore_ascii_case(b"SCAN") {
            parse_scan_raw(&args)
        } else if cmd_name.eq_ignore_ascii_case(b"HSCAN") {
            parse_hscan_raw(&args)
        } else if cmd_name.eq_ignore_ascii_case(b"FLUSHDB") {
            Ok(Command::FlushDb)
        } else if cmd_name.eq_ignore_ascii_case(b"FLUSHALL") {
            Ok(Command::FlushAll)
        } else if cmd_name.eq_ignore_ascii_case(b"COMMAND") {
            Ok(Command::CommandDoc)
        } else if cmd_name.eq_ignore_ascii_case(b"QUIT") {
            Ok(Command::Quit)
        } else if let Some(kv_res) = parse_kv_command_raw(&args) {
            kv_res
        } else {
            Ok(Command::Unknown { name: cmd_name })
        }
    }

    /// Returns `true` if this command is a shared-memory KV control verb forbidden on TCP (`BR1.3`).
    #[inline]
    pub const fn is_kv_unix_only(&self) -> bool {
        matches!(
            self,
            Command::KvHello { .. }
                | Command::KvAlloc { .. }
                | Command::KvCommit { .. }
                | Command::KvAbort { .. }
                | Command::KvLease { .. }
                | Command::KvHandoff { .. }
                | Command::KvRelease { .. }
                | Command::KvRecover { .. }
                | Command::KvReleaseOp { .. }
                | Command::KvGoodbye { .. }
                | Command::KvPrefetch { .. }
                | Command::KvStatus { .. }
                | Command::KvAdminNvmeReopen
                | Command::KvNamespaceInfo { .. }
                | Command::KvNamespaceInvalidate { .. }
                | Command::KvReservedVerb { .. }
        )
    }

    /// Decodes a parsed [`Frame`] into a structured [`Command`].
    pub fn from_frame(frame: Frame<'a>) -> Result<Self, RespError> {
        match frame {
            Frame::Array(args) => {
                if args.is_empty() {
                    return Err(RespError::EmptyCommand);
                }

                let cmd_name = match args[0].as_ref() {
                    Frame::BulkString(bytes) | Frame::SimpleString(bytes) => *bytes,
                    _ => return Err(RespError::InvalidTypeMarker { marker: b'?' }),
                };

                // Match command name (case-insensitive ASCII)
                if cmd_name.eq_ignore_ascii_case(b"PING") {
                    let message = if args.len() > 1 {
                        extract_bulk_bytes(&args[1])?
                    } else {
                        None
                    };
                    Ok(Command::Ping { message })
                } else if cmd_name.eq_ignore_ascii_case(b"GET") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "GET".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "GET")?;
                    Ok(Command::Get { key })
                } else if cmd_name.eq_ignore_ascii_case(b"SET") {
                    if args.len() < 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "SET".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "SET")?;
                    let value = extract_required_bytes(&args[2], "SET")?;

                    let mut ttl_ms = None;
                    let mut i = 3;
                    while i < args.len() {
                        if let Ok(opt) = extract_required_bytes(&args[i], "SET") {
                            if opt.eq_ignore_ascii_case(b"EX") && i + 1 < args.len() {
                                if let Ok(sec_bytes) = extract_required_bytes(&args[i + 1], "SET") {
                                    let sec = std::str::from_utf8(sec_bytes)
                                        .unwrap_or("")
                                        .parse::<u64>()
                                        .unwrap_or(0);
                                    if sec > 0 {
                                        ttl_ms = Some(sec.saturating_mul(1000));
                                    }
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"PX") && i + 1 < args.len() {
                                if let Ok(ms_bytes) = extract_required_bytes(&args[i + 1], "SET") {
                                    let ms = std::str::from_utf8(ms_bytes)
                                        .unwrap_or("")
                                        .parse::<u64>()
                                        .unwrap_or(0);
                                    if ms > 0 {
                                        ttl_ms = Some(ms);
                                    }
                                }
                                i += 2;
                                continue;
                            }
                        }
                        i += 1;
                    }

                    Ok(Command::Set { key, value, ttl_ms })
                } else if cmd_name.eq_ignore_ascii_case(b"MGET") {
                    if args.len() < 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "MGET".into(),
                        });
                    }
                    let mut keys = SmallVec::with_capacity(args.len() - 1);
                    for arg in &args[1..] {
                        keys.push(extract_required_bytes(arg, "MGET")?);
                    }
                    Ok(Command::MGet { keys })
                } else if cmd_name.eq_ignore_ascii_case(b"DEL") {
                    if args.len() < 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "DEL".into(),
                        });
                    }
                    let mut keys = SmallVec::with_capacity(args.len() - 1);
                    for arg in &args[1..] {
                        keys.push(extract_required_bytes(arg, "DEL")?);
                    }
                    Ok(Command::Del { keys })
                } else if cmd_name.eq_ignore_ascii_case(b"EXISTS") {
                    if args.len() < 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "EXISTS".into(),
                        });
                    }
                    let mut keys = SmallVec::with_capacity(args.len() - 1);
                    for arg in &args[1..] {
                        keys.push(extract_required_bytes(arg, "EXISTS")?);
                    }
                    Ok(Command::Exists { keys })
                } else if cmd_name.eq_ignore_ascii_case(b"VADD") {
                    if args.len() < 5 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VADD".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VADD")?;
                    let id = extract_required_bytes(&args[2], "VADD")?;
                    let dim_bytes = extract_required_bytes(&args[3], "VADD")?;
                    let dim_str =
                        std::str::from_utf8(dim_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let dim = dim_str
                        .parse::<usize>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    let vector_bytes = extract_required_bytes(&args[4], "VADD")?;

                    let mut payload = None;
                    let mut ttl_sec = None;
                    let mut tag_mask: u64 = 0;
                    let mut parent_key = None;
                    let mut i = 5;
                    while i < args.len() {
                        if let Ok(opt) = extract_required_bytes(&args[i], "VADD") {
                            if opt.eq_ignore_ascii_case(b"PAYLOAD") && i + 1 < args.len() {
                                if let Ok(p) = extract_required_bytes(&args[i + 1], "VADD") {
                                    payload = Some(p);
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"EX") && i + 1 < args.len() {
                                if let Ok(sec_bytes) = extract_required_bytes(&args[i + 1], "VADD")
                                {
                                    let sec = std::str::from_utf8(sec_bytes)
                                        .unwrap_or("")
                                        .parse::<u32>()
                                        .unwrap_or(0);
                                    if sec > 0 {
                                        ttl_sec = Some(sec);
                                    }
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"TAGS") && i + 1 < args.len() {
                                if let Ok(mask_bytes) = extract_required_bytes(&args[i + 1], "VADD")
                                {
                                    tag_mask = std::str::from_utf8(mask_bytes)
                                        .unwrap_or("0")
                                        .parse::<u64>()
                                        .unwrap_or(0);
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"PARENT") && i + 1 < args.len() {
                                if let Ok(pk) = extract_required_bytes(&args[i + 1], "VADD") {
                                    parent_key = Some(pk);
                                }
                                i += 2;
                                continue;
                            }
                        }
                        i += 1;
                    }

                    Ok(Command::VAdd {
                        index,
                        id,
                        dim,
                        vector_bytes,
                        payload,
                        ttl_sec,
                        tag_mask,
                        parent_key,
                    })
                } else if cmd_name.eq_ignore_ascii_case(b"VSEARCH") {
                    if args.len() < 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VSEARCH".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VSEARCH")?;
                    let query_bytes = extract_required_bytes(&args[2], "VSEARCH")?;
                    let mut top_k = 1usize;
                    let mut threshold = 0.0f32;
                    let mut filter_mask: u64 = 0;

                    let mut i = 3;
                    while i < args.len() {
                        if let Ok(opt) = extract_required_bytes(&args[i], "VSEARCH") {
                            if opt.eq_ignore_ascii_case(b"TOPK") && i + 1 < args.len() {
                                if let Ok(topk_bytes) =
                                    extract_required_bytes(&args[i + 1], "VSEARCH")
                                {
                                    top_k = std::str::from_utf8(topk_bytes)
                                        .unwrap_or("")
                                        .parse::<usize>()
                                        .unwrap_or(1)
                                        .max(1);
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"THRESHOLD") && i + 1 < args.len() {
                                if let Ok(th_bytes) =
                                    extract_required_bytes(&args[i + 1], "VSEARCH")
                                {
                                    threshold = std::str::from_utf8(th_bytes)
                                        .unwrap_or("")
                                        .parse::<f32>()
                                        .unwrap_or(0.0);
                                }
                                i += 2;
                                continue;
                            } else if opt.eq_ignore_ascii_case(b"FILTER") && i + 1 < args.len() {
                                if let Ok(mask_bytes) =
                                    extract_required_bytes(&args[i + 1], "VSEARCH")
                                {
                                    filter_mask = std::str::from_utf8(mask_bytes)
                                        .unwrap_or("0")
                                        .parse::<u64>()
                                        .unwrap_or(0);
                                }
                                i += 2;
                                continue;
                            }
                        }
                        i += 1;
                    }

                    Ok(Command::VSearch {
                        index,
                        query_bytes,
                        top_k,
                        threshold,
                        filter_mask,
                    })
                } else if cmd_name.eq_ignore_ascii_case(b"VADD_BATCH") {
                    if args.len() < 5 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VADD_BATCH".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VADD_BATCH")?;
                    let mut items = SmallVec::new();
                    let mut i = 2;
                    while i + 2 < args.len() {
                        let id = extract_required_bytes(&args[i], "VADD_BATCH")?;
                        let vector_bytes = extract_required_bytes(&args[i + 1], "VADD_BATCH")?;
                        let payload_raw = extract_required_bytes(&args[i + 2], "VADD_BATCH")?;
                        let payload = if payload_raw.is_empty()
                            || payload_raw == b"-"
                            || payload_raw == b"nil"
                        {
                            None
                        } else {
                            Some(payload_raw)
                        };
                        i += 3;
                        let mut ttl_sec = None;
                        if i + 1 < args.len()
                            && let Ok(opt) = extract_required_bytes(&args[i], "VADD_BATCH")
                            && opt.eq_ignore_ascii_case(b"EX")
                            && let Ok(ttl_bytes) =
                                extract_required_bytes(&args[i + 1], "VADD_BATCH")
                        {
                            ttl_sec = std::str::from_utf8(ttl_bytes)
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok());
                            i += 2;
                        }
                        items.push(BatchVectorItem {
                            id,
                            vector_bytes,
                            payload,
                            ttl_sec,
                        });
                    }
                    Ok(Command::VAddBatch { index, items })
                } else if cmd_name.eq_ignore_ascii_case(b"VSEARCH_BATCH") {
                    if args.len() < 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VSEARCH_BATCH".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VSEARCH_BATCH")?;
                    let mut queries = SmallVec::new();
                    let mut top_k = 1usize;
                    let mut threshold = 0.0f32;
                    let mut i = 2;
                    while i < args.len() {
                        if let Ok(arg) = extract_required_bytes(&args[i], "VSEARCH_BATCH") {
                            if arg.eq_ignore_ascii_case(b"TOPK") && i + 1 < args.len() {
                                if let Ok(topk_bytes) =
                                    extract_required_bytes(&args[i + 1], "VSEARCH_BATCH")
                                {
                                    top_k = std::str::from_utf8(topk_bytes)
                                        .unwrap_or("")
                                        .parse::<usize>()
                                        .unwrap_or(1)
                                        .max(1);
                                }
                                i += 2;
                                continue;
                            } else if arg.eq_ignore_ascii_case(b"THRESHOLD") && i + 1 < args.len() {
                                if let Ok(th_bytes) =
                                    extract_required_bytes(&args[i + 1], "VSEARCH_BATCH")
                                {
                                    threshold = std::str::from_utf8(th_bytes)
                                        .unwrap_or("")
                                        .parse::<f32>()
                                        .unwrap_or(0.0);
                                }
                                i += 2;
                                continue;
                            } else {
                                queries.push(arg);
                            }
                        }
                        i += 1;
                    }
                    Ok(Command::VSearchBatch {
                        index,
                        queries,
                        top_k,
                        threshold,
                    })
                } else if cmd_name.eq_ignore_ascii_case(b"VDEL") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VDEL".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VDEL")?;
                    let id = extract_required_bytes(&args[2], "VDEL")?;
                    Ok(Command::VDel { index, id })
                } else if cmd_name.eq_ignore_ascii_case(b"VSTATS") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VSTATS".into(),
                        });
                    }
                    let index = extract_required_bytes(&args[1], "VSTATS")?;
                    Ok(Command::VStats { index })
                } else if cmd_name.eq_ignore_ascii_case(b"VINDEX") {
                    if args.len() < 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "VINDEX".into(),
                        });
                    }
                    let sub = extract_required_bytes(&args[1], "VINDEX")?;
                    if sub.eq_ignore_ascii_case(b"CREATE") {
                        if args.len() < 4 {
                            return Err(RespError::WrongArgumentCount {
                                command: "VINDEX CREATE".into(),
                            });
                        }
                        let name = extract_required_bytes(&args[2], "VINDEX CREATE")?;
                        let mut dim = None;
                        let mut m = None;
                        let mut ef_construction = None;
                        let mut ef_search = None;
                        let mut metric = None;
                        let mut quantization = None;
                        let mut i = 3;
                        while i < args.len() {
                            if let Ok(opt) = extract_required_bytes(&args[i], "VINDEX CREATE") {
                                if opt.eq_ignore_ascii_case(b"DIM") && i + 1 < args.len() {
                                    if let Ok(b) =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE")
                                    {
                                        dim = std::str::from_utf8(b)
                                            .ok()
                                            .and_then(|s| s.parse::<usize>().ok());
                                    }
                                    i += 2;
                                } else if opt.eq_ignore_ascii_case(b"M") && i + 1 < args.len() {
                                    if let Ok(b) =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE")
                                    {
                                        m = std::str::from_utf8(b)
                                            .ok()
                                            .and_then(|s| s.parse::<usize>().ok());
                                    }
                                    i += 2;
                                } else if opt.eq_ignore_ascii_case(b"EF_CONSTRUCTION")
                                    && i + 1 < args.len()
                                {
                                    if let Ok(b) =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE")
                                    {
                                        ef_construction = std::str::from_utf8(b)
                                            .ok()
                                            .and_then(|s| s.parse::<usize>().ok());
                                    }
                                    i += 2;
                                } else if opt.eq_ignore_ascii_case(b"EF_SEARCH")
                                    && i + 1 < args.len()
                                {
                                    if let Ok(b) =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE")
                                    {
                                        ef_search = std::str::from_utf8(b)
                                            .ok()
                                            .and_then(|s| s.parse::<usize>().ok());
                                    }
                                    i += 2;
                                } else if opt.eq_ignore_ascii_case(b"METRIC") && i + 1 < args.len()
                                {
                                    metric =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE").ok();
                                    i += 2;
                                } else if (opt.eq_ignore_ascii_case(b"QUANTIZATION")
                                    || opt.eq_ignore_ascii_case(b"QUANT"))
                                    && i + 1 < args.len()
                                {
                                    quantization =
                                        extract_required_bytes(&args[i + 1], "VINDEX CREATE").ok();
                                    i += 2;
                                } else {
                                    i += 1;
                                }
                            } else {
                                i += 1;
                            }
                        }
                        let dim = dim.ok_or_else(|| RespError::WrongArgumentCount {
                            command: "VINDEX CREATE requires DIM <dimension>".into(),
                        })?;
                        Ok(Command::VIndexCreate {
                            name,
                            dim,
                            m,
                            ef_construction,
                            ef_search,
                            metric,
                            quantization,
                        })
                    } else if sub.eq_ignore_ascii_case(b"DROP") {
                        if args.len() != 3 {
                            return Err(RespError::WrongArgumentCount {
                                command: "VINDEX DROP".into(),
                            });
                        }
                        let name = extract_required_bytes(&args[2], "VINDEX DROP")?;
                        Ok(Command::VIndexDrop { name })
                    } else if sub.eq_ignore_ascii_case(b"INFO") {
                        if args.len() != 3 {
                            return Err(RespError::WrongArgumentCount {
                                command: "VINDEX INFO".into(),
                            });
                        }
                        let name = extract_required_bytes(&args[2], "VINDEX INFO")?;
                        Ok(Command::VIndexInfo { name })
                    } else {
                        Ok(Command::Unknown { name: cmd_name })
                    }
                } else if cmd_name.eq_ignore_ascii_case(b"BGREWRITEAOF") {
                    decode_bgrewriteaof(args.len() > 1)
                } else if cmd_name.eq_ignore_ascii_case(b"AUTH") {
                    if args.len() == 2 {
                        let password = extract_required_bytes(&args[1], "AUTH")?;
                        Ok(Command::Auth {
                            username: None,
                            password,
                        })
                    } else if args.len() >= 3 {
                        let username = extract_required_bytes(&args[1], "AUTH")?;
                        let password = extract_required_bytes(&args[2], "AUTH")?;
                        Ok(Command::Auth {
                            username: Some(username),
                            password,
                        })
                    } else {
                        Err(RespError::WrongArgumentCount {
                            command: "AUTH".into(),
                        })
                    }
                } else if cmd_name.eq_ignore_ascii_case(b"EXPIRE") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "EXPIRE".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "EXPIRE")?;
                    let sec_bytes = extract_required_bytes(&args[2], "EXPIRE")?;
                    let sec_str =
                        std::str::from_utf8(sec_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let seconds = sec_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::Expire { key, seconds })
                } else if cmd_name.eq_ignore_ascii_case(b"PEXPIRE") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "PEXPIRE".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "PEXPIRE")?;
                    let ms_bytes = extract_required_bytes(&args[2], "PEXPIRE")?;
                    let ms_str =
                        std::str::from_utf8(ms_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let milliseconds = ms_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::PExpire { key, milliseconds })
                } else if cmd_name.eq_ignore_ascii_case(b"EXPIREAT") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "EXPIREAT".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "EXPIREAT")?;
                    let ts_bytes = extract_required_bytes(&args[2], "EXPIREAT")?;
                    let ts_str =
                        std::str::from_utf8(ts_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let timestamp = ts_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::ExpireAt { key, timestamp })
                } else if cmd_name.eq_ignore_ascii_case(b"PEXPIREAT") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "PEXPIREAT".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "PEXPIREAT")?;
                    let ts_bytes = extract_required_bytes(&args[2], "PEXPIREAT")?;
                    let ts_str =
                        std::str::from_utf8(ts_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let timestamp_ms = ts_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::PExpireAt { key, timestamp_ms })
                } else if cmd_name.eq_ignore_ascii_case(b"TTL") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "TTL".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "TTL")?;
                    Ok(Command::Ttl { key })
                } else if cmd_name.eq_ignore_ascii_case(b"PTTL") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "PTTL".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "PTTL")?;
                    Ok(Command::PTtl { key })
                } else if cmd_name.eq_ignore_ascii_case(b"PERSIST") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "PERSIST".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "PERSIST")?;
                    Ok(Command::Persist { key })
                } else if cmd_name.eq_ignore_ascii_case(b"MSET") {
                    if args.len() < 3 || !(args.len() - 1).is_multiple_of(2) {
                        return Err(RespError::WrongArgumentCount {
                            command: "MSET".into(),
                        });
                    }
                    let pair_count = (args.len() - 1) / 2;
                    let mut pairs = SmallVec::with_capacity(pair_count.min(8));
                    let mut i = 1;
                    while i < args.len() {
                        let k = extract_required_bytes(&args[i], "MSET")?;
                        let v = extract_required_bytes(&args[i + 1], "MSET")?;
                        pairs.push((k, v));
                        i += 2;
                    }
                    Ok(Command::MSet { pairs })
                } else if cmd_name.eq_ignore_ascii_case(b"INCR") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "INCR".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "INCR")?;
                    Ok(Command::Incr { key })
                } else if cmd_name.eq_ignore_ascii_case(b"DECR") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "DECR".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "DECR")?;
                    Ok(Command::Decr { key })
                } else if cmd_name.eq_ignore_ascii_case(b"INCRBY") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "INCRBY".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "INCRBY")?;
                    let delta_bytes = extract_required_bytes(&args[2], "INCRBY")?;
                    let delta_str =
                        std::str::from_utf8(delta_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let delta = delta_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::IncrBy { key, delta })
                } else if cmd_name.eq_ignore_ascii_case(b"DECRBY") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "DECRBY".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "DECRBY")?;
                    let delta_bytes = extract_required_bytes(&args[2], "DECRBY")?;
                    let delta_str =
                        std::str::from_utf8(delta_bytes).map_err(|_| RespError::InvalidInteger)?;
                    let delta = delta_str
                        .parse::<i64>()
                        .map_err(|_| RespError::InvalidInteger)?;
                    Ok(Command::DecrBy { key, delta })
                } else if cmd_name.eq_ignore_ascii_case(b"APPEND") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "APPEND".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "APPEND")?;
                    let value = extract_required_bytes(&args[2], "APPEND")?;
                    Ok(Command::Append { key, value })
                } else if cmd_name.eq_ignore_ascii_case(b"STRLEN") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "STRLEN".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "STRLEN")?;
                    Ok(Command::Strlen { key })
                } else if cmd_name.eq_ignore_ascii_case(b"HELLO") {
                    let mut protover = None;
                    let mut auth = None;
                    let mut setname = None;
                    let mut idx = 1;

                    if let Some(ver) = args
                        .get(idx)
                        .and_then(|f| extract_required_bytes(f, "HELLO").ok())
                        .and_then(|b| std::str::from_utf8(b).ok())
                        .and_then(|s| s.parse::<i64>().ok())
                    {
                        protover = Some(ver);
                        idx += 1;
                    }

                    while idx < args.len() {
                        if let Ok(flag_bytes) = extract_required_bytes(&args[idx], "HELLO") {
                            if flag_bytes.eq_ignore_ascii_case(b"AUTH") {
                                if idx + 2 < args.len() {
                                    let u = extract_required_bytes(&args[idx + 1], "HELLO AUTH")?;
                                    let p = extract_required_bytes(&args[idx + 2], "HELLO AUTH")?;
                                    auth = Some((u, p));
                                    idx += 3;
                                } else {
                                    return Err(RespError::WrongArgumentCount {
                                        command: "HELLO AUTH".into(),
                                    });
                                }
                            } else if flag_bytes.eq_ignore_ascii_case(b"SETNAME") {
                                if idx + 1 < args.len() {
                                    let n =
                                        extract_required_bytes(&args[idx + 1], "HELLO SETNAME")?;
                                    setname = Some(n);
                                    idx += 2;
                                } else {
                                    return Err(RespError::WrongArgumentCount {
                                        command: "HELLO SETNAME".into(),
                                    });
                                }
                            } else {
                                idx += 1;
                            }
                        } else {
                            idx += 1;
                        }
                    }

                    Ok(Command::Hello {
                        protover,
                        auth,
                        setname,
                    })
                } else if cmd_name.eq_ignore_ascii_case(b"CLIENT") {
                    if args.len() < 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "CLIENT".into(),
                        });
                    }
                    let sub = extract_required_bytes(&args[1], "CLIENT")?;
                    if sub.eq_ignore_ascii_case(b"SETNAME") {
                        if args.len() != 3 {
                            return Err(RespError::WrongArgumentCount {
                                command: "CLIENT SETNAME".into(),
                            });
                        }
                        let name = extract_required_bytes(&args[2], "CLIENT SETNAME")?;
                        Ok(Command::Client {
                            subcommand: ClientSubcommand::SetName(name),
                        })
                    } else if sub.eq_ignore_ascii_case(b"GETNAME") {
                        Ok(Command::Client {
                            subcommand: ClientSubcommand::GetName,
                        })
                    } else if sub.eq_ignore_ascii_case(b"ID") {
                        Ok(Command::Client {
                            subcommand: ClientSubcommand::Id,
                        })
                    } else if sub.eq_ignore_ascii_case(b"LIST") {
                        Ok(Command::Client {
                            subcommand: ClientSubcommand::List,
                        })
                    } else {
                        Ok(Command::Client {
                            subcommand: ClientSubcommand::Unrecognized(sub),
                        })
                    }
                } else if cmd_name.eq_ignore_ascii_case(b"INFO") {
                    let section = if args.len() >= 2 {
                        Some(extract_required_bytes(&args[1], "INFO")?)
                    } else {
                        None
                    };
                    Ok(Command::Info { section })
                } else if cmd_name.eq_ignore_ascii_case(b"DBSIZE") {
                    Ok(Command::DBSize)
                } else if cmd_name.eq_ignore_ascii_case(b"TYPE") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "TYPE".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "TYPE")?;
                    Ok(Command::Type { key })
                } else if cmd_name.eq_ignore_ascii_case(b"HSET") {
                    if args.len() < 4 || (args.len() - 2) % 2 != 0 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HSET".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HSET")?;
                    let pair_count = (args.len() - 2) / 2;
                    let mut pairs = SmallVec::with_capacity(pair_count.min(8));
                    for [field_elem, val_elem] in args[2..].as_chunks::<2>().0 {
                        let field = extract_required_bytes(field_elem, "HSET")?;
                        let val = extract_required_bytes(val_elem, "HSET")?;
                        if field.len() > 4096 || val.len() > 4096 {
                            return Err(RespError::FrameTooLarge {
                                size: field.len().max(val.len()),
                            });
                        }
                        pairs.push((field, val));
                    }
                    Ok(Command::HSet { key, pairs })
                } else if cmd_name.eq_ignore_ascii_case(b"HGET") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HGET".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HGET")?;
                    let field = extract_required_bytes(&args[2], "HGET")?;
                    Ok(Command::HGet { key, field })
                } else if cmd_name.eq_ignore_ascii_case(b"HDEL") {
                    if args.len() < 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HDEL".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HDEL")?;
                    let mut fields = SmallVec::with_capacity((args.len() - 2).min(8));
                    for arg in &args[2..] {
                        fields.push(extract_required_bytes(arg, "HDEL")?);
                    }
                    Ok(Command::HDel { key, fields })
                } else if cmd_name.eq_ignore_ascii_case(b"HEXISTS") {
                    if args.len() != 3 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HEXISTS".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HEXISTS")?;
                    let field = extract_required_bytes(&args[2], "HEXISTS")?;
                    Ok(Command::HExists { key, field })
                } else if cmd_name.eq_ignore_ascii_case(b"HLEN") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HLEN".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HLEN")?;
                    Ok(Command::HLen { key })
                } else if cmd_name.eq_ignore_ascii_case(b"HGETALL") {
                    if args.len() != 2 {
                        return Err(RespError::WrongArgumentCount {
                            command: "HGETALL".into(),
                        });
                    }
                    let key = extract_required_bytes(&args[1], "HGETALL")?;
                    Ok(Command::HGetAll { key })
                } else if cmd_name.eq_ignore_ascii_case(b"SCAN") {
                    let mut raw: SmallVec<[&'a [u8]; 8]> = SmallVec::with_capacity(args.len());
                    for arg in &args {
                        raw.push(extract_required_bytes(arg, "SCAN")?);
                    }
                    parse_scan_raw(&raw)
                } else if cmd_name.eq_ignore_ascii_case(b"HSCAN") {
                    let mut raw: SmallVec<[&'a [u8]; 8]> = SmallVec::with_capacity(args.len());
                    for arg in &args {
                        raw.push(extract_required_bytes(arg, "HSCAN")?);
                    }
                    parse_hscan_raw(&raw)
                } else if cmd_name.eq_ignore_ascii_case(b"FLUSHDB") {
                    Ok(Command::FlushDb)
                } else if cmd_name.eq_ignore_ascii_case(b"FLUSHALL") {
                    Ok(Command::FlushAll)
                } else if cmd_name.eq_ignore_ascii_case(b"COMMAND") {
                    Ok(Command::CommandDoc)
                } else if cmd_name.eq_ignore_ascii_case(b"QUIT") {
                    Ok(Command::Quit)
                } else {
                    let mut raw_args: SmallVec<[&'a [u8]; 16]> =
                        SmallVec::with_capacity(args.len());
                    let mut all_bytes = true;
                    for elem in &args {
                        match elem.as_ref() {
                            Frame::BulkString(b) | Frame::SimpleString(b) => raw_args.push(*b),
                            _ => {
                                all_bytes = false;
                                break;
                            }
                        }
                    }
                    if all_bytes && let Some(kv_res) = parse_kv_command_raw(&raw_args) {
                        kv_res
                    } else if !all_bytes && is_kv_unix_only_verb(cmd_name) {
                        Err(RespError::InvalidTypeMarker { marker: b'?' })
                    } else {
                        Ok(Command::Unknown { name: cmd_name })
                    }
                }
            }
            // Inline commands (e.g. raw PING\r\n)
            Frame::SimpleString(s) if s.eq_ignore_ascii_case(b"PING") => {
                Ok(Command::Ping { message: None })
            }
            Frame::SimpleString(s) if s.eq_ignore_ascii_case(b"DBSIZE") => Ok(Command::DBSize),
            Frame::SimpleString(s) if s.eq_ignore_ascii_case(b"FLUSHDB") => Ok(Command::FlushDb),
            Frame::SimpleString(s) if s.eq_ignore_ascii_case(b"FLUSHALL") => Ok(Command::FlushAll),
            Frame::SimpleString(s) if s.eq_ignore_ascii_case(b"KVSTATS") => Ok(Command::KvStats),
            _ => Err(RespError::InvalidTypeMarker { marker: b'?' }),
        }
    }
}

fn extract_bulk_bytes<'a>(frame: &Frame<'a>) -> Result<Option<&'a [u8]>, RespError> {
    match frame {
        Frame::BulkString(bytes) | Frame::SimpleString(bytes) => Ok(Some(*bytes)),
        Frame::Null => Ok(None),
        _ => Err(RespError::InvalidTypeMarker { marker: b'?' }),
    }
}

fn extract_required_bytes<'a>(frame: &Frame<'a>, cmd: &str) -> Result<&'a [u8], RespError> {
    match frame {
        Frame::BulkString(bytes) | Frame::SimpleString(bytes) => Ok(*bytes),
        _ => Err(RespError::WrongArgumentCount {
            command: cmd.into(),
        }),
    }
}

fn parse_scan_raw<'a>(args: &[&'a [u8]]) -> Result<Command<'a>, RespError> {
    if args.len() < 2 {
        return Err(RespError::WrongArgumentCount {
            command: "SCAN".into(),
        });
    }
    let cursor = std::str::from_utf8(args[1])
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(RespError::InvalidCursor)?;

    if !(args.len() - 2).is_multiple_of(2) {
        return Err(RespError::SyntaxError);
    }

    let mut pattern = None;
    let mut count = None;
    let mut type_filter = None;

    let mut i = 2;
    while i < args.len() {
        let opt = args[i];
        let val = args[i + 1];
        if opt.eq_ignore_ascii_case(b"MATCH") {
            if val.len() > 256 {
                return Err(RespError::PatternTooLong);
            }
            pattern = Some(val);
        } else if opt.eq_ignore_ascii_case(b"COUNT") {
            let parsed = std::str::from_utf8(val)
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .ok_or(RespError::SyntaxError)?;
            if parsed <= 0 {
                return Err(RespError::SyntaxError);
            }
            count = Some((parsed as usize).clamp(1, 10_000));
        } else if opt.eq_ignore_ascii_case(b"TYPE") {
            type_filter = Some(val);
        } else {
            return Err(RespError::SyntaxError);
        }
        i += 2;
    }

    Ok(Command::Scan {
        cursor,
        pattern,
        count,
        type_filter,
    })
}

fn parse_hscan_raw<'a>(args: &[&'a [u8]]) -> Result<Command<'a>, RespError> {
    if args.len() < 3 {
        return Err(RespError::WrongArgumentCount {
            command: "HSCAN".into(),
        });
    }
    let key = args[1];
    let cursor = std::str::from_utf8(args[2])
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(RespError::InvalidCursor)?;

    if !(args.len() - 3).is_multiple_of(2) {
        return Err(RespError::SyntaxError);
    }

    let mut pattern = None;
    let mut count = None;

    let mut i = 3;
    while i < args.len() {
        let opt = args[i];
        let val = args[i + 1];
        if opt.eq_ignore_ascii_case(b"MATCH") {
            if val.len() > 256 {
                return Err(RespError::PatternTooLong);
            }
            pattern = Some(val);
        } else if opt.eq_ignore_ascii_case(b"COUNT") {
            let parsed = std::str::from_utf8(val)
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .ok_or(RespError::SyntaxError)?;
            if parsed <= 0 {
                return Err(RespError::SyntaxError);
            }
            count = Some((parsed as usize).clamp(1, 10_000));
        } else {
            return Err(RespError::SyntaxError);
        }
        i += 2;
    }

    Ok(Command::HScan {
        key,
        cursor,
        pattern,
        count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::parse_frame;

    #[test]
    fn parse_ping_command() {
        let (frame, _) = parse_frame(b"*1\r\n$4\r\nPING\r\n").unwrap().unwrap();
        let cmd = Command::from_frame(frame).unwrap();
        assert_eq!(cmd, Command::Ping { message: None });
    }

    #[test]
    fn parse_get_command() {
        let (frame, _) = parse_frame(b"*2\r\n$3\r\nGET\r\n$6\r\nmy_key\r\n")
            .unwrap()
            .unwrap();
        let cmd = Command::from_frame(frame).unwrap();
        assert_eq!(cmd, Command::Get { key: b"my_key" });
    }

    #[test]
    fn parse_set_command_with_ex() {
        let (frame, _) =
            parse_frame(b"*5\r\n$3\r\nSET\r\n$4\r\nuser\r\n$3\r\n100\r\n$2\r\nEX\r\n$2\r\n60\r\n")
                .unwrap()
                .unwrap();
        let cmd = Command::from_frame(frame).unwrap();
        assert_eq!(
            cmd,
            Command::Set {
                key: b"user",
                value: b"100",
                ttl_ms: Some(60_000),
            }
        );
    }

    #[test]
    fn parse_mget_command() {
        let (frame, _) = parse_frame(b"*3\r\n$4\r\nMGET\r\n$2\r\nk1\r\n$2\r\nk2\r\n")
            .unwrap()
            .unwrap();
        let cmd = Command::from_frame(frame).unwrap();
        match cmd {
            Command::MGet { keys } => {
                assert_eq!(keys.len(), 2);
                assert_eq!(keys[0], b"k1");
                assert_eq!(keys[1], b"k2");
            }
            _ => panic!("expected MGet"),
        }
    }

    #[test]
    fn zero_alloc_parse_command_get() {
        let input = b"*2\r\n$3\r\nGET\r\n$6\r\nmy_key\r\n";
        let (cmd, consumed) = parse_command(input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(cmd, Command::Get { key: b"my_key" });
    }

    #[test]
    fn zero_alloc_parse_command_set_ex() {
        let input = b"*5\r\n$3\r\nSET\r\n$4\r\nuser\r\n$3\r\n100\r\n$2\r\nEX\r\n$2\r\n60\r\n";
        let (cmd, consumed) = parse_command(input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(
            cmd,
            Command::Set {
                key: b"user",
                value: b"100",
                ttl_ms: Some(60_000),
            }
        );
    }

    #[test]
    fn zero_alloc_parse_command_partial() {
        let partial = b"*2\r\n$3\r\nGET\r\n$6\r\nmy_";
        assert_eq!(parse_command(partial).unwrap(), None);
    }

    #[test]
    fn parse_vadd_command() {
        // VADD faq doc1 3 <bytes> PAYLOAD "my answer" EX 3600
        let vec_bytes = [0u8; 12];
        let mut input = Vec::new();
        input.extend_from_slice(
            b"*9\r\n$4\r\nVADD\r\n$3\r\nfaq\r\n$4\r\ndoc1\r\n$1\r\n3\r\n$12\r\n",
        );
        input.extend_from_slice(&vec_bytes);
        input.extend_from_slice(
            b"\r\n$7\r\nPAYLOAD\r\n$9\r\nmy answer\r\n$2\r\nEX\r\n$4\r\n3600\r\n",
        );

        let (cmd, consumed) = parse_command(&input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(
            cmd,
            Command::VAdd {
                index: b"faq",
                id: b"doc1",
                dim: 3,
                vector_bytes: &vec_bytes,
                payload: Some(b"my answer"),
                ttl_sec: Some(3600),
                tag_mask: 0,
                parent_key: None,
            }
        );
    }

    #[test]
    fn parse_vadd_command_with_tags_and_parent() {
        // VADD faq doc1 3 <bytes> PAYLOAD "my answer" EX 3600 TAGS 42 PARENT doc:main
        let vec_bytes = [0u8; 12];
        let mut input = Vec::new();
        input.extend_from_slice(
            b"*13\r\n$4\r\nVADD\r\n$3\r\nfaq\r\n$4\r\ndoc1\r\n$1\r\n3\r\n$12\r\n",
        );
        input.extend_from_slice(&vec_bytes);
        input.extend_from_slice(
            b"\r\n$7\r\nPAYLOAD\r\n$9\r\nmy answer\r\n$2\r\nEX\r\n$4\r\n3600\r\n$4\r\nTAGS\r\n$2\r\n42\r\n$6\r\nPARENT\r\n$8\r\ndoc:main\r\n",
        );

        let (cmd, consumed) = parse_command(&input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(
            cmd,
            Command::VAdd {
                index: b"faq",
                id: b"doc1",
                dim: 3,
                vector_bytes: &vec_bytes,
                payload: Some(b"my answer"),
                ttl_sec: Some(3600),
                tag_mask: 42,
                parent_key: Some(b"doc:main"),
            }
        );
    }

    #[test]
    fn parse_vsearch_command_with_filter() {
        // VSEARCH faq <bytes> TOPK 5 THRESHOLD 0.88 FILTER 42
        let vec_bytes = [0u8; 12];
        let mut input = Vec::new();
        input.extend_from_slice(b"*9\r\n$7\r\nVSEARCH\r\n$3\r\nfaq\r\n$12\r\n");
        input.extend_from_slice(&vec_bytes);
        input.extend_from_slice(
            b"\r\n$4\r\nTOPK\r\n$1\r\n5\r\n$9\r\nTHRESHOLD\r\n$4\r\n0.88\r\n$6\r\nFILTER\r\n$2\r\n42\r\n",
        );

        let (cmd, consumed) = parse_command(&input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(
            cmd,
            Command::VSearch {
                index: b"faq",
                query_bytes: &vec_bytes,
                top_k: 5,
                threshold: 0.88,
                filter_mask: 42,
            }
        );
    }

    #[test]
    fn parse_vsearch_command() {
        // VSEARCH faq <bytes> TOPK 5 THRESHOLD 0.88
        let vec_bytes = [0u8; 12];
        let mut input = Vec::new();
        input.extend_from_slice(b"*7\r\n$7\r\nVSEARCH\r\n$3\r\nfaq\r\n$12\r\n");
        input.extend_from_slice(&vec_bytes);
        input.extend_from_slice(b"\r\n$4\r\nTOPK\r\n$1\r\n5\r\n$9\r\nTHRESHOLD\r\n$4\r\n0.88\r\n");

        let (cmd, consumed) = parse_command(&input).unwrap().unwrap();
        assert_eq!(consumed, input.len());
        assert_eq!(
            cmd,
            Command::VSearch {
                index: b"faq",
                query_bytes: &vec_bytes,
                top_k: 5,
                threshold: 0.88,
                filter_mask: 0,
            }
        );
    }

    #[test]
    fn parse_vdel_and_vstats() {
        let (del_cmd, _) = parse_command(b"*3\r\n$4\r\nVDEL\r\n$3\r\nfaq\r\n$4\r\ndoc1\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            del_cmd,
            Command::VDel {
                index: b"faq",
                id: b"doc1"
            }
        );

        let (stats_cmd, _) = parse_command(b"*2\r\n$6\r\nVSTATS\r\n$3\r\nfaq\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(stats_cmd, Command::VStats { index: b"faq" });
    }

    #[test]
    fn parse_expire_and_pexpire_commands() {
        let (exp_cmd, _) = parse_command(b"*3\r\n$6\r\nEXPIRE\r\n$7\r\nsession\r\n$3\r\n300\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            exp_cmd,
            Command::Expire {
                key: b"session",
                seconds: 300
            }
        );

        let (pexp_cmd, _) =
            parse_command(b"*3\r\n$7\r\nPEXPIRE\r\n$7\r\nsession\r\n$5\r\n50000\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(
            pexp_cmd,
            Command::PExpire {
                key: b"session",
                milliseconds: 50000
            }
        );
    }

    #[test]
    fn parse_expireat_and_pexpireat_commands() {
        let (eat_cmd, _) =
            parse_command(b"*3\r\n$8\r\nEXPIREAT\r\n$3\r\nkey\r\n$10\r\n1893456000\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(
            eat_cmd,
            Command::ExpireAt {
                key: b"key",
                timestamp: 1893456000
            }
        );

        let (peat_cmd, _) =
            parse_command(b"*3\r\n$9\r\nPEXPIREAT\r\n$3\r\nkey\r\n$13\r\n1893456000000\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(
            peat_cmd,
            Command::PExpireAt {
                key: b"key",
                timestamp_ms: 1893456000000
            }
        );
    }

    #[test]
    fn parse_ttl_pttl_and_persist_commands() {
        let (ttl_cmd, _) = parse_command(b"*2\r\n$3\r\nTTL\r\n$4\r\nuser\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(ttl_cmd, Command::Ttl { key: b"user" });

        let (pttl_cmd, _) = parse_command(b"*2\r\n$4\r\nPTTL\r\n$4\r\nuser\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(pttl_cmd, Command::PTtl { key: b"user" });

        let (persist_cmd, _) = parse_command(b"*2\r\n$7\r\nPERSIST\r\n$4\r\nuser\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(persist_cmd, Command::Persist { key: b"user" });
    }

    #[test]
    fn parse_mset_command() {
        let (cmd, _) = parse_command(
            b"*7\r\n$4\r\nMSET\r\n$2\r\nk1\r\n$2\r\nv1\r\n$2\r\nk2\r\n$2\r\nv2\r\n$2\r\nk3\r\n$2\r\nv3\r\n",
        )
        .unwrap()
        .unwrap();

        match cmd {
            Command::MSet { pairs } => {
                assert_eq!(pairs.len(), 3);
                assert_eq!(pairs[0], (b"k1".as_slice(), b"v1".as_slice()));
                assert_eq!(pairs[1], (b"k2".as_slice(), b"v2".as_slice()));
                assert_eq!(pairs[2], (b"k3".as_slice(), b"v3".as_slice()));
            }
            _ => panic!("Expected MSet command"),
        }
    }

    #[test]
    fn parse_incr_decr_and_by_commands() {
        let (incr_cmd, _) = parse_command(b"*2\r\n$4\r\nINCR\r\n$3\r\nctr\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(incr_cmd, Command::Incr { key: b"ctr" });

        let (decr_cmd, _) = parse_command(b"*2\r\n$4\r\nDECR\r\n$3\r\nctr\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(decr_cmd, Command::Decr { key: b"ctr" });

        let (incrby_cmd, _) = parse_command(b"*3\r\n$6\r\nINCRBY\r\n$3\r\nctr\r\n$2\r\n10\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            incrby_cmd,
            Command::IncrBy {
                key: b"ctr",
                delta: 10
            }
        );

        let (decrby_cmd, _) = parse_command(b"*3\r\n$6\r\nDECRBY\r\n$3\r\nctr\r\n$1\r\n5\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            decrby_cmd,
            Command::DecrBy {
                key: b"ctr",
                delta: 5
            }
        );
    }

    #[test]
    fn parse_append_and_strlen_commands() {
        let (app_cmd, _) = parse_command(b"*3\r\n$6\r\nAPPEND\r\n$3\r\nmsg\r\n$5\r\nworld\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            app_cmd,
            Command::Append {
                key: b"msg",
                value: b"world"
            }
        );

        let (str_cmd, _) = parse_command(b"*2\r\n$6\r\nSTRLEN\r\n$3\r\nmsg\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(str_cmd, Command::Strlen { key: b"msg" });
    }

    #[test]
    fn parse_hello_client_and_info_commands() {
        let (hello_cmd, _) =
            parse_command(b"*4\r\n$5\r\nHELLO\r\n$1\r\n3\r\n$7\r\nSETNAME\r\n$9\r\nmy-client\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(
            hello_cmd,
            Command::Hello {
                protover: Some(3),
                auth: None,
                setname: Some(b"my-client")
            }
        );

        let (client_set_cmd, _) =
            parse_command(b"*3\r\n$6\r\nCLIENT\r\n$7\r\nSETNAME\r\n$7\r\nworker1\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(
            client_set_cmd,
            Command::Client {
                subcommand: ClientSubcommand::SetName(b"worker1")
            }
        );

        let (client_get_cmd, _) = parse_command(b"*2\r\n$6\r\nCLIENT\r\n$7\r\nGETNAME\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            client_get_cmd,
            Command::Client {
                subcommand: ClientSubcommand::GetName
            }
        );

        let (info_cmd, _) = parse_command(b"*2\r\n$4\r\nINFO\r\n$6\r\nserver\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            info_cmd,
            Command::Info {
                section: Some(b"server")
            }
        );
    }

    #[test]
    fn parse_vadd_batch_and_vsearch_batch() {
        let (batch_add, _) = parse_command(
            b"*8\r\n$10\r\nVADD_BATCH\r\n$4\r\ndocs\r\n$3\r\nid1\r\n$8\r\n\x00\x00\x80?\x00\x00\x00@\r\n$5\r\ntext1\r\n$3\r\nid2\r\n$8\r\n\x00\x00\x00@\x00\x00\x80?\r\n$5\r\ntext2\r\n"
        )
        .unwrap()
        .unwrap();

        match batch_add {
            Command::VAddBatch { index, items } => {
                assert_eq!(index, b"docs");
                assert_eq!(items.len(), 2);
                assert_eq!(items[0].id, b"id1");
                assert_eq!(items[0].payload, Some(b"text1".as_slice()));
                assert_eq!(items[1].id, b"id2");
                assert_eq!(items[1].payload, Some(b"text2".as_slice()));
            }
            _ => panic!("Expected VAddBatch"),
        }

        let (batch_search, _) = parse_command(
            b"*6\r\n$13\r\nVSEARCH_BATCH\r\n$4\r\ndocs\r\n$8\r\n\x00\x00\x80?\x00\x00\x00@\r\n$8\r\n\x00\x00\x00@\x00\x00\x80?\r\n$4\r\nTOPK\r\n$1\r\n5\r\n"
        )
        .unwrap()
        .unwrap();

        match batch_search {
            Command::VSearchBatch {
                index,
                queries,
                top_k,
                threshold,
            } => {
                assert_eq!(index, b"docs");
                assert_eq!(queries.len(), 2);
                assert_eq!(top_k, 5);
                assert_eq!(threshold, 0.0);
            }
            _ => panic!("Expected VSearchBatch"),
        }
    }

    #[test]
    fn test_parse_dbsize_type_flush() {
        // Inline
        assert_eq!(
            parse_command(b"DBSIZE\r\n").unwrap().unwrap().0,
            Command::DBSize
        );
        assert_eq!(
            parse_command(b"TYPE mykey\r\n").unwrap().unwrap().0,
            Command::Type { key: b"mykey" }
        );
        assert_eq!(
            parse_command(b"FLUSHDB\r\n").unwrap().unwrap().0,
            Command::FlushDb
        );
        assert_eq!(
            parse_command(b"FLUSHALL\r\n").unwrap().unwrap().0,
            Command::FlushAll
        );

        // Multi-bulk
        let resp_dbsize = b"*1\r\n$6\r\nDBSIZE\r\n";
        assert_eq!(
            parse_command(resp_dbsize).unwrap().unwrap().0,
            Command::DBSize
        );

        let resp_type = b"*2\r\n$4\r\nTYPE\r\n$5\r\nhello\r\n";
        assert_eq!(
            parse_command(resp_type).unwrap().unwrap().0,
            Command::Type { key: b"hello" }
        );

        let resp_flushdb = b"*1\r\n$7\r\nFLUSHDB\r\n";
        assert_eq!(
            parse_command(resp_flushdb).unwrap().unwrap().0,
            Command::FlushDb
        );

        let resp_flushall = b"*1\r\n$8\r\nFLUSHALL\r\n";
        assert_eq!(
            parse_command(resp_flushall).unwrap().unwrap().0,
            Command::FlushAll
        );
    }

    #[test]
    fn parse_hash_commands() {
        // HSET
        let raw_hset = b"*4\r\n$4\r\nHSET\r\n$7\r\nmy_hash\r\n$5\r\nfield\r\n$5\r\nvalue\r\n";
        let (cmd, _) = parse_command(raw_hset).unwrap().unwrap();
        assert_eq!(
            cmd,
            Command::HSet {
                key: b"my_hash",
                pairs: smallvec::smallvec![(b"field".as_slice(), b"value".as_slice())],
            }
        );

        // HGET
        let raw_hget = b"*3\r\n$4\r\nHGET\r\n$7\r\nmy_hash\r\n$5\r\nfield\r\n";
        let (cmd, _) = parse_command(raw_hget).unwrap().unwrap();
        assert_eq!(
            cmd,
            Command::HGet {
                key: b"my_hash",
                field: b"field",
            }
        );

        // HDEL
        let raw_hdel = b"*4\r\n$4\r\nHDEL\r\n$7\r\nmy_hash\r\n$2\r\nf1\r\n$2\r\nf2\r\n";
        let (cmd, _) = parse_command(raw_hdel).unwrap().unwrap();
        assert_eq!(
            cmd,
            Command::HDel {
                key: b"my_hash",
                fields: smallvec::smallvec![b"f1".as_slice(), b"f2".as_slice()],
            }
        );

        // HEXISTS
        let raw_hexists = b"*3\r\n$7\r\nHEXISTS\r\n$7\r\nmy_hash\r\n$5\r\nfield\r\n";
        let (cmd, _) = parse_command(raw_hexists).unwrap().unwrap();
        assert_eq!(
            cmd,
            Command::HExists {
                key: b"my_hash",
                field: b"field",
            }
        );

        // HLEN
        let raw_hlen = b"*2\r\n$4\r\nHLEN\r\n$7\r\nmy_hash\r\n";
        let (cmd, _) = parse_command(raw_hlen).unwrap().unwrap();
        assert_eq!(cmd, Command::HLen { key: b"my_hash" });

        // HGETALL
        let raw_hgetall = b"*2\r\n$7\r\nHGETALL\r\n$7\r\nmy_hash\r\n";
        let (cmd, _) = parse_command(raw_hgetall).unwrap().unwrap();
        assert_eq!(cmd, Command::HGetAll { key: b"my_hash" });

        // Multi-pair HSET (zero-alloc)
        let raw_hset_multi = b"*6\r\n$4\r\nHSET\r\n$7\r\nmy_hash\r\n$2\r\nf1\r\n$2\r\nv1\r\n$2\r\nf2\r\n$2\r\nv2\r\n";
        let (cmd_multi, _) = parse_command(raw_hset_multi).unwrap().unwrap();
        assert_eq!(
            cmd_multi,
            Command::HSet {
                key: b"my_hash",
                pairs: smallvec::smallvec![
                    (b"f1".as_slice(), b"v1".as_slice()),
                    (b"f2".as_slice(), b"v2".as_slice()),
                ],
            }
        );

        // Multi-pair HSET via Command::from_frame
        let (frame_multi, _) = parse_frame(raw_hset_multi).unwrap().unwrap();
        let cmd_from_frame = Command::from_frame(frame_multi).unwrap();
        assert_eq!(
            cmd_from_frame,
            Command::HSet {
                key: b"my_hash",
                pairs: smallvec::smallvec![
                    (b"f1".as_slice(), b"v1".as_slice()),
                    (b"f2".as_slice(), b"v2".as_slice()),
                ],
            }
        );

        // Malformed HSET (odd argument count) in parse_command
        let malformed = b"*3\r\n$4\r\nHSET\r\n$7\r\nmy_hash\r\n$5\r\nfield\r\n";
        assert!(matches!(
            parse_command(malformed),
            Err(RespError::WrongArgumentCount { .. })
        ));

        // Malformed HSET (odd argument count) in Command::from_frame
        let (malformed_frame, _) = parse_frame(malformed).unwrap().unwrap();
        assert!(matches!(
            Command::from_frame(malformed_frame),
            Err(RespError::WrongArgumentCount { .. })
        ));

        // Too few arguments (< 4) in parse_command
        let too_few = b"*2\r\n$4\r\nHSET\r\n$7\r\nmy_hash\r\n";
        assert!(matches!(
            parse_command(too_few),
            Err(RespError::WrongArgumentCount { .. })
        ));

        // Field or value too large (> 4096 bytes)
        let large_val = vec![b'a'; 4097];
        let mut large_raw =
            b"*4\r\n$4\r\nHSET\r\n$7\r\nmy_hash\r\n$5\r\nfield\r\n$4097\r\n".to_vec();
        large_raw.extend_from_slice(&large_val);
        large_raw.extend_from_slice(b"\r\n");
        assert!(matches!(
            parse_command(&large_raw),
            Err(RespError::FrameTooLarge { .. })
        ));
    }

    #[test]
    fn parse_scan_and_hscan_commands() {
        // Basic SCAN 0
        let raw_scan = b"*2\r\n$4\r\nSCAN\r\n$1\r\n0\r\n";
        let (cmd, _) = parse_command(raw_scan).unwrap().unwrap();
        assert_eq!(
            cmd,
            Command::Scan {
                cursor: 0,
                pattern: None,
                count: None,
                type_filter: None,
            }
        );

        // SCAN with MATCH, COUNT, TYPE in mixed order
        let raw_scan_opts = b"*8\r\n$4\r\nSCAN\r\n$3\r\n256\r\n$4\r\nTYPE\r\n$6\r\nstring\r\n$5\r\nMATCH\r\n$5\r\nuser*\r\n$5\r\nCOUNT\r\n$2\r\n50\r\n";
        let (cmd_opts, _) = parse_command(raw_scan_opts).unwrap().unwrap();
        assert_eq!(
            cmd_opts,
            Command::Scan {
                cursor: 256,
                pattern: Some(b"user*"),
                count: Some(50),
                type_filter: Some(b"string"),
            }
        );
        let (frame_opts, _) = parse_frame(raw_scan_opts).unwrap().unwrap();
        assert_eq!(Command::from_frame(frame_opts).unwrap(), cmd_opts);

        // SCAN COUNT clamping (> 10_000 -> 10_000)
        let raw_clamp = b"*4\r\n$4\r\nSCAN\r\n$1\r\n0\r\n$5\r\nCOUNT\r\n$6\r\n999999\r\n";
        let (cmd_clamp, _) = parse_command(raw_clamp).unwrap().unwrap();
        assert_eq!(
            cmd_clamp,
            Command::Scan {
                cursor: 0,
                pattern: None,
                count: Some(10_000),
                type_filter: None,
            }
        );

        // SCAN invalid cursor
        let bad_cursor = b"*2\r\n$4\r\nSCAN\r\n$3\r\nabc\r\n";
        assert_eq!(parse_command(bad_cursor), Err(RespError::InvalidCursor));

        // SCAN COUNT 0 -> SyntaxError
        let bad_count = b"*4\r\n$4\r\nSCAN\r\n$1\r\n0\r\n$5\r\nCOUNT\r\n$1\r\n0\r\n";
        assert_eq!(parse_command(bad_count), Err(RespError::SyntaxError));

        // SCAN unknown option -> SyntaxError
        let bad_opt = b"*4\r\n$4\r\nSCAN\r\n$1\r\n0\r\n$3\r\nFOO\r\n$3\r\nBAR\r\n";
        assert_eq!(parse_command(bad_opt), Err(RespError::SyntaxError));

        // SCAN trailing option without argument -> SyntaxError
        let trailing_opt = b"*3\r\n$4\r\nSCAN\r\n$1\r\n0\r\n$5\r\nMATCH\r\n";
        assert_eq!(parse_command(trailing_opt), Err(RespError::SyntaxError));

        // SCAN pattern > 256 bytes -> PatternTooLong
        let long_pat = vec![b'a'; 257];
        let mut raw_long_pat = b"*4\r\n$4\r\nSCAN\r\n$1\r\n0\r\n$5\r\nMATCH\r\n$257\r\n".to_vec();
        raw_long_pat.extend_from_slice(&long_pat);
        raw_long_pat.extend_from_slice(b"\r\n");
        assert_eq!(parse_command(&raw_long_pat), Err(RespError::PatternTooLong));

        // HSCAN basic and with options
        let raw_hscan =
            b"*7\r\n$5\r\nHSCAN\r\n$6\r\nmyhash\r\n$1\r\n0\r\n$5\r\nMATCH\r\n$2\r\nf*\r\n$5\r\nCOUNT\r\n$2\r\n20\r\n";
        let (cmd_hscan, _) = parse_command(raw_hscan).unwrap().unwrap();
        assert_eq!(
            cmd_hscan,
            Command::HScan {
                key: b"myhash",
                cursor: 0,
                pattern: Some(b"f*"),
                count: Some(20),
            }
        );
        let (frame_hscan, _) = parse_frame(raw_hscan).unwrap().unwrap();
        assert_eq!(Command::from_frame(frame_hscan).unwrap(), cmd_hscan);

        // HSCAN rejecting TYPE option -> SyntaxError
        let bad_hscan_type =
            b"*5\r\n$5\r\nHSCAN\r\n$6\r\nmyhash\r\n$1\r\n0\r\n$4\r\nTYPE\r\n$4\r\nhash\r\n";
        assert_eq!(parse_command(bad_hscan_type), Err(RespError::SyntaxError));
    }
}
