//! `kachedb-net` — Connection buffer management, RESP protocol decoding, and command execution.

pub mod admin;
pub mod expiry;
pub mod hashes;
pub use hashes::hash_slab_class;
mod journal;
pub use journal::{replay_mset, replayable_command};
pub mod scan;
pub mod strings;
pub mod vectors;

#[cfg(test)]
mod tests;

use std::io::{ErrorKind, Read, Write};
use std::sync::{Arc, LazyLock, RwLock};

use kachedb_core::{HashedTimingWheel, SlabPool};
use kachedb_hash::{MAX_KEY_LEN, ShardedSwissTable};
use kachedb_proto_resp::{
    Command, CommandFrameDecoder, MAX_COMMAND_BYTES, RespError, encode_error, encode_simple_string,
    raw_frame_is_kv_unix_only,
};
use kachedb_vector::VectorIndexRegistry;

use crate::error::NetError;

pub static DEFAULT_VECTORS: LazyLock<VectorIndexRegistry> = LazyLock::new(VectorIndexRegistry::new);

/// Default buffer capacity for incoming connection stream (64 KB).
const READ_BUF_SIZE: usize = 64 * 1024;
/// Initial write buffer capacity.
const WRITE_BUF_SIZE: usize = 64 * 1024;

/// Transport boundary tag distinguishing TCP/TLS connections from kernel-authenticated `AF_UNIX` sockets (`BR1.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransportKind {
    #[default]
    Tcp,
    Unix {
        peer_uid: u32,
        peer_gid: u32,
        peer_pid: u32,
    },
}

/// Client-specific connection metadata (e.g. protocol version, connection name, auth status).
#[derive(Debug, Clone)]
pub struct ClientState {
    pub name: Option<Vec<u8>>,
    pub client_id: u64,
    pub proto_version: u8,
    pub authenticated: bool,
    pub requirepass: Option<Arc<Vec<u8>>>,
    pub transport_kind: TransportKind,
}

impl Default for ClientState {
    fn default() -> Self {
        Self {
            name: None,
            client_id: 1,
            proto_version: 2,
            authenticated: true,
            requirepass: None,
            transport_kind: TransportKind::Tcp,
        }
    }
}

impl ClientState {
    pub fn with_password(password: Option<Arc<Vec<u8>>>) -> Self {
        let authenticated = password.is_none();
        Self {
            name: None,
            client_id: 1,
            proto_version: 2,
            authenticated,
            requirepass: password,
            transport_kind: TransportKind::Tcp,
        }
    }
}

static REQUIREPASS: RwLock<Option<Vec<u8>>> = RwLock::new(None);
static KV_ORCHESTRATOR: RwLock<Option<Arc<kachedb_kv::KvCacheOrchestrator>>> = RwLock::new(None);

/// Sets the server-wide authentication password.
pub fn set_requirepass(password: Option<String>) {
    let mut lock = REQUIREPASS.write().unwrap();
    *lock = password.map(|s| s.into_bytes());
}

/// Returns the server-wide authentication password if configured.
pub fn get_requirepass() -> Option<Vec<u8>> {
    REQUIREPASS.read().unwrap().clone()
}

/// Registers or clears the process-wide [`kachedb_kv::KvCacheOrchestrator`] for read-only
/// TCP/Unix `KVSTATS` and `INFO kvcache` observability (`C-08`, §3.8).
pub fn set_kv_orchestrator(orchestrator: Option<Arc<kachedb_kv::KvCacheOrchestrator>>) {
    match KV_ORCHESTRATOR.write() {
        Ok(mut guard) => *guard = orchestrator,
        Err(poisoned) => *poisoned.into_inner() = orchestrator,
    }
}

/// Returns the registered [`kachedb_kv::KvCacheOrchestrator`], if any.
pub fn get_kv_orchestrator() -> Option<Arc<kachedb_kv::KvCacheOrchestrator>> {
    match KV_ORCHESTRATOR.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

pub(crate) fn format_kvcache_info_section() -> String {
    match get_kv_orchestrator() {
        Some(orch) => orch.info_kvcache_section(),
        None => kachedb_kv::KvCacheMetricsSnapshot::default().format_info_section(),
    }
}

pub(super) fn seconds_from_millis(now_ms: u64) -> u32 {
    u32::try_from(now_ms / 1000).unwrap_or(u32::MAX)
}

/// Connection state machine managing the read buffer, parsing incoming commands,
/// executing them directly against the per-core `SlabPool` and `ShardedSwissTable`,
/// and staging responses in the write buffer.
pub struct Connection {
    /// Inbound TCP byte buffer.
    read_buf: Vec<u8>,
    /// Read cursor offset in `read_buf`.
    read_pos: usize,
    /// Number of valid bytes currently in `read_buf`.
    read_len: usize,
    decoder: CommandFrameDecoder,
    /// Outbound response buffer.
    pub write_buf: Vec<u8>,
    /// Write cursor offset in `write_buf`.
    pub write_pos: usize,
    /// Explicit command time for deterministic callers and tests.
    time_override_ms: Option<u64>,
    /// Client-specific connection state.
    pub client_state: ClientState,
}

impl Connection {
    /// Creates a new connection handler.
    pub fn new() -> Self {
        let server_password = get_requirepass().map(Arc::new);

        Self {
            read_buf: vec![0u8; READ_BUF_SIZE],
            read_pos: 0,
            read_len: 0,
            decoder: CommandFrameDecoder::new(),
            write_buf: Vec::with_capacity(WRITE_BUF_SIZE),
            write_pos: 0,
            time_override_ms: None,
            client_state: ClientState::with_password(server_password),
        }
    }

    /// Sets the command time override using a whole-second clock.
    pub fn set_current_sec(&mut self, now_sec: u32) {
        self.time_override_ms = Some(u64::from(now_sec) * 1000);
    }

    /// Reads one chunk into the bounded input buffer. A zero result means the
    /// transport would block. The caller processes the chunk before reading again.
    pub fn read_from<R: Read>(&mut self, stream: &mut R) -> Result<usize, NetError> {
        self.prepare_input(1)?;
        let end = self.read_buf.len().min(self.read_len + READ_BUF_SIZE);
        let n = loop {
            match stream.read(&mut self.read_buf[self.read_len..end]) {
                Ok(0) => return Err(NetError::ConnectionClosed),
                Ok(n) => break n,
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(0),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.into()),
            }
        };
        self.read_len += n;
        Ok(n)
    }

    fn prepare_input(&mut self, incoming: usize) -> Result<(), NetError> {
        let unread = self.read_len - self.read_pos;
        let needed = unread
            .checked_add(incoming)
            .filter(|&needed| needed <= MAX_COMMAND_BYTES)
            .ok_or(NetError::BufferOverflow)?;
        if incoming > self.read_buf.len() - self.read_len {
            self.read_buf.copy_within(self.read_pos..self.read_len, 0);
            self.read_pos = 0;
            self.read_len = unread;
            if needed > self.read_buf.len() {
                self.read_buf.resize(needed.next_power_of_two(), 0);
            }
        }
        Ok(())
    }

    /// Parses and processes all complete frames in the read buffer.
    ///
    /// Executes decoded commands directly against `table` and `pool`.
    /// Returns `Ok(true)` if connection should stay open, or `Ok(false)` on `QUIT`.
    pub fn process_incoming(
        &mut self,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
    ) -> Result<bool, NetError> {
        self.process_incoming_with_vectors(table, pool, &DEFAULT_VECTORS)
    }

    /// Parses and processes all complete frames with explicit vector index registry and timing wheel.
    #[inline(always)]
    pub fn process_incoming_with_wheel(
        &mut self,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
        vectors: &VectorIndexRegistry,
        mut timing_wheel: Option<&mut HashedTimingWheel>,
    ) -> Result<bool, NetError> {
        loop {
            let slice = &self.read_buf[self.read_pos..self.read_len];
            if slice.is_empty() {
                break;
            }

            let frame = match self.decoder.parse(slice) {
                Err(RespError::FrameTooLarge { size }) if size > MAX_COMMAND_BYTES => {
                    return Err(NetError::BufferOverflow);
                }
                result => result?,
            };
            match frame {
                Some((Ok(cmd), consumed)) => {
                    self.read_pos += consumed;
                    let now_ms = self
                        .time_override_ms
                        .unwrap_or_else(kachedb_core::epoch_millis);
                    let keep_alive = journal::execute(
                        cmd,
                        &slice[..consumed],
                        &mut self.write_buf,
                        table,
                        pool,
                        now_ms,
                        vectors,
                        timing_wheel.as_deref_mut(),
                        &mut self.client_state,
                    )?;
                    if !keep_alive {
                        return Ok(false);
                    }
                }
                Some((Err(cmd_err), consumed)) => {
                    let raw_frame = &slice[..consumed];
                    self.read_pos += consumed;
                    if self.client_state.transport_kind == TransportKind::Tcp
                        && raw_frame_is_kv_unix_only(raw_frame)
                    {
                        encode_error(&mut self.write_buf, "ERR kv_tcp_forbidden");
                    } else {
                        let msg = cmd_err.to_resp_error_msg();
                        encode_error(&mut self.write_buf, &msg);
                    }
                }
                None => break, // incomplete frame, wait for more data
            }
        }

        if self.read_pos == self.read_len {
            self.read_pos = 0;
            self.read_len = 0;
        }

        Ok(true)
    }

    /// Parses and processes all complete frames with explicit vector index registry.
    pub fn process_incoming_with_vectors(
        &mut self,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
        vectors: &VectorIndexRegistry,
    ) -> Result<bool, NetError> {
        self.process_incoming_with_wheel(table, pool, vectors, None)
    }

    /// Executes a single strongly-typed command against local memory structures (unconstrained time).
    #[inline]
    pub fn execute_command(
        cmd: Command<'_>,
        write_buf: &mut Vec<u8>,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
    ) -> Result<bool, NetError> {
        Self::execute_command_full(cmd, write_buf, table, pool, 0, &DEFAULT_VECTORS, None, None)
    }

    /// Executes a command with explicit `now_sec` for deterministic TTL evaluation.
    pub fn execute_command_with_time(
        cmd: Command<'_>,
        write_buf: &mut Vec<u8>,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
        now_sec: u32,
    ) -> Result<bool, NetError> {
        Self::execute_command_full(
            cmd,
            write_buf,
            table,
            pool,
            now_sec,
            &DEFAULT_VECTORS,
            None,
            None,
        )
    }

    /// Executes a command with explicit `now_sec` and `VectorIndexRegistry`.
    pub fn execute_command_with_vectors(
        cmd: Command<'_>,
        write_buf: &mut Vec<u8>,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
        now_sec: u32,
        vectors: &VectorIndexRegistry,
    ) -> Result<bool, NetError> {
        Self::execute_command_full(cmd, write_buf, table, pool, now_sec, vectors, None, None)
    }

    /// Executes a command with full engine context, including active TimingWheel scheduling and client state.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_command_full(
        cmd: Command<'_>,
        write_buf: &mut Vec<u8>,
        table: &ShardedSwissTable,
        pool: &mut impl kachedb_core::pool::SlotAllocator,
        now_sec: u32,
        vectors: &VectorIndexRegistry,
        timing_wheel: Option<&mut HashedTimingWheel>,
        client_state: Option<&mut ClientState>,
    ) -> Result<bool, NetError> {
        Self::execute_command_at_ms(
            cmd,
            write_buf,
            table,
            pool,
            u64::from(now_sec) * 1000,
            vectors,
            timing_wheel,
            client_state,
        )
    }

    /// Executes a command with an absolute millisecond clock.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_command_at_ms(
        cmd: Command<'_>,
        write_buf: &mut Vec<u8>,
        table: &ShardedSwissTable,
        pool: &mut impl kachedb_core::pool::SlotAllocator,
        now_ms: u64,
        vectors: &VectorIndexRegistry,
        timing_wheel: Option<&mut HashedTimingWheel>,
        mut client_state: Option<&mut ClientState>,
    ) -> Result<bool, NetError> {
        let pass_configured = client_state.as_ref().and_then(|cs| cs.requirepass.clone());
        let is_authed = match (&pass_configured, client_state.as_ref()) {
            (Some(_), Some(cs)) => cs.authenticated,
            (Some(_), None) => false,
            (None, _) => true,
        };

        if !is_authed {
            match cmd {
                Command::Auth { password, .. } => {
                    if let Some(ref expected) = pass_configured {
                        if password == expected.as_slice() {
                            if let Some(ref mut cs) = client_state {
                                cs.authenticated = true;
                            }
                            encode_simple_string(write_buf, "OK");
                        } else {
                            encode_error(write_buf, "ERR invalid password");
                        }
                    } else {
                        encode_error(write_buf, "ERR Client sent AUTH, but no password is set");
                    }
                    return Ok(true);
                }
                Command::Quit => {
                    encode_simple_string(write_buf, "OK");
                    return Ok(false);
                }
                _ => {
                    encode_error(write_buf, "NOAUTH Authentication required.");
                    return Ok(true);
                }
            }
        }

        // Reject all shared-memory KV control verbs over TCP immediately (`BR1.3`, `NFR3.1.3`).
        if cmd.is_kv_unix_only() {
            let is_unix = client_state
                .as_ref()
                .is_some_and(|cs| matches!(cs.transport_kind, TransportKind::Unix { .. }));
            if !is_unix {
                encode_error(write_buf, "ERR kv_tcp_forbidden");
                return Ok(true);
            }
            encode_error(write_buf, "ERR kv_disabled");
            return Ok(true);
        }

        if Self::has_oversized_write_key(&cmd) {
            encode_error(
                write_buf,
                "ERR key exceeds the maximum length of 65535 bytes",
            );
            return Ok(true);
        }

        match cmd {
            // Administrative, server, and session commands
            Command::Ping { .. }
            | Command::Hello { .. }
            | Command::Client { .. }
            | Command::Info { .. }
            | Command::KvStats
            | Command::CommandDoc
            | Command::DBSize
            | Command::Type { .. }
            | Command::FlushDb
            | Command::FlushAll
            | Command::BgRewriteAof
            | Command::Quit
            | Command::Unknown { .. } => {
                admin::handle_admin(cmd, write_buf, table, pool, vectors, now_ms, client_state)
            }

            // String commands
            Command::Get { .. }
            | Command::Set { .. }
            | Command::MGet { .. }
            | Command::MSet { .. }
            | Command::Del { .. }
            | Command::Exists { .. }
            | Command::Incr { .. }
            | Command::Decr { .. }
            | Command::IncrBy { .. }
            | Command::DecrBy { .. }
            | Command::Append { .. }
            | Command::Strlen { .. } => {
                strings::handle_strings(cmd, write_buf, table, pool, now_ms, timing_wheel)
            }

            // Expiry and TTL commands
            Command::Expire { .. }
            | Command::PExpire { .. }
            | Command::ExpireAt { .. }
            | Command::PExpireAt { .. }
            | Command::Ttl { .. }
            | Command::PTtl { .. }
            | Command::Persist { .. } => {
                expiry::handle_expiry(cmd, write_buf, table, pool, now_ms, timing_wheel)
            }

            // Redis Hash primitives
            Command::HSet { .. }
            | Command::HGet { .. }
            | Command::HDel { .. }
            | Command::HExists { .. }
            | Command::HLen { .. }
            | Command::HGetAll { .. }
            | Command::HScan { .. } => {
                hashes::handle_hashes(cmd, write_buf, table, pool, now_ms, timing_wheel)
            }

            // Keyspace cursor scanning
            Command::Scan { .. } => scan::handle_scan(cmd, write_buf, table, now_ms),

            // Vector index and similarity search commands
            Command::VAdd { .. }
            | Command::VSearch { .. }
            | Command::VAddBatch { .. }
            | Command::VSearchBatch { .. }
            | Command::VDel { .. }
            | Command::VStats { .. }
            | Command::VIndexCreate { .. }
            | Command::VIndexDrop { .. }
            | Command::VIndexInfo { .. } => {
                vectors::handle_vectors(cmd, write_buf, vectors, seconds_from_millis(now_ms))
            }

            // Re-authentication on already authed connection
            Command::Auth { password, .. } => {
                if let Some(ref expected) = pass_configured {
                    if password == expected.as_slice() {
                        if let Some(ref mut cs) = client_state {
                            cs.authenticated = true;
                        }
                        encode_simple_string(write_buf, "OK");
                    } else {
                        encode_error(write_buf, "ERR invalid password");
                    }
                } else {
                    encode_error(write_buf, "ERR Client sent AUTH, but no password is set");
                }
                Ok(true)
            }

            // KV control verbs are handled above before reaching transport-agnostic dispatch.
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
            | Command::KvReservedVerb { .. } => {
                encode_error(write_buf, "ERR kv_tcp_forbidden");
                Ok(true)
            }
        }
    }

    fn has_oversized_write_key(cmd: &Command<'_>) -> bool {
        match cmd {
            Command::Set { key, .. }
            | Command::Append { key, .. }
            | Command::Incr { key }
            | Command::Decr { key }
            | Command::IncrBy { key, .. }
            | Command::DecrBy { key, .. }
            | Command::Expire { key, .. }
            | Command::PExpire { key, .. }
            | Command::ExpireAt { key, .. }
            | Command::PExpireAt { key, .. }
            | Command::Persist { key }
            | Command::HSet { key, .. }
            | Command::HDel { key, .. } => key.len() > MAX_KEY_LEN,
            Command::MSet { pairs } => pairs.iter().any(|(key, _)| key.len() > MAX_KEY_LEN),
            Command::Del { keys } => keys.iter().any(|key| key.len() > MAX_KEY_LEN),
            _ => false,
        }
    }

    /// Flushes staged responses from `write_buf` out to `stream`.
    pub fn flush_to_stream(&mut self, stream: &mut impl Write) -> Result<usize, NetError> {
        let remaining = &self.write_buf[self.write_pos..];
        if remaining.is_empty() {
            return Ok(0);
        }

        let n = stream.write(remaining)?;
        self.write_pos += n;

        if self.write_pos >= self.write_buf.len() {
            self.write_buf.clear();
            self.write_pos = 0;
        }

        Ok(n)
    }

    /// Returns `true` if there are pending bytes to write.
    #[inline(always)]
    pub fn has_pending_writes(&self) -> bool {
        self.write_pos < self.write_buf.len()
    }

    /// Returns `true` if there are unparsed bytes in the read buffer.
    #[inline(always)]
    pub fn has_unprocessed_input(&self) -> bool {
        self.read_pos < self.read_len
    }

    // ── io_uring-compatible API (Improvement 2) ───────────────────────────────

    /// Copies as much of the received chunk as can fit. The caller processes
    /// complete frames before passing any unconsumed suffix back to this method.
    #[cfg(any(test, target_os = "linux"))]
    pub fn feed_bytes(&mut self, data: &[u8]) -> Result<usize, NetError> {
        let available = MAX_COMMAND_BYTES - (self.read_len - self.read_pos);
        let count = data.len().min(available);
        if count == 0 && !data.is_empty() {
            return Err(NetError::BufferOverflow);
        }
        self.prepare_input(count)?;
        let end = self.read_len + count;
        self.read_buf[self.read_len..end].copy_from_slice(&data[..count]);
        self.read_len = end;
        Ok(count)
    }

    /// Processes all complete RESP frames currently buffered.
    ///
    /// Identical semantics to [`process_incoming`] but takes no `stream`
    /// parameter — designed for the io_uring path where I/O and processing
    /// are decoupled through the completion queue.
    ///
    /// Returns `Ok(true)` = keep connection open, `Ok(false)` = QUIT received.
    #[cfg(target_os = "linux")]
    pub fn process_pending(
        &mut self,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
    ) -> Result<bool, NetError> {
        self.process_incoming(table, pool)
    }

    /// Parses and processes pending frames with the timing wheel for io_uring.
    #[cfg(target_os = "linux")]
    pub fn process_pending_with_wheel(
        &mut self,
        table: &ShardedSwissTable,
        pool: &mut SlabPool,
        timing_wheel: Option<&mut HashedTimingWheel>,
    ) -> Result<bool, NetError> {
        self.process_incoming_with_wheel(table, pool, &DEFAULT_VECTORS, timing_wheel)
    }

    /// Drains the write buffer into `dest` without allocating a new Vec.
    #[cfg(target_os = "linux")]
    pub fn drain_write_buf_into(&mut self, dest: &mut Vec<u8>) {
        dest.clear();
        dest.extend_from_slice(&self.write_buf[self.write_pos..]);
        self.write_buf.clear();
        self.write_pos = 0;
    }

    /// Drains the write buffer and returns its contents as a `Vec<u8>`.
    ///
    /// Called by the io_uring engine after `process_pending()` to collect
    /// response bytes and submit a `Send` SQE to the ring.
    #[cfg(target_os = "linux")]
    pub fn take_write_buf(&mut self) -> Vec<u8> {
        let buf = self.write_buf[self.write_pos..].to_vec();
        self.write_buf.clear();
        self.write_pos = 0;
        buf
    }
}

impl Default for Connection {
    fn default() -> Self {
        Self::new()
    }
}
