//! Dedicated `AF_UNIX` RESP2/RESP3 control-plane listener (`kachedb-kv-ctrl`)
//! with kernel peer authentication (`SO_PEERCRED` / `LOCAL_PEERPID`), OS process-exit
//! monitoring (peer pidfd `POLLIN` on Linux / `wkr_<euid>_<pid>_<session_id>.lock` `flock`
//! on macOS), and 1-second lease TTL quarantine sweeps (`FR1.3`, `FR3.1`, `C-03`).

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use kachedb_kv::{
    AllocSlotReply, CommitGroupSpec, HandoffLeaseReply, HelloReply, KvCacheOrchestrator, KvError,
    LeaseBatchReply, PeerCreds, RecoverReply,
};
use kachedb_proto_resp::{
    Command, CommandFrameDecoder, MAX_COMMAND_BYTES, RespError, encode_array_header,
    encode_bulk_string, encode_error, encode_integer, encode_null, encode_simple_string,
};
use mio::net::{UnixListener, UnixStream};
use mio::{Events, Interest, Poll, Token, Waker};

use crate::error::NetError;

const LISTENER_TOKEN: Token = Token(0);
const COMPLETIONS_TOKEN: Token = Token(1);
const MUTATION_WORKERS: usize = 2;
const MAX_PENDING_NAMESPACE_OPS: usize = 32;
const MAX_UNIX_CONNECTIONS: usize = 1024;
const MAX_PENDING_MUTATIONS: usize = MAX_UNIX_CONNECTIONS;
const READ_CHUNK_SIZE: usize = 64 * 1024;
const EVENTS_CAPACITY: usize = 256;
const MAX_PENDING_REPLY_BYTES: usize = 16 * 1024 * 1024;

/// Per-connection framing state for an authenticated `AF_UNIX` client.
struct UnixConn {
    stream: UnixStream,
    peer: UnixPeer,
    read_buf: Vec<u8>,
    read_pos: usize,
    read_len: usize,
    decoder: CommandFrameDecoder,
    write_buf: Vec<u8>,
    write_pos: usize,
}

struct UnixPeer {
    creds: PeerCreds,
    #[cfg(target_os = "linux")]
    pidfd: Option<OwnedFd>,
}

impl UnixConn {
    fn new(stream: UnixStream, peer: UnixPeer) -> Self {
        Self {
            stream,
            peer,
            read_buf: vec![0u8; READ_CHUNK_SIZE],
            read_pos: 0,
            read_len: 0,
            decoder: CommandFrameDecoder::new(),
            write_buf: Vec::with_capacity(4096),
            write_pos: 0,
        }
    }

    fn prepare_input(&mut self, incoming: usize) -> Result<(), NetError> {
        let unread = self.read_len - self.read_pos;
        let needed = unread
            .checked_add(incoming)
            .filter(|&n| n <= MAX_COMMAND_BYTES)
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

    fn read_chunk(&mut self) -> Result<usize, NetError> {
        self.prepare_input(1)?;
        let end = self.read_buf.len().min(self.read_len + READ_CHUNK_SIZE);
        let n = loop {
            match self.stream.read(&mut self.read_buf[self.read_len..end]) {
                Ok(0) => return Err(NetError::ConnectionClosed),
                Ok(n) => break n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(0),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        };
        self.read_len += n;
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), NetError> {
        while self.write_pos < self.write_buf.len() {
            match self.stream.write(&self.write_buf[self.write_pos..]) {
                Ok(0) => return Ok(()),
                Ok(n) => {
                    self.write_pos += n;
                    if self.write_pos >= self.write_buf.len() {
                        self.write_buf.clear();
                        self.write_pos = 0;
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    fn compact_output(&mut self) {
        if self.write_pos != 0 {
            self.write_buf.copy_within(self.write_pos.., 0);
            self.write_buf
                .truncate(self.write_buf.len() - self.write_pos);
            self.write_pos = 0;
        }
    }
}

#[cfg(target_os = "linux")]
type WorkerMonitor = OwnedFd;

#[cfg(not(target_os = "linux"))]
struct WorkerMonitor {
    file: File,
    lock_path: PathBuf,
}

#[cfg(not(target_os = "linux"))]
impl WorkerMonitor {
    fn unlink_lock_file(&self) {
        if let (Ok(path), Ok(file)) = (self.lock_path.symlink_metadata(), self.file.metadata())
            && path.dev() == file.dev()
            && path.ino() == file.ino()
        {
            let _ = std::fs::remove_file(&self.lock_path);
        }
    }
}

struct Mutation {
    token: Token,
    peer: PeerCreds,
    frame: Vec<u8>,
}

struct PendingMutation {
    session_id: String,
    peer: PeerCreds,
    client_op_id: Option<u64>,
}

type MutationReply = (Token, Vec<u8>);

struct ControlState {
    monitors: HashMap<String, WorkerMonitor>,
    dead_sessions: HashSet<String>,
    pending: HashMap<Token, PendingMutation>,
    mutations: Sender<Mutation>,
    namespace_ops: Sender<Mutation>,
    admin_ops: Sender<Token>,
    admin_pending: Option<Token>,
}

impl ControlState {
    fn queue_admin_reopen(
        &mut self,
        token: Token,
    ) -> Result<(), crossbeam_channel::TrySendError<Token>> {
        if self.admin_pending.is_some() {
            return Err(crossbeam_channel::TrySendError::Full(token));
        }
        self.admin_ops.try_send(token)?;
        self.admin_pending = Some(token);
        Ok(())
    }

    fn finish_request(&mut self, token: Token) {
        if self.admin_pending == Some(token) {
            self.admin_pending = None;
        }
        self.pending.remove(&token);
    }

    fn remove_monitor(&mut self, sid: &str) {
        let monitor = self.monitors.remove(sid);
        #[cfg(not(target_os = "linux"))]
        if let Some(monitor) = &monitor {
            monitor.unlink_lock_file();
        }
        drop(monitor);
    }
}

/// Dedicated `AF_UNIX` KV control-plane server running on its own `mio` event loop.
pub struct KvUnixControlServer {
    #[cfg(not(target_os = "linux"))]
    socket_dir: PathBuf,
    server_euid: u32,
    listener: UnixListener,
    orchestrator: Arc<KvCacheOrchestrator>,
    connection_limit: usize,
    socket_path: SocketPathLease,
}

struct SocketPathLease {
    path: PathBuf,
    inode: Option<(u64, u64)>,
    _lock: File,
}

impl SocketPathLease {
    fn acquire(path: &Path, expected_uid: u32) -> io::Result<Self> {
        let mut lock_path = path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(lock_path)?;
        let meta = lock.metadata()?;
        if !meta.is_file() || meta.uid() != expected_uid {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "invalid KV socket lock file",
            ));
        }
        // SAFETY: The file owns a valid descriptor for the lifetime of the path lease.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            path: path.to_path_buf(),
            inode: None,
            _lock: lock,
        })
    }
}

impl Drop for SocketPathLease {
    fn drop(&mut self) {
        if let Ok(meta) = std::fs::symlink_metadata(&self.path)
            && meta.file_type().is_socket()
            && self.inode == Some((meta.dev(), meta.ino()))
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl KvUnixControlServer {
    /// Creates/verifies `<socket_dir>` (`0700`, `lstat` non-symlink owned by `server_euid`),
    /// removes any stale socket file, binds `socket_path` (`0600`), and returns the ready server.
    pub fn bind(
        socket_path: &Path,
        orchestrator: Arc<KvCacheOrchestrator>,
    ) -> Result<Self, NetError> {
        let socket_dir = socket_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                NetError::Io(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "kv-unix-socket '{}' has no parent directory",
                        socket_path.display()
                    ),
                ))
            })?
            .to_path_buf();

        // SAFETY: `geteuid` has no preconditions and always succeeds.
        let server_euid = unsafe { libc::geteuid() };
        ensure_socket_dir_0700(&socket_dir, server_euid)?;
        let mut path_lease = SocketPathLease::acquire(socket_path, server_euid)?;
        remove_stale_socket_if_present(socket_path)?;

        let std_listener = StdUnixListener::bind(socket_path)?;
        let meta = std::fs::symlink_metadata(socket_path)?;
        path_lease.inode = Some((meta.dev(), meta.ino()));
        set_mode_0600(socket_path)?;
        std_listener.set_nonblocking(true)?;
        let listener = UnixListener::from_std(std_listener);

        log::info!(
            "KV AF_UNIX control plane bound at {} (mode 0600, euid {})",
            socket_path.display(),
            server_euid
        );

        Ok(Self {
            socket_path: path_lease,
            #[cfg(not(target_os = "linux"))]
            socket_dir,
            server_euid,
            listener,
            orchestrator,
            connection_limit: unix_connection_limit(),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path.path
    }

    /// Runs the `kachedb-kv-ctrl` `mio` event loop until `shutdown` becomes `true`.
    pub fn run(mut self, shutdown: Arc<AtomicBool>) -> Result<(), NetError> {
        let mut poll = Poll::new()?;
        let mut events = Events::with_capacity(EVENTS_CAPACITY);
        poll.registry()
            .register(&mut self.listener, LISTENER_TOKEN, Interest::READABLE)?;

        let waker = Arc::new(Waker::new(poll.registry(), COMPLETIONS_TOKEN)?);
        let (mutations, requests) = crossbeam_channel::bounded(MAX_PENDING_MUTATIONS);
        let (namespace_ops, namespace_requests) =
            crossbeam_channel::bounded(MAX_PENDING_NAMESPACE_OPS);
        let (admin_ops, admin_requests) = crossbeam_channel::bounded(1);
        let (replies, completions) = crossbeam_channel::unbounded();
        // A blocking filesystem call in reopen has its own lifetime. The admin thread
        // owns the orchestrator while it runs, but cannot extend the listener's shutdown.
        let admin_replies = replies.clone();
        let admin_waker = Arc::clone(&waker);
        let admin_orchestrator = Arc::clone(&self.orchestrator);
        let admin_shutdown = Arc::clone(&shutdown);
        std::thread::Builder::new()
            .name("kachedb-kv-admin".into())
            .spawn(move || {
                run_admin_reopens(
                    admin_requests,
                    admin_replies,
                    &admin_waker,
                    &admin_orchestrator,
                    &admin_shutdown,
                );
            })?;
        std::thread::scope(|scope| {
            let namespace_replies = replies.clone();
            let namespace_waker = Arc::clone(&waker);
            let namespace_orchestrator = Arc::clone(&self.orchestrator);
            scope.spawn(move || {
                run_mutations(
                    namespace_requests,
                    namespace_replies,
                    &namespace_waker,
                    &namespace_orchestrator,
                );
            });
            for _ in 0..MUTATION_WORKERS {
                let requests = requests.clone();
                let replies = replies.clone();
                let waker = Arc::clone(&waker);
                let orchestrator = Arc::clone(&self.orchestrator);
                scope.spawn(move || run_mutations(requests, replies, &waker, &orchestrator));
            }
            drop(requests);
            drop(replies);
            let state = ControlState {
                monitors: HashMap::new(),
                dead_sessions: HashSet::new(),
                pending: HashMap::new(),
                mutations,
                namespace_ops,
                admin_ops,
                admin_pending: None,
            };
            self.run_listener(&mut poll, &mut events, &shutdown, state, completions)
        })
    }

    fn run_listener(
        &mut self,
        poll: &mut Poll,
        events: &mut Events,
        shutdown: &AtomicBool,
        mut state: ControlState,
        completions: Receiver<MutationReply>,
    ) -> Result<(), NetError> {
        let mut conns: HashMap<Token, UnixConn> = HashMap::new();
        let mut next_token = 2;
        let mut last_ttl_sweep = Instant::now();
        let mut last_liveness_probe = Instant::now();

        while !shutdown.load(Ordering::Relaxed) {
            match poll.poll(events, Some(Duration::from_millis(50))) {
                Ok(_) => {}
                Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(NetError::Io(e)),
            }

            if last_liveness_probe.elapsed() >= Duration::from_millis(150) {
                last_liveness_probe = Instant::now();
                for (sid, monitor) in &state.monitors {
                    if !state.dead_sessions.contains(sid) && worker_exited(monitor) {
                        state.dead_sessions.insert(sid.clone());
                    }
                }
            }

            let mut ready = HashSet::new();
            let mut close = HashSet::new();
            for (token, reply) in completions.try_iter() {
                state.finish_request(token);
                if let Some(conn) = conns.get_mut(&token) {
                    conn.compact_output();
                    if conn.write_buf.len() + reply.len() > MAX_PENDING_REPLY_BYTES {
                        close.insert(token);
                    } else {
                        conn.write_buf.extend_from_slice(&reply);
                        ready.insert(token);
                    }
                }
            }

            // A worker may already have claimed an operation for a dead session. Drain
            // outstanding jobs for THAT dead session (new commands for it are already
            // rejected with `kv_auth_required`) without stalling healthy sessions.
            if !state.dead_sessions.is_empty() {
                let ready_dead: Vec<String> = state
                    .dead_sessions
                    .iter()
                    .filter(|sid| {
                        !state
                            .pending
                            .values()
                            .any(|mutation| mutation.session_id == **sid)
                    })
                    .cloned()
                    .collect();
                for sid in ready_dead {
                    state.dead_sessions.remove(&sid);
                    state.remove_monitor(&sid);
                    let reclaimed = self.orchestrator.reclaim_dead_session(&sid);
                    log::info!("KV worker session {sid} exited, reclaimed {reclaimed} holds");
                }
            }

            // 1-second TTL quarantine sweep is thread-safe and runs independently of
            // unrelated in-flight mutations so healthy `KVABORT`/`KVRELEASE` calls never stall.
            if last_ttl_sweep.elapsed() >= Duration::from_secs(1) {
                last_ttl_sweep = Instant::now();
                let quarantined = self.orchestrator.sweep_expired_leases();
                if quarantined > 0 {
                    log::info!("KV 1s TTL sweep quarantined {quarantined} expired leases");
                }
            }

            for event in events.iter() {
                let token = event.token();
                if token == LISTENER_TOKEN {
                    self.accept_connections(poll, &mut conns, &mut next_token);
                } else if let Some(conn) = conns.get_mut(&token) {
                    if event.is_writable() && conn.flush().is_err() {
                        close.insert(token);
                    }
                    if event.is_readable() {
                        ready.insert(token);
                    }
                }
            }
            for token in ready {
                if close.contains(&token) || state.pending.contains_key(&token) {
                    continue;
                }
                if let Some(conn) = conns.get_mut(&token)
                    && !self.read_commands(token, conn, &mut state)
                {
                    close.insert(token);
                }
            }
            for token in close {
                if let Some(mut conn) = conns.remove(&token) {
                    let _ = poll.registry().deregister(&mut conn.stream);
                }
            }
        }
        Ok(())
    }

    fn accept_connections(
        &mut self,
        poll: &Poll,
        conns: &mut HashMap<Token, UnixConn>,
        next_token: &mut usize,
    ) {
        loop {
            let (mut stream, _) = match self.listener.accept() {
                Ok(accepted) => accepted,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => {
                    log::error!("KV AF_UNIX accept error: {e}");
                    break;
                }
            };
            if conns.len() >= self.connection_limit {
                let _ = stream.write_all(b"-ERR kv_connection_limit\r\n");
                continue;
            }
            let fd = stream.as_raw_fd();
            let peer = match extract_peer_creds(fd) {
                Ok(peer) if peer.uid == self.server_euid && peer.pid > 0 => peer,
                _ => {
                    let _ = stream.write_all(b"-ERR kv_auth_required\r\n");
                    continue;
                }
            };
            #[cfg(target_os = "linux")]
            let peer_pidfd = self
                .orchestrator
                .is_enabled()
                .then(|| open_linux_peer_pidfd(fd, peer.pid).ok())
                .flatten();

            let token = Token(*next_token);
            *next_token += 1;
            if let Err(e) = poll.registry().register(
                &mut stream,
                token,
                Interest::READABLE | Interest::WRITABLE,
            ) {
                log::warn!("KV AF_UNIX register error for pid {}: {e}", peer.pid);
                continue;
            }
            let peer = UnixPeer {
                creds: peer,
                #[cfg(target_os = "linux")]
                pidfd: peer_pidfd,
            };
            conns.insert(token, UnixConn::new(stream, peer));
        }
    }

    fn read_commands(&self, token: Token, conn: &mut UnixConn, state: &mut ControlState) -> bool {
        loop {
            conn.compact_output();
            match self.process_frame(token, conn, state) {
                Ok(Some(consumed)) => {
                    conn.read_pos += consumed;
                    if conn.read_pos == conn.read_len {
                        conn.read_pos = 0;
                        conn.read_len = 0;
                    }
                }
                Ok(None) => {
                    if conn.flush().is_err() {
                        return false;
                    }
                    match conn.read_chunk() {
                        Ok(0) => return true,
                        Ok(_) => continue,
                        Err(_) => return false,
                    }
                }
                Err(()) => {
                    let _ = conn.flush();
                    return false;
                }
            }
            if conn.write_buf.len() > MAX_PENDING_REPLY_BYTES {
                return false;
            }
            if state.pending.contains_key(&token) {
                return conn.flush().is_ok();
            }
        }
    }

    fn process_frame(
        &self,
        token: Token,
        conn: &mut UnixConn,
        state: &mut ControlState,
    ) -> Result<Option<usize>, ()> {
        let input = &conn.read_buf[conn.read_pos..conn.read_len];
        match conn.decoder.parse(input) {
            Ok(Some((Ok(cmd), consumed))) => {
                if self.dispatch(
                    token,
                    &conn.peer,
                    state,
                    cmd,
                    &input[..consumed],
                    &mut conn.write_buf,
                ) {
                    Ok(Some(consumed))
                } else {
                    Err(())
                }
            }
            Ok(Some((Err(err), consumed))) => {
                encode_error(&mut conn.write_buf, &err.to_resp_error_msg());
                Ok(Some(consumed))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                encode_error(&mut conn.write_buf, &err.to_resp_error_msg());
                Err(())
            }
        }
    }

    fn dispatch(
        &self,
        token: Token,
        peer: &UnixPeer,
        state: &mut ControlState,
        cmd: Command<'_>,
        frame: &[u8],
        write_buf: &mut Vec<u8>,
    ) -> bool {
        let sid = command_session(&cmd);
        if let Some(sid) = sid
            && self.orchestrator.is_enabled()
        {
            #[cfg(target_os = "linux")]
            let peer_alive = peer.pidfd.as_ref().is_some_and(|fd| !worker_exited(fd));
            #[cfg(not(target_os = "linux"))]
            let peer_alive = true;
            #[cfg(target_os = "linux")]
            if state.monitors.get(sid).is_some_and(worker_exited) {
                state.dead_sessions.insert(sid.to_string());
            }
            if !peer_alive
                || state.dead_sessions.contains(sid)
                || !matches!(cmd, Command::KvHello { .. }) && !state.monitors.contains_key(sid)
            {
                encode_error(write_buf, &KvError::AuthRequired.to_resp_error());
                return true;
            }
        }
        match cmd {
            Command::KvHello {
                proto_ver,
                session_id,
                namespace,
            } => {
                let (Ok(sid), Ok(ns)) = (
                    std::str::from_utf8(session_id),
                    std::str::from_utf8(namespace),
                ) else {
                    encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                    return true;
                };
                let result = self.hello(
                    peer.creds,
                    #[cfg(target_os = "linux")]
                    peer.pidfd.as_ref(),
                    state,
                    proto_ver,
                    sid,
                    ns,
                );
                match result {
                    Ok(reply) => encode_kvhello_reply(write_buf, &reply),
                    Err(err) => encode_error(write_buf, &err.to_resp_error()),
                }
                true
            }
            Command::KvGoodbye { .. } => {
                let Some(sid) = sid else {
                    encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                    return true;
                };
                let result = if state
                    .pending
                    .values()
                    .any(|mutation| mutation.session_id == sid)
                {
                    Ok(false)
                } else {
                    self.orchestrator.kv_goodbye(peer.creds, sid)
                };
                match result {
                    Ok(retired) => {
                        if retired {
                            state.remove_monitor(sid);
                        }
                        encode_integer(write_buf, i64::from(retired));
                    }
                    Err(err) => encode_error(write_buf, &err.to_resp_error()),
                }
                true
            }
            Command::KvRecover { client_op_id, .. } => {
                let Some(sid) = sid else {
                    encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                    return true;
                };
                // A worker may not have claimed this ID yet. Keep it recoverable
                // from admission until the listener receives its completion.
                let queued = state.pending.values().any(|mutation| {
                    mutation.session_id == sid
                        && mutation.peer.pid == peer.creds.pid
                        && mutation.peer.uid == peer.creds.uid
                        && mutation.client_op_id == Some(client_op_id)
                });
                match self.orchestrator.kv_recover_with_queued_op(
                    peer.creds,
                    sid,
                    client_op_id,
                    queued,
                ) {
                    Ok(reply) => encode_kvrecover_reply(write_buf, &reply),
                    Err(err) => encode_error(write_buf, &err.to_resp_error()),
                }
                true
            }
            Command::KvAdminNvmeReopen if self.orchestrator.is_enabled() => {
                match state.queue_admin_reopen(token) {
                    Ok(()) => {
                        state.pending.insert(
                            token,
                            PendingMutation {
                                session_id: String::new(),
                                peer: peer.creds,
                                client_op_id: None,
                            },
                        );
                        true
                    }
                    Err(crossbeam_channel::TrySendError::Full(_)) => {
                        encode_error(write_buf, &KvError::NvmeReopenInProgress.to_resp_error());
                        true
                    }
                    Err(crossbeam_channel::TrySendError::Disconnected(_)) => false,
                }
            }
            Command::KvAlloc { .. }
            | Command::KvCommit { .. }
            | Command::KvAbort { .. }
            | Command::KvLease { .. }
            | Command::KvHandoff { .. }
            | Command::KvRelease { .. }
            | Command::KvPrefetch { .. }
            | Command::KvNamespaceInfo { .. }
            | Command::KvNamespaceInvalidate { .. }
                if self.orchestrator.is_enabled() =>
            {
                let is_namespace_admin = matches!(
                    cmd,
                    Command::KvNamespaceInfo { .. } | Command::KvNamespaceInvalidate { .. }
                );
                let sid = match sid {
                    Some(sid) => sid,
                    None if is_namespace_admin => "",
                    None => {
                        encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                        return true;
                    }
                };
                if !is_namespace_admin && state.pending.len() >= MAX_PENDING_MUTATIONS {
                    encode_error(write_buf, &KvError::OpInProgress.to_resp_error());
                    return true;
                }
                let queue = if is_namespace_admin {
                    &state.namespace_ops
                } else {
                    &state.mutations
                };
                let request = Mutation {
                    token,
                    peer: peer.creds,
                    frame: frame.to_vec(),
                };
                if let Err(err) = queue.try_send(request) {
                    if let Command::KvNamespaceInvalidate {
                        namespace,
                        request_id,
                        ..
                    } = cmd
                    {
                        kachedb_kv::audit_namespace_invalidation_rejection(
                            peer.creds,
                            namespace,
                            request_id,
                            KvError::OpInProgress,
                        );
                    }
                    if matches!(err, crossbeam_channel::TrySendError::Full(_)) {
                        encode_error(write_buf, &KvError::OpInProgress.to_resp_error());
                        return true;
                    }
                    return false;
                }
                let client_op_id = match cmd {
                    Command::KvAlloc { client_op_id, .. }
                    | Command::KvCommit { client_op_id, .. }
                    | Command::KvLease { client_op_id, .. }
                    | Command::KvHandoff { client_op_id, .. } => Some(client_op_id),
                    _ => None,
                };
                state.pending.insert(
                    token,
                    PendingMutation {
                        session_id: sid.to_string(),
                        peer: peer.creds,
                        client_op_id,
                    },
                );
                true
            }
            _ => dispatch_unix_command(cmd, peer.creds, &self.orchestrator, write_buf),
        }
    }

    fn hello(
        &self,
        peer: PeerCreds,
        #[cfg(target_os = "linux")] peer_pidfd: Option<&OwnedFd>,
        state: &mut ControlState,
        proto_ver: u8,
        sid: &str,
        ns: &str,
    ) -> Result<HelloReply, KvError> {
        if proto_ver != 1 {
            return Err(KvError::InvalidKey);
        }
        kachedb_kv::validate_kv_session_id(sid)?;
        kachedb_kv::validate_kv_namespace(ns)?;
        let mut monitor = None;
        if self.orchestrator.is_enabled() {
            if let Some(existing) = state.monitors.get(sid) {
                if worker_exited(existing) {
                    state.dead_sessions.insert(sid.to_string());
                    return Err(KvError::AuthRequired);
                }
            } else {
                #[cfg(target_os = "linux")]
                let new_monitor = peer_pidfd.ok_or(KvError::AuthRequired)?.try_clone();
                #[cfg(not(target_os = "linux"))]
                let new_monitor =
                    verify_macos_worker_lock(&self.socket_dir, self.server_euid, peer, sid);
                monitor = Some(new_monitor.map_err(|_| KvError::AuthRequired)?);
            }
        }
        let reply = self.orchestrator.kv_hello(peer, proto_ver, sid, ns)?;
        if let Some(monitor) = monitor {
            state.monitors.insert(sid.to_string(), monitor);
        }
        Ok(reply)
    }
}

fn command_session<'a>(cmd: &Command<'a>) -> Option<&'a str> {
    let sid = match cmd {
        Command::KvHello { session_id, .. }
        | Command::KvAlloc { session_id, .. }
        | Command::KvCommit { session_id, .. }
        | Command::KvAbort { session_id, .. }
        | Command::KvLease { session_id, .. }
        | Command::KvHandoff {
            to_worker_session_id: session_id,
            ..
        }
        | Command::KvRelease { session_id, .. }
        | Command::KvRecover { session_id, .. }
        | Command::KvReleaseOp { session_id, .. }
        | Command::KvPrefetch { session_id, .. }
        | Command::KvGoodbye { session_id } => session_id,
        _ => return None,
    };
    std::str::from_utf8(sid).ok()
}

fn run_mutations(
    requests: Receiver<Mutation>,
    replies: Sender<MutationReply>,
    waker: &Waker,
    orchestrator: &KvCacheOrchestrator,
) {
    let mut decoder = CommandFrameDecoder::new();
    for request in requests {
        let mut reply = Vec::new();
        match decoder.parse(&request.frame) {
            Ok(Some((Ok(cmd), _))) => {
                dispatch_unix_command(cmd, request.peer, orchestrator, &mut reply);
            }
            _ => encode_error(&mut reply, &KvError::InvalidKey.to_resp_error()),
        }
        if replies.send((request.token, reply)).is_err() {
            break;
        }
        let _ = waker.wake();
    }
}

fn run_admin_reopens(
    requests: Receiver<Token>,
    replies: Sender<MutationReply>,
    waker: &Waker,
    orchestrator: &KvCacheOrchestrator,
    shutdown: &AtomicBool,
) {
    for token in requests {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let mut reply = Vec::new();
        match orchestrator.kv_admin_nvme_reopen() {
            Ok(_new_gen) => encode_simple_string(&mut reply, "OK"),
            Err(err) => encode_error(&mut reply, &err.to_resp_error()),
        }
        if replies.send((token, reply)).is_err() {
            break;
        }
        let _ = waker.wake();
    }
}

fn dispatch_unix_command(
    cmd: Command<'_>,
    peer: PeerCreds,
    orchestrator: &KvCacheOrchestrator,
    write_buf: &mut Vec<u8>,
) -> bool {
    match cmd {
        Command::Ping { message } => {
            match message {
                Some(m) => encode_bulk_string(write_buf, m),
                None => encode_simple_string(write_buf, "PONG"),
            }
            true
        }
        Command::Quit => {
            encode_simple_string(write_buf, "OK");
            false
        }
        Command::KvAlloc {
            session_id,
            client_op_id,
            namespace,
            size_class,
            count,
        } => {
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_alloc(peer, sid, client_op_id, ns, size_class, count) {
                Ok(slots) => encode_kvalloc_reply(write_buf, &slots),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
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
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            let specs: Vec<CommitGroupSpec> = groups
                .into_iter()
                .map(|g| CommitGroupSpec {
                    write_lease_id: g.write_lease_id,
                    layer_group_id: g.layer_group_id,
                    payload_bytes: g.payload_bytes,
                    crc32: g.crc32,
                })
                .collect();
            match orchestrator.kv_commit(
                peer,
                sid,
                client_op_id,
                ns,
                key_version,
                logical_key_digest,
                expected_groups,
                manifest_meta_bytes,
                &specs,
            ) {
                Ok(mgen) => {
                    encode_array_header(write_buf, 1);
                    let s = mgen.to_string();
                    encode_bulk_string(write_buf, s.as_bytes());
                }
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvAbort {
            session_id,
            namespace,
            quiesced,
            write_lease_ids,
        } => {
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_abort(peer, sid, ns, quiesced, &write_lease_ids) {
                Ok(n) => encode_integer(write_buf, n as i64),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvLease {
            session_id,
            client_op_id,
            namespace,
            key_version,
            expected_prev_digest,
            expected_start_pos,
            logical_key_digests,
        } => {
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_lease(
                peer,
                sid,
                client_op_id,
                ns,
                key_version,
                expected_prev_digest,
                expected_start_pos,
                &logical_key_digests,
            ) {
                Ok(batch) => encode_kvlease_reply(write_buf, &batch),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvHandoff {
            to_worker_session_id,
            client_op_id,
            namespace,
            from_session_id,
            read_lease_ids,
        } => {
            let (Ok(to_sid), Ok(ns), Ok(from_sid)) = (
                std::str::from_utf8(to_worker_session_id),
                std::str::from_utf8(namespace),
                std::str::from_utf8(from_session_id),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_handoff(peer, to_sid, client_op_id, ns, from_sid, &read_lease_ids)
            {
                Ok(items) => encode_kvhandoff_reply(write_buf, &items),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvRelease {
            session_id,
            namespace,
            read_lease_ids,
        } => {
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_release(peer, sid, ns, &read_lease_ids) {
                Ok(n) => encode_integer(write_buf, n as i64),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvReleaseOp {
            session_id,
            client_op_id,
            quiesced,
        } => {
            let Ok(sid) = std::str::from_utf8(session_id) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_release_op(peer, sid, client_op_id, quiesced) {
                Ok(n) => encode_integer(write_buf, n as i64),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvPrefetch {
            session_id,
            namespace,
            logical_key_digests,
        } => {
            let (Ok(sid), Ok(ns)) = (
                std::str::from_utf8(session_id),
                std::str::from_utf8(namespace),
            ) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_prefetch(peer, sid, ns, &logical_key_digests) {
                Ok(pf) => {
                    encode_array_header(write_buf, 5);
                    encode_integer(write_buf, pf.queued as i64);
                    encode_integer(write_buf, pf.already_ram as i64);
                    encode_integer(write_buf, pf.deduped as i64);
                    encode_integer(write_buf, pf.missing as i64);
                    encode_integer(write_buf, pf.rejected as i64);
                }
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvStatus {
            namespace,
            logical_key_digests,
        } => {
            let Ok(ns) = std::str::from_utf8(namespace) else {
                encode_error(write_buf, &KvError::InvalidKey.to_resp_error());
                return true;
            };
            match orchestrator.kv_status(ns, &logical_key_digests) {
                Ok(statuses) => {
                    encode_array_header(write_buf, statuses.len());
                    for st in statuses {
                        encode_bulk_string(write_buf, st.as_str().as_bytes());
                    }
                }
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvStats => {
            let text = orchestrator.info_kvcache_section();
            encode_bulk_string(write_buf, text.as_bytes());
            true
        }
        Command::Info { section } => {
            if section.is_some_and(|s| s.eq_ignore_ascii_case(b"server")) {
                let pkg_ver = env!("CARGO_PKG_VERSION");
                let text = format!("# Server\r\nkachedb_version:{pkg_ver}\r\n");
                encode_bulk_string(write_buf, text.as_bytes());
            } else {
                let text = orchestrator.info_kvcache_section();
                encode_bulk_string(write_buf, text.as_bytes());
            }
            true
        }
        Command::KvNamespaceInfo { namespace } => {
            let result = std::str::from_utf8(namespace)
                .map_err(|_| KvError::InvalidKey)
                .and_then(|ns| orchestrator.kv_namespace_info(ns));
            match result {
                Ok(info) => {
                    encode_array_header(write_buf, 5);
                    encode_u64_bulk(write_buf, info.boot_epoch_id);
                    encode_bulk_string(write_buf, info.boot_token.as_bytes());
                    encode_u64_bulk(write_buf, info.generation);
                    encode_u64_bulk(write_buf, info.manifest_count as u64);
                    encode_u64_bulk(write_buf, info.logical_payload_bytes);
                }
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvNamespaceInvalidate {
            namespace,
            boot_token,
            expected_generation,
            request_id,
        } => {
            let as_str = |bytes| std::str::from_utf8(bytes).map_err(|_| KvError::InvalidKey);
            let result = match (as_str(namespace), as_str(boot_token), as_str(request_id)) {
                (Ok(namespace), Ok(boot_token), Ok(request_id)) => orchestrator
                    .kv_namespace_invalidate(
                        peer,
                        namespace,
                        boot_token,
                        expected_generation,
                        request_id,
                    ),
                _ => {
                    kachedb_kv::audit_namespace_invalidation_rejection(
                        peer,
                        namespace,
                        request_id,
                        KvError::InvalidKey,
                    );
                    Err(KvError::InvalidKey)
                }
            };
            match result {
                Ok(reply) => {
                    encode_array_header(write_buf, 4);
                    encode_u64_bulk(write_buf, reply.boot_epoch_id);
                    encode_u64_bulk(write_buf, reply.previous_generation);
                    encode_u64_bulk(write_buf, reply.new_generation);
                    encode_bulk_string(write_buf, request_id);
                }
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvAdminNvmeReopen => {
            match orchestrator.kv_admin_nvme_reopen() {
                Ok(_new_gen) => encode_simple_string(write_buf, "OK"),
                Err(err) => encode_error(write_buf, &err.to_resp_error()),
            }
            true
        }
        Command::KvReservedVerb { verb } | Command::Unknown { name: verb } => {
            let name = std::str::from_utf8(verb).unwrap_or("unknown");
            encode_error(write_buf, &format!("ERR unknown command '{name}'"));
            true
        }
        _ => {
            encode_error(
                write_buf,
                &RespError::KvProtocolError("kv_invalid_key".into()).to_resp_error_msg(),
            );
            true
        }
    }
}

// ─── Wire Reply Encoders (Exact C-03 Schema) ──────────────────────────────────

fn encode_u64_bulk(buf: &mut Vec<u8>, v: u64) {
    let s = v.to_string();
    encode_bulk_string(buf, s.as_bytes());
}

fn encode_kvhello_reply(buf: &mut Vec<u8>, reply: &HelloReply) {
    encode_array_header(buf, 5);
    encode_integer(buf, i64::from(reply.proto_ver));
    encode_u64_bulk(buf, reply.boot_epoch_id);
    encode_bulk_string(buf, reply.kv_mode.as_bytes());
    encode_integer(buf, reply.lease_ttl_ms as i64);
    encode_array_header(buf, reply.arenas.len());
    for a in &reply.arenas {
        encode_array_header(buf, 9);
        encode_integer(buf, i64::from(a.arena_id));
        encode_integer(buf, i64::from(a.size_class.as_u8()));
        encode_bulk_string(buf, a.shm_path.as_os_str().as_bytes());
        encode_integer(buf, a.total_arena_bytes as i64);
        encode_integer(buf, a.slots_base_offset as i64);
        encode_integer(buf, a.slot_stride as i64);
        encode_integer(buf, i64::from(a.slot_count));
        encode_integer(buf, i64::from(a.header_bytes));
        encode_integer(buf, a.payload_offset as i64);
    }
}

fn encode_kvalloc_reply(buf: &mut Vec<u8>, slots: &[AllocSlotReply]) {
    encode_array_header(buf, slots.len());
    for s in slots {
        encode_array_header(buf, 6);
        encode_u64_bulk(buf, s.boot_epoch_id);
        encode_integer(buf, i64::from(s.arena_id));
        encode_integer(buf, i64::from(s.slot_idx));
        encode_u64_bulk(buf, s.generation);
        encode_u64_bulk(buf, s.lease_id);
        encode_integer(buf, s.lease_ttl_ms as i64);
    }
}

fn encode_kvlease_reply(buf: &mut Vec<u8>, batch: &LeaseBatchReply) {
    encode_array_header(buf, 2);
    encode_integer(buf, batch.contiguous_ready_blocks as i64);
    encode_array_header(buf, batch.blocks.len());
    for blk in &batch.blocks {
        encode_array_header(buf, 4);
        encode_integer(buf, blk.logical_idx as i64);
        encode_u64_bulk(buf, blk.manifest_gen);
        encode_integer(buf, blk.lease_ttl_ms as i64);
        encode_array_header(buf, blk.groups.len());
        for g in &blk.groups {
            encode_array_header(buf, 7);
            encode_u64_bulk(buf, g.read_lease_id);
            encode_integer(buf, i64::from(g.arena_id));
            encode_integer(buf, i64::from(g.slot_idx));
            encode_u64_bulk(buf, g.generation);
            encode_integer(buf, i64::from(g.layer_group_id));
            encode_integer(buf, i64::from(g.payload_bytes));
            encode_integer(buf, i64::from(g.crc32));
        }
    }
}

fn encode_kvhandoff_reply(buf: &mut Vec<u8>, items: &[HandoffLeaseReply]) {
    encode_array_header(buf, items.len());
    for it in items {
        encode_array_header(buf, 8);
        encode_u64_bulk(buf, it.read_lease_id);
        encode_integer(buf, i64::from(it.arena_id));
        encode_integer(buf, i64::from(it.slot_idx));
        encode_u64_bulk(buf, it.generation);
        encode_integer(buf, i64::from(it.layer_group_id));
        encode_integer(buf, i64::from(it.payload_bytes));
        encode_integer(buf, i64::from(it.crc32));
        encode_integer(buf, it.remaining_ttl_ms as i64);
    }
}

fn encode_kvrecover_reply(buf: &mut Vec<u8>, reply: &RecoverReply) {
    encode_array_header(buf, 2);
    match reply {
        RecoverReply::Active(slots) => {
            encode_bulk_string(buf, b"active");
            encode_kvalloc_reply(buf, slots);
        }
        RecoverReply::Committed(mgen) => {
            encode_bulk_string(buf, b"committed");
            encode_array_header(buf, 1);
            encode_u64_bulk(buf, *mgen);
        }
        RecoverReply::InProgress => {
            encode_bulk_string(buf, b"in_progress");
            encode_null(buf);
        }
        RecoverReply::HandedOff => {
            encode_bulk_string(buf, b"handed_off");
            encode_null(buf);
        }
        RecoverReply::Expired => {
            encode_bulk_string(buf, b"expired");
            encode_null(buf);
        }
    }
}

// ─── Kernel Peer Credentials & OS Process Liveness ────────────────────────────

#[cfg(target_os = "linux")]
fn extract_peer_creds(fd: RawFd) -> io::Result<PeerCreds> {
    // SAFETY: `libc::ucred` is a plain C struct where an all-zero bit pattern is valid prior to `getsockopt`.
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `fd` is an accepted AF_UNIX stream socket; `cred` is writable and sized accurately.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    if cred.pid <= 0 {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "invalid peer pid from SO_PEERCRED",
        ));
    }
    Ok(PeerCreds {
        uid: cred.uid,
        gid: cred.gid,
        pid: cred.pid as u32,
    })
}

#[cfg(target_os = "macos")]
fn extract_peer_creds(fd: RawFd) -> io::Result<PeerCreds> {
    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    // SAFETY: `fd` is an accepted AF_UNIX stream socket; `uid` and `gid` are writable out-params.
    if unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let mut pid: libc::pid_t = 0;
    let mut len = std::mem::size_of::<libc::pid_t>() as libc::socklen_t;
    // SAFETY: `LOCAL_PEERPID` on macOS returns the kernel-verified peer PID as `pid_t`.
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_LOCAL,
            libc::LOCAL_PEERPID,
            (&mut pid as *mut libc::pid_t).cast(),
            &mut len,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    if pid <= 0 {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "invalid peer pid from LOCAL_PEERPID",
        ));
    }
    Ok(PeerCreds {
        uid,
        gid,
        pid: pid as u32,
    })
}

#[cfg(target_os = "linux")]
fn open_linux_peer_pidfd(socket_fd: RawFd, peer_pid: u32) -> io::Result<OwnedFd> {
    let mut fd: libc::c_int = -1;
    let mut len = std::mem::size_of_val(&fd) as libc::socklen_t;
    // SAFETY: getsockopt writes an owned peer pidfd into a correctly sized output buffer.
    let rc = unsafe {
        libc::getsockopt(
            socket_fd,
            libc::SOL_SOCKET,
            libc::SO_PEERPIDFD,
            (&mut fd as *mut libc::c_int).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::ENOPROTOOPT) {
            return Err(err);
        }
        // Older kernels only support opening a pidfd by PID. Capture it once at
        // accept and never share it with a later connection based on its PID.
        // SAFETY: pidfd_open accepts a PID and zero flags.
        let opened = unsafe { libc::syscall(libc::SYS_pidfd_open, peer_pid, 0u32) };
        if opened < 0 {
            return Err(io::Error::last_os_error());
        }
        fd = opened as RawFd;
    }
    // SAFETY: the successful syscall returned a new, owned descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn worker_exited(pidfd: &WorkerMonitor) -> bool {
    let mut pfd = libc::pollfd {
        fd: pidfd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: pfd is a writable array of one pollfd. A zero timeout is nonblocking.
    unsafe { libc::poll(&mut pfd, 1, 0) };
    pfd.revents & (libc::POLLIN | libc::POLLHUP) != 0
}

#[cfg(not(target_os = "linux"))]
fn verify_macos_worker_lock(
    socket_dir: &Path,
    server_euid: u32,
    peer: PeerCreds,
    session_id: &str,
) -> io::Result<WorkerMonitor> {
    let lock_path = socket_dir.join(format!("wkr_{}_{}_{}.lock", peer.uid, peer.pid, session_id));
    let c_path = CString::new(lock_path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "lock path contains NUL"))?;

    // Open WITHOUT `O_CREAT` and WITH `O_NOFOLLOW`: client MUST have created & flocked it pre-connect.
    // SAFETY: `c_path` is NUL-terminated; `O_NOFOLLOW` prevents symlink traversal.
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_RDWR | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }

    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is open and `st` is writable.
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned by this function and closed once on `fstat` failure.
        unsafe { libc::close(fd) };
        return Err(err);
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG || st.st_uid != server_euid {
        // SAFETY: closing owned `fd` on failed verification.
        unsafe { libc::close(fd) };
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "worker lockfile is not a regular file owned by server EUID",
        ));
    }

    // Non-blocking exclusive flock probe: MUST fail with `EWOULDBLOCK` if worker is alive!
    // SAFETY: `fd` is open; `LOCK_EX | LOCK_NB` probes liveness without blocking.
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        // Worker does NOT hold the lock -> dead or spoofed! Unlock and reject.
        // SAFETY: `fd` is exclusively owned by this function; release lock and close once before rejecting.
        unsafe {
            libc::flock(fd, libc::LOCK_UN);
            libc::close(fd);
        }
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "worker lockfile is unlocked (worker not alive)",
        ));
    }
    let err = io::Error::last_os_error();
    if err.kind() != ErrorKind::WouldBlock {
        // SAFETY: `fd` is owned by this function and closed once on unexpected `flock` error.
        unsafe { libc::close(fd) };
        return Err(err);
    }

    // SAFETY: successful open above returned an owned file descriptor.
    Ok(WorkerMonitor {
        file: unsafe { File::from_raw_fd(fd) },
        lock_path,
    })
}

#[cfg(not(target_os = "linux"))]
fn worker_exited(monitor: &WorkerMonitor) -> bool {
    // SAFETY: monitor owns an open file descriptor. The lock is retained until
    // the dead worker's file can be unlinked and the monitor is dropped.
    unsafe { libc::flock(monitor.file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

// ─── Socket Directory & File Permission Hardening ─────────────────────────────

fn ensure_socket_dir_0700(dir: &Path, expected_uid: u32) -> Result<(), NetError> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    let c_dir = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "socket dir contains NUL"))?;
    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `lstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `lstat` verifies the directory entry without following symlinks.
    if unsafe { libc::lstat(c_dir.as_ptr(), &mut st) } != 0 {
        return Err(NetError::Io(io::Error::last_os_error()));
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return Err(NetError::Io(io::Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "kv-unix-socket parent '{}' is not a directory",
                dir.display()
            ),
        )));
    }
    if st.st_uid != expected_uid {
        return Err(NetError::Io(io::Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "kv-unix-socket parent '{}' owner UID {} != server EUID {}",
                dir.display(),
                st.st_uid,
                expected_uid
            ),
        )));
    }
    if (st.st_mode & 0o7777) != 0o700 {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "kv-unix-socket parent '{}' must have mode 0700",
                dir.display()
            ),
        )
        .into());
    }
    Ok(())
}

fn unix_connection_limit() -> usize {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is valid writable storage for getrlimit.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0 {
        // Leave room for the TCP server, the listener's temporary accept fd,
        // and session monitors that outlive a connection.
        ((limit.rlim_cur / 8).min(MAX_UNIX_CONNECTIONS as libc::rlim_t) as usize).max(1)
    } else {
        16
    }
}

fn remove_stale_socket_if_present(socket_path: &Path) -> Result<(), NetError> {
    let c_path = CString::new(socket_path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "socket path contains NUL"))?;
    // SAFETY: `libc::stat` is a plain C struct where an all-zero bit pattern is valid prior to `lstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `lstat` inspects the path without following symlinks.
    if unsafe { libc::lstat(c_path.as_ptr(), &mut st) } != 0 {
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::NotFound {
            return Ok(());
        }
        return Err(NetError::Io(err));
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFSOCK {
        return Err(NetError::Io(io::Error::new(
            ErrorKind::AlreadyExists,
            format!(
                "refusing to unlink non-socket path at kv-unix-socket '{}'",
                socket_path.display()
            ),
        )));
    }
    match UnixStream::connect(socket_path) {
        Err(err) if err.kind() == ErrorKind::ConnectionRefused => {
            std::fs::remove_file(socket_path)?;
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        _ => {
            return Err(io::Error::new(
                ErrorKind::AddrInUse,
                format!(
                    "KV socket '{}' may still have a live listener",
                    socket_path.display()
                ),
            )
            .into());
        }
    }
    Ok(())
}

fn set_mode_0600(path: &Path) -> Result<(), NetError> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "socket path contains NUL"))?;
    // SAFETY: `path` was just bound inside our verified `0700` directory.
    if unsafe { libc::chmod(c_path.as_ptr(), 0o600) } != 0 {
        return Err(NetError::Io(io::Error::last_os_error()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream as StdUnixStream;
    use std::sync::atomic::AtomicUsize;

    use kachedb_core::SlabPool;
    use kachedb_hash::ShardedSwissTable;
    use kachedb_kv::KvOrchestratorConfig;
    use kachedb_nvme::{NvmeConfig, NvmeStore};
    use kachedb_proto_resp::{Frame, parse_command, parse_frame};
    use kachedb_shm::{KvShmArenaConfig, KvShmArenaManager};

    use crate::connection::{ClientState, Connection, DEFAULT_VECTORS};

    #[test]
    fn admin_reopen_rejects_overlap_even_after_worker_dequeues_request() {
        let (mutations, _mutation_rx) = crossbeam_channel::bounded(1);
        let (namespace_ops, _namespace_rx) = crossbeam_channel::bounded(1);
        let (admin_ops, admin_rx) = crossbeam_channel::bounded(1);
        let mut state = ControlState {
            monitors: HashMap::new(),
            dead_sessions: HashSet::new(),
            pending: HashMap::new(),
            mutations,
            namespace_ops,
            admin_ops,
            admin_pending: None,
        };
        let (first, second) = (Token(2), Token(3));
        state.queue_admin_reopen(first).unwrap();
        assert_eq!(admin_rx.try_recv().unwrap(), first);
        assert!(matches!(
            state.queue_admin_reopen(second),
            Err(crossbeam_channel::TrySendError::Full(_))
        ));
        assert!(admin_rx.is_empty());
        state.finish_request(second);
        assert!(state.queue_admin_reopen(second).is_err());
        state.finish_request(first);
        state.queue_admin_reopen(second).unwrap();
        assert_eq!(admin_rx.try_recv().unwrap(), second);
    }

    static SOCK_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct ShortTempDir(PathBuf);

    impl ShortTempDir {
        fn new(tag: &str) -> Self {
            let n = SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
            // Keep path well under macOS 104-byte `sun_path` limit.
            let dir = PathBuf::from(format!("/tmp/kdb_u1_{}_{}_{}", std::process::id(), tag, n));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for ShortTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(not(target_os = "linux"))]
    struct HeldWorkerLock {
        fd: RawFd,
        path: PathBuf,
    }

    #[cfg(not(target_os = "linux"))]
    impl HeldWorkerLock {
        fn acquire(socket_dir: &Path, session_id: &str) -> Self {
            let uid = unsafe { libc::geteuid() };
            let pid = std::process::id();
            let path = socket_dir.join(format!("wkr_{uid}_{pid}_{session_id}.lock"));
            let c_path = CString::new(path.as_os_str().as_bytes()).unwrap();
            let fd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            assert!(fd >= 0, "open worker lockfile failed");
            assert_eq!(
                unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) },
                0,
                "flock worker lockfile failed"
            );
            Self { fd, path }
        }
    }

    #[cfg(not(target_os = "linux"))]
    impl Drop for HeldWorkerLock {
        fn drop(&mut self) {
            unsafe {
                libc::flock(self.fd, libc::LOCK_UN);
                libc::close(self.fd);
            }
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn send_and_recv_frame(stream: &mut StdUnixStream, req: &[u8]) -> Vec<u8> {
        stream.write_all(req).unwrap();
        stream.flush().unwrap();
        let mut buf = vec![0u8; 4096];
        let n = stream.read(&mut buf).unwrap();
        buf.truncate(n);
        buf
    }

    #[test]
    fn kv_unix_tcp_forbids_all_kv_verbs_and_preserves_info_server() {
        let table = ShardedSwissTable::new();
        let mut pool = SlabPool::new(0, 4 * 1024 * 1024).unwrap();
        let mut cs = ClientState::default(); // TransportKind::Tcp

        let tcp_forbidden_cmds: [&[u8]; 15] = [
            b"*2\r\n$9\r\nKVGOODBYE\r\n$2\r\nw1\r\n",
            b"*4\r\n$7\r\nKVHELLO\r\n$1\r\n1\r\n$2\r\nw1\r\n$7\r\ndefault\r\n",
            b"*6\r\n$7\r\nKVALLOC\r\n$2\r\nw1\r\n$1\r\n1\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n",
            b"*13\r\n$8\r\nKVCOMMIT\r\n$2\r\nw1\r\n$1\r\n1\r\n$7\r\ndefault\r\n$1\r\n1\r\n$32\r\n0123456789abcdef0123456789abcdef\r\n$1\r\n1\r\n$1\r\nx\r\n$1\r\n1\r\n$1\r\n1\r\n$1\r\n0\r\n$2\r\n16\r\n$1\r\n0\r\n",
            b"*5\r\n$7\r\nKVABORT\r\n$2\r\nw1\r\n$7\r\ndefault\r\n$1\r\n1\r\n$1\r\n1\r\n",
            b"*8\r\n$7\r\nKVLEASE\r\n$2\r\nw1\r\n$1\r\n1\r\n$7\r\ndefault\r\n$1\r\n2\r\n$32\r\n00000000000000000000000000000000\r\n$1\r\n0\r\n$32\r\n0123456789abcdef0123456789abcdef\r\n",
            b"*6\r\n$9\r\nKVHANDOFF\r\n$2\r\nw2\r\n$1\r\n1\r\n$7\r\ndefault\r\n$2\r\nw1\r\n$1\r\n1\r\n",
            b"*4\r\n$9\r\nKVRELEASE\r\n$2\r\nw1\r\n$7\r\ndefault\r\n$1\r\n1\r\n",
            b"*3\r\n$9\r\nKVRECOVER\r\n$2\r\nw1\r\n$1\r\n1\r\n",
            b"*4\r\n$12\r\nKVRELEASE_OP\r\n$2\r\nw1\r\n$1\r\n1\r\n$1\r\n1\r\n",
            b"*4\r\n$10\r\nKVPREFETCH\r\n$2\r\nw1\r\n$7\r\ndefault\r\n$32\r\n0123456789abcdef0123456789abcdef\r\n",
            b"*3\r\n$8\r\nKVSTATUS\r\n$7\r\ndefault\r\n$32\r\n0123456789abcdef0123456789abcdef\r\n",
            b"*3\r\n$7\r\nKVADMIN\r\n$4\r\nNVME\r\n$6\r\nREOPEN\r\n",
            b"*4\r\n$7\r\nKVADMIN\r\n$9\r\nNAMESPACE\r\n$4\r\nINFO\r\n$7\r\ndefault\r\n",
            b"*7\r\n$7\r\nKVADMIN\r\n$9\r\nNAMESPACE\r\n$10\r\nINVALIDATE\r\n$7\r\ndefault\r\n$34\r\n1.0123456789abcdef0123456789abcdef\r\n$1\r\n1\r\n$2\r\nid\r\n",
        ];

        for wire in tcp_forbidden_cmds {
            let (cmd, _) = parse_command(wire).unwrap().unwrap();
            let mut out = Vec::new();
            Connection::execute_command_full(
                cmd,
                &mut out,
                &table,
                &mut pool,
                0,
                &DEFAULT_VECTORS,
                None,
                Some(&mut cs),
            )
            .unwrap();
            assert_eq!(out, b"-ERR kv_tcp_forbidden\r\n");
        }

        // Verify inline KV commands and malformed multi-bulk KV commands over TCP STILL return
        // `-ERR kv_tcp_forbidden` (`BR1.3`) when processed through `Connection`.
        let extra_tcp_forbidden: &[&[u8]] = &[
            b"KVHELLO 1 w1 default\r\n",
            b"kvalloc w1 1 default 0 1\r\n",
            b"KVGOODBYE w1\r\n",
            b"KVADMIN NVME REOPEN\r\n",
            b"KVADMIN NAMESPACE INFO default\r\n",
            b"KVADMIN NAMESPACE INVALIDATE default\r\n",
            b"*2\r\n$9\r\nKVGOODBYE\r\n$2\r\nw1\r\n",
            b"*1\r\n$9\r\nKVGOODBYE\r\n",
            b"*2\r\n$7\r\nKVALLOC\r\n$3\r\nfoo\r\n",
            b"*1\r\n$7\r\nKVHELLO\r\n",
            b"*3\r\n$8\r\nKVCOMMIT\r\n$2\r\nw1\r\n$3\r\nbad\r\n",
            b"*2\r\n$10\r\nKVPREFETCH\r\n$7\r\ndefault\r\n",
            b"*2\r\n$8\r\nKVSTATUS\r\n$7\r\ndefault\r\n",
        ];
        for wire in extra_tcp_forbidden {
            let mut conn = Connection::new();
            let mut cursor = std::io::Cursor::new(*wire);
            conn.read_from(&mut cursor).unwrap();
            let keep = conn.process_incoming(&table, &mut pool).unwrap();
            assert!(keep);
            assert_eq!(
                conn.write_buf.as_slice(),
                b"-ERR kv_tcp_forbidden\r\n",
                "wire={:?}",
                String::from_utf8_lossy(wire)
            );
        }

        // Verify `INFO server` preserves `kachedb_version:` verbatim (`C-08`).
        let (info_cmd, _) = parse_command(b"*2\r\n$4\r\nINFO\r\n$6\r\nserver\r\n")
            .unwrap()
            .unwrap();
        let mut out = Vec::new();
        Connection::execute_command_full(
            info_cmd,
            &mut out,
            &table,
            &mut pool,
            0,
            &DEFAULT_VECTORS,
            None,
            Some(&mut cs),
        )
        .unwrap();
        let out_str = String::from_utf8_lossy(&out);
        assert!(out_str.contains("kachedb_version:"));
        assert!(!out_str.contains("# KVCache"));

        // Verify `KVSTATS` and `INFO kvcache` succeed over TCP (`C-03`, `C-08`).
        for tcp_ok in [
            b"*1\r\n$7\r\nKVSTATS\r\n".as_slice(),
            b"*2\r\n$4\r\nINFO\r\n$7\r\nkvcache\r\n".as_slice(),
        ] {
            let (ok_cmd, _) = parse_command(tcp_ok).unwrap().unwrap();
            let mut ok_out = Vec::new();
            Connection::execute_command_full(
                ok_cmd,
                &mut ok_out,
                &table,
                &mut pool,
                0,
                &DEFAULT_VECTORS,
                None,
                Some(&mut cs),
            )
            .unwrap();
            let ok_str = String::from_utf8_lossy(&ok_out);
            assert!(ok_str.contains("# KVCache\r\n"));
            assert!(ok_str.contains("kv_proto_version:1\r\n"));
        }
    }

    #[test]
    fn kv_unix_socket_can_only_have_one_owner() {
        let dir = ShortTempDir::new("ownership");
        let path = dir.0.join("kv.sock");
        let make_orchestrator = || {
            Arc::new(KvCacheOrchestrator::new_disabled(
                KvOrchestratorConfig::default(),
            ))
        };

        // Older servers may hold a live listener without the path lock.
        let existing = StdUnixListener::bind(&path).unwrap();
        assert!(KvUnixControlServer::bind(&path, make_orchestrator()).is_err());
        assert!(StdUnixStream::connect(&path).is_ok());
        drop(existing);

        // A stale inode can be replaced, and an active path lease cannot be displaced.
        let first = KvUnixControlServer::bind(&path, make_orchestrator()).unwrap();
        assert!(KvUnixControlServer::bind(&path, make_orchestrator()).is_err());
        assert!(StdUnixStream::connect(&path).is_ok());
        drop(first);
        assert!(!path.exists());
        assert!(KvUnixControlServer::bind(&path, make_orchestrator()).is_ok());
    }

    #[test]
    fn kv_unix_rejects_shared_socket_directory_without_changing_its_mode() {
        use std::os::unix::fs::PermissionsExt;

        let dir = ShortTempDir::new("mode");
        let shared = dir.0.join("shared");
        std::fs::DirBuilder::new()
            .mode(0o755)
            .create(&shared)
            .unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o755)).unwrap();
        let before = shared.metadata().unwrap().permissions().mode();
        let orch = Arc::new(KvCacheOrchestrator::new_disabled(
            KvOrchestratorConfig::default(),
        ));
        let result = KvUnixControlServer::bind(&shared.join("kv.sock"), Arc::clone(&orch));
        assert!(
            matches!(result, Err(NetError::Io(err)) if err.kind() == ErrorKind::PermissionDenied)
        );
        assert_eq!(shared.metadata().unwrap().permissions().mode(), before);

        let private = dir.0.join("private");
        let server = KvUnixControlServer::bind(&private.join("kv.sock"), orch).unwrap();
        assert_eq!(server.socket_path(), private.join("kv.sock"));
        assert_eq!(
            private.metadata().unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[test]
    fn kv_unix_limits_connections_before_any_session_registers() {
        let dir = ShortTempDir::new("limit");
        let sock = dir.0.join("kv.sock");
        let orch = Arc::new(KvCacheOrchestrator::new_disabled(
            KvOrchestratorConfig::default(),
        ));
        let mut server = KvUnixControlServer::bind(&sock, orch).unwrap();
        server.connection_limit = 1;
        let shutdown = Arc::new(AtomicBool::new(false));
        let listener_shutdown = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || server.run(listener_shutdown).unwrap());
        let mut first = StdUnixStream::connect(&sock).unwrap();
        first
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let ping = b"*1\r\n$4\r\nPING\r\n";
        assert_eq!(send_and_recv_frame(&mut first, ping), b"+PONG\r\n");
        let mut excess = StdUnixStream::connect(&sock).unwrap();
        excess
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut response = [0; b"-ERR kv_connection_limit\r\n".len()];
        excess.read_exact(&mut response).unwrap();
        assert_eq!(&response, b"-ERR kv_connection_limit\r\n");
        assert_eq!(send_and_recv_frame(&mut first, ping), b"+PONG\r\n");
        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();
    }

    #[test]
    fn kv_unix_shutdown_does_not_wait_for_blocked_reopen() {
        let dir = ShortTempDir::new("reopen");
        let shm_dir = dir.0.join("shm");
        std::fs::create_dir(&shm_dir).unwrap();
        let mgr = Arc::new(
            KvShmArenaManager::create(KvShmArenaConfig {
                instance_id: "stop-reopen".into(),
                shm_dir,
                ram_max_mb: 1,
                class_weights: [100, 0, 0],
                high_watermark: 80,
                low_watermark: 65,
                promotion_reserve_pct: 10,
                nvme_active: false,
            })
            .unwrap(),
        );
        let (entered, entered_rx) = crossbeam_channel::bounded(1);
        let (resume, resume_rx) = crossbeam_channel::bounded(1);
        let store = Arc::new(NvmeStore::open_with_capacity_probe(
            NvmeConfig {
                nvme_dir: dir.0.join("nvme"),
                max_disk_bytes: 8 * 1024 * 1024,
                class_weights: [100, 0, 0],
                direct_io: false,
                reopen_hook: Some(Arc::new(move |_| {
                    entered.send(()).map_err(|err| err.to_string())?;
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .map_err(|err| err.to_string())
                })),
                ..NvmeConfig::default()
            },
            mgr.boot_epoch_id(),
            |_| Ok(0),
        ));
        let orch = Arc::new(KvCacheOrchestrator::new_with_nvme(
            mgr,
            Some(Arc::clone(&store)),
            KvOrchestratorConfig::default(),
        ));
        let path = dir.0.join("kv.sock");
        let server = KvUnixControlServer::bind(&path, Arc::clone(&orch)).unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let listener_shutdown = Arc::clone(&shutdown);
        let listener = std::thread::spawn(move || server.run(listener_shutdown).unwrap());
        let mut stream = StdUnixStream::connect(&path).unwrap();
        stream
            .write_all(b"*3\r\n$7\r\nKVADMIN\r\n$4\r\nNVME\r\n$6\r\nREOPEN\r\n")
            .unwrap();
        let entered_result = entered_rx.recv_timeout(Duration::from_secs(2));

        let (done, done_rx) = crossbeam_channel::bounded(1);
        let stopper = std::thread::spawn(move || {
            shutdown.store(true, Ordering::Release);
            orch.begin_shutdown();
            listener.join().unwrap();
            orch.shutdown(Duration::from_millis(30));
            done.send(()).unwrap();
        });
        let stopped = done_rx.recv_timeout(Duration::from_secs(2));
        let was_stalled = store.backend_state().read().reopen_in_progress;
        let _ = resume.send(());
        stopper.join().unwrap();
        entered_result.expect("reopen must reach the blocking hook through the Unix socket");
        stopped.expect("shutdown must finish while reopen is still blocked");
        assert!(was_stalled);

        let deadline = Instant::now() + Duration::from_secs(2);
        while store.backend_state().read().reopen_in_progress && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let state = store.backend_state().read();
        assert!(!state.reopen_in_progress && state.active_epoch.is_none());
        assert_eq!(state.nvme_reserved_disk_bytes, 0);
    }

    #[test]
    fn kv_unix_disabled_mode_hello_and_alloc_error() {
        let dir = ShortTempDir::new("dis");
        let sock_path = dir.0.join("kv.sock");
        let orch = Arc::new(KvCacheOrchestrator::new_disabled(
            KvOrchestratorConfig::default(),
        ));
        let server = KvUnixControlServer::bind(&sock_path, orch).unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd_t = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || server.run(sd_t).unwrap());

        let mut client = StdUnixStream::connect(&sock_path).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let hello_raw = send_and_recv_frame(
            &mut client,
            b"*4\r\n$7\r\nKVHELLO\r\n$1\r\n1\r\n$4\r\nwkr1\r\n$7\r\ndefault\r\n",
        );
        let (frame, _) = parse_frame(&hello_raw).unwrap().unwrap();
        match frame {
            Frame::Array(elems) => {
                assert_eq!(elems.len(), 5);
                assert_eq!(*elems[2], Frame::BulkString(b"disabled"));
                assert_eq!(*elems[4], Frame::Array(smallvec::SmallVec::new()));
            }
            other => panic!("unexpected frame: {other:?}"),
        }

        let alloc_raw = send_and_recv_frame(
            &mut client,
            b"*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$1\r\n1\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n",
        );
        assert_eq!(alloc_raw, b"-ERR kv_disabled\r\n");
        let request = b"*4\r\n$7\r\nKVADMIN\r\n$9\r\nNAMESPACE\r\n$4\r\nINFO\r\n$7\r\ndefault\r\n";
        assert_eq!(
            send_and_recv_frame(&mut client, request),
            b"-ERR kv_disabled\r\n"
        );

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }

    #[test]
    fn kv_unix_enabled_roundtrip_and_missing_lockfile_rejection() {
        let dir = ShortTempDir::new("ena");
        let sock_dir = dir.0.join("sock");
        let shm_dir = dir.0.join("shm");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&sock_dir)
            .unwrap();
        std::fs::create_dir_all(&shm_dir).unwrap();
        let sock_path = sock_dir.join("kv.sock");

        let mgr = Arc::new(
            KvShmArenaManager::create(KvShmArenaConfig {
                instance_id: "ux1".into(),
                shm_dir,
                ram_max_mb: 2,
                class_weights: [100, 0, 0],
                high_watermark: 80,
                low_watermark: 65,
                promotion_reserve_pct: 10,
                nvme_active: false,
            })
            .unwrap(),
        );
        let orch = Arc::new(KvCacheOrchestrator::new(
            mgr,
            KvOrchestratorConfig::default(),
        ));
        let server = KvUnixControlServer::bind(&sock_path, Arc::clone(&orch)).unwrap();

        let shutdown = Arc::new(AtomicBool::new(false));
        let sd_t = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || server.run(sd_t).unwrap());

        let mut client = StdUnixStream::connect(&sock_path).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        // On macOS, KVHELLO without pre-locked worker lockfile must be rejected with kv_auth_required!
        #[cfg(not(target_os = "linux"))]
        {
            let rej = send_and_recv_frame(
                &mut client,
                b"*4\r\n$7\r\nKVHELLO\r\n$1\r\n1\r\n$6\r\nnolock\r\n$7\r\ndefault\r\n",
            );
            assert_eq!(rej, b"-ERR kv_auth_required\r\n");
        }

        #[cfg(not(target_os = "linux"))]
        let _lock = HeldWorkerLock::acquire(&sock_dir, "wkr1");

        // KVHELLO succeeds and advertises 1 arena (`ram_only`)
        let hello_raw = send_and_recv_frame(
            &mut client,
            b"*4\r\n$7\r\nKVHELLO\r\n$1\r\n1\r\n$4\r\nwkr1\r\n$7\r\ndefault\r\n",
        );
        let (frame, _) = parse_frame(&hello_raw).unwrap().unwrap();
        match frame {
            Frame::Array(elems) => {
                assert_eq!(*elems[2], Frame::BulkString(b"ram_only"));
                assert!(matches!(elems[4].as_ref(), Frame::Array(a) if a.len() == 1));
            }
            other => panic!("unexpected {other:?}"),
        }

        // Admin commands use peer credentials without registering a worker on the admin socket.
        let mut admin = StdUnixStream::connect(&sock_path).unwrap();
        admin
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = |args: &[&[u8]]| {
            let mut bytes = Vec::new();
            encode_array_header(&mut bytes, args.len());
            for arg in args {
                encode_bulk_string(&mut bytes, arg);
            }
            send_and_recv_frame(&mut admin, &bytes)
        };
        let info = request(&[b"kvadmin", b"namespace", b"info", b"default"]);
        let (Frame::Array(fields), _) = parse_frame(&info).unwrap().unwrap() else {
            panic!("expected namespace info array");
        };
        assert_eq!(fields.len(), 5);
        assert_eq!(*fields[2], Frame::BulkString(b"1"));
        let Frame::BulkString(boot_token) = *fields[1] else {
            panic!("expected a boot token");
        };
        assert!(matches!(
            parse_frame(&request(&[
                b"KVADMIN",
                b"NAMESPACE",
                b"INVALIDATE",
                b"default",
                boot_token,
                b"18446744073709551616",
                b"invalid-generation"
            ]))
            .unwrap()
            .unwrap()
            .0,
            Frame::Error(_)
        ));
        let args: [&[u8]; 7] = [
            b"KVADMIN",
            b"NAMESPACE",
            b"INVALIDATE",
            b"default",
            boot_token,
            b"1",
            b"wire-audit-id",
        ];
        let receipt = request(&args);
        let (Frame::Array(fields), _) = parse_frame(&receipt).unwrap().unwrap() else {
            panic!("expected namespace invalidation receipt");
        };
        assert_eq!(fields.len(), 4);
        assert_eq!(*fields[2], Frame::BulkString(b"2"));
        assert_eq!(*fields[3], Frame::BulkString(b"wire-audit-id"));
        assert_eq!(request(&args), b"-ERR kv_namespace_conflict\r\n");

        // KVALLOC 1 slot -> returns [[epoch, 0, slot_idx, gen, lease_id, ttl]]
        let alloc_raw = send_and_recv_frame(
            &mut client,
            b"*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$2\r\n42\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n",
        );
        let (alloc_frame, _) = parse_frame(&alloc_raw).unwrap().unwrap();
        let lease_id_bytes = match alloc_frame {
            Frame::Array(slots) => match slots[0].as_ref() {
                Frame::Array(fields) => match fields[4].as_ref() {
                    Frame::BulkString(b) => b.to_vec(),
                    other => panic!("expected bulk lease_id, got {other:?}"),
                },
                other => panic!("expected slot array, got {other:?}"),
            },
            other => panic!("expected alloc array, got {other:?}"),
        };

        // KVRECOVER returns ["active", [...]]
        let rec_raw = send_and_recv_frame(
            &mut client,
            b"*3\r\n$9\r\nKVRECOVER\r\n$4\r\nwkr1\r\n$2\r\n42\r\n",
        );
        let (rec_frame, _) = parse_frame(&rec_raw).unwrap().unwrap();
        match rec_frame {
            Frame::Array(elems) => assert_eq!(*elems[0], Frame::BulkString(b"active")),
            other => panic!("unexpected {other:?}"),
        }

        // KVABORT frees the slot cleanly
        let mut abort_req = Vec::new();
        encode_array_header(&mut abort_req, 5);
        encode_bulk_string(&mut abort_req, b"KVABORT");
        encode_bulk_string(&mut abort_req, b"wkr1");
        encode_bulk_string(&mut abort_req, b"default");
        encode_bulk_string(&mut abort_req, b"1");
        encode_bulk_string(&mut abort_req, &lease_id_bytes);
        let abort_raw = send_and_recv_frame(&mut client, &abort_req);
        assert_eq!(abort_raw, b":1\r\n");

        let mut recovery = StdUnixStream::connect(&sock_path).unwrap();
        recovery
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let (claimed, claim) = crossbeam_channel::bounded(1);
        let (resume, resumed) = crossbeam_channel::bounded(1);
        orch.set_post_claim_hook(Some(Arc::new(move |sid, op| {
            if sid == "wkr1" && op == 43 {
                claimed.send(()).unwrap();
                let _ = resumed.recv_timeout(Duration::from_secs(4));
            }
        })));
        let alloc_and_ping = b"*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$2\r\n43\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n*1\r\n$4\r\nPING\r\n";
        client.write_all(alloc_and_ping).unwrap();
        claim.recv_timeout(Duration::from_secs(2)).unwrap();
        let duplicate = b"*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$2\r\n43\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n";
        let conflict = b"*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$2\r\n43\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n2\r\n";
        assert_eq!(
            send_and_recv_frame(&mut recovery, duplicate),
            b"-ERR kv_op_in_progress\r\n"
        );
        assert_eq!(
            send_and_recv_frame(&mut recovery, conflict),
            b"-ERR kv_op_conflict\r\n"
        );
        let recover = b"*3\r\n$9\r\nKVRECOVER\r\n$4\r\nwkr1\r\n$2\r\n43\r\n";
        let raw = send_and_recv_frame(&mut recovery, recover);
        let (frame, _) = parse_frame(&raw).unwrap().unwrap();
        assert!(matches!(frame, Frame::Array(items)
            if *items[0] == Frame::BulkString(b"in_progress")));
        let cancel = b"*4\r\n$12\r\nKVRELEASE_OP\r\n$4\r\nwkr1\r\n$2\r\n43\r\n$1\r\n1\r\n";
        let in_progress = send_and_recv_frame(&mut recovery, cancel);
        resume.send(()).unwrap();
        assert_eq!(in_progress, b"-ERR kv_op_in_progress\r\n");
        let expected = b"-ERR kv_op_expired\r\n+PONG\r\n";
        let mut reply = [0; b"-ERR kv_op_expired\r\n+PONG\r\n".len()];
        client.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, expected);
        assert_eq!(send_and_recv_frame(&mut recovery, cancel), b":0\r\n");

        let (claimed, claim) = crossbeam_channel::bounded(MUTATION_WORKERS);
        let (resume, resumed) = crossbeam_channel::bounded(MUTATION_WORKERS);
        orch.set_post_claim_hook(Some(Arc::new(move |sid, op| {
            if sid == "wkr1" && (44..=45).contains(&op) {
                claimed.send(()).unwrap();
                let _ = resumed.recv_timeout(Duration::from_secs(6));
            }
        })));
        let allocation = |op| {
            format!(
                "*6\r\n$7\r\nKVALLOC\r\n$4\r\nwkr1\r\n$2\r\n{op}\r\n$7\r\ndefault\r\n$1\r\n0\r\n$1\r\n1\r\n"
            )
        };
        client.write_all(allocation(44).as_bytes()).unwrap();
        recovery.write_all(allocation(45).as_bytes()).unwrap();
        for _ in 0..MUTATION_WORKERS {
            claim.recv_timeout(Duration::from_secs(2)).unwrap();
        }

        let inspection = send_and_recv_frame(
            &mut admin,
            b"*4\r\n$7\r\nKVADMIN\r\n$9\r\nNAMESPACE\r\n$4\r\nINFO\r\n$7\r\ndefault\r\n",
        );
        assert!(
            matches!(parse_frame(&inspection).unwrap(), Some((Frame::Array(fields), _))
            if *fields[2] == Frame::BulkString(b"2"))
        );

        let mut queued = StdUnixStream::connect(&sock_path).unwrap();
        queued
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        queued.write_all(allocation(46).as_bytes()).unwrap();
        let mut probe = StdUnixStream::connect(&sock_path).unwrap();
        probe
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let recover_queued = b"*3\r\n$9\r\nKVRECOVER\r\n$4\r\nwkr1\r\n$2\r\n46\r\n";
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let raw = send_and_recv_frame(&mut probe, recover_queued);
            let (frame, _) = parse_frame(&raw).unwrap().unwrap();
            if matches!(frame, Frame::Array(items) if *items[0] == Frame::BulkString(b"in_progress"))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "queued operation was not recoverable"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let cancel_queued = b"*4\r\n$12\r\nKVRELEASE_OP\r\n$4\r\nwkr1\r\n$2\r\n46\r\n$1\r\n1\r\n";
        assert_eq!(send_and_recv_frame(&mut probe, cancel_queued), b":0\r\n");
        for _ in 0..MUTATION_WORKERS {
            resume.send(()).unwrap();
        }
        let mut reply = [0; b"-ERR kv_op_expired\r\n".len()];
        queued.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"-ERR kv_op_expired\r\n");

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }
}
