#![allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]

//! `kachedb-net` — High-performance asynchronous TCP engine with thread-per-core event loops.
//!
//! Exposes a Redis/Valkey wire-compatible TCP server engine executing zero-copy
//! command dispatch directly against core-local `SwissTable` and `SlabPool` structures.
//!
//! # Architecture
//!
//! - **Thread-per-core**: 1 worker thread per physical CPU core.
//! - **Shared-nothing memory**: Zero cross-thread mutex locks during request handling.
//! - **Cross-platform**: Uses `io_uring` on Linux and `mio` on macOS/BSD.

pub mod accept;
pub mod aof_encode;
pub mod connection;
pub mod durability;
pub mod engine;
pub mod error;
pub mod kv_unix;
pub mod shutdown;
pub mod tls;

#[cfg(target_os = "linux")]
pub mod engine_uring;

pub use accept::{
    AcceptDispatcher, create_dispatch_channels, dec_active_clients, get_active_clients,
    get_max_clients, inc_active_clients, set_max_clients,
};
pub use aof_encode::{AofOp, encode_frame};
pub use connection::{
    Connection, DEFAULT_VECTORS, TransportKind, get_kv_orchestrator, get_requirepass,
    set_kv_orchestrator, set_requirepass,
};
pub use engine::WorkerThread;
pub use error::NetError;
pub use kv_unix::KvUnixControlServer;
pub use shutdown::ShutdownBarrier;
pub use tls::{TlsState, init_crypto_provider, load_server_config};

#[cfg(target_os = "linux")]
pub use engine_uring::UringWorkerThread;
