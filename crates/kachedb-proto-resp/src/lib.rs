//! `kachedb-proto-resp` — Zero-allocation streaming parser & serializer for RESP2 and RESP3 wire protocol.
//!
//! Provides high-throughput framing and command translation for Redis and Valkey compatible wire protocol.
//!
//! # Highlights
//!
//! - **Borrowed data**: `Frame<'a>` and `Command<'a>` borrow sub-slices directly from the incoming I/O buffer.
//! - **Streaming parser**: `parse_frame` cleanly handles fragmented TCP stream buffers.
//! - **RESP2 & RESP3 support**: Supports standard arrays, bulk strings, nulls, simple strings, and errors.

pub mod command;
mod command_frame;
pub mod error;
pub mod frame;

pub use command::{
    ClientSubcommand, Command, KvCommitGroupArg, MAX_KV_BATCH_ITEMS, ParsedCommandFrame,
    is_kv_unix_only_verb, parse_command, parse_command_frame, raw_frame_is_kv_unix_only,
};
pub use command_frame::{
    CommandFrameDecoder, MAX_ARGUMENT_BYTES, MAX_ARGUMENTS, MAX_COMMAND_BYTES,
    parse_command_frame_for_replay,
};
pub use error::RespError;
pub use frame::{
    Frame, encode_array_header, encode_bulk_string, encode_error, encode_integer, encode_null,
    encode_simple_string, parse_frame,
};
