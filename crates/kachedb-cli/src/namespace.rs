//! Local operator commands for the KV-cache namespace control plane.

use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use kachedb_proto_resp::{encode_array_header, encode_bulk_string};

#[derive(Debug, PartialEq, Eq)]
pub struct NamespaceCommand {
    socket: String,
    namespace: String,
    invalidate: bool,
    yes: bool,
    expected: Option<(String, u64)>,
    request_id: Option<String>,
}

impl NamespaceCommand {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let (action, args) = args.split_first().ok_or(USAGE)?;
        let invalidate = match action.as_str() {
            "info" => false,
            "invalidate" => true,
            _ => return Err(USAGE.into()),
        };
        let mut socket = None;
        let mut namespace = None;
        let mut yes = false;
        let mut token = None;
        let mut generation = None;
        let mut request_id = None;
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--" if namespace.is_none() => {
                    let name = args.next().ok_or(USAGE)?;
                    if args.next().is_some() {
                        return Err(USAGE.into());
                    }
                    namespace = Some(name.clone());
                }
                "--unix-socket" if socket.is_none() => socket = Some(next_value(&mut args, arg)?),
                "--yes" if invalidate && !yes => yes = true,
                "--expected-boot-token" if invalidate && token.is_none() => {
                    let value = next_value(&mut args, arg)?;
                    if boot_epoch(&value).is_none() {
                        return Err("Invalid --expected-boot-token".into());
                    }
                    token = Some(value);
                }
                "--expected-generation" if invalidate && generation.is_none() => {
                    let value = next_value(&mut args, arg)?;
                    generation = Some(
                        unsigned(&value)
                            .filter(|&n| n != 0)
                            .ok_or("Invalid --expected-generation")?,
                    );
                }
                "--request-id" if invalidate && request_id.is_none() => {
                    let value = next_value(&mut args, arg)?;
                    if value.len() > 128
                        || matches!(value.as_str(), "." | "..")
                        || !value.bytes().all(|byte| {
                            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')
                        })
                    {
                        return Err("Invalid --request-id".into());
                    }
                    request_id = Some(value);
                }
                _ if !arg.starts_with("--") && namespace.is_none() => {
                    namespace = Some(arg.clone());
                }
                _ => return Err(format!("Unexpected argument {arg:?}\n{USAGE}")),
            }
        }

        let namespace = namespace.ok_or(USAGE)?;
        if namespace.is_empty()
            || namespace.len() > 256
            || namespace
                .bytes()
                .any(|byte| byte == 0 || byte.is_ascii_whitespace())
        {
            return Err("Invalid namespace".into());
        }
        let expected = match (token, generation) {
            (None, None) => None,
            (Some(token), Some(generation)) => Some((token, generation)),
            _ => {
                return Err("Pass --expected-boot-token and --expected-generation together".into());
            }
        };

        Ok(Self {
            socket: socket.ok_or("Pass an explicit --unix-socket path")?,
            namespace,
            invalidate,
            yes,
            expected,
            request_id,
        })
    }

    pub fn run(&self) -> Result<(), AdminError> {
        if self.invalidate && !self.yes && !io::stdin().is_terminal() {
            return Err(AdminError::Rejected(
                "Non-interactive invalidation requires --yes".into(),
            ));
        }

        let mut conn = AdminConnection::connect(&self.socket)?;
        let capability = match conn.request(&["KVSTATS"], 0) {
            Err(AdminError::Rejected(error)) if error.starts_with("ERR unknown command ") => {
                return Err(AdminError::Unsupported);
            }
            other => other?,
        };
        if !capability[0]
            .lines()
            .any(|line| line == "kv_namespace_invalidation:1")
        {
            return Err(AdminError::Unsupported);
        }

        if !self.invalidate {
            self.print_info(&conn.info(&self.namespace)?);
            return Ok(());
        }

        let (epoch, boot, generation) =
            if let (true, Some((boot, generation))) = (self.yes, &self.expected) {
                let epoch = boot_epoch(boot)
                    .ok_or_else(|| AdminError::Rejected("Invalid --expected-boot-token".into()))?;
                self.print_version(epoch, boot, *generation);
                (epoch, boot.clone(), *generation)
            } else {
                let info = conn.info(&self.namespace)?;
                self.print_info(&info);
                if self.expected.as_ref().is_some_and(|(boot, generation)| {
                    boot != &info.boot_token || *generation != info.generation
                }) {
                    return Err(AdminError::Conflict);
                }
                (info.boot_epoch, info.boot_token, info.generation)
            };

        if !self.yes {
            print!("Invalidate this namespace generation? [y/N] ");
            io::stdout().flush()?;
            let mut answer = String::new();
            io::stdin().read_line(&mut answer)?;
            if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                println!("Invalidation cancelled.");
                return Ok(());
            }
        }

        let request_id = match &self.request_id {
            Some(id) => id.clone(),
            None => {
                let mut bytes = [0; 16];
                getrandom::fill(&mut bytes).map_err(|err| AdminError::Rejected(err.to_string()))?;
                bytes.iter().map(|byte| format!("{byte:02x}")).collect()
            }
        };

        let result = conn.request(
            &[
                "KVADMIN",
                "NAMESPACE",
                "INVALIDATE",
                &self.namespace,
                &boot,
                &generation.to_string(),
                &request_id,
            ],
            4,
        );
        let reply = match result {
            Ok(reply) => reply,
            Err(AdminError::Conflict) => {
                if let Ok(current) = conn.info(&self.namespace) {
                    println!("Current namespace version");
                    self.print_info(&current);
                }
                return Err(AdminError::Conflict);
            }
            Err(AdminError::Transport(err)) => {
                return Err(unknown_outcome(err, &request_id));
            }
            Err(err) => return Err(err),
        };

        let expected_next = generation.checked_add(1);
        if unsigned(&reply[0]) != Some(epoch)
            || unsigned(&reply[1]) != Some(generation)
            || expected_next.is_none()
            || unsigned(&reply[2]) != expected_next
            || reply[3] != request_id
        {
            return Err(unknown_outcome(
                "Malformed invalidation receipt",
                &request_id,
            ));
        }
        println!("new_generation={} request_id={request_id}", reply[2]);
        Ok(())
    }

    fn print_version(&self, boot_epoch: u64, boot_token: &str, generation: u64) {
        println!(
            "unix_socket={:?} namespace={:?}",
            self.socket, self.namespace
        );
        println!("boot_epoch_id={boot_epoch} boot_token={boot_token} generation={generation}");
    }

    fn print_info(&self, info: &NamespaceInfo) {
        self.print_version(info.boot_epoch, &info.boot_token, info.generation);
        println!(
            "manifest_count={} logical_payload_bytes={}",
            info.manifest_count, info.logical_payload_bytes,
        );
    }
}

const USAGE: &str = "Usage: kachedb-cli kv namespace <info|invalidate> --unix-socket PATH NAME [--yes] [--expected-boot-token TOKEN --expected-generation N] [--request-id ID]";

fn next_value(args: &mut std::slice::Iter<'_, String>, flag: &str) -> Result<String, String> {
    args.next()
        .filter(|value| !value.is_empty() && !value.starts_with("--"))
        .cloned()
        .ok_or_else(|| format!("Missing value for {flag}"))
}

#[derive(Debug)]
pub enum AdminError {
    Rejected(String),
    Conflict,
    Unsupported,
    Transport(String),
}

impl AdminError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Rejected(_) => 1,
            Self::Conflict => 2,
            Self::Unsupported => 3,
            Self::Transport(_) => 4,
        }
    }
}

impl std::fmt::Display for AdminError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(message) | Self::Transport(message) => f.write_str(message),
            Self::Conflict => f.write_str("Namespace version conflict"),
            Self::Unsupported => f.write_str("Server does not advertise KV namespace invalidation"),
        }
    }
}

impl From<io::Error> for AdminError {
    fn from(err: io::Error) -> Self {
        Self::Transport(err.to_string())
    }
}

fn unknown_outcome(error: impl std::fmt::Display, request_id: &str) -> AdminError {
    AdminError::Transport(format!(
        "Invalidation outcome is unknown for request {request_id} ({error}). Retry only with the same inspected boot token, generation, and request ID."
    ))
}

struct NamespaceInfo {
    boot_epoch: u64,
    boot_token: String,
    generation: u64,
    manifest_count: u64,
    logical_payload_bytes: u64,
}

struct AdminConnection(BufReader<UnixStream>);

impl AdminConnection {
    fn connect(path: &str) -> Result<Self, AdminError> {
        let stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        Ok(Self(BufReader::new(stream)))
    }

    fn info(&mut self, namespace: &str) -> Result<NamespaceInfo, AdminError> {
        let fields = self.request(&["KVADMIN", "NAMESPACE", "INFO", namespace], 5)?;
        let number = |index: usize| unsigned(&fields[index]).ok_or_else(malformed_reply);
        let boot_epoch = number(0)?;
        let boot_token = fields[1].clone();
        let generation = number(2)?;
        if boot_epoch != self::boot_epoch(&boot_token).ok_or_else(malformed_reply)?
            || generation == 0
        {
            return Err(malformed_reply());
        }
        Ok(NamespaceInfo {
            boot_epoch,
            boot_token,
            generation,
            manifest_count: number(3)?,
            logical_payload_bytes: number(4)?,
        })
    }

    fn request(&mut self, args: &[&str], array_len: usize) -> Result<Vec<String>, AdminError> {
        let mut request = Vec::new();
        encode_array_header(&mut request, args.len());
        for arg in args {
            encode_bulk_string(&mut request, arg.as_bytes());
        }
        self.0.get_mut().write_all(&request)?;

        let header = self.read_header()?;
        if let Some(error) = header.strip_prefix('-') {
            return Err(if error == "ERR kv_namespace_conflict" {
                AdminError::Conflict
            } else {
                AdminError::Rejected(error.to_owned())
            });
        }
        if array_len == 0 {
            return Ok(vec![self.read_bulk(&header)?]);
        }
        if header.strip_prefix('*').and_then(unsigned) != Some(array_len as u64) {
            return Err(malformed_reply());
        }
        (0..array_len)
            .map(|_| {
                let header = self.read_header()?;
                self.read_bulk(&header)
            })
            .collect()
    }

    fn read_header(&mut self) -> Result<String, AdminError> {
        let mut line = String::new();
        self.0.by_ref().take(512).read_line(&mut line)?;
        let len = line.strip_suffix("\r\n").ok_or_else(malformed_reply)?.len();
        line.truncate(len);
        Ok(line)
    }

    fn read_bulk(&mut self, header: &str) -> Result<String, AdminError> {
        let len = header
            .strip_prefix('$')
            .and_then(unsigned)
            .filter(|&n| n <= 128 * 1024)
            .ok_or_else(malformed_reply)? as usize;
        let mut buf = vec![0; len + 2];
        self.0.read_exact(&mut buf)?;
        if !buf.ends_with(b"\r\n") {
            return Err(malformed_reply());
        }
        buf.truncate(len);
        String::from_utf8(buf).map_err(|_| malformed_reply())
    }
}

fn unsigned(field: &str) -> Option<u64> {
    (!field.is_empty() && field.bytes().all(|b| b.is_ascii_digit()))
        .then(|| field.parse().ok())
        .flatten()
}

fn boot_epoch(token: &str) -> Option<u64> {
    let (epoch, nonce) = token.split_once('.')?;
    if epoch.len() > 20
        || nonce.len() != 32
        || !nonce
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    unsigned(epoch)
}

fn malformed_reply() -> AdminError {
    AdminError::Transport("Unexpected namespace admin response".into())
}
