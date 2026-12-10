use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "kachedb-compat-{name}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

#[derive(Debug, PartialEq)]
enum Reply {
    Simple(String),
    Error(String),
    Integer(i64),
    Bulk(Option<Vec<u8>>),
    Array(Vec<Reply>),
}

struct RespClient {
    reader: BufReader<TcpStream>,
}

impl RespClient {
    fn connect(port: u16) -> std::io::Result<Self> {
        let stream = TcpStream::connect(("127.0.0.1", port))?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        Ok(Self {
            reader: BufReader::new(stream),
        })
    }

    fn cmd(&mut self, args: &[&[u8]]) -> std::io::Result<Reply> {
        let mut frame = format!("*{}\r\n", args.len()).into_bytes();
        for arg in args {
            frame.extend_from_slice(format!("${}\r\n", arg.len()).as_bytes());
            frame.extend_from_slice(arg);
            frame.extend_from_slice(b"\r\n");
        }
        self.reader.get_mut().write_all(&frame)?;
        self.reader.get_mut().flush()?;
        self.read_reply()
    }

    fn read_line(&mut self) -> std::io::Result<String> {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF reading RESP",
            ));
        }
        Ok(line.trim_end_matches(['\r', '\n']).to_string())
    }

    fn read_reply(&mut self) -> std::io::Result<Reply> {
        let line = self.read_line()?;
        let (prefix, rest) = line.split_at(1);
        match prefix {
            "+" => Ok(Reply::Simple(rest.to_string())),
            "-" => Ok(Reply::Error(rest.to_string())),
            ":" => Ok(Reply::Integer(rest.parse::<i64>().unwrap())),
            "$" => {
                let len = rest.parse::<isize>().unwrap();
                if len < 0 {
                    return Ok(Reply::Bulk(None));
                }
                let mut buf = vec![0u8; len as usize];
                self.reader.read_exact(&mut buf)?;
                let mut crlf = [0u8; 2];
                self.reader.read_exact(&mut crlf)?;
                Ok(Reply::Bulk(Some(buf)))
            }
            "*" => {
                let count = rest.parse::<usize>().unwrap();
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_reply()?);
                }
                Ok(Reply::Array(items))
            }
            other => panic!("unexpected RESP prefix {other:?} in line {line:?}"),
        }
    }
}

struct RunningServer(Child);

impl RunningServer {
    fn start(cmd: &mut Command, port: u16) -> (Self, RespClient) {
        let mut child = Self(cmd.spawn().unwrap());
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(mut client) = RespClient::connect(port)
                && matches!(client.cmd(&[b"PING"]), Ok(Reply::Simple(ref s)) if s == "PONG")
            {
                return (child, client);
            }
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "kachedb-server exited prematurely"
            );
            assert!(Instant::now() < deadline, "kachedb-server did not start");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            unsafe {
                libc::kill(self.0.id() as libc::pid_t, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if self.0.try_wait().ok().flatten().is_some() {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// C-08 backward-compatibility gate:
/// 1. Default `kv-cache-enabled no` + `--no-shm` creates ZERO files in `kv-shm-dir`.
/// 2. `INFO server` preserves `kachedb_version:<semver>` verbatim and omits `# KVCache`.
/// 3. `INFO kvcache` & `KVSTATS` emit `# KVCache` with `kv_mode:disabled` cleanly.
/// 4. Legacy `kachedb-mcp` (SET/GET/MSET/MGET/DEL/INFO server) and `kachedb-proxy`
///    (VINDEX CREATE/VADD/VSEARCH) TCP RESP commands pass without regressions.
#[test]
fn c08_legacy_default_opt_in_zero_shm_and_mcp_proxy_tcp_compat() {
    let dir = TempDir::new("c08-default");
    let shm_dir = dir.0.join("empty_shm");
    fs::create_dir_all(&shm_dir).unwrap();
    let port = free_port();
    let conf_path = dir.0.join("default.conf");
    fs::write(
        &conf_path,
        format!(
            "bind 127.0.0.1\n\
             port {port}\n\
             workers 2\n\
             pool-mb 8\n\
             shm no\n\
             snapshot no\n\
             appendonly no\n\
             kv-shm-dir {}\n",
            shm_dir.display()
        ),
    )
    .unwrap();

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kachedb-server"));
    cmd.current_dir(&dir.0)
        .args(["--config", conf_path.to_str().unwrap(), "--no-shm"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let (_server, mut client) = RunningServer::start(&mut cmd, port);

    // 1. Zero /dev/shm files created when kv-cache-enabled defaults to `no`.
    let shm_entries: Vec<_> = fs::read_dir(&shm_dir).unwrap().collect();
    assert!(
        shm_entries.is_empty(),
        "Expected 0 files in kv-shm-dir when kv-cache-enabled=no, found {shm_entries:?}"
    );

    // 2. INFO server preserves kachedb_version:<semver> verbatim and omits # KVCache.
    let info_srv = match client.cmd(&[b"INFO", b"server"]).unwrap() {
        Reply::Bulk(Some(b)) => String::from_utf8(b).unwrap(),
        other => panic!("unexpected INFO server reply: {other:?}"),
    };
    let expected_ver = format!("kachedb_version:{}", env!("CARGO_PKG_VERSION"));
    assert!(
        info_srv.contains(&expected_ver),
        "INFO server missing {expected_ver:?}: {info_srv}"
    );
    assert!(
        !info_srv.contains("# KVCache"),
        "INFO server must not include # KVCache section"
    );

    // 3. INFO kvcache and KVSTATS report kv_mode:disabled cleanly.
    for cmd_args in [
        &[b"INFO".as_slice(), b"kvcache".as_slice()][..],
        &[b"KVSTATS".as_slice()][..],
    ] {
        let info_kv = match client.cmd(cmd_args).unwrap() {
            Reply::Bulk(Some(b)) => String::from_utf8(b).unwrap(),
            other => panic!("unexpected {cmd_args:?} reply: {other:?}"),
        };
        assert!(info_kv.starts_with("# KVCache\r\n"));
        assert!(info_kv.contains("kv_proto_version:1\r\n"));
        assert!(info_kv.contains("kv_mode:disabled\r\n"));
    }

    // 4. Legacy kachedb-mcp KV + atomic MSET commands work cleanly.
    assert_eq!(
        client.cmd(&[b"SET", b"mcp:k1", b"v1"]).unwrap(),
        Reply::Simple("OK".into())
    );
    assert_eq!(
        client.cmd(&[b"GET", b"mcp:k1"]).unwrap(),
        Reply::Bulk(Some(b"v1".to_vec()))
    );
    assert_eq!(
        client
            .cmd(&[b"MSET", b"mcp:a", b"1", b"mcp:b", b"2"])
            .unwrap(),
        Reply::Simple("OK".into())
    );
    assert_eq!(
        client.cmd(&[b"MGET", b"mcp:a", b"mcp:b"]).unwrap(),
        Reply::Array(vec![
            Reply::Bulk(Some(b"1".to_vec())),
            Reply::Bulk(Some(b"2".to_vec())),
        ])
    );
    assert_eq!(client.cmd(&[b"DEL", b"mcp:k1"]).unwrap(), Reply::Integer(1));

    // 5. Legacy kachedb-proxy vector TCP RESP commands (VINDEX CREATE / VADD / VSEARCH).
    assert_eq!(
        client
            .cmd(&[
                b"VINDEX",
                b"CREATE",
                b"compat_idx",
                b"DIM",
                b"4",
                b"METRIC",
                b"COSINE"
            ])
            .unwrap(),
        Reply::Simple("OK".into())
    );
    let vec_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let vadd_reply = client
        .cmd(&[
            b"VADD",
            b"compat_idx",
            b"doc:1",
            b"4",
            &vec_bytes,
            b"PAYLOAD",
            b"payload-1",
        ])
        .unwrap();
    assert!(
        matches!(vadd_reply, Reply::Integer(1) | Reply::Simple(_)),
        "unexpected VADD reply: {vadd_reply:?}"
    );
    let search_reply = client
        .cmd(&[
            b"VSEARCH",
            b"compat_idx",
            &vec_bytes,
            b"TOPK",
            b"1",
            b"THRESHOLD",
            b"0.0",
        ])
        .unwrap();
    match search_reply {
        Reply::Array(items) => assert!(!items.is_empty(), "expected >= 1 VSEARCH match"),
        other => panic!("unexpected VSEARCH reply: {other:?}"),
    }

    // 6. Still zero SHM files after full TCP workload.
    assert!(fs::read_dir(&shm_dir).unwrap().next().is_none());
}
