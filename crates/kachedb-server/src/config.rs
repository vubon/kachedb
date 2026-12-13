//! `kachedb-server` — Server configuration and runtime options.

use std::net::SocketAddr;
use std::path::PathBuf;

use crate::aof::AppendFsync;

/// Per-size-class RAM budget weights for Tier-2 shared-memory KV arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRamClassWeights {
    /// Weight for `Kv64KB` (68 KiB stride) arena. `0` disables this class.
    pub kv_64kb: u32,
    /// Weight for `Kv256KB` (260 KiB stride) arena. `0` disables this class.
    pub kv_256kb: u32,
    /// Weight for `Kv2MB` (2,052 KiB stride) arena. `0` disables this class.
    pub kv_2mb: u32,
}

impl Default for KvRamClassWeights {
    fn default() -> Self {
        Self {
            kv_64kb: 15,
            kv_256kb: 35,
            kv_2mb: 50,
        }
    }
}

impl KvRamClassWeights {
    /// Parses a comma-separated class-weight specification such as
    /// `"64KB:15,256KB:35,2MB:50"` (or `"2MB:100"`). Unmentioned classes default to `0`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("kv-ram-class-weights must not be empty".to_string());
        }
        let mut weights = Self {
            kv_64kb: 0,
            kv_256kb: 0,
            kv_2mb: 0,
        };
        let mut seen_any = false;
        for part in trimmed.split(',') {
            let item = part.trim();
            if item.is_empty() {
                continue;
            }
            let Some((raw_class, raw_weight)) = item.split_once(':') else {
                return Err(format!(
                    "invalid kv-ram-class-weights entry '{item}': expected CLASS:WEIGHT"
                ));
            };
            let weight: u32 = raw_weight.trim().parse().map_err(|_| {
                format!(
                    "invalid weight '{}' for class '{}' in kv-ram-class-weights",
                    raw_weight.trim(),
                    raw_class.trim()
                )
            })?;
            match raw_class.trim().to_ascii_uppercase().as_str() {
                "64KB" | "KV64KB" | "0" => weights.kv_64kb = weight,
                "256KB" | "KV256KB" | "1" => weights.kv_256kb = weight,
                "2MB" | "KV2MB" | "2" => weights.kv_2mb = weight,
                other => {
                    return Err(format!(
                        "unknown KV slab class '{other}' in kv-ram-class-weights (expected 64KB, 256KB, or 2MB)"
                    ));
                }
            }
            seen_any = true;
        }
        if !seen_any {
            return Err("kv-ram-class-weights must specify at least one class".to_string());
        }
        if weights.sum() == 0 {
            return Err("kv-ram-class-weights sum must be greater than 0".to_string());
        }
        Ok(weights)
    }

    /// Returns the total weight sum across all three slab classes.
    #[inline]
    pub const fn sum(self) -> u64 {
        (self.kv_64kb as u64) + (self.kv_256kb as u64) + (self.kv_2mb as u64)
    }

    /// Returns weights ordered by class id `[Kv64KB, Kv256KB, Kv2MB]`.
    #[inline]
    pub const fn as_array(self) -> [u32; 3] {
        [self.kv_64kb, self.kv_256kb, self.kv_2mb]
    }
}

/// Boot-time configuration governing opt-in KV shared-memory arenas, Unix-socket
/// control plane, and capacity ceilings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvControlConfig {
    /// Path-safe alphanumeric instance identifier (`[A-Za-z0-9_.-]{1,128}`).
    pub instance_id: String,
    /// Opt-in KV-cache offload activation (default: `false`).
    pub kv_cache_enabled: bool,
    /// Local `AF_UNIX` control socket path (default: `/var/run/kachedb/kachedb-kv.sock`).
    pub kv_unix_socket_path: PathBuf,
    /// Backing POSIX shared-memory root directory (default: `/dev/shm`).
    pub kv_shm_dir: PathBuf,
    /// Superblock-inclusive Tier-2 RAM arena budget in MiB (default: `4096`).
    pub kv_ram_max_mb: usize,
    /// Per-class RAM budget weights (default: `64KB:15,256KB:35,2MB:50`).
    pub kv_ram_class_weights: KvRamClassWeights,
    /// High watermark percentage (default: `80`).
    pub kv_ram_high_watermark: u8,
    /// Low watermark percentage (default: `65`).
    pub kv_ram_low_watermark: u8,
    /// Promotion reserve slot percentage when NVMe is active (default: `10`, range `0..=50`).
    pub kv_ram_promotion_reserve_pct: u8,
    /// Maximum in-memory manifest/index metadata budget in MiB (default: `256`).
    pub kv_metadata_max_mb: usize,
    /// Maximum concurrent authenticated worker sessions (default: `256`).
    pub kv_max_sessions: usize,
    pub kv_max_namespaces: usize,
    /// Maximum concurrent active/quarantined slot leases (default: `65536`).
    pub kv_max_active_leases: usize,
    /// Default slot lease TTL in milliseconds (default: `30000`, min `100`).
    pub kv_lease_ttl_ms: u64,
    /// Opt-in Tier-3 NVMe warm block store activation (default: `false`).
    pub kv_nvme_enabled: bool,
    /// Directory for Tier-3 NVMe segment files (default: `/var/lib/kachedb/kv-nvme`).
    pub kv_nvme_dir: PathBuf,
    /// Aggregate on-disk ceiling across active + draining + reopening epochs in GiB (default: `64`).
    pub kv_nvme_max_gb: u64,
    /// Optional MiB override for `kv-nvme-max-mb` in small test/dev environments (`None` uses `kv_nvme_max_gb`).
    pub kv_nvme_max_mb_override: Option<u64>,
    /// Dedicated async NVMe I/O worker threads (default: `2`).
    pub kv_nvme_io_threads: usize,
    /// Enable `O_DIRECT` (Linux) / `F_NOCACHE` (macOS) with logged fallback (default: `true`).
    pub kv_nvme_direct_io: bool,
    /// Consecutive device I/O errors before tripping to `runtime_degraded` (default: `16`).
    pub kv_nvme_error_threshold: u32,
    /// Maximum queued spill + promotion operations (default: `1024`).
    pub kv_spill_queue_depth: usize,
    /// Maximum concurrent in-flight spill + promotion bytes in MiB (default: `256`).
    pub kv_nvme_max_inflight_mb: usize,
}

impl Default for KvControlConfig {
    fn default() -> Self {
        Self {
            instance_id: "0".to_string(),
            kv_cache_enabled: false,
            kv_unix_socket_path: PathBuf::from("/var/run/kachedb/kachedb-kv.sock"),
            kv_shm_dir: PathBuf::from("/dev/shm"),
            kv_ram_max_mb: 4096,
            kv_ram_class_weights: KvRamClassWeights::default(),
            kv_ram_high_watermark: 80,
            kv_ram_low_watermark: 65,
            kv_ram_promotion_reserve_pct: 10,
            kv_metadata_max_mb: 256,
            kv_max_sessions: 256,
            kv_max_namespaces: 1024,
            kv_max_active_leases: 65_536,
            kv_lease_ttl_ms: 30_000,
            kv_nvme_enabled: false,
            kv_nvme_dir: PathBuf::from("/var/lib/kachedb/kv-nvme"),
            kv_nvme_max_gb: 64,
            kv_nvme_max_mb_override: None,
            kv_nvme_io_threads: 2,
            kv_nvme_direct_io: true,
            kv_nvme_error_threshold: 16,
            kv_spill_queue_depth: 1024,
            kv_nvme_max_inflight_mb: 256,
        }
    }
}

impl KvControlConfig {
    /// Returns the effective aggregate NVMe disk byte cap (`kv_nvme_max_mb_override` or `kv_nvme_max_gb * GiB`).
    pub fn effective_nvme_max_bytes(&self) -> Result<u64, String> {
        if let Some(mb) = self.kv_nvme_max_mb_override {
            if mb == 0 {
                return Err("kv-nvme-max-mb must be >= 1".to_string());
            }
            mb.checked_mul(1024 * 1024)
                .ok_or_else(|| "kv-nvme-max-mb byte overflow".to_string())
        } else {
            if self.kv_nvme_max_gb == 0 {
                return Err("kv-nvme-max-gb must be >= 1".to_string());
            }
            self.kv_nvme_max_gb
                .checked_mul(1024 * 1024 * 1024)
                .ok_or_else(|| "kv-nvme-max-gb byte overflow".to_string())
        }
    }

    /// Validates all `KvControlConfig` invariants (`BR1.1`, §3.5).
    pub fn validate(&self) -> Result<(), String> {
        if self.instance_id.is_empty()
            || self.instance_id.len() > 128
            || self.instance_id == "."
            || self.instance_id == ".."
            || !self
                .instance_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Err(format!(
                "invalid instance-id '{}': must match [A-Za-z0-9_.-]{{1,128}} and not be '.' or '..'",
                self.instance_id
            ));
        }

        if self.kv_ram_max_mb == 0 {
            return Err("kv-ram-max-mb must be >= 1".to_string());
        }

        if self.kv_ram_class_weights.sum() == 0 {
            return Err("kv-ram-class-weights sum must be > 0".to_string());
        }

        if self.kv_ram_low_watermark == 0
            || self.kv_ram_high_watermark > 100
            || self.kv_ram_low_watermark >= self.kv_ram_high_watermark
        {
            return Err(format!(
                "invalid KV RAM watermarks: low={} high={} (require 0 < low < high <= 100)",
                self.kv_ram_low_watermark, self.kv_ram_high_watermark
            ));
        }

        if self.kv_ram_promotion_reserve_pct > 50 {
            return Err(format!(
                "invalid kv-ram-promotion-reserve-pct {}: must be in 0..=50",
                self.kv_ram_promotion_reserve_pct
            ));
        }

        if self.kv_metadata_max_mb == 0 {
            return Err("kv-metadata-max-mb must be >= 1".to_string());
        }

        if self.kv_max_namespaces == 0 {
            return Err("kv-max-namespaces must be >= 1".to_string());
        }
        if self.kv_max_sessions == 0 {
            return Err("kv-max-sessions must be >= 1".to_string());
        }

        if self.kv_max_active_leases == 0 {
            return Err("kv-max-active-leases must be >= 1".to_string());
        }

        if self.kv_lease_ttl_ms < 100 {
            return Err(format!(
                "invalid kv-lease-ttl-ms {}: must be >= 100",
                self.kv_lease_ttl_ms
            ));
        }

        let _ = self.effective_nvme_max_bytes()?;

        if self.kv_nvme_dir.as_os_str().is_empty() {
            return Err("kv-nvme-dir must not be empty".to_string());
        }
        if self.kv_nvme_io_threads == 0 {
            return Err("kv-nvme-io-threads must be >= 1".to_string());
        }
        if self.kv_nvme_error_threshold == 0 {
            return Err("kv-nvme-error-threshold must be >= 1".to_string());
        }
        if self.kv_spill_queue_depth == 0 {
            return Err("kv-spill-queue-depth must be >= 1".to_string());
        }
        if self.kv_nvme_max_inflight_mb == 0 {
            return Err("kv-nvme-max-inflight-mb must be >= 1".to_string());
        }

        Ok(())
    }
}

/// Server configuration options.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Optional path to loaded configuration file.
    pub config_path: Option<PathBuf>,
    /// Listening TCP socket address.
    pub bind_addr: SocketAddr,
    /// Number of worker threads (default: available physical/logical CPU cores).
    pub num_workers: usize,
    /// Slab pool memory capacity per worker core in megabytes.
    pub pool_mb_per_core: usize,
    /// Maximum simultaneous client connections (default: 10,000).
    pub maxclients: usize,
    /// Legacy POSIX shared memory flag preserved for config/CLI backward compatibility.
    pub shm_enabled: bool,
    /// Opt-in KV-cache shared-memory offload and Unix control plane configuration.
    pub kv: KvControlConfig,
    /// Enable Append-Only File (AOF) persistence.
    pub aof_enabled: bool,
    pub aof_repair: bool,
    /// Path to the `.kaof` log file.
    pub aof_path: PathBuf,
    /// AOF fsync policy (always, everysec, no).
    pub appendfsync: AppendFsync,
    /// Path to TLS server certificate PEM file.
    pub tls_cert_path: Option<PathBuf>,
    /// Path to TLS private key PEM file.
    pub tls_key_path: Option<PathBuf>,
    /// Optional path to TLS CA certificate PEM file for client mTLS.
    pub tls_ca_path: Option<PathBuf>,
    /// Optional password required to authenticate via AUTH command.
    pub requirepass: Option<String>,
    /// Enable periodic background snapshotting (dump.kdb).
    pub snapshot_enabled: bool,
    /// Path to the binary snapshot file.
    pub snapshot_path: PathBuf,
    /// Snapshot interval in seconds (default: 300).
    pub snapshot_interval_secs: u64,
    /// Enable snapshot encryption-at-rest.
    pub snapshot_encryption_enabled: bool,
    /// Cipher suite for snapshot encryption (aes-256-gcm or chacha20-poly1305).
    pub snapshot_encryption_cipher: crate::crypto::CipherSuite,
    /// Plaintext passphrase or 64-char hex key for snapshot encryption.
    pub snapshot_encryption_key: Option<String>,
    /// Path to a 32-byte raw binary key or key file for snapshot encryption.
    pub snapshot_encryption_key_path: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let default_cores = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);

        Self {
            config_path: None,
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 6379)),
            num_workers: default_cores,
            pool_mb_per_core: 64,
            maxclients: 10_000,
            shm_enabled: true,
            kv: KvControlConfig::default(),
            aof_enabled: false,
            aof_repair: false,
            aof_path: PathBuf::from("kachedb.aof"),
            appendfsync: AppendFsync::EverySec,
            tls_cert_path: None,
            tls_key_path: None,
            tls_ca_path: None,
            requirepass: None,
            snapshot_enabled: true,
            snapshot_path: PathBuf::from("dump.kdb"),
            snapshot_interval_secs: 300,
            snapshot_encryption_enabled: false,
            snapshot_encryption_cipher: crate::crypto::CipherSuite::Aes256Gcm,
            snapshot_encryption_key: None,
            snapshot_encryption_key_path: None,
        }
    }
}

impl ServerConfig {
    /// Returns the active `SnapshotEncryptionConfig` from these server settings.
    pub fn snapshot_encryption_config(&self) -> crate::snapshot::SnapshotEncryptionConfig {
        crate::snapshot::SnapshotEncryptionConfig {
            enabled: self.snapshot_encryption_enabled,
            cipher: self.snapshot_encryption_cipher,
            key: self.snapshot_encryption_key.clone(),
            key_file: self.snapshot_encryption_key_path.clone(),
        }
    }

    /// Loads directives from a configuration file into this `ServerConfig`.
    pub fn load_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read config file '{:?}': {e}", path))?;

        self.config_path = Some(path.to_path_buf());
        self.load_str(&content)
    }

    /// Parses configuration directives from a string.
    pub fn load_str(&mut self, content: &str) -> Result<(), String> {
        for (line_num, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
                continue;
            }

            // Split into directive and value (by '=' or whitespace)
            let parts: Vec<&str> = if let Some((k, v)) = trimmed.split_once('=') {
                vec![k.trim(), v.trim()]
            } else {
                trimmed.split_whitespace().collect()
            };

            if parts.is_empty() {
                continue;
            }

            let key = parts[0].to_lowercase();
            let value = if parts.len() > 1 {
                // If value is quoted, strip quotes
                let raw_val = parts[1..].join(" ");
                let val_trimmed = raw_val.trim();
                if (val_trimmed.starts_with('"') && val_trimmed.ends_with('"'))
                    || (val_trimmed.starts_with('\'') && val_trimmed.ends_with('\''))
                {
                    val_trimmed[1..val_trimmed.len() - 1].to_string()
                } else {
                    val_trimmed.to_string()
                }
            } else {
                String::new()
            };

            match key.as_str() {
                "bind" => {
                    if let Ok(ip) = value.parse::<std::net::IpAddr>() {
                        self.bind_addr.set_ip(ip);
                    } else if let Ok(addr) = value.parse::<SocketAddr>() {
                        self.bind_addr = addr;
                    } else {
                        return Err(format!(
                            "Invalid bind address '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "port" => {
                    if let Ok(port) = value.parse::<u16>() {
                        self.bind_addr.set_port(port);
                    } else {
                        return Err(format!("Invalid port '{value}' on line {}", line_num + 1));
                    }
                }
                "workers" => {
                    if let Ok(w) = value.parse::<usize>() {
                        self.num_workers = if w == 0 {
                            std::thread::available_parallelism()
                                .map(|p| p.get())
                                .unwrap_or(1)
                        } else {
                            w
                        };
                    } else {
                        return Err(format!(
                            "Invalid workers '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "pool-mb" | "pool_mb" | "pool_mb_per_core" => {
                    if let Ok(mb) = value.parse::<usize>() {
                        self.pool_mb_per_core = mb;
                    } else {
                        return Err(format!(
                            "Invalid pool-mb '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "maxclients" => {
                    if let Ok(mc) = value.parse::<usize>() {
                        self.maxclients = mc;
                    } else {
                        return Err(format!(
                            "Invalid maxclients '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "shm" => {
                    self.shm_enabled =
                        matches!(value.to_lowercase().as_str(), "yes" | "true" | "1");
                }
                "appendonly" | "aof" => {
                    self.aof_enabled =
                        matches!(value.to_lowercase().as_str(), "yes" | "true" | "1");
                }
                "appendfilename" | "aof-file" | "aof_file" => {
                    self.aof_path = PathBuf::from(&value);
                }
                "appendfsync" => {
                    if let Some(p) = AppendFsync::parse(&value) {
                        self.appendfsync = p;
                    } else {
                        return Err(format!(
                            "Invalid appendfsync '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "tls-cert" | "tls_cert" => {
                    self.tls_cert_path = Some(PathBuf::from(&value));
                }
                "tls-key" | "tls_key" => {
                    self.tls_key_path = Some(PathBuf::from(&value));
                }
                "tls-ca" | "tls_ca" => {
                    self.tls_ca_path = Some(PathBuf::from(&value));
                }
                "requirepass" => {
                    if !value.is_empty() {
                        self.requirepass = Some(value);
                    }
                }
                "snapshot" | "snapshot-enabled" | "snapshot_enabled" => {
                    self.snapshot_enabled =
                        matches!(value.to_lowercase().as_str(), "yes" | "true" | "1");
                }
                "dbfilename" | "snapshot-file" | "snapshot_file" | "snapshot-path" => {
                    self.snapshot_path = PathBuf::from(&value);
                }
                "snapshot-interval" | "snapshot_interval" | "save-interval" => {
                    if let Ok(interval) = value.parse::<u64>() {
                        self.snapshot_interval_secs = interval;
                    } else {
                        return Err(format!(
                            "Invalid snapshot-interval '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "snapshot-encryption" | "snapshot_encryption" => {
                    self.snapshot_encryption_enabled =
                        matches!(value.to_lowercase().as_str(), "yes" | "true" | "1");
                }
                "snapshot-encryption-cipher" | "snapshot_encryption_cipher" | "snapshot-cipher" => {
                    if let Ok(c) = crate::crypto::CipherSuite::from_str_name(&value) {
                        self.snapshot_encryption_cipher = c;
                    } else {
                        return Err(format!(
                            "Invalid snapshot cipher '{value}' on line {}",
                            line_num + 1
                        ));
                    }
                }
                "snapshot-encryption-key" | "snapshot_encryption_key" | "snapshot-key" => {
                    if !value.is_empty() {
                        self.snapshot_encryption_key = Some(value);
                    }
                }
                "snapshot-encryption-key-file"
                | "snapshot_encryption_key_file"
                | "snapshot-key-file"
                | "snapshot-key-path" => {
                    if !value.is_empty() {
                        self.snapshot_encryption_key_path = Some(PathBuf::from(&value));
                    }
                }
                "instance-id" | "instance_id" => {
                    self.kv.instance_id = value;
                }
                "kv-cache-enabled" | "kv_cache_enabled" => {
                    self.kv.kv_cache_enabled = parse_bool_directive(&value, &key, line_num + 1)?;
                }
                "kv-unix-socket"
                | "kv_unix_socket"
                | "kv-unix-socket-path"
                | "kv_unix_socket_path" => {
                    if value.is_empty() {
                        return Err(format!("Invalid {key} '' on line {}", line_num + 1));
                    }
                    self.kv.kv_unix_socket_path = PathBuf::from(&value);
                }
                "kv-shm-dir" | "kv_shm_dir" => {
                    if value.is_empty() {
                        return Err(format!("Invalid {key} '' on line {}", line_num + 1));
                    }
                    self.kv.kv_shm_dir = PathBuf::from(&value);
                }
                "kv-ram-max-mb" | "kv_ram_max_mb" => {
                    self.kv.kv_ram_max_mb = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-ram-class-weights" | "kv_ram_class_weights" => {
                    self.kv.kv_ram_class_weights =
                        KvRamClassWeights::parse(&value).map_err(|e| {
                            format!("Invalid {key} '{value}' on line {}: {e}", line_num + 1)
                        })?;
                }
                "kv-ram-high-watermark" | "kv_ram_high_watermark" => {
                    self.kv.kv_ram_high_watermark = value
                        .parse::<u8>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-ram-low-watermark" | "kv_ram_low_watermark" => {
                    self.kv.kv_ram_low_watermark = value
                        .parse::<u8>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-ram-promotion-reserve-pct" | "kv_ram_promotion_reserve_pct" => {
                    self.kv.kv_ram_promotion_reserve_pct = value
                        .parse::<u8>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-metadata-max-mb" | "kv_metadata_max_mb" => {
                    self.kv.kv_metadata_max_mb = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-max-namespaces" | "kv_max_namespaces" => {
                    self.kv.kv_max_namespaces = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-max-sessions" | "kv_max_sessions" => {
                    self.kv.kv_max_sessions = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-max-active-leases" | "kv_max_active_leases" => {
                    self.kv.kv_max_active_leases = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-lease-ttl-ms" | "kv_lease_ttl_ms" => {
                    self.kv.kv_lease_ttl_ms = value
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-nvme-enabled" | "kv_nvme_enabled" => {
                    self.kv.kv_nvme_enabled = parse_bool_directive(&value, &key, line_num + 1)?;
                }
                "kv-nvme-dir" | "kv_nvme_dir" => {
                    if value.is_empty() {
                        return Err(format!("Invalid {key} '' on line {}", line_num + 1));
                    }
                    self.kv.kv_nvme_dir = PathBuf::from(&value);
                }
                "kv-nvme-max-gb" | "kv_nvme_max_gb" => {
                    self.kv.kv_nvme_max_gb = value
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                    self.kv.kv_nvme_max_mb_override = None;
                }
                "kv-nvme-max-mb" | "kv_nvme_max_mb" => {
                    let mb = value
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                    self.kv.kv_nvme_max_mb_override = Some(mb);
                }
                "kv-nvme-io-threads" | "kv_nvme_io_threads" => {
                    self.kv.kv_nvme_io_threads = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-nvme-direct-io" | "kv_nvme_direct_io" => {
                    self.kv.kv_nvme_direct_io = parse_bool_directive(&value, &key, line_num + 1)?;
                }
                "kv-nvme-error-threshold" | "kv_nvme_error_threshold" => {
                    self.kv.kv_nvme_error_threshold = value
                        .parse::<u32>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-spill-queue-depth" | "kv_spill_queue_depth" => {
                    self.kv.kv_spill_queue_depth = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                "kv-nvme-max-inflight-mb" | "kv_nvme_max_inflight_mb" => {
                    self.kv.kv_nvme_max_inflight_mb = value
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid {key} '{value}' on line {}", line_num + 1))?;
                }
                other => {
                    log::warn!(
                        "Unknown config directive '{other}' on line {}",
                        line_num + 1
                    );
                }
            }
        }

        self.kv.validate()?;
        Ok(())
    }

    /// Parses configuration from command line arguments, loading any specified config file first.
    pub fn parse_args() -> Self {
        let args: Vec<String> = std::env::args().collect();
        match Self::parse_args_from(&args) {
            Ok(Some(config)) => config,
            Ok(None) => {
                print_help();
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("⚠️ Configuration error: {e}");
                std::process::exit(1);
            }
        }
    }

    /// Parses configuration from an explicit argument slice.
    /// Returns `Ok(None)` when `--help` / `-h` is requested.
    pub fn parse_args_from(args: &[String]) -> Result<Option<Self>, String> {
        let mut config = Self::default();

        // Pass 1: check for config file flag (-c / --config)
        let mut i = 1;
        while i < args.len() {
            if (args[i] == "--config" || args[i] == "-c") && i + 1 < args.len() {
                let path = PathBuf::from(&args[i + 1]);
                config.load_file(&path)?;
                break;
            }
            i += 1;
        }

        // Pass 2: parse CLI flags (which take precedence over config file values)
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--config" | "-c" if i + 1 < args.len() => {
                    i += 2;
                }
                "--bind" | "-b" if i + 1 < args.len() => {
                    if let Ok(addr) = args[i + 1].parse() {
                        config.bind_addr = addr;
                    }
                    i += 2;
                }
                "--port" | "-p" if i + 1 < args.len() => {
                    if let Ok(port) = args[i + 1].parse::<u16>() {
                        config.bind_addr.set_port(port);
                    }
                    i += 2;
                }
                "--workers" | "-w" if i + 1 < args.len() => {
                    if let Ok(w) = args[i + 1].parse::<usize>() {
                        config.num_workers = if w == 0 {
                            std::thread::available_parallelism()
                                .map(|p| p.get())
                                .unwrap_or(1)
                        } else {
                            w
                        };
                    }
                    i += 2;
                }
                "--pool-mb" if i + 1 < args.len() => {
                    if let Ok(mb) = args[i + 1].parse() {
                        config.pool_mb_per_core = mb;
                    }
                    i += 2;
                }
                "--maxclients" if i + 1 < args.len() => {
                    if let Ok(mc) = args[i + 1].parse() {
                        config.maxclients = mc;
                    }
                    i += 2;
                }
                "--no-shm" => {
                    config.shm_enabled = false;
                    i += 1;
                }
                "--instance-id" if i + 1 < args.len() => {
                    config.kv.instance_id = args[i + 1].clone();
                    i += 2;
                }
                "--kv-cache-enabled" => {
                    if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        config.kv.kv_cache_enabled =
                            parse_bool_cli(&args[i + 1], "--kv-cache-enabled")?;
                        i += 2;
                    } else {
                        config.kv.kv_cache_enabled = true;
                        i += 1;
                    }
                }
                "--no-kv-cache" => {
                    config.kv.kv_cache_enabled = false;
                    i += 1;
                }
                "--kv-unix-socket" if i + 1 < args.len() => {
                    config.kv.kv_unix_socket_path = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--kv-shm-dir" if i + 1 < args.len() => {
                    config.kv.kv_shm_dir = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--kv-ram-max-mb" if i + 1 < args.len() => {
                    config.kv.kv_ram_max_mb = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-ram-max-mb '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-ram-class-weights" if i + 1 < args.len() => {
                    config.kv.kv_ram_class_weights = KvRamClassWeights::parse(&args[i + 1])?;
                    i += 2;
                }
                "--kv-ram-high-watermark" if i + 1 < args.len() => {
                    config.kv.kv_ram_high_watermark = args[i + 1].parse().map_err(|_| {
                        format!("invalid --kv-ram-high-watermark '{}'", args[i + 1])
                    })?;
                    i += 2;
                }
                "--kv-ram-low-watermark" if i + 1 < args.len() => {
                    config.kv.kv_ram_low_watermark = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-ram-low-watermark '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-ram-promotion-reserve-pct" if i + 1 < args.len() => {
                    config.kv.kv_ram_promotion_reserve_pct = args[i + 1].parse().map_err(|_| {
                        format!("invalid --kv-ram-promotion-reserve-pct '{}'", args[i + 1])
                    })?;
                    i += 2;
                }
                "--kv-metadata-max-mb" if i + 1 < args.len() => {
                    config.kv.kv_metadata_max_mb = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-metadata-max-mb '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-max-namespaces" if i + 1 < args.len() => {
                    config.kv.kv_max_namespaces = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-max-namespaces '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-max-sessions" if i + 1 < args.len() => {
                    config.kv.kv_max_sessions = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-max-sessions '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-max-active-leases" if i + 1 < args.len() => {
                    config.kv.kv_max_active_leases = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-max-active-leases '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-lease-ttl-ms" if i + 1 < args.len() => {
                    config.kv.kv_lease_ttl_ms = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-lease-ttl-ms '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-nvme-enabled" => {
                    if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        config.kv.kv_nvme_enabled =
                            parse_bool_cli(&args[i + 1], "--kv-nvme-enabled")?;
                        i += 2;
                    } else {
                        config.kv.kv_nvme_enabled = true;
                        i += 1;
                    }
                }
                "--no-kv-nvme" => {
                    config.kv.kv_nvme_enabled = false;
                    i += 1;
                }
                "--kv-nvme-dir" if i + 1 < args.len() => {
                    config.kv.kv_nvme_dir = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--kv-nvme-max-gb" if i + 1 < args.len() => {
                    config.kv.kv_nvme_max_gb = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-nvme-max-gb '{}'", args[i + 1]))?;
                    config.kv.kv_nvme_max_mb_override = None;
                    i += 2;
                }
                "--kv-nvme-max-mb" if i + 1 < args.len() => {
                    let mb: u64 = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-nvme-max-mb '{}'", args[i + 1]))?;
                    config.kv.kv_nvme_max_mb_override = Some(mb);
                    i += 2;
                }
                "--kv-nvme-io-threads" if i + 1 < args.len() => {
                    config.kv.kv_nvme_io_threads = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-nvme-io-threads '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-nvme-direct-io" => {
                    if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        config.kv.kv_nvme_direct_io =
                            parse_bool_cli(&args[i + 1], "--kv-nvme-direct-io")?;
                        i += 2;
                    } else {
                        config.kv.kv_nvme_direct_io = true;
                        i += 1;
                    }
                }
                "--kv-nvme-error-threshold" if i + 1 < args.len() => {
                    config.kv.kv_nvme_error_threshold = args[i + 1].parse().map_err(|_| {
                        format!("invalid --kv-nvme-error-threshold '{}'", args[i + 1])
                    })?;
                    i += 2;
                }
                "--kv-spill-queue-depth" if i + 1 < args.len() => {
                    config.kv.kv_spill_queue_depth = args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --kv-spill-queue-depth '{}'", args[i + 1]))?;
                    i += 2;
                }
                "--kv-nvme-max-inflight-mb" if i + 1 < args.len() => {
                    config.kv.kv_nvme_max_inflight_mb = args[i + 1].parse().map_err(|_| {
                        format!("invalid --kv-nvme-max-inflight-mb '{}'", args[i + 1])
                    })?;
                    i += 2;
                }
                "--aof-repair" => {
                    config.aof_repair = true;
                    i += 1;
                }
                "--aof" => {
                    config.aof_enabled = true;
                    i += 1;
                }
                "--aof-file" if i + 1 < args.len() => {
                    config.aof_path = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--appendfsync" if i + 1 < args.len() => {
                    if let Some(p) = AppendFsync::parse(&args[i + 1]) {
                        config.appendfsync = p;
                    }
                    i += 2;
                }
                "--tls-cert" if i + 1 < args.len() => {
                    config.tls_cert_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--tls-key" if i + 1 < args.len() => {
                    config.tls_key_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--tls-ca" if i + 1 < args.len() => {
                    config.tls_ca_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--requirepass" if i + 1 < args.len() => {
                    config.requirepass = Some(args[i + 1].clone());
                    i += 2;
                }
                "--no-snapshot" => {
                    config.snapshot_enabled = false;
                    i += 1;
                }
                "--snapshot" => {
                    config.snapshot_enabled = true;
                    i += 1;
                }
                "--dbfilename" | "--snapshot-file" if i + 1 < args.len() => {
                    config.snapshot_path = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--snapshot-interval" if i + 1 < args.len() => {
                    if let Ok(sec) = args[i + 1].parse() {
                        config.snapshot_interval_secs = sec;
                    }
                    i += 2;
                }
                "--snapshot-encryption" => {
                    config.snapshot_encryption_enabled = true;
                    i += 1;
                }
                "--no-snapshot-encryption" => {
                    config.snapshot_encryption_enabled = false;
                    i += 1;
                }
                "--snapshot-cipher" if i + 1 < args.len() => {
                    if let Ok(c) = crate::crypto::CipherSuite::from_str_name(&args[i + 1]) {
                        config.snapshot_encryption_cipher = c;
                    }
                    i += 2;
                }
                "--snapshot-key" if i + 1 < args.len() => {
                    config.snapshot_encryption_key = Some(args[i + 1].clone());
                    i += 2;
                }
                "--snapshot-key-file" if i + 1 < args.len() => {
                    config.snapshot_encryption_key_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--help" | "-h" => {
                    return Ok(None);
                }
                other => {
                    return Err(format!("unknown or missing-value CLI argument '{other}'"));
                }
            }
        }

        config.kv.validate()?;
        Ok(Some(config))
    }
}

fn parse_bool_directive(value: &str, key: &str, line: usize) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "yes" | "true" | "1" => Ok(true),
        "no" | "false" | "0" => Ok(false),
        _ => Err(format!(
            "Invalid boolean for {key} '{value}' on line {line}"
        )),
    }
}

fn parse_bool_cli(value: &str, flag: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "yes" | "true" | "1" => Ok(true),
        "no" | "false" | "0" => Ok(false),
        _ => Err(format!("Invalid boolean for {flag} '{value}'")),
    }
}

fn print_help() {
    println!(
        r#"
  _  __           _          _____  ____  
 | |/ /          | |        |  __ \|  _ \ 
 | ' / __ _  ___ | |__   ___| |  | | |_) |
 |  < / _` |/ __|| '_ \ / _ \ |  | |  _ < 
 | . \ (_| | (__ | | | |  __/ |__| | |_) |
 |_|\_\__,_|\___||_| |_|\___|_____/|____/ 

 KacheDB: The Zero-Copy Redis-Compatible & LLM KV-Cache Storage Engine

 USAGE:
     kachedb-server [OPTIONS]

 OPTIONS:
     -c, --config <PATH>           Path to kachedb.conf configuration file
     -b, --bind <ADDR>             Bind address (default: 127.0.0.1:6379)
     -p, --port <PORT>             TCP listening port (default: 6379)
     -w, --workers <N>             Number of worker threads (default: CPU core count)
         --pool-mb <MB>            Slab memory pool capacity per core in MB (default: 64)
         --maxclients <N>          Maximum simultaneous client connections (default: 10000)
         --no-shm                  Disable POSIX shared memory (/dev/shm) IPC
         --aof                     Enable Append-Only File (AOF) persistence
         --aof-repair              Back up a damaged AOF and truncate to its last valid frame
         --aof-file <PATH>         Path to AOF log file (default: kachedb.aof)
         --appendfsync <POLICY>    AOF fsync policy: always, everysec, no (default: everysec)
         --snapshot-encryption     Enable snapshot encryption-at-rest
         --no-snapshot-encryption  Disable snapshot encryption-at-rest
         --snapshot-cipher <CIPH>  Cipher suite: aes-256-gcm or chacha20-poly1305
         --snapshot-key <KEY>      Passphrase or 64-char hex key for snapshot encryption
         --snapshot-key-file <PTH> Path to 32-byte key file for snapshot encryption
         --tls-cert <PATH>         Path to TLS certificate PEM file
         --tls-key <PATH>          Path to TLS private key PEM file
         --tls-ca <PATH>           Path to TLS CA PEM file (enables mTLS)
         --requirepass <PASS>      Require authentication password via AUTH
         --instance-id <ID>        Unique instance ID for KV SHM arena naming
         --kv-cache-enabled        Enable hierarchical KV-cache offloader (Tier 2 SHM)
         --no-kv-cache             Disable hierarchical KV-cache offloader
         --kv-unix-socket <PATH>   AF_UNIX control socket path for KV-cache commands
         --kv-shm-dir <DIR>        Directory for KV-cache POSIX shared-memory arenas
         --kv-ram-max-mb <MB>      Total Tier-2 RAM arena budget in MB (default: 4096)
         --kv-ram-class-weights <W>  Class weights "64KB:15,256KB:35,2MB:50"
         --kv-ram-high-watermark <P> RAM high watermark percentage (default: 80)
         --kv-ram-low-watermark <P>  RAM low watermark percentage (default: 65)
         --kv-ram-promotion-reserve-pct <P> Promotion reserve percentage (default: 10)
         --kv-metadata-max-mb <MB> Maximum KV manifest metadata budget in MB (default: 256)
         --kv-max-namespaces <N>   Maximum KV namespaces registered per boot (default: 1024)
         --kv-max-sessions <N>     Maximum concurrent KV worker sessions (default: 256)
         --kv-max-active-leases <N> Maximum concurrent KV read/write leases (default: 65536)
         --kv-lease-ttl-ms <MS>    KV lease TTL in milliseconds (default: 30000)
         --kv-nvme-enabled         Enable Tier-3 NVMe warm block store (default: disabled)
         --no-kv-nvme              Disable Tier-3 NVMe warm block store
         --kv-nvme-dir <DIR>       Directory for Tier-3 NVMe segment files
         --kv-nvme-max-gb <GB>     Aggregate Tier-3 NVMe disk ceiling in GiB (default: 64)
         --kv-nvme-max-mb <MB>     Override aggregate Tier-3 NVMe disk ceiling in MiB
         --kv-nvme-io-threads <N>  Dedicated async NVMe I/O worker threads (default: 2)
         --kv-nvme-direct-io <B>   Enable O_DIRECT / F_NOCACHE with fallback (default: yes)
         --kv-nvme-error-threshold <N> Consecutive device errors before degrade (default: 16)
         --kv-spill-queue-depth <N> Max queued spill + promotion ops (default: 1024)
         --kv-nvme-max-inflight-mb <MB> Max concurrent in-flight NVMe bytes in MiB (default: 256)
     -h, --help                    Print this help information
"#
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_defaults() {
        let cfg = ServerConfig::default();
        assert_eq!(cfg.bind_addr.port(), 6379);
        assert_eq!(cfg.maxclients, 10_000);
        assert_eq!(cfg.pool_mb_per_core, 64);
        assert!(cfg.shm_enabled);
        assert!(!cfg.aof_enabled);
    }

    #[test]
    fn test_load_file_parsing() {
        let sample_conf = r#"
# KacheDB Sample Config
port 6380
bind 0.0.0.0
workers 2
pool-mb 80
maxclients 5000
shm no
appendonly yes
appendfilename custom.aof
appendfsync always
requirepass "supersecret"
"#;

        let mut cfg = ServerConfig::default();
        cfg.load_str(sample_conf).unwrap();

        assert_eq!(cfg.bind_addr.port(), 6380);
        assert_eq!(cfg.bind_addr.ip().to_string(), "0.0.0.0");
        assert_eq!(cfg.num_workers, 2);
        assert_eq!(cfg.pool_mb_per_core, 80);
        assert_eq!(cfg.maxclients, 5000);
        assert!(!cfg.shm_enabled);
        assert!(cfg.aof_enabled);
        assert_eq!(cfg.aof_path, PathBuf::from("custom.aof"));
        assert_eq!(cfg.appendfsync, AppendFsync::Always);
        assert_eq!(cfg.requirepass.as_deref(), Some("supersecret"));

        // Also test file I/O
        let temp_path = std::env::temp_dir().join("kachedb_test_config.conf");
        std::fs::write(&temp_path, sample_conf).unwrap();
        let mut file_cfg = ServerConfig::default();
        file_cfg.load_file(&temp_path).unwrap();
        let _ = std::fs::remove_file(&temp_path);
        assert_eq!(file_cfg.bind_addr.port(), 6380);
        assert_eq!(file_cfg.maxclients, 5000);
    }

    #[test]
    fn test_canonical_kachedb_conf() {
        let root_conf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../kachedb.conf");
        if root_conf.exists() {
            let mut cfg = ServerConfig::default();
            cfg.load_file(&root_conf)
                .expect("canonical kachedb.conf must parse successfully");
            assert_eq!(cfg.bind_addr.port(), 6379);
            assert_eq!(cfg.maxclients, 10000);
            assert!(cfg.shm_enabled);
            assert!(!cfg.aof_enabled);
        }
    }

    #[test]
    fn test_snapshot_encryption_config_parsing() {
        let conf = r#"
snapshot-encryption yes
snapshot-encryption-cipher chacha20-poly1305
snapshot-encryption-key "super_secret_test_pass"
snapshot-encryption-key-file /tmp/kachedb.key
"#;
        let mut cfg = ServerConfig::default();
        cfg.load_str(conf).unwrap();
        assert!(cfg.snapshot_encryption_enabled);
        assert_eq!(
            cfg.snapshot_encryption_cipher,
            crate::crypto::CipherSuite::ChaCha20Poly1305
        );
        assert_eq!(
            cfg.snapshot_encryption_key.as_deref(),
            Some("super_secret_test_pass")
        );
        assert_eq!(
            cfg.snapshot_encryption_key_path.as_deref(),
            Some(std::path::Path::new("/tmp/kachedb.key"))
        );

        let enc_cfg = cfg.snapshot_encryption_config();
        assert!(enc_cfg.enabled);
        assert_eq!(enc_cfg.cipher, crate::crypto::CipherSuite::ChaCha20Poly1305);
    }

    #[test]
    fn test_kv_control_config_defaults_and_directives() {
        let cfg = ServerConfig::default();
        assert_eq!(cfg.kv.instance_id, "0");
        assert!(!cfg.kv.kv_cache_enabled);
        assert_eq!(
            cfg.kv.kv_unix_socket_path,
            PathBuf::from("/var/run/kachedb/kachedb-kv.sock")
        );
        assert_eq!(cfg.kv.kv_shm_dir, PathBuf::from("/dev/shm"));
        assert_eq!(cfg.kv.kv_ram_max_mb, 4096);
        assert_eq!(cfg.kv.kv_ram_class_weights.as_array(), [15, 35, 50]);
        assert_eq!(cfg.kv.kv_ram_high_watermark, 80);
        assert_eq!(cfg.kv.kv_ram_low_watermark, 65);
        assert_eq!(cfg.kv.kv_ram_promotion_reserve_pct, 10);
        assert_eq!(cfg.kv.kv_metadata_max_mb, 256);
        assert_eq!(cfg.kv.kv_max_sessions, 256);
        assert_eq!(cfg.kv.kv_max_namespaces, 1024);
        assert_eq!(cfg.kv.kv_max_active_leases, 65_536);
        assert_eq!(cfg.kv.kv_lease_ttl_ms, 30_000);
        assert!(!cfg.kv.kv_nvme_enabled);
        assert_eq!(
            cfg.kv.kv_nvme_dir,
            PathBuf::from("/var/lib/kachedb/kv-nvme")
        );
        assert_eq!(cfg.kv.kv_nvme_max_gb, 64);
        assert_eq!(cfg.kv.kv_nvme_io_threads, 2);
        assert!(cfg.kv.kv_nvme_direct_io);
        assert_eq!(cfg.kv.kv_nvme_error_threshold, 16);
        assert_eq!(cfg.kv.kv_spill_queue_depth, 1024);
        assert_eq!(cfg.kv.kv_nvme_max_inflight_mb, 256);
        assert!(cfg.kv.validate().is_ok());

        let conf = r#"
instance-id prod_node-1.a
kv-cache-enabled yes
kv-unix-socket /tmp/kdb_test/kv.sock
kv-shm-dir /tmp/kdb_shm
kv-ram-max-mb 1024
kv-ram-class-weights 64KB:10,256KB:20,2MB:70
kv-ram-high-watermark 90
kv-ram-low-watermark 70
kv-ram-promotion-reserve-pct 15
kv-metadata-max-mb 128
kv-max-sessions 64
kv-max-namespaces 512
kv-max-active-leases 4096
kv-lease-ttl-ms 15000
kv-nvme-enabled yes
kv-nvme-dir /tmp/kdb_nvme
kv-nvme-max-gb 128
kv-nvme-io-threads 4
kv-nvme-direct-io no
kv-nvme-error-threshold 8
kv-spill-queue-depth 512
kv-nvme-max-inflight-mb 128
"#;
        let mut parsed = ServerConfig::default();
        parsed.load_str(conf).unwrap();
        assert_eq!(parsed.kv.instance_id, "prod_node-1.a");
        assert!(parsed.kv.kv_cache_enabled);
        assert_eq!(
            parsed.kv.kv_unix_socket_path,
            PathBuf::from("/tmp/kdb_test/kv.sock")
        );
        assert_eq!(parsed.kv.kv_shm_dir, PathBuf::from("/tmp/kdb_shm"));
        assert_eq!(parsed.kv.kv_ram_max_mb, 1024);
        assert_eq!(parsed.kv.kv_ram_class_weights.as_array(), [10, 20, 70]);
        assert_eq!(parsed.kv.kv_ram_high_watermark, 90);
        assert_eq!(parsed.kv.kv_ram_low_watermark, 70);
        assert_eq!(parsed.kv.kv_ram_promotion_reserve_pct, 15);
        assert_eq!(parsed.kv.kv_metadata_max_mb, 128);
        assert_eq!(parsed.kv.kv_max_sessions, 64);
        assert_eq!(parsed.kv.kv_max_namespaces, 512);
        assert_eq!(parsed.kv.kv_max_active_leases, 4096);
        assert_eq!(parsed.kv.kv_lease_ttl_ms, 15_000);
        assert!(parsed.kv.kv_nvme_enabled);
        assert_eq!(parsed.kv.kv_nvme_dir, PathBuf::from("/tmp/kdb_nvme"));
        assert_eq!(parsed.kv.kv_nvme_max_gb, 128);
        assert_eq!(parsed.kv.kv_nvme_io_threads, 4);
        assert!(!parsed.kv.kv_nvme_direct_io);
        assert_eq!(parsed.kv.kv_nvme_error_threshold, 8);
        assert_eq!(parsed.kv.kv_spill_queue_depth, 512);
        assert_eq!(parsed.kv.kv_nvme_max_inflight_mb, 128);
    }

    #[test]
    fn test_kv_control_config_cli_overrides_and_validation() {
        let args: Vec<String> = [
            "kachedb-server",
            "--instance-id",
            "node-7",
            "--kv-cache-enabled",
            "yes",
            "--kv-ram-max-mb",
            "256",
            "--kv-ram-class-weights",
            "2MB:100",
            "--kv-lease-ttl-ms",
            "5000",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = ServerConfig::parse_args_from(&args).unwrap().unwrap();
        assert_eq!(cfg.kv.instance_id, "node-7");
        assert!(cfg.kv.kv_cache_enabled);
        assert_eq!(cfg.kv.kv_ram_max_mb, 256);
        assert_eq!(cfg.kv.kv_ram_class_weights.as_array(), [0, 0, 100]);
        assert_eq!(cfg.kv.kv_lease_ttl_ms, 5000);

        // Invalid instance_id (path traversal)
        let bad = KvControlConfig {
            instance_id: "../escape".to_string(),
            ..Default::default()
        };
        assert!(bad.validate().is_err());

        // Invalid watermarks (low >= high)
        let bad_wm = KvControlConfig {
            kv_ram_low_watermark: 80,
            kv_ram_high_watermark: 80,
            ..Default::default()
        };
        assert!(bad_wm.validate().is_err());

        // Invalid weights (zero sum)
        assert!(KvRamClassWeights::parse("64KB:0,256KB:0,2MB:0").is_err());
    }
}
