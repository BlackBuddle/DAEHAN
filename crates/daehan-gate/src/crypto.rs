use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Incremental pure-Rust FIPS 180-4 SHA-256 hasher (`0` external crates, `#![forbid(unsafe_code)]`).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buffer = [0u8; 64];
            self.buf_len = 0;
        } else {
            for b in &mut self.buffer[self.buf_len..56] {
                *b = 0;
            }
        }

        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes SHA-256 over a single byte slice.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Pure-Rust RFC 2104 HMAC-SHA256.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Constant-time equality over fixed 32-byte digests/MACs (delegates to `daehan_contract::ct_eq`
/// with `core::hint::black_box` anti-elision barrier).
#[inline(never)]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    daehan_contract::ct_eq(a, b)
}

/// Constant-time byte-slice comparison (delegates to `daehan_contract::ct_eq`).
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    daehan_contract::ct_eq(a, b)
}

/// Fills `dst` with cryptographically strong OS entropy (`#![forbid(unsafe_code)]`, `0` external deps):
/// - On Unix: reads exact bytes directly from `/dev/urandom`.
/// - On non-Unix (Windows): samples independent `std::collections::hash_map::RandomState` instances
///   (backed by OS `ProcessPrng`/`BCryptGenRandom`) and extracts via domain-separated SHA-256 without
///   relying on predictable PID/timestamps. Fails closed if entropy source appears degenerate.
pub fn fill_os_random(dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = fs::File::open("/dev/urandom")
            .map_err(|e| format!("failed to open OS CSPRNG /dev/urandom: {e}"))?;
        f.read_exact(dst)
            .map_err(|e| format!("failed reading OS CSPRNG /dev/urandom: {e}"))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};

        let mut offset = 0usize;
        let mut block_idx = 0u64;
        while offset < dst.len() {
            let mut h = Sha256::new();
            h.update(b"daehan-os-csprng-v1|");
            h.update(&block_idx.to_le_bytes());

            let mut first_sample = None;
            let mut saw_distinct = false;
            for sample_i in 0u64..8 {
                let rs = RandomState::new();
                let mut h1 = rs.build_hasher();
                h1.write_u64(sample_i);
                h1.write_u64(block_idx);
                let v1 = h1.finish();

                let mut h2 = rs.build_hasher();
                h2.write_u64(sample_i ^ 0xA5A5_5A5A_F0F0_0F0F);
                h2.write_u64(block_idx.wrapping_add(1));
                let v2 = h2.finish();

                if let Some(prev) = first_sample {
                    if prev != (v1, v2) {
                        saw_distinct = true;
                    }
                } else {
                    first_sample = Some((v1, v2));
                }
                h.update(&v1.to_le_bytes());
                h.update(&v2.to_le_bytes());
            }
            if !saw_distinct {
                return Err("OS CSPRNG entropy source produced degenerate constant output".into());
            }
            let digest = h.finalize();
            let take = (dst.len() - offset).min(digest.len());
            dst[offset..offset + take].copy_from_slice(&digest[..take]);
            offset += take;
            block_idx = block_idx.saturating_add(1);
        }
        Ok(())
    }
}

/// Generates a fresh 32-byte ephemeral HMAC master key from OS CSPRNG.
pub fn generate_ephemeral_key_32() -> Result<[u8; 32], String> {
    let mut key = [0u8; 32];
    fill_os_random(&mut key)?;
    Ok(key)
}

/// Strictly validates and loads a 32-byte operator HMAC key file:
/// - On Unix: opens with `O_NOFOLLOW` and verifies `fstat` (`file.metadata()`) on the opened
///   descriptor (`is_file()`, `len <= 256`, `mode & 0o077 == 0`, owner UID match) before reading.
/// - On non-Unix: rejects symlinks/non-regular files and enforces the 256-byte limit.
/// - Parses either 64 hex chars or 32 raw bytes (`0` unsafe, `0` external deps).
pub fn load_hmac_key_file_strict(path: &Path) -> Result<[u8; 32], String> {
    use std::io::Read;

    #[cfg(unix)]
    let raw = {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "arm")
        ))]
        const O_NOFOLLOW: i32 = 0o100_000;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "aarch64", target_arch = "arm"))
        ))]
        const O_NOFOLLOW: i32 = 0o400_000;
        #[cfg(any(target_os = "macos", target_os = "freebsd"))]
        const O_NOFOLLOW: i32 = 0x0100;
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "freebsd")))]
        const O_NOFOLLOW: i32 = 0;

        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(path)
            .map_err(|e| {
                format!(
                    "failed to open HMAC key file '{}' (O_NOFOLLOW): {e}",
                    path.display()
                )
            })?;
        let meta = file
            .metadata()
            .map_err(|e| format!("failed to fstat HMAC key file '{}': {e}", path.display()))?;
        if !meta.file_type().is_file() {
            return Err(format!(
                "HMAC key file '{}' must be a regular file",
                path.display()
            ));
        }
        if meta.len() > 256 {
            return Err(format!(
                "HMAC key file '{}' exceeds 256-byte limit (got {} bytes)",
                path.display(),
                meta.len()
            ));
        }
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(format!(
                "HMAC key file '{}' must have 0600 permissions (no group/other access; got {:04o})",
                path.display(),
                mode
            ));
        }
        if let Some(current_euid) = current_process_euid() {
            if meta.uid() != current_euid {
                return Err(format!(
                    "HMAC key file '{}' owner UID {} does not match process UID {}",
                    path.display(),
                    meta.uid(),
                    current_euid
                ));
            }
        }
        let mut buf = Vec::with_capacity(meta.len().min(256) as usize);
        file.take(257)
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read HMAC key file '{}': {e}", path.display()))?;
        if buf.len() > 256 {
            return Err(format!(
                "HMAC key file '{}' exceeds 256-byte limit",
                path.display()
            ));
        }
        buf
    };

    #[cfg(not(unix))]
    let raw = {
        let lmeta = fs::symlink_metadata(path)
            .map_err(|e| format!("failed to stat HMAC key file '{}': {e}", path.display()))?;
        if lmeta.file_type().is_symlink() {
            return Err(format!(
                "HMAC key file '{}' must not be a symlink",
                path.display()
            ));
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| format!("failed to open HMAC key file '{}': {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("failed to fstat HMAC key file '{}': {e}", path.display()))?;
        if !meta.file_type().is_file() {
            return Err(format!(
                "HMAC key file '{}' must be a regular file",
                path.display()
            ));
        }
        if meta.len() > 256 {
            return Err(format!(
                "HMAC key file '{}' exceeds 256-byte limit (got {} bytes)",
                path.display(),
                meta.len()
            ));
        }
        let mut buf = Vec::with_capacity(meta.len().min(256) as usize);
        file.take(257)
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read HMAC key file '{}': {e}", path.display()))?;
        if buf.len() > 256 {
            return Err(format!(
                "HMAC key file '{}' exceeds 256-byte limit",
                path.display()
            ));
        }
        buf
    };

    if let Ok(text) = std::str::from_utf8(&raw) {
        if let Some(key) = from_hex_32(text.trim()) {
            return Ok(key);
        }
    }
    if raw.len() == 32 {
        let mut key = [0u8; 32];
        key.copy_from_slice(&raw);
        return Ok(key);
    }
    Err(format!(
        "HMAC key file '{}' must contain 64 hex characters or 32 raw bytes",
        path.display()
    ))
}

#[cfg(unix)]
fn current_process_euid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                let mut cols = rest.split_whitespace();
                let _real = cols.next();
                if let Some(eff) = cols.next().and_then(|v| v.parse::<u32>().ok()) {
                    return Some(eff);
                }
            }
        }
    }
    fs::metadata("/proc/self").ok().map(|m| m.uid())
}

/// Pure-Rust CRC32C (Castagnoli polynomial `0x82F63B78`).
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82f6_3b78 & mask);
        }
    }
    !crc
}

pub fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn from_hex_32(s: &str) -> Option<[u8; 32]> {
    let raw = s.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(raw[i * 2])?;
        let lo = hex_nibble(raw[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a unique 16-byte challenge nonce backed by OS CSPRNG + monotonic counter.
pub fn generate_nonce_16(domain_salt: &[u8]) -> [u8; 16] {
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut os_rand = [0u8; 16];
    let _ = fill_os_random(&mut os_rand);

    let mut h = Sha256::new();
    h.update(b"daehan-gate-nonce-v2");
    h.update(&os_rand);
    h.update(&(domain_salt.len() as u64).to_le_bytes());
    h.update(domain_salt);
    h.update(&seq.to_le_bytes());
    h.update(&now_ns.to_le_bytes());
    h.update(&pid.to_le_bytes());
    let digest = h.finalize();

    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&digest[..16]);
    nonce
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hmac_sha256_rfc4231_vectors() {
        // RFC 4231 Test Case 2: Key = "Jefe", Data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            to_hex(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 1: Key = 20x 0x0b, Data = "Hi There"
        let mac1 = hmac_sha256(&[0x0b; 20], b"Hi There");
        assert_eq!(
            to_hex(&mac1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    #[test]
    fn crc32c_standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }

    #[test]
    fn load_hmac_key_file_strict_validates_fstat_size_and_unix_nofollow() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("hmac_key_strict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let key_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let key_path = dir.join("valid.key");
        fs::write(&key_path, format!("{key_hex}\n")).expect("write key");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
        }
        let loaded = load_hmac_key_file_strict(&key_path).expect("valid key loads");
        assert_eq!(to_hex(&loaded), key_hex);

        let big_path = dir.join("oversized.key");
        fs::write(&big_path, vec![b'a'; 300]).expect("write oversized");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&big_path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
        }
        assert!(load_hmac_key_file_strict(&big_path).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::{symlink, PermissionsExt};
            let sym_path = dir.join("link.key");
            symlink(&key_path, &sym_path).expect("create symlink");
            assert!(
                load_hmac_key_file_strict(&sym_path).is_err(),
                "O_NOFOLLOW must reject symlink"
            );

            let loose_path = dir.join("loose.key");
            fs::write(&loose_path, key_hex).expect("write loose");
            fs::set_permissions(&loose_path, fs::Permissions::from_mode(0o644)).expect("chmod 0644");
            assert!(
                load_hmac_key_file_strict(&loose_path).is_err(),
                "fstat must reject 0644 permissions"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
