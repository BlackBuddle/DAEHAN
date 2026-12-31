// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-platform non-blocking gate IPC transport (`#![forbid(unsafe_code)]`):
//! - Unix/Linux: `AF_UNIX` (`0700` socket dir, `0600` socket file, stale-socket check, RAII unlink)
//! - Non-Unix (Windows dev/test): loopback-only `127.0.0.1:0` with per-boot 32 B CSPRNG auth
//!   secret verified inside bounded worker threads so silent clients never block the acceptor.

use std::time::Duration;

pub(super) enum AcceptPoll {
    Accepted(EndpointStream),
    Empty,
    TransientBackoff(Duration),
}

#[cfg(unix)]
mod imp {
    use std::fs::{self, Permissions};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::super::frame::FrameReadError;
    use super::AcceptPoll;

    pub(in super::super) struct BoundEndpoint {
        listener: UnixListener,
        path: PathBuf,
    }

    impl BoundEndpoint {
        pub(in super::super) fn bind(path: &Path) -> Result<Self, String> {
            let parent = path
                .parent()
                .ok_or_else(|| format!("socket path '{}' has no parent dir", path.display()))?;
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create socket dir '{}': {e}", parent.display()))?;
            fs::set_permissions(parent, Permissions::from_mode(0o700)).map_err(|e| {
                format!(
                    "failed to set 0700 permissions on socket dir '{}': {e}",
                    parent.display()
                )
            })?;

            match fs::symlink_metadata(path) {
                Ok(meta) => {
                    if !meta.file_type().is_socket() {
                        return Err(format!(
                            "refusing to remove non-socket path '{}'",
                            path.display()
                        ));
                    }
                    if UnixStream::connect(path).is_ok() {
                        return Err(format!(
                            "socket '{}' is already bound by an active daemon",
                            path.display()
                        ));
                    }
                    fs::remove_file(path).map_err(|e| {
                        format!("failed to unlink stale socket '{}': {e}", path.display())
                    })?;
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(format!(
                        "failed to stat socket path '{}': {e}",
                        path.display()
                    ));
                }
            }

            let listener = UnixListener::bind(path)
                .map_err(|e| format!("UnixListener::bind('{}') failed: {e}", path.display()))?;
            fs::set_permissions(path, Permissions::from_mode(0o600)).map_err(|e| {
                let _ = fs::remove_file(path);
                format!(
                    "failed to set 0600 permissions on socket '{}': {e}",
                    path.display()
                )
            })?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("set_nonblocking failed on '{}': {e}", path.display()))?;
            Ok(Self {
                listener,
                path: path.to_path_buf(),
            })
        }

        pub(in super::super) fn poll_accept(&self) -> AcceptPoll {
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    if stream.set_nonblocking(false).is_err() {
                        return AcceptPoll::TransientBackoff(Duration::from_millis(1));
                    }
                    AcceptPoll::Accepted(EndpointStream { inner: stream })
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => AcceptPoll::Empty,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::Interrupted
                            | ErrorKind::ConnectionAborted
                            | ErrorKind::ConnectionReset
                            | ErrorKind::TimedOut
                    ) =>
                {
                    AcceptPoll::TransientBackoff(Duration::from_millis(1))
                }
                Err(_) => AcceptPoll::TransientBackoff(Duration::from_millis(20)),
            }
        }
    }

    impl Drop for BoundEndpoint {
        fn drop(&mut self) {
            if let Ok(meta) = fs::symlink_metadata(&self.path) {
                if meta.file_type().is_socket() {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
    }

    pub(in super::super) struct EndpointStream {
        inner: UnixStream,
    }

    impl EndpointStream {
        pub(in super::super) fn connect(path: &Path, timeout: Duration) -> Result<Self, String> {
            let stream = UnixStream::connect(path)
                .map_err(|e| format!("UnixStream::connect('{}') failed: {e}", path.display()))?;
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("client set_read_timeout failed: {e}"))?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("client set_write_timeout failed: {e}"))?;
            Ok(Self { inner: stream })
        }

        pub(in super::super) fn complete_server_handshake(
            &mut self,
            _deadline: Instant,
            _stop_flag: &AtomicBool,
        ) -> Result<(), FrameReadError> {
            Ok(())
        }

        pub(in super::super) fn set_read_timeout(
            &self,
            dur: Option<Duration>,
        ) -> std::io::Result<()> {
            self.inner.set_read_timeout(dur)
        }

        pub(in super::super) fn set_write_timeout(
            &self,
            dur: Option<Duration>,
        ) -> std::io::Result<()> {
            self.inner.set_write_timeout(dur)
        }
    }

    impl Read for EndpointStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for EndpointStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    pub(in super::super) fn verify_endpoint_ready(path: &Path) -> Result<(), String> {
        let meta = fs::symlink_metadata(path)
            .map_err(|e| format!("gate socket '{}' not ready: {e}", path.display()))?;
        if !meta.file_type().is_socket() {
            return Err(format!("'{}' is not a Unix domain socket", path.display()));
        }
        Ok(())
    }
}

#[cfg(not(unix))]
mod imp {
    use std::fs::{self, OpenOptions};
    use std::io::{ErrorKind, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use crate::crypto::{ct_eq_32, from_hex_32, generate_ephemeral_key_32, to_hex};

    use super::super::frame::{read_exact_with_deadline, FrameReadError};
    use super::AcceptPoll;

    static DESC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    pub(in super::super) struct BoundEndpoint {
        listener: TcpListener,
        descriptor_path: PathBuf,
        auth_secret: [u8; 32],
    }

    impl BoundEndpoint {
        pub(in super::super) fn bind(path: &Path) -> Result<Self, String> {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "failed to create loopback descriptor dir '{}': {e}",
                            parent.display()
                        )
                    })?;
                }
            }
            let auth_secret = generate_ephemeral_key_32()?;
            let listener = TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("TcpListener::bind(127.0.0.1:0) failed: {e}"))?;
            let local_addr = listener
                .local_addr()
                .map_err(|e| format!("local_addr failed: {e}"))?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("TcpListener set_nonblocking failed: {e}"))?;

            let seq = DESC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
            {
                let mut f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                    .map_err(|e| {
                        format!(
                            "failed creating loopback descriptor '{}': {e}",
                            tmp_path.display()
                        )
                    })?;
                if let Err(e) =
                    f.write_all(format!("{local_addr} {}\n", to_hex(&auth_secret)).as_bytes())
                {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(format!(
                        "failed writing loopback descriptor '{}': {e}",
                        tmp_path.display()
                    ));
                }
            }
            let _ = fs::remove_file(path);
            fs::rename(&tmp_path, path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!(
                    "failed publishing loopback descriptor '{}': {e}",
                    path.display()
                )
            })?;

            Ok(Self {
                listener,
                descriptor_path: path.to_path_buf(),
                auth_secret,
            })
        }

        pub(in super::super) fn poll_accept(&self) -> AcceptPoll {
            match self.listener.accept() {
                Ok((stream, peer)) => {
                    if !peer.ip().is_loopback() {
                        return AcceptPoll::Empty;
                    }
                    if stream.set_nonblocking(false).is_err() {
                        return AcceptPoll::TransientBackoff(Duration::from_millis(1));
                    }
                    let _ = stream.set_nodelay(true);
                    AcceptPoll::Accepted(EndpointStream {
                        inner: stream,
                        pending_auth_secret: Some(self.auth_secret),
                    })
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => AcceptPoll::Empty,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::Interrupted
                            | ErrorKind::ConnectionAborted
                            | ErrorKind::ConnectionReset
                            | ErrorKind::TimedOut
                    ) =>
                {
                    AcceptPoll::TransientBackoff(Duration::from_millis(1))
                }
                Err(_) => AcceptPoll::TransientBackoff(Duration::from_millis(20)),
            }
        }
    }

    impl Drop for BoundEndpoint {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.descriptor_path);
        }
    }

    pub(in super::super) struct EndpointStream {
        inner: TcpStream,
        pending_auth_secret: Option<[u8; 32]>,
    }

    fn read_loopback_endpoint(path: &Path) -> Result<(SocketAddr, [u8; 32]), String> {
        let raw = fs::read_to_string(path).map_err(|e| {
            format!(
                "failed reading loopback endpoint descriptor '{}': {e}",
                path.display()
            )
        })?;
        let trimmed = raw.trim();
        let mut parts = trimmed.split_whitespace();
        let addr_str = parts
            .next()
            .ok_or_else(|| format!("empty loopback endpoint descriptor '{}'", path.display()))?;
        let secret_hex = parts.next().ok_or_else(|| {
            format!(
                "loopback endpoint descriptor '{}' missing auth secret",
                path.display()
            )
        })?;
        let addr: SocketAddr = addr_str.parse().map_err(|e| {
            format!(
                "invalid loopback address '{}' in '{}': {e}",
                addr_str,
                path.display()
            )
        })?;
        if !addr.ip().is_loopback() {
            return Err(format!(
                "refusing non-loopback gate endpoint address '{}'",
                addr
            ));
        }
        let secret = from_hex_32(secret_hex)
            .ok_or_else(|| format!("invalid loopback auth secret in '{}'", path.display()))?;
        Ok((addr, secret))
    }

    impl EndpointStream {
        pub(in super::super) fn connect(path: &Path, timeout: Duration) -> Result<Self, String> {
            let (addr, secret) = read_loopback_endpoint(path)?;
            let mut stream = TcpStream::connect_timeout(&addr, timeout)
                .map_err(|e| format!("TcpStream::connect_timeout({addr}) failed: {e}"))?;
            let _ = stream.set_nodelay(true);
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("client set_read_timeout failed: {e}"))?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("client set_write_timeout failed: {e}"))?;
            stream
                .write_all(&secret)
                .and_then(|()| stream.flush())
                .map_err(|e| format!("loopback auth secret write failed: {e}"))?;
            Ok(Self {
                inner: stream,
                pending_auth_secret: None,
            })
        }

        pub(in super::super) fn complete_server_handshake(
            &mut self,
            deadline: Instant,
            stop_flag: &AtomicBool,
        ) -> Result<(), FrameReadError> {
            let Some(expected) = self.pending_auth_secret.take() else {
                return Ok(());
            };
            let mut provided = [0u8; 32];
            read_exact_with_deadline(self, &mut provided, deadline, stop_flag)?;
            if !ct_eq_32(&provided, &expected) {
                return Err(FrameReadError::TimeoutOrEof);
            }
            Ok(())
        }

        pub(in super::super) fn set_read_timeout(
            &self,
            dur: Option<Duration>,
        ) -> std::io::Result<()> {
            self.inner.set_read_timeout(dur)
        }

        pub(in super::super) fn set_write_timeout(
            &self,
            dur: Option<Duration>,
        ) -> std::io::Result<()> {
            self.inner.set_write_timeout(dur)
        }
    }

    impl Read for EndpointStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for EndpointStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    pub(in super::super) fn verify_endpoint_ready(path: &Path) -> Result<(), String> {
        let _ = read_loopback_endpoint(path)?;
        Ok(())
    }
}

pub(super) use self::imp::{verify_endpoint_ready, BoundEndpoint, EndpointStream};
