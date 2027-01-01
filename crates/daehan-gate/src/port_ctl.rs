// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OS Port Controller (`OsPortController`): Linux `/proc/net/{tcp,tcp6,udp}` parsing,
//! conflict-avoiding localhost port allocation, and clean RAII-stoppable safe-Rust TCP
//! forwarding proxies (`#![forbid(unsafe_code)]`, `0` external crates, `0` shell calls).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use daehan_contract::{
    OsPortAllocRequest, OsPortAllocResult, OsPortEntry, OsPortProxyRequest,
};

use crate::error::GateError;

const PROXY_ACCEPT_POLL: Duration = Duration::from_millis(10);
const PROXY_IO_TIMEOUT: Duration = Duration::from_millis(50);
const PROXY_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const PROXY_BUF_BYTES: usize = 8192;

fn decode_linux_tcp_state(hex_state: &str) -> &'static str {
    match u8::from_str_radix(hex_state.trim(), 16).ok() {
        Some(0x01) => "ESTABLISHED",
        Some(0x02) => "SYN_SENT",
        Some(0x03) => "SYN_RECV",
        Some(0x04) => "FIN_WAIT1",
        Some(0x05) => "FIN_WAIT2",
        Some(0x06) => "TIME_WAIT",
        Some(0x07) => "CLOSE",
        Some(0x08) => "CLOSE_WAIT",
        Some(0x09) => "LAST_ACK",
        Some(0x0A) => "LISTEN",
        Some(0x0B) => "CLOSING",
        _ => "UNKNOWN",
    }
}

fn parse_hex_ipv4(hex_ip: &str) -> Option<String> {
    if hex_ip.len() != 8 {
        return None;
    }
    let raw = u32::from_str_radix(hex_ip, 16).ok()?;
    let b = raw.to_le_bytes();
    Some(Ipv4Addr::new(b[0], b[1], b[2], b[3]).to_string())
}

fn parse_hex_ipv6(hex_ip: &str) -> Option<String> {
    if hex_ip.len() != 32 {
        return None;
    }
    let mut octets = [0u8; 16];
    for word_idx in 0..4 {
        let start = word_idx * 8;
        let word = u32::from_str_radix(&hex_ip[start..start + 8], 16).ok()?;
        let le = word.to_le_bytes();
        octets[word_idx * 4..word_idx * 4 + 4].copy_from_slice(&le);
    }
    Some(Ipv6Addr::from(octets).to_string())
}

/// Parses a Linux `/proc/net/{tcp,tcp6,udp}` table into structured [`OsPortEntry`] records.
#[must_use]
pub fn parse_proc_net_table(content: &str, proto: &str, is_v6: bool) -> Vec<OsPortEntry> {
    let mut entries = Vec::new();
    for (line_idx, raw_line) in content.lines().enumerate() {
        if line_idx == 0 {
            continue;
        }
        let cols: Vec<&str> = raw_line.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let Some((hex_ip, hex_port)) = cols[1].split_once(':') else {
            continue;
        };
        let Ok(local_port) = u16::from_str_radix(hex_port, 16) else {
            continue;
        };
        let Some(local_addr) = (if is_v6 {
            parse_hex_ipv6(hex_ip)
        } else {
            parse_hex_ipv4(hex_ip)
        }) else {
            continue;
        };
        let state = decode_linux_tcp_state(cols[3]).to_owned();
        entries.push(OsPortEntry {
            proto: proto.to_owned(),
            local_addr,
            local_port,
            state,
            pid: None,
            managed_by_daehan: false,
        });
    }
    entries
}

fn pump_half_duplex(mut src: TcpStream, mut dst: TcpStream, stop: Arc<AtomicBool>) {
    let _ = src.set_read_timeout(Some(PROXY_IO_TIMEOUT));
    let _ = dst.set_write_timeout(Some(PROXY_CONNECT_TIMEOUT));
    let mut buf = [0u8; PROXY_BUF_BYTES];
    while !stop.load(Ordering::Acquire) {
        match src.read(&mut buf) {
            Ok(0) => {
                let _ = dst.shutdown(Shutdown::Write);
                break;
            }
            Ok(n) => {
                if dst.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
}

const MAX_PROXY_CONCURRENT_CONNS: usize = 64;

fn run_proxy_accept_loop(listener: TcpListener, target_port: u16, stop: Arc<AtomicBool>) {
    let target_addr = SocketAddr::from(([127, 0, 0, 1], target_port));
    let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();

    while !stop.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((client, _peer)) => {
                conn_handles.retain(|h| !h.is_finished());
                if conn_handles.len() >= MAX_PROXY_CONCURRENT_CONNS {
                    drop(client);
                    continue;
                }
                let stop_conn = Arc::clone(&stop);
                if let Ok(handle) = thread::Builder::new()
                    .name("dh-port-proxy-conn".to_owned())
                    .spawn(move || {
                        let Ok(upstream) =
                            TcpStream::connect_timeout(&target_addr, PROXY_CONNECT_TIMEOUT)
                        else {
                            return;
                        };
                        let _ = client.set_nodelay(true);
                        let _ = upstream.set_nodelay(true);
                        let (Ok(client_rd), Ok(upstream_wr)) =
                            (client.try_clone(), upstream.try_clone())
                        else {
                            return;
                        };
                        let stop_a = Arc::clone(&stop_conn);
                        let stop_b = Arc::clone(&stop_conn);
                        let c2u = thread::spawn(move || {
                            pump_half_duplex(client_rd, upstream_wr, stop_a);
                        });
                        pump_half_duplex(upstream, client, stop_b);
                        let _ = c2u.join();
                    })
                {
                    conn_handles.push(handle);
                }
                conn_handles.retain(|h| !h.is_finished());
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(PROXY_ACCEPT_POLL);
            }
            Err(_) => {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(PROXY_ACCEPT_POLL);
            }
        }
    }

    for handle in conn_handles {
        let _ = handle.join();
    }
}

struct ManagedProxy {
    listen_port: u16,
    target_port: u16,
    label: String,
    stop: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl ManagedProxy {
    fn signal_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    fn join(&mut self) {
        self.signal_stop();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

struct ReservedPort {
    port: u16,
    label: String,
}

/// Manages localhost port scanning, conflict-avoiding allocation, and safe-Rust TCP proxies.
pub struct OsPortController {
    proxies: BTreeMap<u16, ManagedProxy>,
    reserved: BTreeMap<u16, ReservedPort>,
}

impl OsPortController {
    #[must_use]
    pub fn new() -> Self {
        Self {
            proxies: BTreeMap::new(),
            reserved: BTreeMap::new(),
        }
    }

    /// Scans active ports (parsing Linux `/proc/net/{tcp,tcp6,udp}` when available) and
    /// merges all DAEHAN-managed proxies and reservations.
    #[must_use]
    pub fn scan_ports(&self) -> Vec<OsPortEntry> {
        let mut entries = Vec::new();
        let mut managed_ports = BTreeSet::new();

        for proxy in self.proxies.values() {
            managed_ports.insert(proxy.listen_port);
            entries.push(OsPortEntry {
                proto: "tcp".to_owned(),
                local_addr: "127.0.0.1".to_owned(),
                local_port: proxy.listen_port,
                state: format!("LISTEN(->{}:{})", proxy.target_port, proxy.label),
                pid: Some(std::process::id()),
                managed_by_daehan: true,
            });
        }

        for res in self.reserved.values() {
            if managed_ports.insert(res.port) {
                entries.push(OsPortEntry {
                    proto: "tcp".to_owned(),
                    local_addr: "127.0.0.1".to_owned(),
                    local_port: res.port,
                    state: format!("RESERVED({})", res.label),
                    pid: Some(std::process::id()),
                    managed_by_daehan: true,
                });
            }
        }

        #[cfg(target_os = "linux")]
        {
            for (path, proto, is_v6) in [
                ("/proc/net/tcp", "tcp", false),
                ("/proc/net/tcp6", "tcp6", true),
                ("/proc/net/udp", "udp", false),
            ] {
                if let Ok(raw) = std::fs::read_to_string(path) {
                    for mut entry in parse_proc_net_table(&raw, proto, is_v6) {
                        if proto == "tcp" && managed_ports.contains(&entry.local_port) {
                            continue;
                        }
                        if managed_ports.contains(&entry.local_port) {
                            entry.managed_by_daehan = true;
                        }
                        entries.push(entry);
                    }
                }
            }
        }

        entries
    }

    /// Allocates a guaranteed free localhost TCP port. If `req.preferred_port` is occupied
    /// or already reserved, automatically falls back to an OS-assigned ephemeral port with
    /// `conflict_avoided: true`.
    pub fn allocate_free_port(
        &mut self,
        req: OsPortAllocRequest,
    ) -> Result<OsPortAllocResult, GateError> {
        let mut conflict_avoided = false;
        if let Some(pref) = req.preferred_port {
            if pref > 0 && !self.proxies.contains_key(&pref) && !self.reserved.contains_key(&pref)
            {
                if let Ok(probe) = TcpListener::bind(("127.0.0.1", pref)) {
                    drop(probe);
                    self.reserved.insert(
                        pref,
                        ReservedPort {
                            port: pref,
                            label: req.label.clone(),
                        },
                    );
                    return Ok(OsPortAllocResult {
                        allocated_port: pref,
                        preferred_port: Some(pref),
                        conflict_avoided: false,
                        label: req.label,
                    });
                }
            }
            conflict_avoided = true;
        }

        let probe = TcpListener::bind(("127.0.0.1", 0))?;
        let allocated_port = probe.local_addr()?.port();
        drop(probe);
        if let Some(pref) = req.preferred_port {
            if allocated_port != pref {
                conflict_avoided = true;
            }
        }
        self.reserved.insert(
            allocated_port,
            ReservedPort {
                port: allocated_port,
                label: req.label.clone(),
            },
        );
        Ok(OsPortAllocResult {
            allocated_port,
            preferred_port: req.preferred_port,
            conflict_avoided,
            label: req.label,
        })
    }

    /// Starts a managed localhost TCP forwarding proxy (`127.0.0.1:<listen> -> 127.0.0.1:<target>`).
    pub fn start_proxy(&mut self, req: OsPortProxyRequest) -> Result<OsPortEntry, GateError> {
        if req.target_port == 0 {
            return Err(GateError::InvalidCfg(
                "proxy target_port must be in 1..=65535".into(),
            ));
        }
        let bind_port = req.listen_port.unwrap_or(0);
        if bind_port > 0 && bind_port == req.target_port {
            return Err(GateError::InvalidCfg(format!(
                "proxy listen_port ({bind_port}) must not equal target_port"
            )));
        }
        if bind_port > 0 && self.proxies.contains_key(&bind_port) {
            return Err(GateError::QuotaExceeded(format!(
                "managed proxy already bound on port {bind_port}"
            )));
        }

        let listener = TcpListener::bind(("127.0.0.1", bind_port))?;
        let listen_port = listener.local_addr()?.port();
        if listen_port == req.target_port {
            return Err(GateError::InvalidCfg(format!(
                "proxy bound listen_port ({listen_port}) equals target_port"
            )));
        }
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let target_port = req.target_port;
        let join_handle = thread::Builder::new()
            .name(format!("dh-port-proxy-{listen_port}"))
            .spawn(move || run_proxy_accept_loop(listener, target_port, stop_loop))
            .map_err(|e| GateError::ExecError(format!("failed to spawn proxy thread: {e}")))?;

        self.reserved.remove(&listen_port);
        self.proxies.insert(
            listen_port,
            ManagedProxy {
                listen_port,
                target_port,
                label: req.label,
                stop,
                join_handle: Some(join_handle),
            },
        );

        Ok(OsPortEntry {
            proto: "tcp".to_owned(),
            local_addr: "127.0.0.1".to_owned(),
            local_port: listen_port,
            state: "LISTEN".to_owned(),
            pid: Some(std::process::id()),
            managed_by_daehan: true,
        })
    }

    /// Stops and joins a managed proxy on `port` (or releases a reserved port).
    pub fn stop_proxy(&mut self, port: u16) -> bool {
        let mut stopped = false;
        if let Some(mut proxy) = self.proxies.remove(&port) {
            proxy.join();
            stopped = true;
        }
        if self.reserved.remove(&port).is_some() {
            stopped = true;
        }
        stopped
    }

    /// Stops and joins all managed proxies and clears all reservations cleanly.
    pub fn shutdown_all(&mut self) {
        for proxy in self.proxies.values() {
            proxy.signal_stop();
        }
        let mut drained = BTreeMap::new();
        std::mem::swap(&mut self.proxies, &mut drained);
        for (_, mut proxy) in drained {
            proxy.join();
        }
        self.reserved.clear();
    }
}

impl Default for OsPortController {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for OsPortController {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parses_proc_net_ipv4_and_ipv6_tables() {
        let sample_v4 = "\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 12345
   1: 00000000:0016 00000000:0000 01 00000000:00000000 00:00000000 00000000     0        0 12346
";
        let v4 = parse_proc_net_table(sample_v4, "tcp", false);
        assert_eq!(v4.len(), 2);
        assert_eq!(v4[0].local_addr, "127.0.0.1");
        assert_eq!(v4[0].local_port, 8080);
        assert_eq!(v4[0].state, "LISTEN");
        assert_eq!(v4[1].local_addr, "0.0.0.0");
        assert_eq!(v4[1].local_port, 22);
        assert_eq!(v4[1].state, "ESTABLISHED");

        let sample_v6 = "\
  sl  local_address                         remote_address                        st
   0: 00000000000000000000000001000000:22B8 00000000000000000000000000000000:0000 0A
";
        let v6 = parse_proc_net_table(sample_v6, "tcp6", true);
        assert_eq!(v6.len(), 1);
        assert_eq!(v6[0].local_addr, "::1");
        assert_eq!(v6[0].local_port, 8888);
        assert_eq!(v6[0].state, "LISTEN");
    }
}
