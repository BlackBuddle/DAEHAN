// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! SOLE `unsafe`-quarantined FFI module in `daehan-comp` (`crates/daehan-comp/src/drm_egl_ffi.rs`).
//! - Runtime `dlopen`/`dlsym` discovery of `libdrm.so.2`, `libgbm.so.1`, `libEGL.so.1`, and
//!   `libGLESv2.so.2` (`0` compile-time `-ldrm`/`-lgbm`/`-lEGL`/`-lGLESv2` linkage).
//! - Linux `AF_UNIX` `SCM_RIGHTS` FD passing (`sendmsg`/`recvmsg`) for zero-copy `DMA-BUF`.
//! - Safe pure-Rust simulation fallback on Windows or non-GPU/headless Linux hosts.

#![allow(unsafe_code)]

use core::fmt::{self, Write as _};
use std::env;
use std::path::Path;

use daehan_contract::comp_wire::json_escape_into;

pub const MAX_SCM_RIGHTS_FDS: usize = 8;
pub const LINUX_MSG_CTRUNC: i32 = 0x08;
pub const LINUX_SOL_SOCKET: i32 = 1;
pub const LINUX_SCM_RIGHTS: i32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicLibProbe {
    pub soname: &'static str,
    pub available: bool,
    pub resolved_symbols: usize,
    pub required_symbols: usize,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmEglProbeReport {
    pub drm: DynamicLibProbe,
    pub gbm: DynamicLibProbe,
    pub egl: DynamicLibProbe,
    pub glesv2: DynamicLibProbe,
    pub drm_render_nodes: Vec<String>,
    pub scm_rights_supported: bool,
}

impl DrmEglProbeReport {
    #[must_use]
    pub fn drm_kms_ready(&self) -> bool {
        self.drm.available
            && self.gbm.available
            && self.egl.available
            && self.glesv2.available
            && !self.drm_render_nodes.is_empty()
    }

    #[must_use]
    pub fn egl_ready(&self) -> bool {
        self.egl.available && self.glesv2.available
    }

    #[must_use]
    pub fn unavailable_summary(&self) -> String {
        let mut missing = Vec::new();
        for lib in [&self.drm, &self.gbm, &self.egl, &self.glesv2] {
            if !lib.available {
                missing.push(format!("{} ({})", lib.soname, lib.detail));
            }
        }
        if self.drm_render_nodes.is_empty() {
            missing.push("no /dev/dri/card* DRM KMS node detected".to_owned());
        }
        if missing.is_empty() { "drm-kms ready".to_owned() } else { missing.join("; ") }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"drm_kms_ready\":{},\"egl_ready\":{},\"scm_rights_supported\":{},\"libs\":[",
            self.drm_kms_ready(), self.egl_ready(), self.scm_rights_supported
        );
        for (i, lib) in [&self.drm, &self.gbm, &self.egl, &self.glesv2].iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let mut esc = String::new();
            json_escape_into(&lib.detail, &mut esc);
            let _ = write!(
                out,
                "{{\"soname\":\"{}\",\"available\":{},\"resolved_symbols\":{},\"required_symbols\":{},\"detail\":\"{}\"}}",
                lib.soname, lib.available, lib.resolved_symbols, lib.required_symbols, esc
            );
        }
        out.push_str("],\"drm_nodes\":[");
        for (i, node) in self.drm_render_nodes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let mut esc = String::new();
            json_escape_into(node, &mut esc);
            let _ = write!(out, "\"{esc}\"");
        }
        out.push_str("]}");
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedHostProbe {
    pub wayland_display: Option<String>,
    pub runtime_dir: Option<String>,
    pub socket_exists: bool,
    pub egl_ready: bool,
    pub reason: String,
}

impl NestedHostProbe {
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        self.socket_exists && self.egl_ready
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfiTransportError {
    PlatformUnsupported { operation: &'static str },
    InvalidFd { fd: i32 },
    TooManyFds { count: usize, max: usize },
    EmptyPayload,
    ControlMessageTruncated { discarded_fds: usize },
    SyscallFailed { operation: &'static str, errno: i32 },
}

impl fmt::Display for FfiTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PlatformUnsupported { operation } => {
                write!(f, "{operation} is only supported on Linux AF_UNIX sockets")
            }
            Self::InvalidFd { fd } => write!(f, "invalid file descriptor ({fd} < 0)"),
            Self::TooManyFds { count, max } => write!(f, "too many SCM_RIGHTS fds ({count} > {max})"),
            Self::EmptyPayload => write!(f, "SCM_RIGHTS payload must contain at least 1 byte"),
            Self::ControlMessageTruncated { discarded_fds } => write!(
                f,
                "SCM_RIGHTS control buffer truncated (MSG_CTRUNC); closed {discarded_fds} fd(s)"
            ),
            Self::SyscallFailed { operation, errno } => {
                write!(f, "Linux syscall {operation} failed (errno={errno})")
            }
        }
    }
}

impl std::error::Error for FfiTransportError {}

pub enum DrmEglRuntime {
    #[cfg(target_os = "linux")]
    Live {
        _drm: linux_ffi::DynamicLibHandle,
        _gbm: linux_ffi::DynamicLibHandle,
        _egl: linux_ffi::DynamicLibHandle,
        _glesv2: linux_ffi::DynamicLibHandle,
        report: DrmEglProbeReport,
    },
    SimFallback {
        report: DrmEglProbeReport,
        reason: String,
    },
}

impl DrmEglRuntime {
    #[must_use]
    pub fn probe_or_sim() -> Self {
        #[cfg(target_os = "linux")]
        {
            linux_ffi::open_live_or_sim()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let report = probe_drm_egl_runtime();
            let reason = report.unavailable_summary();
            Self::SimFallback { report, reason }
        }
    }

    #[must_use]
    pub const fn is_live_hardware(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::Live { .. } => true,
            Self::SimFallback { .. } => false,
        }
    }

    #[must_use]
    pub fn probe_report(&self) -> &DrmEglProbeReport {
        match self {
            #[cfg(target_os = "linux")]
            Self::Live { report, .. } => report,
            Self::SimFallback { report, .. } => report,
        }
    }
}

#[must_use]
pub fn probe_drm_egl_runtime() -> DrmEglProbeReport {
    #[cfg(target_os = "linux")]
    {
        linux_ffi::probe_all_libs()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let make = |soname: &'static str, req: usize| DynamicLibProbe {
            soname,
            available: false,
            resolved_symbols: 0,
            required_symbols: req,
            detail: "non-Linux platform (pure-Rust SimFallback active)".to_owned(),
        };
        DrmEglProbeReport {
            drm: make("libdrm.so.2", 5),
            gbm: make("libgbm.so.1", 5),
            egl: make("libEGL.so.1", 5),
            glesv2: make("libGLESv2.so.2", 4),
            drm_render_nodes: Vec::new(),
            scm_rights_supported: false,
        }
    }
}

#[must_use]
pub fn probe_nested_wayland_host() -> NestedHostProbe {
    let report = probe_drm_egl_runtime();
    let wayland_display = env::var("WAYLAND_DISPLAY").ok().filter(|s| !s.trim().is_empty());
    let runtime_dir = env::var("XDG_RUNTIME_DIR").ok().filter(|s| !s.trim().is_empty());
    let socket_exists = match (&wayland_display, &runtime_dir) {
        (Some(disp), Some(dir)) => {
            let p = if Path::new(disp).is_absolute() {
                Path::new(disp).to_path_buf()
            } else {
                Path::new(dir).join(disp)
            };
            p.exists()
        }
        _ => false,
    };
    let reason = if !cfg!(target_os = "linux") {
        "nested Wayland backend requires Linux host Wayland compositor + EGL/GLESv2".to_owned()
    } else if wayland_display.is_none() || runtime_dir.is_none() {
        "WAYLAND_DISPLAY or XDG_RUNTIME_DIR is unset in current session".to_owned()
    } else if !socket_exists {
        "host Wayland display socket does not exist under XDG_RUNTIME_DIR".to_owned()
    } else if !report.egl_ready() {
        format!("EGL/GLESv2 unavailable: {}; {}", report.egl.detail, report.glesv2.detail)
    } else {
        "nested Wayland host socket and EGL/GLESv2 ready".to_owned()
    };
    NestedHostProbe { wayland_display, runtime_dir, socket_exists, egl_ready: report.egl_ready(), reason }
}

pub fn send_fd_with_payload(sock_fd: i32, payload: &[u8], fds: &[i32]) -> Result<usize, FfiTransportError> {
    if sock_fd < 0 {
        return Err(FfiTransportError::InvalidFd { fd: sock_fd });
    }
    if payload.is_empty() {
        return Err(FfiTransportError::EmptyPayload);
    }
    if fds.len() > MAX_SCM_RIGHTS_FDS {
        return Err(FfiTransportError::TooManyFds { count: fds.len(), max: MAX_SCM_RIGHTS_FDS });
    }
    for &fd in fds {
        if fd < 0 {
            return Err(FfiTransportError::InvalidFd { fd });
        }
    }
    #[cfg(target_os = "linux")]
    {
        linux_ffi::send_scm_rights(sock_fd, payload, fds)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (sock_fd, payload, fds);
        Err(FfiTransportError::PlatformUnsupported { operation: "sendmsg(SCM_RIGHTS)" })
    }
}

pub fn recv_fd_with_payload(sock_fd: i32, buf: &mut [u8], max_fds: usize) -> Result<(usize, Vec<i32>), FfiTransportError> {
    if sock_fd < 0 {
        return Err(FfiTransportError::InvalidFd { fd: sock_fd });
    }
    if buf.is_empty() {
        return Err(FfiTransportError::EmptyPayload);
    }
    let clamped = max_fds.min(MAX_SCM_RIGHTS_FDS);
    #[cfg(target_os = "linux")]
    {
        linux_ffi::recv_scm_rights(sock_fd, buf, clamped)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (sock_fd, buf, clamped);
        Err(FfiTransportError::PlatformUnsupported { operation: "recvmsg(SCM_RIGHTS)" })
    }
}

const CMSG_HDR_RAW_SIZE: usize = core::mem::size_of::<usize>() + 2 * core::mem::size_of::<i32>();

const fn checked_cmsg_align(len: usize) -> Option<usize> {
    let a = core::mem::align_of::<usize>();
    match len.checked_add(a - 1) {
        Some(v) => Some(v & !(a - 1)),
        None => None,
    }
}

/// Pure-Rust `cmsghdr` chain parser (`0` `unsafe`): iterates EVERY `CmsgHdr` entry in `ctrl`,
/// retains at most `max_fds` from `SOL_SOCKET`/`SCM_RIGHTS`, immediately invokes `close_fd` for
/// every excess/padding-slack FD, and on `MSG_CTRUNC` closes ALL collected FDs and fails closed.
pub fn finalize_scm_rights_control_buf(
    ctrl: &[u8],
    msg_flags: i32,
    max_fds: usize,
    mut close_fd: impl FnMut(i32),
) -> Result<Vec<i32>, FfiTransportError> {
    let mut out_fds = Vec::new();
    let Some(hdr_aligned) = checked_cmsg_align(CMSG_HDR_RAW_SIZE) else {
        return Ok(out_fds);
    };
    let usize_sz = core::mem::size_of::<usize>();
    let mut offset = 0usize;
    while let Some(hdr_end) = offset.checked_add(hdr_aligned) {
        if hdr_end > ctrl.len() {
            break;
        }
        let cmsg_len = usize::from_ne_bytes(
            ctrl[offset..offset + usize_sz].try_into().expect("cmsg_len slice"),
        );
        let cmsg_level = i32::from_ne_bytes(
            ctrl[offset + usize_sz..offset + usize_sz + 4].try_into().expect("cmsg_level slice"),
        );
        let cmsg_type = i32::from_ne_bytes(
            ctrl[offset + usize_sz + 4..offset + usize_sz + 8].try_into().expect("cmsg_type slice"),
        );
        if cmsg_len < hdr_aligned {
            break;
        }
        let Some(entry_end) = offset.checked_add(cmsg_len) else {
            break;
        };
        if entry_end > ctrl.len() {
            break;
        }
        if cmsg_level == LINUX_SOL_SOCKET && cmsg_type == LINUX_SCM_RIGHTS {
            for chunk in ctrl[hdr_end..entry_end].chunks_exact(core::mem::size_of::<i32>()) {
                let fd = i32::from_ne_bytes(chunk.try_into().expect("fd slice"));
                if out_fds.len() < max_fds {
                    out_fds.push(fd);
                } else if fd >= 0 {
                    close_fd(fd);
                }
            }
        }
        let Some(step) = checked_cmsg_align(cmsg_len) else {
            break;
        };
        if step == 0 {
            break;
        }
        let Some(next_offset) = offset.checked_add(step) else {
            break;
        };
        offset = next_offset;
    }
    if (msg_flags & LINUX_MSG_CTRUNC) != 0 {
        let discarded = out_fds.len();
        for &fd in &out_fds {
            if fd >= 0 {
                close_fd(fd);
            }
        }
        return Err(FfiTransportError::ControlMessageTruncated { discarded_fds: discarded });
    }
    Ok(out_fds)
}

#[cfg(target_os = "linux")]
mod linux_ffi {
    use core::ffi::{c_char, c_int, c_void};
    use core::mem::{align_of, size_of};
    use core::ptr;
    use std::path::Path;

    use super::{DrmEglProbeReport, DrmEglRuntime, DynamicLibProbe, FfiTransportError, MAX_SCM_RIGHTS_FDS};

    const RTLD_LAZY: c_int = 0x0001;
    const SOL_SOCKET: c_int = 1;
    const SCM_RIGHTS: c_int = 1;
    const MSG_NOSIGNAL: c_int = 0x4000;
    const MSG_CMSG_CLOEXEC: c_int = 0x4000_0000;

    #[repr(C)]
    struct IoVec { iov_base: *mut c_void, iov_len: usize }

    #[repr(C)]
    struct MsgHdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        #[cfg(target_pointer_width = "64")]
        _pad0: u32,
        msg_iov: *mut IoVec,
        msg_iovlen: usize,
        msg_control: *mut c_void,
        msg_controllen: usize,
        msg_flags: c_int,
        #[cfg(target_pointer_width = "64")]
        _pad1: c_int,
    }

    #[repr(C)]
    struct CmsgHdr { cmsg_len: usize, cmsg_level: c_int, cmsg_type: c_int }

    #[repr(C, align(8))]
    struct ControlBuf([u8; 128]);

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn sendmsg(sockfd: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
        fn recvmsg(sockfd: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
        fn __errno_location() -> *mut c_int;
    }

    pub(super) struct DynamicLibHandle { handle: *mut c_void }
    unsafe impl Send for DynamicLibHandle {}
    unsafe impl Sync for DynamicLibHandle {}

    impl Drop for DynamicLibHandle {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { let _ = dlclose(self.handle); }
                self.handle = ptr::null_mut();
            }
        }
    }

    const DRM_SYMS: &[&[u8]] = &[
        b"drmModeGetResources\0", b"drmModeFreeResources\0",
        b"drmModeAtomicAlloc\0", b"drmModeAtomicFree\0", b"drmPrimeHandleToFD\0",
    ];
    const GBM_SYMS: &[&[u8]] = &[
        b"gbm_create_device\0", b"gbm_device_destroy\0",
        b"gbm_bo_create\0", b"gbm_bo_get_fd\0", b"gbm_bo_destroy\0",
    ];
    const EGL_SYMS: &[&[u8]] = &[
        b"eglGetDisplay\0", b"eglInitialize\0", b"eglTerminate\0",
        b"eglGetProcAddress\0", b"eglSwapBuffers\0",
    ];
    const GLES_SYMS: &[&[u8]] = &[b"glGetString\0", b"glViewport\0", b"glClear\0", b"glFinish\0"];

    fn open_and_verify(
        soname: &'static str,
        soname_nul: &'static [u8],
        symbols: &[&[u8]],
    ) -> (Option<DynamicLibHandle>, DynamicLibProbe) {
        let h = unsafe { dlopen(soname_nul.as_ptr().cast::<c_char>(), RTLD_LAZY) };
        if h.is_null() {
            return (None, DynamicLibProbe {
                soname, available: false, resolved_symbols: 0, required_symbols: symbols.len(),
                detail: format!("dlopen(\"{soname}\") returned NULL"),
            });
        }
        let resolved = symbols.iter().filter(|sym| !unsafe { dlsym(h, sym.as_ptr().cast::<c_char>()) }.is_null()).count();
        let ok = resolved == symbols.len();
        let probe = DynamicLibProbe {
            soname, available: ok, resolved_symbols: resolved, required_symbols: symbols.len(),
            detail: if ok { "loaded".to_owned() } else { format!("resolved {resolved}/{} symbols", symbols.len()) },
        };
        if ok { (Some(DynamicLibHandle { handle: h }), probe) } else { unsafe { let _ = dlclose(h); } (None, probe) }
    }

    fn discover_drm_nodes() -> Vec<String> {
        (0..8).map(|i| format!("/dev/dri/card{i}")).filter(|p| Path::new(p).exists()).collect()
    }

    pub(super) fn probe_all_libs() -> DrmEglProbeReport {
        let (_, drm) = open_and_verify("libdrm.so.2", b"libdrm.so.2\0", DRM_SYMS);
        let (_, gbm) = open_and_verify("libgbm.so.1", b"libgbm.so.1\0", GBM_SYMS);
        let (_, egl) = open_and_verify("libEGL.so.1", b"libEGL.so.1\0", EGL_SYMS);
        let (_, glesv2) = open_and_verify("libGLESv2.so.2", b"libGLESv2.so.2\0", GLES_SYMS);
        DrmEglProbeReport { drm, gbm, egl, glesv2, drm_render_nodes: discover_drm_nodes(), scm_rights_supported: true }
    }

    pub(super) fn open_live_or_sim() -> DrmEglRuntime {
        let (h_drm, drm) = open_and_verify("libdrm.so.2", b"libdrm.so.2\0", DRM_SYMS);
        let (h_gbm, gbm) = open_and_verify("libgbm.so.1", b"libgbm.so.1\0", GBM_SYMS);
        let (h_egl, egl) = open_and_verify("libEGL.so.1", b"libEGL.so.1\0", EGL_SYMS);
        let (h_gles, glesv2) = open_and_verify("libGLESv2.so.2", b"libGLESv2.so.2\0", GLES_SYMS);
        let report = DrmEglProbeReport { drm, gbm, egl, glesv2, drm_render_nodes: discover_drm_nodes(), scm_rights_supported: true };
        if let (Some(_drm), Some(_gbm), Some(_egl), Some(_glesv2)) = (h_drm, h_gbm, h_egl, h_gles) {
            if !report.drm_render_nodes.is_empty() {
                return DrmEglRuntime::Live { _drm, _gbm, _egl, _glesv2, report };
            }
        }
        let reason = report.unavailable_summary();
        DrmEglRuntime::SimFallback { report, reason }
    }

    const fn cmsg_align(len: usize) -> usize { let a = align_of::<usize>(); (len + a - 1) & !(a - 1) }
    const fn cmsg_len(data_len: usize) -> usize { cmsg_align(size_of::<CmsgHdr>()) + data_len }
    const fn cmsg_space(data_len: usize) -> usize { cmsg_align(size_of::<CmsgHdr>()) + cmsg_align(data_len) }

    pub(super) fn send_scm_rights(sock_fd: i32, payload: &[u8], fds: &[i32]) -> Result<usize, FfiTransportError> {
        let mut iov = IoVec { iov_base: payload.as_ptr() as *mut c_void, iov_len: payload.len() };
        let mut cbuf = ControlBuf([0u8; 128]);
        let fd_bytes = fds.len() * size_of::<c_int>();
        let (ctrl_ptr, ctrl_len) = if fds.is_empty() { (ptr::null_mut(), 0usize) } else {
            let space = cmsg_space(fd_bytes);
            if space > cbuf.0.len() {
                return Err(FfiTransportError::TooManyFds { count: fds.len(), max: MAX_SCM_RIGHTS_FDS });
            }
            unsafe {
                let hdr = cbuf.0.as_mut_ptr().cast::<CmsgHdr>();
                (*hdr).cmsg_len = cmsg_len(fd_bytes);
                (*hdr).cmsg_level = SOL_SOCKET;
                (*hdr).cmsg_type = SCM_RIGHTS;
                let data_ptr = cbuf.0.as_mut_ptr().add(cmsg_align(size_of::<CmsgHdr>())).cast::<c_int>();
                for (i, &fd) in fds.iter().enumerate() {
                    ptr::write_unaligned(data_ptr.add(i), fd as c_int);
                }
            }
            (cbuf.0.as_mut_ptr().cast::<c_void>(), space)
        };
        let msg = MsgHdr {
            msg_name: ptr::null_mut(), msg_namelen: 0,
            #[cfg(target_pointer_width = "64")] _pad0: 0,
            msg_iov: &mut iov, msg_iovlen: 1, msg_control: ctrl_ptr, msg_controllen: ctrl_len, msg_flags: 0,
            #[cfg(target_pointer_width = "64")] _pad1: 0,
        };
        let rc = unsafe { sendmsg(sock_fd as c_int, &msg, MSG_NOSIGNAL) };
        if rc < 0 {
            return Err(FfiTransportError::SyscallFailed { operation: "sendmsg", errno: unsafe { *__errno_location() } });
        }
        Ok(rc as usize)
    }

    pub(super) fn recv_scm_rights(sock_fd: i32, buf: &mut [u8], max_fds: usize) -> Result<(usize, Vec<i32>), FfiTransportError> {
        let mut iov = IoVec { iov_base: buf.as_mut_ptr().cast::<c_void>(), iov_len: buf.len() };
        let mut cbuf = ControlBuf([0u8; 128]);
        let want_space = if max_fds == 0 { 0 } else { cmsg_space(max_fds * size_of::<c_int>()).min(cbuf.0.len()) };
        let mut msg = MsgHdr {
            msg_name: ptr::null_mut(), msg_namelen: 0,
            #[cfg(target_pointer_width = "64")] _pad0: 0,
            msg_iov: &mut iov, msg_iovlen: 1,
            msg_control: if want_space > 0 { cbuf.0.as_mut_ptr().cast::<c_void>() } else { ptr::null_mut() },
            msg_controllen: want_space, msg_flags: 0,
            #[cfg(target_pointer_width = "64")] _pad1: 0,
        };
        let rc = unsafe { recvmsg(sock_fd as c_int, &mut msg, MSG_CMSG_CLOEXEC) };
        if rc < 0 {
            return Err(FfiTransportError::SyscallFailed { operation: "recvmsg", errno: unsafe { *__errno_location() } });
        }
        let ctrl_len = msg.msg_controllen.min(want_space);
        let out_fds = super::finalize_scm_rights_control_buf(
            &cbuf.0[..ctrl_len],
            msg.msg_flags as i32,
            max_fds,
            |fd| unsafe { let _ = close(fd as c_int); },
        )?;
        Ok((rc as usize, out_fds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_drm_egl_runtime_never_panics() {
        let rt = DrmEglRuntime::probe_or_sim();
        let json = rt.probe_report().to_json();
        for lib in ["libdrm.so.2", "libgbm.so.1", "libEGL.so.1", "libGLESv2.so.2"] {
            assert!(json.contains(lib));
        }
        assert!(!probe_nested_wayland_host().reason.is_empty());
    }

    #[test]
    fn test_scm_rights_rejects_invalid_args_safely() {
        assert!(matches!(send_fd_with_payload(-1, b"x", &[]), Err(FfiTransportError::InvalidFd { fd: -1 })));
        assert!(matches!(send_fd_with_payload(3, b"", &[]), Err(FfiTransportError::EmptyPayload)));
        assert!(matches!(
            send_fd_with_payload(3, b"x", &[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            Err(FfiTransportError::TooManyFds { count: 9, max: 8 })
        ));
    }
}
