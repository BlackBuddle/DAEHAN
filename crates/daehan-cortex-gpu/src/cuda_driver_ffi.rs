// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined runtime `dlopen("libcuda.so.1")` CUDA Driver API adapter:
//! - Runtime GPU discovery (`cuDeviceGetName`, `cuDeviceGetAttribute`, `cuMemGetInfo_v2` -> `GpuDeviceCaps`).
//! - Manifest-driven dynamic dual-stream Pinned-DMA (`num_layers x layer_activation_bytes`).
//! - Bounds-checked `DeviceBufferId` allocations (`0` forged pointers, RAII `Drop` cleanup).
//! - Zero-alloc stack-packed `KernelArg` PTX/CUBIN launch ABI + built-in `daehan_dp4a_gemv_f32`.
//! - Mandatory 1-block PTX `P0` wake kick before DeepSleep bulk HtoD restoration.
//!
//! Zero compile-time `-lcuda` `DT_NEEDED` dependency: `daehand` never aborts at ELF load time when
//! `nvidia.ko` is absent or recovering. `unsafe` in `daehan-cortex-gpu` is strictly confined here.

#![allow(unsafe_code)]

use std::collections::HashMap;

use daehan_contract::{GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr};

use crate::port::{
    CacheBlendStitchReport, CacheBlendStitchRequest, CortexBackendKind, CortexError,
    CortexPipelineConfig, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec,
    LiveGpuTelemetry, PipelineSyncTelemetry, PowerTransitionReport, WakeP0Report,
    ASYNC_STAGING_RING_SLOTS,
};

/// `RTX 4070 SUPER` (`AD104`) physical L2 cache size (`36 MiB`, `M13`).
pub const AD104_L2_TOTAL_BYTES: usize = 36 * 1024 * 1024;
/// Maximum DeltaNet/KDA recurrent state L2 persistence budget (`24 MiB`, `M13`).
pub const AD104_L2_MAX_PERSIST_BYTES: usize = 24 * 1024 * 1024;
/// `CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06`.
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: i32 = 0x06;
/// `CUstreamAttrID::CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1`.
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: i32 = 1;
/// `CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL = 0`.
pub const CU_ACCESS_PROPERTY_NORMAL: i32 = 0;
/// `CUaccessProperty::CU_ACCESS_PROPERTY_STREAMING = 1`.
pub const CU_ACCESS_PROPERTY_STREAMING: i32 = 1;
/// `CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING = 2`.
pub const CU_ACCESS_PROPERTY_PERSISTING: i32 = 2;

/// Opaque RAII handle to an instantiated `CUgraphExec` owned by [`CudaDriverCortex`] (`M18`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaGraphHandle(pub u64);

/// Telemetry returned by [`CudaDriverCortex::configure_l2_persisting_window`] (`M13`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2PersistenceReport {
    pub applied: bool,
    pub requested_limit_bytes: usize,
    pub applied_limit_bytes: usize,
    pub window_bytes: usize,
    pub hit_ratio: f32,
}

/// Discovered stream priority range and low-priority prefill stream availability (`M19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPriorityInfo {
    pub least_priority: i32,
    pub greatest_priority: i32,
    pub low_priority_stream_active: bool,
}

/// Clamp L2 persistence budget (`<= 24 MiB`), window bytes, and hit ratio (`[0.0, 1.0]`).
#[inline]
#[must_use]
pub fn clamp_l2_persist_window(
    requested_limit_bytes: usize,
    window_bytes: usize,
    hit_ratio: f32,
) -> (usize, usize, f32) {
    let limit = requested_limit_bytes.min(AD104_L2_MAX_PERSIST_BYTES);
    let win = window_bytes.min(AD104_L2_TOTAL_BYTES);
    let ratio = if hit_ratio.is_finite() {
        hit_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (limit, win, ratio)
}

/// Monotonic per-cortex asynchronous pinned staging ring cursor & in-flight slot tracker (`ENG-08`).
///
/// Shared across trunk `HotGpuModelRuntime` and companion `mtp_gpu` runtimes bound to the same
/// `LinuxCudaDriverCortex` so interleaved async DMA transfers never alias pinned slots or
/// overwrite in-flight host staging buffers without synchronizing the slot's `CUevent`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct AsyncStagingRingState {
    cursor: usize,
    in_flight: [bool; ASYNC_STAGING_RING_SLOTS],
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl AsyncStagingRingState {
    const fn new() -> Self {
        Self {
            cursor: 0,
            in_flight: [false; ASYNC_STAGING_RING_SLOTS],
        }
    }

    #[inline]
    fn acquire_slot(&mut self) -> (usize, bool) {
        let slot = self.cursor % ASYNC_STAGING_RING_SLOTS;
        self.cursor = self.cursor.wrapping_add(1);
        (slot, self.in_flight[slot])
    }

    #[inline]
    fn mark_in_flight(&mut self, slot: usize) {
        self.in_flight[slot % ASYNC_STAGING_RING_SLOTS] = true;
    }

    #[inline]
    fn mark_slot_synced(&mut self, slot: usize) {
        self.in_flight[slot % ASYNC_STAGING_RING_SLOTS] = false;
    }

    #[inline]
    fn mark_all_synced(&mut self) {
        self.in_flight.fill(false);
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct AllocatedDeviceBuffer {
    id: DeviceBufferId,
    d_ptr: u64,
    host_ptr: usize,
    is_host_mapped: bool,
    byte_len: usize,
}

/// Compacting `O(1)` device-buffer table with `swap_remove` slot reclamation, checked ID
/// allocation (`ENG-15`), and exact live allocated byte tracking (`B0` hygiene).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct DeviceBufferSlotTable {
    next_buf_id: u32,
    entries: Vec<AllocatedDeviceBuffer>,
    index_by_id: HashMap<DeviceBufferId, usize>,
    total_allocated_bytes: u64,
    total_host_mapped_bytes: u64,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl DeviceBufferSlotTable {
    fn with_capacity(cap: usize) -> Self {
        Self {
            next_buf_id: 1,
            entries: Vec::with_capacity(cap),
            index_by_id: HashMap::with_capacity(cap),
            total_allocated_bytes: 0,
            total_host_mapped_bytes: 0,
        }
    }

    fn reserve_next_id(&self) -> Result<(DeviceBufferId, u32), CortexError> {
        let id = self.next_buf_id;
        let next = id
            .checked_add(1)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Ok((DeviceBufferId(id), next))
    }

    fn insert(&mut self, id: DeviceBufferId, next_id: u32, d_ptr: u64, byte_len: usize) {
        self.insert_with_backing(id, next_id, d_ptr, 0, false, byte_len);
    }

    fn insert_with_backing(
        &mut self,
        id: DeviceBufferId,
        next_id: u32,
        d_ptr: u64,
        host_ptr: usize,
        is_host_mapped: bool,
        byte_len: usize,
    ) {
        self.next_buf_id = next_id;
        let idx = self.entries.len();
        self.entries.push(AllocatedDeviceBuffer {
            id,
            d_ptr,
            host_ptr,
            is_host_mapped,
            byte_len,
        });
        self.index_by_id.insert(id, idx);
        if is_host_mapped {
            self.total_host_mapped_bytes = self
                .total_host_mapped_bytes
                .saturating_add(byte_len as u64);
        } else {
            self.total_allocated_bytes = self.total_allocated_bytes.saturating_add(byte_len as u64);
        }
    }

    #[inline]
    fn find(&self, id: DeviceBufferId) -> Result<&AllocatedDeviceBuffer, CortexError> {
        let &idx = self
            .index_by_id
            .get(&id)
            .ok_or(CortexError::InvalidDeviceBuffer(id))?;
        self.entries
            .get(idx)
            .ok_or(CortexError::InvalidDeviceBuffer(id))
    }

    fn remove(&mut self, id: DeviceBufferId) -> Result<AllocatedDeviceBuffer, CortexError> {
        let idx = self
            .index_by_id
            .remove(&id)
            .ok_or(CortexError::InvalidDeviceBuffer(id))?;
        let removed = self.entries.swap_remove(idx);
        if idx < self.entries.len() {
            let moved_id = self.entries[idx].id;
            self.index_by_id.insert(moved_id, idx);
        }
        if removed.is_host_mapped {
            self.total_host_mapped_bytes = self
                .total_host_mapped_bytes
                .saturating_sub(removed.byte_len as u64);
        } else {
            self.total_allocated_bytes = self
                .total_allocated_bytes
                .saturating_sub(removed.byte_len as u64);
        }
        Ok(removed)
    }

    fn drain_all(&mut self) -> std::vec::Drain<'_, AllocatedDeviceBuffer> {
        self.index_by_id.clear();
        self.total_allocated_bytes = 0;
        self.total_host_mapped_bytes = 0;
        self.entries.drain(..)
    }

    #[inline]
    const fn total_allocated_bytes(&self) -> u64 {
        self.total_allocated_bytes
    }

    #[inline]
    const fn total_host_mapped_bytes(&self) -> u64 {
        self.total_host_mapped_bytes
    }
}

#[cfg(target_os = "linux")]
mod linux_cuda {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use core::ptr;
    use std::time::Instant;

    use daehan_contract::{GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr, DELTANET_FOOTER_MAGIC};
    use daehan_core::{cacheblend_stitching, gpu_sleep_power_fsm_step};

    use super::{
        clamp_l2_persist_window, AllocatedDeviceBuffer, AsyncStagingRingState, CudaGraphHandle,
        DeviceBufferSlotTable, L2PersistenceReport, StreamPriorityInfo,
        CU_ACCESS_PROPERTY_PERSISTING, CU_ACCESS_PROPERTY_STREAMING,
        CU_LIMIT_PERSISTING_L2_CACHE_SIZE, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    };
    use crate::port::{
        validate_builtin_hot_kernel_contract, validate_dp4a_gemv_contract, CacheBlendStitchReport,
        CacheBlendStitchRequest, CortexBackendKind, CortexError, CortexPipelineConfig,
        DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, LiveGpuTelemetry,
        PipelineSyncTelemetry, PowerTransitionReport, PtxParamSignature, WakeP0Report,
        ASYNC_STAGING_RING_SLOTS, ASYNC_STAGING_SLOT_BYTES, BUILTIN_DP4A_GEMV_MODULE_ID,
        DEEPSLEEP_VRAM_THRESHOLD_BYTES, DP4A_GEMV_ENTRY_SYMBOL, DP4A_GEMV_PTX, MAX_KERNEL_ARGS,
        P0_WAKE_DUMMY_PTX, P0_WAKE_ENTRY_SYMBOL,
    };

    const RTLD_LAZY: c_int = 0x0001;
    const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
    const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
    const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
    /// `4 MiB` pinned host staging buffer:
    /// - Lower `512 KiB` (`128 × 4,096 B`) reserved for zero-sync async staging ring
    ///   (`upload_device_buffer_async` / `stage_typed_ptr_table_async`).
    /// - Upper `3.5 MiB` (`3,670,016 B >= 2.262 MiB VQFF`) reserved for synchronous
    ///   `upload_device_buffer` / `download_device_buffer` transfers.
    const PINNED_IO_STAGING_BYTES: usize = 4 * 1024 * 1024;
    const ASYNC_RING_TOTAL_BYTES: usize = ASYNC_STAGING_RING_SLOTS * ASYNC_STAGING_SLOT_BYTES;
    const SYNC_IO_STAGING_OFFSET: usize = ASYNC_RING_TOTAL_BYTES;
    const SYNC_IO_STAGING_BYTES: usize = PINNED_IO_STAGING_BYTES - SYNC_IO_STAGING_OFFSET;

    const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
    const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
    const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: c_int = 40;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

    const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
    const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
    const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
    const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

    const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
    const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_int = 1;

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuStream = *mut c_void;
    type CuEvent = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuGraph = *mut c_void;
    type CuGraphExec = *mut c_void;
    type CuExternalMemory = *mut c_void;
    type CuDevicePtr = u64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    union CuExternalMemoryHandleUnion {
        fd: c_int,
        _pad: [*const c_void; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CudaExternalMemoryHandleDesc {
        handle_type: c_int,
        handle: CuExternalMemoryHandleUnion,
        size: u64,
        flags: c_uint,
        reserved: [c_uint; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CudaExternalMemoryBufferDesc {
        offset: u64,
        size: u64,
        flags: c_uint,
        reserved: [c_uint; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuAccessPolicyWindow {
        base_ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: c_int,
        miss_prop: c_int,
    }

    #[repr(C)]
    union CuStreamAttrValue {
        access_policy_window: CuAccessPolicyWindow,
        _pad: [u64; 8],
    }

    struct CapturedCudaGraph {
        graph: CuGraph,
        exec: CuGraphExec,
    }

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
    type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
    type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
    type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuCtxDestroy = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
    type FnCuMemHostGetDevicePointer =
        unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult;
    type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuMemcpyHtoDAsync =
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
    type FnCuMemcpyDtoHAsync =
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
    type FnCuMemsetD8Async =
        unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
    type FnCuMemsetD8 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
    type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
    type FnCuStreamCreateWithPriority =
        unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult;
    type FnCuCtxGetStreamPriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult;
    type FnCuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CuResult;
    type FnCuStreamSetAttribute =
        unsafe extern "C" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult;
    type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
    type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
    type FnCuGraphCreate = unsafe extern "C" fn(*mut CuGraph, c_uint) -> CuResult;
    type FnCuGraphInstantiateWithFlags =
        unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
    type FnCuGraphInstantiate = unsafe extern "C" fn(
        *mut CuGraphExec,
        CuGraph,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> CuResult;
    type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
    type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
    type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
    type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
    type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
    type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
    type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
    type FnCuModuleGetFunction =
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    type FnCuFuncGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult;
    type FnCuLaunchKernel = unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;
    type FnCuImportExternalMemory = unsafe extern "C" fn(
        *mut CuExternalMemory,
        *const CudaExternalMemoryHandleDesc,
    ) -> CuResult;
    type FnCuExternalMemoryGetMappedBuffer = unsafe extern "C" fn(
        *mut CuDevicePtr,
        CuExternalMemory,
        *const CudaExternalMemoryBufferDesc,
    ) -> CuResult;
    type FnCuDestroyExternalMemory = unsafe extern "C" fn(CuExternalMemory) -> CuResult;

    /// Standalone RAII dynamic `libcuda.so.1` external-memory symbol bundle so
    /// [`super::CudaImportedExternalMemory`] remains self-contained and safe on `Drop`.
    pub(super) struct ExtMemLib {
        handle: *mut c_void,
        cu_import_external_memory: FnCuImportExternalMemory,
        cu_external_memory_get_mapped_buffer: FnCuExternalMemoryGetMappedBuffer,
        cu_destroy_external_memory: FnCuDestroyExternalMemory,
        cu_mem_free: FnCuMemFree,
    }

    // SAFETY: `dlopen` handle and resolved immutable CUDA Driver API function pointers are
    // process-wide symbols safe to share across threads.
    unsafe impl Send for ExtMemLib {}
    unsafe impl Sync for ExtMemLib {}

    impl ExtMemLib {
        pub(super) fn try_load() -> Option<std::sync::Arc<Self>> {
            unsafe {
                let h = dlopen(b"libcuda.so.1\0".as_ptr().cast::<c_char>(), RTLD_LAZY);
                if h.is_null() {
                    return None;
                }
                let p_import =
                    resolve_sym(h, b"cuImportExternalMemory\0", b"cuImportExternalMemory\0").ok();
                let p_map = resolve_sym(
                    h,
                    b"cuExternalMemoryGetMappedBuffer\0",
                    b"cuExternalMemoryGetMappedBuffer\0",
                )
                .ok();
                let p_destroy = resolve_sym(
                    h,
                    b"cuDestroyExternalMemory\0",
                    b"cuDestroyExternalMemory\0",
                )
                .ok();
                let p_free = resolve_sym(h, b"cuMemFree_v2\0", b"cuMemFree\0").ok();
                let (Some(pi), Some(pm), Some(pd), Some(pf)) =
                    (p_import, p_map, p_destroy, p_free)
                else {
                    let _ = dlclose(h);
                    return None;
                };
                Some(std::sync::Arc::new(Self {
                    handle: h,
                    cu_import_external_memory: core::mem::transmute::<
                        *mut c_void,
                        FnCuImportExternalMemory,
                    >(pi),
                    cu_external_memory_get_mapped_buffer: core::mem::transmute::<
                        *mut c_void,
                        FnCuExternalMemoryGetMappedBuffer,
                    >(pm),
                    cu_destroy_external_memory: core::mem::transmute::<
                        *mut c_void,
                        FnCuDestroyExternalMemory,
                    >(pd),
                    cu_mem_free: core::mem::transmute::<*mut c_void, FnCuMemFree>(pf),
                }))
            }
        }

        pub(super) fn import_fd(
            lib: &std::sync::Arc<Self>,
            fd: i32,
            size_bytes: u64,
            offset_bytes: u64,
        ) -> Result<super::CudaImportedExternalMemory, String> {
            extern "C" {
                fn dup(oldfd: c_int) -> c_int;
                fn close(fd: c_int) -> c_int;
            }
            let mapped_size = size_bytes
                .checked_sub(offset_bytes)
                .filter(|&s| s > 0)
                .ok_or_else(|| "invalid DMA-BUF offset_bytes (>= size_bytes)".to_string())?;
            let dup_fd = unsafe { dup(fd as c_int) };
            if dup_fd < 0 {
                return Err(format!("dup(fd={fd}) failed before cuImportExternalMemory"));
            }
            let handle_desc = CudaExternalMemoryHandleDesc {
                handle_type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                handle: CuExternalMemoryHandleUnion { fd: dup_fd },
                size: size_bytes,
                flags: 0,
                reserved: [0; 16],
            };
            let buf_desc = CudaExternalMemoryBufferDesc {
                offset: offset_bytes,
                size: mapped_size,
                flags: 0,
                reserved: [0; 16],
            };
            unsafe {
                let mut ext_mem: CuExternalMemory = ptr::null_mut();
                let rc_imp = (lib.cu_import_external_memory)(&mut ext_mem, &handle_desc);
                if rc_imp != 0 || ext_mem.is_null() {
                    let _ = close(dup_fd);
                    return Err(format!(
                        "cuImportExternalMemory failed (CUresult={rc_imp})"
                    ));
                }
                let mut dev_ptr: CuDevicePtr = 0;
                let rc_map = (lib.cu_external_memory_get_mapped_buffer)(
                    &mut dev_ptr,
                    ext_mem,
                    &buf_desc,
                );
                if rc_map != 0 || dev_ptr == 0 {
                    let _ = (lib.cu_destroy_external_memory)(ext_mem);
                    return Err(format!(
                        "cuExternalMemoryGetMappedBuffer failed (CUresult={rc_map})"
                    ));
                }
                Ok(super::CudaImportedExternalMemory {
                    lib: std::sync::Arc::clone(lib),
                    ext_mem,
                    device_ptr: dev_ptr,
                    size_bytes,
                    offset_bytes,
                    source_fd: fd,
                })
            }
        }

        pub(super) unsafe fn destroy_mapping(&self, ext_mem: CuExternalMemory, device_ptr: u64) {
            if device_ptr != 0 {
                let _ = (self.cu_mem_free)(device_ptr);
            }
            if !ext_mem.is_null() {
                let _ = (self.cu_destroy_external_memory)(ext_mem);
            }
        }
    }

    impl Drop for ExtMemLib {
        fn drop(&mut self) {
            unsafe {
                if !self.handle.is_null() {
                    let _ = dlclose(self.handle);
                    self.handle = ptr::null_mut();
                }
            }
        }
    }

    #[allow(dead_code)]
    struct CudaDriverVtable {
        handle: *mut c_void,
        cu_init: FnCuInit,
        cu_device_get: FnCuDeviceGet,
        cu_device_get_name: FnCuDeviceGetName,
        cu_device_get_attribute: FnCuDeviceGetAttribute,
        cu_ctx_create: FnCuCtxCreate,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_ctx_destroy: FnCuCtxDestroy,
        cu_mem_get_info: FnCuMemGetInfo,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_mem_host_alloc: FnCuMemHostAlloc,
        cu_mem_host_get_device_pointer: Option<FnCuMemHostGetDevicePointer>,
        cu_mem_free_host: FnCuMemFreeHost,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
        cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
        cu_memset_d8_async: Option<FnCuMemsetD8Async>,
        cu_memset_d8: Option<FnCuMemsetD8>,
        cu_stream_create: FnCuStreamCreate,
        cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority>,
        cu_ctx_get_stream_priority_range: Option<FnCuCtxGetStreamPriorityRange>,
        cu_ctx_set_limit: Option<FnCuCtxSetLimit>,
        cu_stream_set_attribute: Option<FnCuStreamSetAttribute>,
        cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
        cu_stream_end_capture: Option<FnCuStreamEndCapture>,
        cu_graph_create: Option<FnCuGraphCreate>,
        cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
        cu_graph_instantiate: Option<FnCuGraphInstantiate>,
        cu_graph_launch: Option<FnCuGraphLaunch>,
        cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
        cu_graph_destroy: Option<FnCuGraphDestroy>,
        cu_stream_destroy: FnCuStreamDestroy,
        cu_stream_synchronize: FnCuStreamSynchronize,
        cu_event_create: FnCuEventCreate,
        cu_event_destroy: FnCuEventDestroy,
        cu_event_record: FnCuEventRecord,
        cu_event_synchronize: FnCuEventSynchronize,
        cu_module_load_data: FnCuModuleLoadData,
        cu_module_unload: FnCuModuleUnload,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_func_get_attribute: FnCuFuncGetAttribute,
        cu_launch_kernel: FnCuLaunchKernel,
        cu_import_external_memory: Option<FnCuImportExternalMemory>,
        cu_external_memory_get_mapped_buffer: Option<FnCuExternalMemoryGetMappedBuffer>,
        cu_destroy_external_memory: Option<FnCuDestroyExternalMemory>,
    }

    unsafe fn resolve_sym(
        h: *mut c_void,
        primary: &'static [u8],
        fallback: &'static [u8],
    ) -> Result<*mut c_void, CortexError> {
        let p = dlsym(h, primary.as_ptr().cast::<c_char>());
        if !p.is_null() {
            return Ok(p);
        }
        let fb = dlsym(h, fallback.as_ptr().cast::<c_char>());
        if !fb.is_null() {
            return Ok(fb);
        }
        Err(CortexError::CudaDriverUnavailable(
            "required CUDA Driver API symbol missing in libcuda.so.1",
        ))
    }

    impl CudaDriverVtable {
        unsafe fn load() -> Result<Self, CortexError> {
            let h = dlopen(b"libcuda.so.1\0".as_ptr().cast::<c_char>(), RTLD_LAZY);
            if h.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "dlopen(\"libcuda.so.1\") returned NULL",
                ));
            }
            macro_rules! sym {
                ($p:literal, $f:literal, $ty:ty) => {{
                    match resolve_sym(h, $p, $f) {
                        Ok(ptr_fn) => core::mem::transmute::<*mut c_void, $ty>(ptr_fn),
                        Err(e) => {
                            let _ = dlclose(h);
                            return Err(e);
                        }
                    }
                }};
            }
            Ok(Self {
                handle: h,
                cu_init: sym!(b"cuInit\0", b"cuInit\0", FnCuInit),
                cu_device_get: sym!(b"cuDeviceGet\0", b"cuDeviceGet\0", FnCuDeviceGet),
                cu_device_get_name: sym!(
                    b"cuDeviceGetName\0",
                    b"cuDeviceGetName\0",
                    FnCuDeviceGetName
                ),
                cu_device_get_attribute: sym!(
                    b"cuDeviceGetAttribute\0",
                    b"cuDeviceGetAttribute\0",
                    FnCuDeviceGetAttribute
                ),
                cu_ctx_create: sym!(b"cuCtxCreate_v2\0", b"cuCtxCreate\0", FnCuCtxCreate),
                cu_ctx_set_current: sym!(
                    b"cuCtxSetCurrent\0",
                    b"cuCtxSetCurrent\0",
                    FnCuCtxSetCurrent
                ),
                cu_ctx_destroy: sym!(b"cuCtxDestroy_v2\0", b"cuCtxDestroy\0", FnCuCtxDestroy),
                cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0", b"cuMemGetInfo\0", FnCuMemGetInfo),
                cu_mem_alloc: sym!(b"cuMemAlloc_v2\0", b"cuMemAlloc\0", FnCuMemAlloc),
                cu_mem_free: sym!(b"cuMemFree_v2\0", b"cuMemFree\0", FnCuMemFree),
                cu_mem_host_alloc: sym!(
                    b"cuMemHostAlloc\0",
                    b"cuMemHostAlloc\0",
                    FnCuMemHostAlloc
                ),
                cu_mem_host_get_device_pointer: resolve_sym(
                    h,
                    b"cuMemHostGetDevicePointer_v2\0",
                    b"cuMemHostGetDevicePointer\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuMemHostGetDevicePointer>(p)),
                cu_mem_free_host: sym!(b"cuMemFreeHost\0", b"cuMemFreeHost\0", FnCuMemFreeHost),
                cu_memcpy_htod: sym!(b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0", FnCuMemcpyHtoD),
                cu_memcpy_dtoh: sym!(b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0", FnCuMemcpyDtoH),
                cu_memcpy_htod_async: sym!(
                    b"cuMemcpyHtoDAsync_v2\0",
                    b"cuMemcpyHtoDAsync\0",
                    FnCuMemcpyHtoDAsync
                ),
                cu_memcpy_dtoh_async: sym!(
                    b"cuMemcpyDtoHAsync_v2\0",
                    b"cuMemcpyDtoHAsync\0",
                    FnCuMemcpyDtoHAsync
                ),
                cu_memset_d8_async: resolve_sym(
                    h,
                    b"cuMemsetD8Async_v2\0",
                    b"cuMemsetD8Async\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuMemsetD8Async>(p)),
                cu_memset_d8: resolve_sym(
                    h,
                    b"cuMemsetD8_v2\0",
                    b"cuMemsetD8\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuMemsetD8>(p)),
                cu_stream_create: sym!(b"cuStreamCreate\0", b"cuStreamCreate\0", FnCuStreamCreate),
                cu_stream_create_with_priority: resolve_sym(
                    h,
                    b"cuStreamCreateWithPriority\0",
                    b"cuStreamCreateWithPriority\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuStreamCreateWithPriority>(p)),
                cu_ctx_get_stream_priority_range: resolve_sym(
                    h,
                    b"cuCtxGetStreamPriorityRange\0",
                    b"cuCtxGetStreamPriorityRange\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuCtxGetStreamPriorityRange>(p)),
                cu_ctx_set_limit: resolve_sym(
                    h,
                    b"cuCtxSetLimit\0",
                    b"cuCtxSetLimit\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuCtxSetLimit>(p)),
                cu_stream_set_attribute: resolve_sym(
                    h,
                    b"cuStreamSetAttribute\0",
                    b"cuStreamSetAttribute\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuStreamSetAttribute>(p)),
                cu_stream_begin_capture: resolve_sym(
                    h,
                    b"cuStreamBeginCapture_v2\0",
                    b"cuStreamBeginCapture\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuStreamBeginCapture>(p)),
                cu_stream_end_capture: resolve_sym(
                    h,
                    b"cuStreamEndCapture\0",
                    b"cuStreamEndCapture\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuStreamEndCapture>(p)),
                cu_graph_create: resolve_sym(
                    h,
                    b"cuGraphCreate\0",
                    b"cuGraphCreate\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphCreate>(p)),
                cu_graph_instantiate_with_flags: resolve_sym(
                    h,
                    b"cuGraphInstantiateWithFlags\0",
                    b"cuGraphInstantiateWithFlags\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphInstantiateWithFlags>(p)),
                cu_graph_instantiate: resolve_sym(
                    h,
                    b"cuGraphInstantiate_v2\0",
                    b"cuGraphInstantiate\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphInstantiate>(p)),
                cu_graph_launch: resolve_sym(
                    h,
                    b"cuGraphLaunch\0",
                    b"cuGraphLaunch\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphLaunch>(p)),
                cu_graph_exec_destroy: resolve_sym(
                    h,
                    b"cuGraphExecDestroy\0",
                    b"cuGraphExecDestroy\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphExecDestroy>(p)),
                cu_graph_destroy: resolve_sym(
                    h,
                    b"cuGraphDestroy\0",
                    b"cuGraphDestroy\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuGraphDestroy>(p)),
                cu_stream_destroy: sym!(
                    b"cuStreamDestroy_v2\0",
                    b"cuStreamDestroy\0",
                    FnCuStreamDestroy
                ),
                cu_stream_synchronize: sym!(
                    b"cuStreamSynchronize\0",
                    b"cuStreamSynchronize\0",
                    FnCuStreamSynchronize
                ),
                cu_event_create: sym!(b"cuEventCreate\0", b"cuEventCreate\0", FnCuEventCreate),
                cu_event_destroy: sym!(
                    b"cuEventDestroy_v2\0",
                    b"cuEventDestroy\0",
                    FnCuEventDestroy
                ),
                cu_event_record: sym!(b"cuEventRecord\0", b"cuEventRecord\0", FnCuEventRecord),
                cu_event_synchronize: sym!(
                    b"cuEventSynchronize\0",
                    b"cuEventSynchronize\0",
                    FnCuEventSynchronize
                ),
                cu_module_load_data: sym!(
                    b"cuModuleLoadData\0",
                    b"cuModuleLoadData\0",
                    FnCuModuleLoadData
                ),
                cu_module_unload: sym!(
                    b"cuModuleUnload\0",
                    b"cuModuleUnload\0",
                    FnCuModuleUnload
                ),
                cu_module_get_function: sym!(
                    b"cuModuleGetFunction\0",
                    b"cuModuleGetFunction\0",
                    FnCuModuleGetFunction
                ),
                cu_func_get_attribute: sym!(
                    b"cuFuncGetAttribute\0",
                    b"cuFuncGetAttribute\0",
                    FnCuFuncGetAttribute
                ),
                cu_launch_kernel: sym!(b"cuLaunchKernel\0", b"cuLaunchKernel\0", FnCuLaunchKernel),
                cu_import_external_memory: resolve_sym(
                    h,
                    b"cuImportExternalMemory\0",
                    b"cuImportExternalMemory\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuImportExternalMemory>(p)),
                cu_external_memory_get_mapped_buffer: resolve_sym(
                    h,
                    b"cuExternalMemoryGetMappedBuffer\0",
                    b"cuExternalMemoryGetMappedBuffer\0",
                )
                .ok()
                .map(|p| {
                    core::mem::transmute::<*mut c_void, FnCuExternalMemoryGetMappedBuffer>(p)
                }),
                cu_destroy_external_memory: resolve_sym(
                    h,
                    b"cuDestroyExternalMemory\0",
                    b"cuDestroyExternalMemory\0",
                )
                .ok()
                .map(|p| core::mem::transmute::<*mut c_void, FnCuDestroyExternalMemory>(p)),
            })
        }
    }

    struct LoadedCudaModule {
        entry_symbol: String,
        module: CuModule,
        func: CuFunction,
        param_sig: Option<PtxParamSignature>,
        jit_attr: PtxKernelJitAttr,
    }

    unsafe fn query_cu_func_jit_attr(
        vt: &CudaDriverVtable,
        module_id: &str,
        func: CuFunction,
    ) -> Result<PtxKernelJitAttr, CortexError> {
        let mut max_threads: c_int = 0;
        let mut shared_bytes: c_int = 0;
        let mut local_bytes: c_int = 0;
        let mut num_regs: c_int = 0;
        check_cu(
            "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)",
            (vt.cu_func_get_attribute)(
                &mut max_threads,
                CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(SHARED_SIZE_BYTES)",
            (vt.cu_func_get_attribute)(
                &mut shared_bytes,
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(LOCAL_SIZE_BYTES)",
            (vt.cu_func_get_attribute)(
                &mut local_bytes,
                CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(NUM_REGS)",
            (vt.cu_func_get_attribute)(&mut num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func),
        )?;
        Ok(PtxKernelJitAttr {
            module_name: module_id.to_string(),
            num_regs: num_regs.max(0) as u32,
            local_size_bytes: local_bytes.max(0) as u32,
            shared_size_bytes: shared_bytes.max(0) as u32,
            max_threads_per_block: max_threads.max(0) as u32,
        })
    }

    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    struct AlignedParamBuffer {
        bytes: [u8; MAX_KERNEL_ARGS * 8],
    }

    type NvmlReturn = c_int;
    type NvmlDevice = *mut c_void;
    type FnNvmlInit = unsafe extern "C" fn() -> NvmlReturn;
    type FnNvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
    type FnNvmlGetHandleByIndex = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
    type FnNvmlGetU32 = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }
    type FnNvmlGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;

    struct OptionalNvml {
        handle: *mut c_void,
        dev: NvmlDevice,
        shutdown: Option<FnNvmlShutdown>,
        get_pstate: Option<FnNvmlGetU32>,
        get_power_mw: Option<FnNvmlGetU32>,
        get_curr_gen: Option<FnNvmlGetU32>,
        get_curr_width: Option<FnNvmlGetU32>,
        get_max_gen: Option<FnNvmlGetU32>,
        get_max_width: Option<FnNvmlGetU32>,
        get_memory_info: Option<FnNvmlGetMemoryInfo>,
    }

    impl OptionalNvml {
        unsafe fn try_load(device_ordinal: i32) -> Option<Self> {
            if device_ordinal < 0 {
                return None;
            }
            let h = dlopen(b"libnvidia-ml.so.1\0".as_ptr().cast::<c_char>(), RTLD_LAZY);
            if h.is_null() {
                return None;
            }
            let init_ptr = resolve_sym(h, b"nvmlInit_v2\0", b"nvmlInit\0").ok();
            let get_dev_ptr = resolve_sym(
                h,
                b"nvmlDeviceGetHandleByIndex_v2\0",
                b"nvmlDeviceGetHandleByIndex\0",
            )
            .ok();
            let (Some(ip), Some(gdp)) = (init_ptr, get_dev_ptr) else {
                let _ = dlclose(h);
                return None;
            };
            let fn_init = core::mem::transmute::<*mut c_void, FnNvmlInit>(ip);
            let fn_get_dev = core::mem::transmute::<*mut c_void, FnNvmlGetHandleByIndex>(gdp);
            if fn_init() != 0 {
                let _ = dlclose(h);
                return None;
            }
            let shutdown_ptr = dlsym(h, b"nvmlShutdown\0".as_ptr().cast::<c_char>());
            let shutdown = if shutdown_ptr.is_null() {
                None
            } else {
                Some(core::mem::transmute::<*mut c_void, FnNvmlShutdown>(
                    shutdown_ptr,
                ))
            };
            let mut dev: NvmlDevice = ptr::null_mut();
            if fn_get_dev(device_ordinal as c_uint, &mut dev) != 0 {
                if let Some(sd) = shutdown {
                    let _ = sd();
                }
                let _ = dlclose(h);
                return None;
            }
            let opt_u32 = |sym: &'static [u8]| -> Option<FnNvmlGetU32> {
                let p = dlsym(h, sym.as_ptr().cast::<c_char>());
                if p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute::<*mut c_void, FnNvmlGetU32>(p))
                }
            };
            let get_memory_info_ptr = dlsym(
                h,
                b"nvmlDeviceGetMemoryInfo\0".as_ptr().cast::<c_char>(),
            );
            let get_memory_info = if get_memory_info_ptr.is_null() {
                None
            } else {
                Some(core::mem::transmute::<*mut c_void, FnNvmlGetMemoryInfo>(
                    get_memory_info_ptr,
                ))
            };
            Some(Self {
                handle: h,
                dev,
                shutdown,
                get_pstate: opt_u32(b"nvmlDeviceGetPerformanceState\0"),
                get_power_mw: opt_u32(b"nvmlDeviceGetPowerUsage\0"),
                get_curr_gen: opt_u32(b"nvmlDeviceGetCurrPcieLinkGeneration\0"),
                get_curr_width: opt_u32(b"nvmlDeviceGetCurrPcieLinkWidth\0"),
                get_max_gen: opt_u32(b"nvmlDeviceGetMaxPcieLinkGeneration\0"),
                get_max_width: opt_u32(b"nvmlDeviceGetMaxPcieLinkWidth\0"),
                get_memory_info,
            })
        }

        unsafe fn memory_info(&self) -> Option<(u64, u64)> {
            let f = self.get_memory_info?;
            let mut mem = NvmlMemory::default();
            if f(self.dev, &mut mem) == 0 && mem.total > 0 {
                Some((mem.free, mem.total))
            } else {
                None
            }
        }

        unsafe fn sample(&self) -> LiveGpuTelemetry {
            let read_u32 = |f_opt: Option<FnNvmlGetU32>, default: u32| -> u32 {
                if let Some(f) = f_opt {
                    let mut v: c_uint = 0;
                    if f(self.dev, &mut v) == 0 {
                        return v;
                    }
                }
                default
            };
            let pstate = read_u32(self.get_pstate, 0);
            let power_mw = read_u32(self.get_power_mw, 0);
            let max_gen = read_u32(self.get_max_gen, 4) as u8;
            let max_width = read_u32(self.get_max_width, 16) as u8;
            let curr_gen = read_u32(self.get_curr_gen, u32::from(max_gen)) as u8;
            let curr_width = read_u32(self.get_curr_width, u32::from(max_width)) as u8;
            LiveGpuTelemetry {
                pstate,
                power_watts: f64::from(power_mw) / 1000.0,
                curr_pcie_gen: curr_gen,
                curr_pcie_width: curr_width,
                max_pcie_gen: max_gen,
                max_pcie_width: max_width,
            }
        }
    }

    pub struct LinuxCudaDriverCortex {
        vt: CudaDriverVtable,
        nvml: Option<OptionalNvml>,
        caps: GpuDeviceCaps,
        config: CortexPipelineConfig,
        target_resident_vram_bytes: u64,
        ctx: CuContext,
        stream: CuStream,
        stream_dtoh: CuStream,
        stream_low_prio: CuStream,
        stream_priority_range: (c_int, c_int),
        use_low_prio_stream: bool,
        l2_persist_limit_bytes: usize,
        next_graph_id: u64,
        captured_graphs: std::collections::HashMap<u64, CapturedCudaGraph>,
        async_ring: AsyncStagingRingState,
        async_ring_events: [CuEvent; ASYNC_STAGING_RING_SLOTS],
        h_pinned_htod: *mut u8,
        h_pinned_dtoh: *mut u8,
        h_pinned_io: *mut u8,
        d_act_in: CuDevicePtr,
        d_act_out: CuDevicePtr,
        p0_wake_module: CuModule,
        p0_wake_func: CuFunction,
        user_modules: Vec<LoadedCudaModule>,
        module_index: std::collections::HashMap<String, usize>,
        device_buffers: DeviceBufferSlotTable,
        power_state: GpuPowerState,
        resident_vram_bytes: u64,
        queued_mask: u128,
        kernel_written_layers_mask: u128,
        queued_layers: u32,
        queued_kernels: u32,
        p0_kick_count: u64,
        ctx_gen: u64,
    }

    // SAFETY: CUDA context is explicitly bound via monotonic generation-tracked `TLS_BOUND_CTX_GEN`
    // (`cuCtxSetCurrent`) before every Driver API call, and `&mut self` guards all stream mutations.
    unsafe impl Send for LinuxCudaDriverCortex {}

    static NEXT_CTX_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

    std::thread_local! {
        static TLS_BOUND_CTX_GEN: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }

    #[inline]
    fn check_cu(api: &'static str, rc: CuResult) -> Result<(), CortexError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(CortexError::CudaCallFailed { api, code: rc })
        }
    }

    unsafe fn query_gpu_device_caps(vt: &CudaDriverVtable, dev: CuDevice) -> GpuDeviceCaps {
        let mut name_buf = [0u8; 128];
        let name_rc = (vt.cu_device_get_name)(
            name_buf.as_mut_ptr().cast::<c_char>(),
            (name_buf.len() - 1) as c_int,
            dev,
        );
        let device_name = if name_rc == 0 {
            let nul_pos = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned()
        } else {
            "CUDA-GPU".to_string()
        };

        let attr = |id: c_int, default: u32| -> u32 {
            let mut val: c_int = 0;
            if (vt.cu_device_get_attribute)(&mut val, id, dev) == 0 && val >= 0 {
                val as u32
            } else {
                default
            }
        };

        let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 8);
        let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0);
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 1);
        let mem_bus_bits = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, 128);
        let mem_clk_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, 1_000_000);
        let async_engines = attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, 1);
        let max_threads = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024);
        let max_smem = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 49_152);

        let mut free_vram: usize = 0;
        let mut total_vram: usize = 0;
        let _ = (vt.cu_mem_get_info)(&mut free_vram, &mut total_vram);

        // DDR double-data-rate theoretical peak bandwidth: 2 * mem_clk_hz * (bus_width_bits / 8) / 1e9.
        let estimated_bw_gbs =
            2.0 * (f64::from(mem_clk_khz) * 1000.0) * (f64::from(mem_bus_bits) / 8.0) / 1.0e9;

        GpuDeviceCaps {
            device_name,
            compute_capability_major: cc_major,
            compute_capability_minor: cc_minor,
            sm_count,
            total_vram_bytes: total_vram as u64,
            free_vram_bytes: free_vram as u64,
            memory_bus_width_bits: mem_bus_bits,
            memory_clock_khz: mem_clk_khz,
            estimated_vram_bw_gbs: estimated_bw_gbs.max(50.0),
            async_engine_count: async_engines,
            max_threads_per_block: max_threads,
            max_shared_mem_per_block: max_smem,
        }
    }

    impl LinuxCudaDriverCortex {
        pub fn try_open_with_config(
            device_ordinal: i32,
            config: CortexPipelineConfig,
        ) -> Result<Self, CortexError> {
            let _ = CortexPipelineConfig::new(config.num_layers, config.layer_activation_bytes)?;
            let total_bytes = config.total_pipeline_dma_bytes();

            // SAFETY: Dynamically resolves `libcuda.so.1` symbols and initializes isolated context/stream.
            unsafe {
                let vt = CudaDriverVtable::load()?;
                if let Err(e) = check_cu("cuInit", (vt.cu_init)(0)) {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }
                let mut dev: CuDevice = 0;
                if let Err(e) = check_cu("cuDeviceGet", (vt.cu_device_get)(&mut dev, device_ordinal))
                {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }
                let mut ctx: CuContext = ptr::null_mut();
                if let Err(e) = check_cu("cuCtxCreate", (vt.cu_ctx_create)(&mut ctx, 0x01, dev)) {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }

                let caps = query_gpu_device_caps(&vt, dev);
                let target_vram = config.resolve_resident_vram_bytes(&caps);

                let mut stream: CuStream = ptr::null_mut();
                let mut stream_dtoh: CuStream = ptr::null_mut();
                let mut stream_low_prio: CuStream = ptr::null_mut();
                let mut least_prio: c_int = 0;
                let mut greatest_prio: c_int = 0;
                let mut async_ring_events: [CuEvent; ASYNC_STAGING_RING_SLOTS] =
                    [ptr::null_mut(); ASYNC_STAGING_RING_SLOTS];
                let mut h_in: *mut c_void = ptr::null_mut();
                let mut h_out: *mut c_void = ptr::null_mut();
                let mut h_io: *mut c_void = ptr::null_mut();
                let mut d_in: CuDevicePtr = 0;
                let mut d_out: CuDevicePtr = 0;
                let mut p0_mod: CuModule = ptr::null_mut();
                let mut p0_fn: CuFunction = ptr::null_mut();

                let init_res = (|| -> Result<(), CortexError> {
                    check_cu(
                        "cuStreamCreate(htod)",
                        (vt.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
                    )?;
                    check_cu(
                        "cuStreamCreate(dtoh)",
                        (vt.cu_stream_create)(&mut stream_dtoh, CU_STREAM_NON_BLOCKING),
                    )?;
                    // M19: Optional lowest-priority non-blocking stream for background prefills.
                    if let (Some(get_range), Some(create_prio)) = (
                        vt.cu_ctx_get_stream_priority_range,
                        vt.cu_stream_create_with_priority,
                    ) {
                        if get_range(&mut least_prio, &mut greatest_prio) == 0 {
                            let _ = create_prio(
                                &mut stream_low_prio,
                                CU_STREAM_NON_BLOCKING,
                                least_prio,
                            );
                        }
                    }
                    for ev in &mut async_ring_events {
                        check_cu(
                            "cuEventCreate(async_ring)",
                            (vt.cu_event_create)(ev, CU_EVENT_DISABLE_TIMING),
                        )?;
                    }
                    check_cu(
                        "cuMemHostAlloc(htod)",
                        (vt.cu_mem_host_alloc)(&mut h_in, total_bytes, 0),
                    )?;
                    check_cu(
                        "cuMemHostAlloc(dtoh)",
                        (vt.cu_mem_host_alloc)(&mut h_out, total_bytes, 0),
                    )?;
                    check_cu(
                        "cuMemHostAlloc(io_staging)",
                        (vt.cu_mem_host_alloc)(&mut h_io, PINNED_IO_STAGING_BYTES, 0),
                    )?;
                    check_cu("cuMemAlloc(in)", (vt.cu_mem_alloc)(&mut d_in, total_bytes))?;
                    check_cu("cuMemAlloc(out)", (vt.cu_mem_alloc)(&mut d_out, total_bytes))?;
                    ptr::write_bytes(h_in.cast::<u8>(), 0, total_bytes);
                    ptr::write_bytes(h_out.cast::<u8>(), 0, total_bytes);
                    ptr::write_bytes(h_io.cast::<u8>(), 0, PINNED_IO_STAGING_BYTES);

                    check_cu(
                        "cuModuleLoadData(P0_WAKE_DUMMY_PTX)",
                        (vt.cu_module_load_data)(&mut p0_mod, P0_WAKE_DUMMY_PTX.as_ptr().cast()),
                    )?;
                    let sym_c = b"daehan_p0_wake_kick\0";
                    check_cu(
                        "cuModuleGetFunction(daehan_p0_wake_kick)",
                        (vt.cu_module_get_function)(
                            &mut p0_fn,
                            p0_mod,
                            sym_c.as_ptr().cast::<c_char>(),
                        ),
                    )?;
                    let _ = P0_WAKE_ENTRY_SYMBOL;
                    Ok(())
                })();

                if let Err(e) = init_res {
                    if !p0_mod.is_null() {
                        let _ = (vt.cu_module_unload)(p0_mod);
                    }
                    if d_out != 0 {
                        let _ = (vt.cu_mem_free)(d_out);
                    }
                    if d_in != 0 {
                        let _ = (vt.cu_mem_free)(d_in);
                    }
                    if !h_io.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_io);
                    }
                    if !h_out.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_out);
                    }
                    if !h_in.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_in);
                    }
                    if !stream_low_prio.is_null() {
                        let _ = (vt.cu_stream_destroy)(stream_low_prio);
                    }
                    if !stream_dtoh.is_null() {
                        let _ = (vt.cu_stream_destroy)(stream_dtoh);
                    }
                    if !stream.is_null() {
                        let _ = (vt.cu_stream_destroy)(stream);
                    }
                    for ev in &mut async_ring_events {
                        if !ev.is_null() {
                            let _ = (vt.cu_event_destroy)(*ev);
                        }
                    }
                    let _ = (vt.cu_ctx_destroy)(ctx);
                    // Reset TLS bound-context generation after destroying `ctx` (`ENG-13`) so any
                    // pre-existing `LinuxCudaDriverCortex` on this thread re-binds its context.
                    TLS_BOUND_CTX_GEN.with(|c| c.set(0));
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }

                let nvml = OptionalNvml::try_load(device_ordinal);
                let ctx_gen = NEXT_CTX_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                TLS_BOUND_CTX_GEN.with(|c| c.set(ctx_gen));

                let mut instance = Self {
                    vt,
                    nvml,
                    caps,
                    config,
                    target_resident_vram_bytes: target_vram,
                    ctx,
                    stream,
                    stream_dtoh,
                    stream_low_prio,
                    stream_priority_range: (least_prio, greatest_prio),
                    use_low_prio_stream: false,
                    l2_persist_limit_bytes: 0,
                    next_graph_id: 1,
                    captured_graphs: std::collections::HashMap::new(),
                    async_ring: AsyncStagingRingState::new(),
                    async_ring_events,
                    h_pinned_htod: h_in.cast::<u8>(),
                    h_pinned_dtoh: h_out.cast::<u8>(),
                    h_pinned_io: h_io.cast::<u8>(),
                    d_act_in: d_in,
                    d_act_out: d_out,
                    p0_wake_module: p0_mod,
                    p0_wake_func: p0_fn,
                    user_modules: Vec::with_capacity(64),
                    module_index: std::collections::HashMap::with_capacity(64),
                    device_buffers: DeviceBufferSlotTable::with_capacity(64),
                    power_state: GpuPowerState::P0Active,
                    resident_vram_bytes: target_vram,
                    queued_mask: 0,
                    kernel_written_layers_mask: 0,
                    queued_layers: 0,
                    queued_kernels: 0,
                    p0_kick_count: 0,
                    ctx_gen,
                };
                instance.load_module_image(
                    BUILTIN_DP4A_GEMV_MODULE_ID,
                    DP4A_GEMV_PTX,
                    DP4A_GEMV_ENTRY_SYMBOL,
                )?;
                Ok(instance)
            }
        }

        unsafe fn register_ptx_module(
            &mut self,
            module_id: &str,
            entry_symbol: &str,
            module: CuModule,
            func: CuFunction,
            param_sig: Option<PtxParamSignature>,
        ) -> Result<(), CortexError> {
            let jit_attr = match query_cu_func_jit_attr(&self.vt, module_id, func) {
                Ok(attr) => attr,
                Err(e) => {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
            };
            if !jit_attr.passes_zero_spill_gate() {
                let _ = (self.vt.cu_module_unload)(module);
                return Err(CortexError::PtxKernelZeroSpillGateFailed {
                    module_id: jit_attr.module_name,
                    num_regs: jit_attr.num_regs,
                    local_size_bytes: jit_attr.local_size_bytes,
                    max_threads_per_block: jit_attr.max_threads_per_block,
                });
            }
            if let Some(&prev_idx) = self.module_index.get(module_id) {
                if let Err(e) = check_cu(
                    "cuStreamSynchronize(module_hotswap)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                ) {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
                self.async_ring.mark_all_synced();
                let prev = &mut self.user_modules[prev_idx];
                let _ = (self.vt.cu_module_unload)(prev.module);
                prev.entry_symbol.clear();
                prev.entry_symbol.push_str(entry_symbol);
                prev.module = module;
                prev.func = func;
                prev.param_sig = param_sig;
                prev.jit_attr = jit_attr;
            } else {
                let new_idx = self.user_modules.len();
                self.module_index.insert(module_id.to_string(), new_idx);
                self.user_modules.push(LoadedCudaModule {
                    entry_symbol: entry_symbol.to_string(),
                    module,
                    func,
                    param_sig,
                    jit_attr,
                });
            }
            Ok(())
        }

        unsafe fn bind_ctx_if_needed(&mut self) -> Result<(), CortexError> {
            let need_bind = TLS_BOUND_CTX_GEN.with(|c| c.get() != self.ctx_gen);
            if need_bind {
                check_cu("cuCtxSetCurrent", (self.vt.cu_ctx_set_current)(self.ctx))?;
                TLS_BOUND_CTX_GEN.with(|c| c.set(self.ctx_gen));
            }
            Ok(())
        }

        fn find_live_buffer(&self, id: DeviceBufferId) -> Result<&AllocatedDeviceBuffer, CortexError> {
            self.device_buffers.find(id)
        }

        fn active_link_pair(&self) -> (u8, u8) {
            if let Some(ref nv) = self.nvml {
                // SAFETY: `nv` holds a valid `nvmlDevice_t` handle initialized in `try_open_with_config`.
                let t = unsafe { nv.sample() };
                let gen = if t.curr_pcie_gen > 0 {
                    t.curr_pcie_gen
                } else {
                    t.max_pcie_gen.max(4)
                };
                let width = if t.curr_pcie_width > 0 {
                    t.curr_pcie_width
                } else {
                    t.max_pcie_width.max(16)
                };
                (gen, width)
            } else {
                (4, 16)
            }
        }

        #[inline]
        fn active_compute_stream(&self) -> CuStream {
            if self.use_low_prio_stream && !self.stream_low_prio.is_null() {
                self.stream_low_prio
            } else {
                self.stream
            }
        }

        pub fn stream_priority_info(&self) -> StreamPriorityInfo {
            StreamPriorityInfo {
                least_priority: self.stream_priority_range.0,
                greatest_priority: self.stream_priority_range.1,
                low_priority_stream_active: !self.stream_low_prio.is_null(),
            }
        }

        pub fn set_use_low_priority_stream(&mut self, enabled: bool) -> bool {
            if enabled && !self.stream_low_prio.is_null() {
                self.use_low_prio_stream = true;
            } else {
                self.use_low_prio_stream = false;
            }
            self.use_low_prio_stream
        }

        /// M13: Pin up to `24 MiB` of DeltaNet/KDA recurrent state inside `AD104` `36 MiB` L2.
        /// Gracefully no-ops (`applied: false`) on older drivers lacking L2 persistence APIs.
        pub fn configure_l2_persisting_window(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            byte_len: usize,
            persist_limit_bytes: usize,
            hit_ratio: f32,
        ) -> Result<L2PersistenceReport, CortexError> {
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: byte_len,
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: byte_len,
                    capacity: cap,
                });
            }
            let (clamped_limit, clamped_win, clamped_ratio) =
                clamp_l2_persist_window(persist_limit_bytes, byte_len, hit_ratio);
            let (Some(set_limit), Some(set_attr)) =
                (self.vt.cu_ctx_set_limit, self.vt.cu_stream_set_attribute)
            else {
                return Ok(L2PersistenceReport {
                    applied: false,
                    requested_limit_bytes: persist_limit_bytes,
                    applied_limit_bytes: 0,
                    window_bytes: clamped_win,
                    hit_ratio: clamped_ratio,
                });
            };
            let base_ptr = (d_ptr + byte_offset as u64) as usize as *mut c_void;
            unsafe {
                self.bind_ctx_if_needed()?;
                if set_limit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped_limit) != 0 {
                    return Ok(L2PersistenceReport {
                        applied: false,
                        requested_limit_bytes: persist_limit_bytes,
                        applied_limit_bytes: 0,
                        window_bytes: clamped_win,
                        hit_ratio: clamped_ratio,
                    });
                }
                let attr = CuStreamAttrValue {
                    access_policy_window: CuAccessPolicyWindow {
                        base_ptr,
                        num_bytes: clamped_win,
                        hit_ratio: clamped_ratio,
                        hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
                        miss_prop: CU_ACCESS_PROPERTY_STREAMING,
                    },
                };
                if set_attr(
                    self.active_compute_stream(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                ) != 0
                {
                    return Ok(L2PersistenceReport {
                        applied: false,
                        requested_limit_bytes: persist_limit_bytes,
                        applied_limit_bytes: 0,
                        window_bytes: clamped_win,
                        hit_ratio: clamped_ratio,
                    });
                }
            }
            self.l2_persist_limit_bytes = clamped_limit;
            Ok(L2PersistenceReport {
                applied: true,
                requested_limit_bytes: persist_limit_bytes,
                applied_limit_bytes: clamped_limit,
                window_bytes: clamped_win,
                hit_ratio: clamped_ratio,
            })
        }

        pub fn reset_l2_persisting_window(&mut self) -> Result<bool, CortexError> {
            let Some(set_attr) = self.vt.cu_stream_set_attribute else {
                return Ok(false);
            };
            unsafe {
                self.bind_ctx_if_needed()?;
                let attr = CuStreamAttrValue {
                    access_policy_window: CuAccessPolicyWindow {
                        base_ptr: ptr::null_mut(),
                        num_bytes: 0,
                        hit_ratio: 0.0,
                        hit_prop: CU_ACCESS_PROPERTY_STREAMING,
                        miss_prop: CU_ACCESS_PROPERTY_STREAMING,
                    },
                };
                let ok = set_attr(
                    self.active_compute_stream(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                ) == 0;
                if let Some(set_limit) = self.vt.cu_ctx_set_limit {
                    let _ = set_limit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0);
                }
                self.l2_persist_limit_bytes = 0;
                Ok(ok)
            }
        }

        pub fn graph_api_available(&self) -> bool {
            self.vt.cu_graph_create.is_some()
                && (self.vt.cu_graph_instantiate_with_flags.is_some()
                    || self.vt.cu_graph_instantiate.is_some())
                && self.vt.cu_graph_launch.is_some()
                && self.vt.cu_graph_exec_destroy.is_some()
                && self.vt.cu_graph_destroy.is_some()
        }

        unsafe fn instantiate_graph_raw(
            &self,
            graph: CuGraph,
        ) -> Result<CuGraphExec, CortexError> {
            let mut exec: CuGraphExec = ptr::null_mut();
            if let Some(inst_flags) = self.vt.cu_graph_instantiate_with_flags {
                check_cu("cuGraphInstantiateWithFlags", inst_flags(&mut exec, graph, 0))?;
                return Ok(exec);
            }
            if let Some(inst_legacy) = self.vt.cu_graph_instantiate {
                check_cu(
                    "cuGraphInstantiate",
                    inst_legacy(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0),
                )?;
                return Ok(exec);
            }
            Err(CortexError::CudaDriverUnavailable(
                "cuGraphInstantiate missing in libcuda.so.1",
            ))
        }

        pub fn begin_stream_capture(&mut self) -> Result<bool, CortexError> {
            let Some(begin_fn) = self.vt.cu_stream_begin_capture else {
                return Ok(false);
            };
            if !self.graph_api_available() {
                return Ok(false);
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu(
                    "cuStreamBeginCapture",
                    begin_fn(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                )?;
            }
            Ok(true)
        }

        pub fn end_stream_capture_and_instantiate(
            &mut self,
        ) -> Result<Option<CudaGraphHandle>, CortexError> {
            let Some(end_fn) = self.vt.cu_stream_end_capture else {
                return Ok(None);
            };
            if !self.graph_api_available() {
                return Ok(None);
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                let mut graph: CuGraph = ptr::null_mut();
                check_cu("cuStreamEndCapture", end_fn(self.stream, &mut graph))?;
                let exec = match self.instantiate_graph_raw(graph) {
                    Ok(e) => e,
                    Err(err) => {
                        if let Some(destroy_g) = self.vt.cu_graph_destroy {
                            let _ = destroy_g(graph);
                        }
                        return Err(err);
                    }
                };
                let id = self.next_graph_id;
                self.next_graph_id = self.next_graph_id.wrapping_add(1).max(1);
                self.captured_graphs
                    .insert(id, CapturedCudaGraph { graph, exec });
                Ok(Some(CudaGraphHandle(id)))
            }
        }

        pub fn create_empty_graph_exec(&mut self) -> Result<Option<CudaGraphHandle>, CortexError> {
            let Some(create_fn) = self.vt.cu_graph_create else {
                return Ok(None);
            };
            if !self.graph_api_available() {
                return Ok(None);
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                let mut graph: CuGraph = ptr::null_mut();
                check_cu("cuGraphCreate", create_fn(&mut graph, 0))?;
                let exec = match self.instantiate_graph_raw(graph) {
                    Ok(e) => e,
                    Err(err) => {
                        if let Some(destroy_g) = self.vt.cu_graph_destroy {
                            let _ = destroy_g(graph);
                        }
                        return Err(err);
                    }
                };
                let id = self.next_graph_id;
                self.next_graph_id = self.next_graph_id.wrapping_add(1).max(1);
                self.captured_graphs
                    .insert(id, CapturedCudaGraph { graph, exec });
                Ok(Some(CudaGraphHandle(id)))
            }
        }

        pub fn launch_captured_graph(
            &mut self,
            handle: CudaGraphHandle,
        ) -> Result<bool, CortexError> {
            let Some(launch_fn) = self.vt.cu_graph_launch else {
                return Ok(false);
            };
            let Some(entry) = self.captured_graphs.get(&handle.0) else {
                return Ok(false);
            };
            let exec = entry.exec;
            let st = self.active_compute_stream();
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu("cuGraphLaunch", launch_fn(exec, st))?;
            }
            Ok(true)
        }

        pub fn destroy_captured_graph(
            &mut self,
            handle: CudaGraphHandle,
        ) -> Result<bool, CortexError> {
            let Some(entry) = self.captured_graphs.remove(&handle.0) else {
                return Ok(false);
            };
            unsafe {
                self.bind_ctx_if_needed()?;
                if let Some(destroy_exec) = self.vt.cu_graph_exec_destroy {
                    let _ = destroy_exec(entry.exec);
                }
                if let Some(destroy_graph) = self.vt.cu_graph_destroy {
                    let _ = destroy_graph(entry.graph);
                }
            }
            Ok(true)
        }

        pub fn supports_dmabuf_external_memory(&self) -> bool {
            self.vt.cu_import_external_memory.is_some()
                && self.vt.cu_external_memory_get_mapped_buffer.is_some()
                && self.vt.cu_destroy_external_memory.is_some()
        }

        pub fn import_dmabuf_fd(
            &mut self,
            fd: i32,
            size_bytes: u64,
            offset_bytes: u64,
        ) -> Result<super::CudaImportedExternalMemory, String> {
            if fd < 0 {
                return Err(format!("invalid DMA-BUF fd ({fd} < 0)"));
            }
            if size_bytes == 0 {
                return Err("invalid DMA-BUF size_bytes (0)".to_string());
            }
            if offset_bytes >= size_bytes {
                return Err(format!(
                    "invalid DMA-BUF offset_bytes ({offset_bytes}) >= size_bytes ({size_bytes})"
                ));
            }
            if !self.supports_dmabuf_external_memory() {
                return Err("CUDA external memory symbols unavailable in libcuda.so.1".to_string());
            }
            unsafe {
                self.bind_ctx_if_needed()
                    .map_err(|e| format!("failed to bind CUDA context for DMA-BUF import: {e}"))?;
            }
            let lib = ExtMemLib::try_load()
                .ok_or_else(|| "CUDA external memory symbols unavailable in libcuda.so.1".to_string())?;
            ExtMemLib::import_fd(&lib, fd, size_bytes, offset_bytes)
        }

        unsafe fn launch_1block_p0_kick(&mut self) -> Result<f64, CortexError> {
            self.bind_ctx_if_needed()?;
            let t0 = Instant::now();
            check_cu(
                "cuLaunchKernel(daehan_p0_wake_kick)",
                (self.vt.cu_launch_kernel)(
                    self.p0_wake_func,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    self.stream,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
            )?;
            check_cu(
                "cuMemcpyHtoDAsync(p0_link_wake)",
                (self.vt.cu_memcpy_htod_async)(
                    self.d_act_in,
                    self.h_pinned_htod.cast(),
                    self.config.layer_activation_bytes,
                    self.stream,
                ),
            )?;
            check_cu(
                "cuStreamSynchronize(p0_wake)",
                (self.vt.cu_stream_synchronize)(self.stream),
            )?;
            self.async_ring.mark_all_synced();
            self.p0_kick_count += 1;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }
    }

    impl Drop for LinuxCudaDriverCortex {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.vt.cu_ctx_set_current)(self.ctx);
                let _ = (self.vt.cu_stream_synchronize)(self.stream);
                let _ = (self.vt.cu_stream_synchronize)(self.stream_dtoh);
                if !self.stream_low_prio.is_null() {
                    let _ = (self.vt.cu_stream_synchronize)(self.stream_low_prio);
                }
                for (_, cg) in self.captured_graphs.drain() {
                    if let Some(destroy_exec) = self.vt.cu_graph_exec_destroy {
                        let _ = destroy_exec(cg.exec);
                    }
                    if let Some(destroy_graph) = self.vt.cu_graph_destroy {
                        let _ = destroy_graph(cg.graph);
                    }
                }
                for buf in self.device_buffers.drain_all() {
                    if buf.is_host_mapped {
                        if buf.host_ptr != 0 {
                            let _ = (self.vt.cu_mem_free_host)(buf.host_ptr as *mut c_void);
                        }
                    } else if buf.d_ptr != 0 {
                        let _ = (self.vt.cu_mem_free)(buf.d_ptr);
                    }
                }
                for ev in &mut self.async_ring_events {
                    if !ev.is_null() {
                        let _ = (self.vt.cu_event_destroy)(*ev);
                        *ev = ptr::null_mut();
                    }
                }
                for m in self.user_modules.drain(..) {
                    if !m.module.is_null() {
                        let _ = (self.vt.cu_module_unload)(m.module);
                    }
                }
                if !self.p0_wake_module.is_null() {
                    let _ = (self.vt.cu_module_unload)(self.p0_wake_module);
                }
                if self.d_act_out != 0 {
                    let _ = (self.vt.cu_mem_free)(self.d_act_out);
                }
                if self.d_act_in != 0 {
                    let _ = (self.vt.cu_mem_free)(self.d_act_in);
                }
                if !self.h_pinned_io.is_null() {
                    let _ = (self.vt.cu_mem_free_host)(self.h_pinned_io.cast());
                }
                if !self.h_pinned_dtoh.is_null() {
                    let _ = (self.vt.cu_mem_free_host)(self.h_pinned_dtoh.cast());
                }
                if !self.h_pinned_htod.is_null() {
                    let _ = (self.vt.cu_mem_free_host)(self.h_pinned_htod.cast());
                }
                if !self.stream_low_prio.is_null() {
                    let _ = (self.vt.cu_stream_destroy)(self.stream_low_prio);
                }
                if !self.stream_dtoh.is_null() {
                    let _ = (self.vt.cu_stream_destroy)(self.stream_dtoh);
                }
                if !self.stream.is_null() {
                    let _ = (self.vt.cu_stream_destroy)(self.stream);
                }
                if !self.ctx.is_null() {
                    let _ = (self.vt.cu_ctx_destroy)(self.ctx);
                }
                TLS_BOUND_CTX_GEN.with(|c| c.set(0));
                if !self.vt.handle.is_null() {
                    let _ = dlclose(self.vt.handle);
                }
                if let Some(nv) = self.nvml.take() {
                    if let Some(sd) = nv.shutdown {
                        let _ = sd();
                    }
                    if !nv.handle.is_null() {
                        let _ = dlclose(nv.handle);
                    }
                }
            }
        }
    }

    impl HotCortexPort for LinuxCudaDriverCortex {
        fn backend_kind(&self) -> CortexBackendKind {
            CortexBackendKind::CudaDriver
        }

        fn device_caps(&self) -> &GpuDeviceCaps {
            &self.caps
        }

        fn pipeline_config(&self) -> CortexPipelineConfig {
            self.config
        }

        fn live_gpu_telemetry(&self) -> Option<LiveGpuTelemetry> {
            self.nvml.as_ref().map(|nv| unsafe { nv.sample() })
        }

        fn query_free_vram_bytes(&mut self) -> u64 {
            let (free, _, _) = self.query_physical_vram_info();
            free
        }

        fn query_physical_vram_info(&mut self) -> (u64, u64, bool) {
            if let Some(ref nv) = self.nvml {
                if let Some((free, total)) = unsafe { nv.memory_info() } {
                    return (free, total, true);
                }
            }
            unsafe {
                if self.bind_ctx_if_needed().is_ok() {
                    let mut free_vram: usize = 0;
                    let mut total_vram: usize = 0;
                    if (self.vt.cu_mem_get_info)(&mut free_vram, &mut total_vram) == 0
                        && total_vram > 0
                    {
                        return (free_vram as u64, total_vram as u64, false);
                    }
                }
            }
            (self.caps.free_vram_bytes, self.caps.total_vram_bytes, false)
        }

        fn power_state(&self) -> GpuPowerState {
            self.power_state
        }

        fn resident_vram_bytes(&self) -> u64 {
            self.resident_vram_bytes
        }

        fn allocated_device_bytes(&self) -> u64 {
            self.device_buffers.total_allocated_bytes()
        }

        fn allocated_host_mapped_bytes(&self) -> u64 {
            self.device_buffers.total_host_mapped_bytes()
        }

        fn p0_kick_count(&self) -> u64 {
            self.p0_kick_count
        }

        fn evaluate_power_transition(
            &mut self,
            idle_sec: f64,
            scanout_active: bool,
            deep_sleep_thresh_sec: f64,
        ) -> Result<PowerTransitionReport, CortexError> {
            let prev_state = self.power_state;
            if prev_state == GpuPowerState::DeepSleep {
                return Ok(PowerTransitionReport {
                    prev_state,
                    new_state: GpuPowerState::DeepSleep,
                    idle_watts: 1.20,
                    estimated_wake_ms: 467.0,
                    resident_vram_bytes: self.resident_vram_bytes,
                    d3cold_blocked_by_scanout: false,
                });
            }
            let would_deep = idle_sec.is_finite() && idle_sec >= deep_sleep_thresh_sec.max(10.0);
            let fsm = gpu_sleep_power_fsm_step(
                idle_sec,
                u32::from(scanout_active),
                deep_sleep_thresh_sec,
            );
            self.power_state = fsm.state;
            if fsm.state == GpuPowerState::DeepSleep {
                self.resident_vram_bytes = DEEPSLEEP_VRAM_THRESHOLD_BYTES - (32 * 1024 * 1024);
            }
            Ok(PowerTransitionReport {
                prev_state,
                new_state: self.power_state,
                idle_watts: fsm.idle_watts,
                estimated_wake_ms: fsm.wake_latency_ms,
                resident_vram_bytes: self.resident_vram_bytes,
                d3cold_blocked_by_scanout: scanout_active && would_deep,
            })
        }

        fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError> {
            let prev_state = self.power_state;
            match prev_state {
                GpuPowerState::P0Active => {
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: false,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: 0,
                        wake_elapsed_ms: 0.0,
                    })
                }
                GpuPowerState::P8LightSleep => {
                    let kick_ms = unsafe { self.launch_1block_p0_kick()? };
                    self.power_state = GpuPowerState::P0Active;
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: true,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: 0,
                        wake_elapsed_ms: kick_ms,
                    })
                }
                GpuPowerState::DeepSleep => {
                    // Mandatory 1-block PTX SM kick BEFORE bulk HtoD restoration!
                    let kick_ms = unsafe { self.launch_1block_p0_kick()? };
                    let prev_vram = self.resident_vram_bytes;
                    self.power_state = GpuPowerState::P0Active;
                    self.resident_vram_bytes = self.target_resident_vram_bytes;
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: true,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: self.target_resident_vram_bytes.saturating_sub(prev_vram),
                        wake_elapsed_ms: kick_ms,
                    })
                }
            }
        }

        fn submit_layer_activation_dma(
            &mut self,
            layer_idx: usize,
            host_act: &[u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let n_layers = self.config.num_layers;
            let act_bytes = self.config.layer_activation_bytes;
            if layer_idx >= n_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx,
                    num_layers: n_layers,
                });
            }
            if host_act.len() != act_bytes {
                return Err(CortexError::InvalidDmaPayloadSize {
                    got: host_act.len(),
                    expected: act_bytes,
                });
            }
            let off = layer_idx * act_bytes;
            let bit = 1u128 << layer_idx;
            let already_queued = (self.queued_mask & bit) != 0;
            unsafe {
                self.bind_ctx_if_needed()?;
                if already_queued {
                    // Prevent host overwrite race on pinned buffer if caller re-submits same layer mid-step.
                    check_cu(
                        "cuStreamSynchronize(resubmit_htod)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.async_ring.mark_all_synced();
                    check_cu(
                        "cuStreamSynchronize(resubmit_dtoh)",
                        (self.vt.cu_stream_synchronize)(self.stream_dtoh),
                    )?;
                }
                let h_src = self.h_pinned_htod.add(off);
                let h_dst = self.h_pinned_dtoh.add(off);
                ptr::copy_nonoverlapping(host_act.as_ptr(), h_src, act_bytes);
                let d_in_off = self.d_act_in + (off as u64);
                let d_out_off = self.d_act_out + (off as u64);
                check_cu(
                    "cuMemcpyHtoDAsync",
                    (self.vt.cu_memcpy_htod_async)(
                        d_in_off,
                        h_src.cast(),
                        act_bytes,
                        self.stream,
                    ),
                )?;
                check_cu(
                    "cuMemcpyDtoHAsync",
                    (self.vt.cu_memcpy_dtoh_async)(
                        h_dst.cast(),
                        d_out_off,
                        act_bytes,
                        self.stream_dtoh,
                    ),
                )?;
            }
            self.power_state = GpuPowerState::P0Active;
            if !already_queued {
                self.queued_mask |= bit;
                self.queued_layers += 1;
            }
            Ok(())
        }

        fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError> {
            if byte_len == 0 {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: DeviceBufferId(0),
                    offset: 0,
                    len: 0,
                    capacity: 0,
                });
            }
            let (id, next_id) = self.device_buffers.reserve_next_id()?;
            let mut d_ptr: CuDevicePtr = 0;
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu("cuMemAlloc(user_buf)", (self.vt.cu_mem_alloc)(&mut d_ptr, byte_len))?;
            }
            self.device_buffers.insert(id, next_id, d_ptr, byte_len);
            Ok(id)
        }

        fn alloc_host_mapped_device_buffer(
            &mut self,
            byte_len: usize,
        ) -> Result<DeviceBufferId, CortexError> {
            if byte_len == 0 {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: DeviceBufferId(0),
                    offset: 0,
                    len: 0,
                    capacity: 0,
                });
            }
            let Some(get_dev_ptr) = self.vt.cu_mem_host_get_device_pointer else {
                return Err(CortexError::CudaDriverUnavailable(
                    "cuMemHostGetDevicePointer missing in libcuda.so.1",
                ));
            };
            let (id, next_id) = self.device_buffers.reserve_next_id()?;
            let mut h_ptr: *mut c_void = ptr::null_mut();
            let mut d_ptr: CuDevicePtr = 0;
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu(
                    "cuMemHostAlloc(DEVICEMAP)",
                    (self.vt.cu_mem_host_alloc)(&mut h_ptr, byte_len, CU_MEMHOSTALLOC_DEVICEMAP),
                )?;
                if let Err(e) = check_cu(
                    "cuMemHostGetDevicePointer",
                    get_dev_ptr(&mut d_ptr, h_ptr, 0),
                ) {
                    let _ = (self.vt.cu_mem_free_host)(h_ptr);
                    return Err(e);
                }
                ptr::write_bytes(h_ptr.cast::<u8>(), 0, byte_len);
            }
            self.device_buffers
                .insert_with_backing(id, next_id, d_ptr, h_ptr as usize, true, byte_len);
            Ok(id)
        }

        fn is_host_mapped_buffer(&self, buffer_id: DeviceBufferId) -> bool {
            self.device_buffers
                .find(buffer_id)
                .map(|b| b.is_host_mapped)
                .unwrap_or(false)
        }

        fn upload_device_buffer(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            src: &[u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(src.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                // B0 hygiene: `stream_dtoh` only accesses `d_act_out`/`h_pinned_dtoh` and never
                // aliases user `DeviceBufferId` allocations or `h_pinned_io`, so skip redundant
                // `cuStreamSynchronize(self.stream_dtoh)` on hot uploads.
                if src.len() <= SYNC_IO_STAGING_BYTES && !self.h_pinned_io.is_null() {
                    let sync_base = self.h_pinned_io.add(SYNC_IO_STAGING_OFFSET);
                    ptr::copy_nonoverlapping(src.as_ptr(), sync_base, src.len());
                    check_cu(
                        "cuMemcpyHtoDAsync(upload_pinned)",
                        (self.vt.cu_memcpy_htod_async)(
                            d_ptr + (byte_offset as u64),
                            sync_base.cast(),
                            src.len(),
                            self.stream,
                        ),
                    )?;
                } else {
                    check_cu(
                        "cuMemcpyHtoDAsync(upload)",
                        (self.vt.cu_memcpy_htod_async)(
                            d_ptr + (byte_offset as u64),
                            src.as_ptr().cast(),
                            src.len(),
                            self.stream,
                        ),
                    )?;
                }
                check_cu(
                    "cuStreamSynchronize(upload_complete)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                )?;
                self.async_ring.mark_all_synced();
            }
            Ok(())
        }

        fn upload_device_buffer_async(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            src: &[u8],
            _ring_slot: usize,
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            if src.len() > ASYNC_STAGING_SLOT_BYTES {
                return Err(CortexError::OutputBufferTooSmall {
                    got: ASYNC_STAGING_SLOT_BYTES,
                    min: src.len(),
                });
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(src.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            if self.h_pinned_io.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "pinned staging buffer is null",
                ));
            }
            let (slot, needs_wait) = self.async_ring.acquire_slot();
            let slot_off = slot * ASYNC_STAGING_SLOT_BYTES;
            let slot_ev = self.async_ring_events[slot];
            unsafe {
                self.bind_ctx_if_needed()?;
                if needs_wait {
                    check_cu(
                        "cuEventSynchronize(ring_async_slot)",
                        (self.vt.cu_event_synchronize)(slot_ev),
                    )?;
                    self.async_ring.mark_slot_synced(slot);
                }
                let slot_ptr = self.h_pinned_io.add(slot_off);
                ptr::copy_nonoverlapping(src.as_ptr(), slot_ptr, src.len());
                check_cu(
                    "cuMemcpyHtoDAsync(ring_async)",
                    (self.vt.cu_memcpy_htod_async)(
                        d_ptr + (byte_offset as u64),
                        slot_ptr.cast(),
                        src.len(),
                        self.stream,
                    ),
                )?;
                check_cu(
                    "cuEventRecord(ring_async_slot)",
                    (self.vt.cu_event_record)(slot_ev, self.stream),
                )?;
                self.async_ring.mark_in_flight(slot);
            }
            Ok(())
        }

        fn stage_typed_ptr_table_async(
            &mut self,
            dst_buf: DeviceBufferId,
            dst_offset: usize,
            entries: &[(DeviceBufferId, usize, usize)],
            _ring_slot: usize,
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let table_bytes = entries
                .len()
                .checked_mul(8)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if table_bytes > ASYNC_STAGING_SLOT_BYTES {
                return Err(CortexError::OutputBufferTooSmall {
                    got: ASYNC_STAGING_SLOT_BYTES,
                    min: table_bytes,
                });
            }
            let (dst_d_ptr, dst_cap) = {
                let b = self.find_live_buffer(dst_buf)?;
                (b.d_ptr, b.byte_len)
            };
            let dst_end = dst_offset
                .checked_add(table_bytes)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst_cap,
                })?;
            if dst_offset % 8 != 0 || dst_end > dst_cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst_cap,
                });
            }
            if entries.is_empty() {
                return Ok(());
            }

            // Bounds-check EVERY entry BEFORE writing into the pinned ring (`0` forged pointers!).
            let mut resolved = [0u64; ASYNC_STAGING_SLOT_BYTES / 8];
            for (idx, &(buf_id, byte_off, min_len)) in entries.iter().enumerate() {
                let b = self.find_live_buffer(buf_id)?;
                let end = byte_off.checked_add(min_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id: buf_id,
                        offset: byte_off,
                        len: min_len,
                        capacity: b.byte_len,
                    },
                )?;
                if byte_off % 4 != 0 || byte_off >= b.byte_len || end > b.byte_len {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id: buf_id,
                        offset: byte_off,
                        len: min_len,
                        capacity: b.byte_len,
                    });
                }
                resolved[idx] = b.d_ptr + (byte_off as u64);
            }

            if self.h_pinned_io.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "pinned staging buffer is null",
                ));
            }
            let (slot, needs_wait) = self.async_ring.acquire_slot();
            let slot_off = slot * ASYNC_STAGING_SLOT_BYTES;
            let slot_ev = self.async_ring_events[slot];
            unsafe {
                self.bind_ctx_if_needed()?;
                if needs_wait {
                    check_cu(
                        "cuEventSynchronize(ptr_table_async_slot)",
                        (self.vt.cu_event_synchronize)(slot_ev),
                    )?;
                    self.async_ring.mark_slot_synced(slot);
                }
                let slot_ptr = self.h_pinned_io.add(slot_off);
                for (idx, &d_addr) in resolved[..entries.len()].iter().enumerate() {
                    let le = d_addr.to_le_bytes();
                    ptr::copy_nonoverlapping(le.as_ptr(), slot_ptr.add(idx * 8), 8);
                }
                check_cu(
                    "cuMemcpyHtoDAsync(ptr_table_async)",
                    (self.vt.cu_memcpy_htod_async)(
                        dst_d_ptr + (dst_offset as u64),
                        slot_ptr.cast(),
                        table_bytes,
                        self.stream,
                    ),
                )?;
                check_cu(
                    "cuEventRecord(ptr_table_async_slot)",
                    (self.vt.cu_event_record)(slot_ev, self.stream),
                )?;
                self.async_ring.mark_in_flight(slot);
            }
            Ok(())
        }

        fn download_device_buffer(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            dst: &mut [u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(dst.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: dst.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: dst.len(),
                    capacity: cap,
                });
            }
            if dst.is_empty() {
                return Ok(());
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                // B0 hygiene: `stream_dtoh` never touches user `DeviceBufferId` buffers or
                // `h_pinned_io`, eliminating the redundant per-layer `stream_dtoh` sync stall.
                if dst.len() <= SYNC_IO_STAGING_BYTES && !self.h_pinned_io.is_null() {
                    let sync_base = self.h_pinned_io.add(SYNC_IO_STAGING_OFFSET);
                    check_cu(
                        "cuMemcpyDtoHAsync(download_pinned)",
                        (self.vt.cu_memcpy_dtoh_async)(
                            sync_base.cast(),
                            d_ptr + (byte_offset as u64),
                            dst.len(),
                            self.stream,
                        ),
                    )?;
                    check_cu(
                        "cuStreamSynchronize(download_complete)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.async_ring.mark_all_synced();
                    ptr::copy_nonoverlapping(sync_base, dst.as_mut_ptr(), dst.len());
                } else {
                    check_cu(
                        "cuMemcpyDtoHAsync(download)",
                        (self.vt.cu_memcpy_dtoh_async)(
                            dst.as_mut_ptr().cast(),
                            d_ptr + (byte_offset as u64),
                            dst.len(),
                            self.stream,
                        ),
                    )?;
                    check_cu(
                        "cuStreamSynchronize(download_complete)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.async_ring.mark_all_synced();
                }
            }
            Ok(())
        }

        fn memset_device_buffer_zero(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            byte_len: usize,
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: byte_len,
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: byte_len,
                    capacity: cap,
                });
            }
            if byte_len == 0 {
                return Ok(());
            }
            if let Some(memset_async) = self.vt.cu_memset_d8_async {
                unsafe {
                    self.bind_ctx_if_needed()?;
                    check_cu(
                        "cuMemsetD8Async",
                        memset_async(d_ptr + (byte_offset as u64), 0, byte_len, self.stream),
                    )?;
                }
                return Ok(());
            }
            if let Some(memset_sync) = self.vt.cu_memset_d8 {
                unsafe {
                    self.bind_ctx_if_needed()?;
                    check_cu(
                        "cuStreamSynchronize(memset_sync)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.async_ring.mark_all_synced();
                    check_cu(
                        "cuMemsetD8",
                        memset_sync(d_ptr + (byte_offset as u64), 0, byte_len),
                    )?;
                }
                return Ok(());
            }
            // Fallback only if neither cuMemsetD8Async nor cuMemsetD8 symbols exist in libcuda.
            let zeros = vec![0u8; byte_len.min(64 * 1024)];
            let mut off = 0usize;
            while off < byte_len {
                let n = (byte_len - off).min(zeros.len());
                self.upload_device_buffer(buffer_id, byte_offset + off, &zeros[..n])?;
                off += n;
            }
            Ok(())
        }

        fn configure_l2_persisting_window(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            byte_len: usize,
            hit_ratio: f32,
        ) -> Result<bool, CortexError> {
            let rep = LinuxCudaDriverCortex::configure_l2_persisting_window(
                self,
                buffer_id,
                byte_offset,
                byte_len,
                byte_len.min(super::AD104_L2_MAX_PERSIST_BYTES),
                hit_ratio,
            )?;
            Ok(rep.applied)
        }

        fn reset_l2_persisting_window(&mut self) -> Result<bool, CortexError> {
            LinuxCudaDriverCortex::reset_l2_persisting_window(self)
        }

        fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError> {
            let (d_ptr, host_ptr, is_host_mapped) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.host_ptr, b.is_host_mapped)
            };
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu("cuStreamSynchronize(free_buf)", (self.vt.cu_stream_synchronize)(self.stream))?;
                self.async_ring.mark_all_synced();
                if is_host_mapped {
                    if host_ptr != 0 {
                        check_cu(
                            "cuMemFreeHost(host_mapped)",
                            (self.vt.cu_mem_free_host)(host_ptr as *mut c_void),
                        )?;
                    }
                } else if d_ptr != 0 {
                    check_cu("cuMemFree(user_buf)", (self.vt.cu_mem_free)(d_ptr))?;
                }
            }
            let _ = self.device_buffers.remove(buffer_id)?;
            Ok(())
        }

        fn load_module_image(
            &mut self,
            module_id: &str,
            ptx_or_cubin: &[u8],
            entry_symbol: &str,
        ) -> Result<(), CortexError> {
            if module_id.is_empty() || entry_symbol.is_empty() || ptx_or_cubin.is_empty() {
                return Err(CortexError::ModuleImageInvalid {
                    module_id: module_id.to_string(),
                    reason: "empty module_id, entry_symbol, or image",
                });
            }
            let is_elf = ptx_or_cubin.starts_with(b"\x7FELF");
            let param_sig = if is_elf {
                None
            } else {
                let trimmed = ptx_or_cubin.strip_suffix(b"\0").unwrap_or(ptx_or_cubin);
                let text = core::str::from_utf8(trimmed).map_err(|_| {
                    CortexError::ModuleImageInvalid {
                        module_id: module_id.to_string(),
                        reason: "PTX module is not valid UTF-8",
                    }
                })?;
                PtxParamSignature::parse_from_ptx(module_id, text, entry_symbol)?
            };

            let mut ptx_nul_buf: Vec<u8> = Vec::new();
            let data_ptr = if is_elf || ptx_or_cubin.ends_with(b"\0") {
                ptx_or_cubin.as_ptr()
            } else {
                ptx_nul_buf.reserve_exact(ptx_or_cubin.len() + 1);
                ptx_nul_buf.extend_from_slice(ptx_or_cubin);
                ptx_nul_buf.push(0);
                ptx_nul_buf.as_ptr()
            };
            let mut c_sym = Vec::with_capacity(entry_symbol.len() + 1);
            c_sym.extend_from_slice(entry_symbol.as_bytes());
            c_sym.push(0);

            unsafe {
                self.bind_ctx_if_needed()?;
                let mut module: CuModule = ptr::null_mut();
                check_cu(
                    "cuModuleLoadData",
                    (self.vt.cu_module_load_data)(&mut module, data_ptr.cast()),
                )?;
                let mut func: CuFunction = ptr::null_mut();
                if let Err(e) = check_cu(
                    "cuModuleGetFunction",
                    (self.vt.cu_module_get_function)(
                        &mut func,
                        module,
                        c_sym.as_ptr().cast::<c_char>(),
                    ),
                ) {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
                self.register_ptx_module(module_id, entry_symbol, module, func, param_sig)?;
            }
            Ok(())
        }

        fn launch_kernel_with_args(
            &mut self,
            spec: &KernelLaunchSpec,
            args: &[KernelArg],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            if args.len() > MAX_KERNEL_ARGS {
                return Err(CortexError::TooManyKernelArgs {
                    got: args.len(),
                    max: MAX_KERNEL_ARGS,
                });
            }
            if spec.grid_dim.contains(&0) || spec.block_dim.contains(&0) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let n_layers = self.config.num_layers;
            let act_bytes = self.config.layer_activation_bytes;
            if spec.target_layer_idx >= n_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx: spec.target_layer_idx,
                    num_layers: n_layers,
                });
            }
            let mod_idx = self
                .module_index
                .get(spec.module_id.as_ref())
                .copied()
                .ok_or_else(|| CortexError::ModuleNotFound(spec.module_id.to_string()))?;
            let func = self.user_modules[mod_idx].func;
            let param_sig = self.user_modules[mod_idx].param_sig;
            let entry_symbol = self.user_modules[mod_idx].entry_symbol.as_str();

            if let Some(sig) = param_sig {
                sig.validate_args(spec.module_id.as_ref(), args)?;
            }
            if entry_symbol == DP4A_GEMV_ENTRY_SYMBOL {
                let cfg = self.config;
                let _ = validate_dp4a_gemv_contract(spec, args, &cfg, |id| {
                    self.device_buffers.find(id).map(|b| b.byte_len)
                })?;
            } else {
                let cfg = self.config;
                let _ = validate_builtin_hot_kernel_contract(entry_symbol, spec, args, &cfg, |id| {
                    self.device_buffers.find(id).map(|b| b.byte_len)
                })?;
            }

            // Stack-pack C-ABI natural-aligned parameter buffer for `CU_LAUNCH_PARAM_BUFFER_POINTER`
            // (`0 B` heap allocation, `0` NULL pointer arrays -> immune to SIGSEGV/OOB even on `.cubin`!).
            let mut param_buf = AlignedParamBuffer {
                bytes: [0u8; MAX_KERNEL_ARGS * 8],
            };
            let mut arg_buf_size: usize = 0;
            let mut written_mask: u128 = 0;

            for &arg in args {
                let width = arg.byte_width() as usize;
                let off = (arg_buf_size + (width - 1)) & !(width - 1);
                match arg {
                    KernelArg::LayerActIn { layer_idx } => {
                        if layer_idx >= n_layers {
                            return Err(CortexError::LayerOutOfRange {
                                layer_idx,
                                num_layers: n_layers,
                            });
                        }
                        let d_ptr = self.d_act_in + ((layer_idx * act_bytes) as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                    }
                    KernelArg::LayerActOut { layer_idx } => {
                        if layer_idx >= n_layers {
                            return Err(CortexError::LayerOutOfRange {
                                layer_idx,
                                num_layers: n_layers,
                            });
                        }
                        let d_ptr = self.d_act_out + ((layer_idx * act_bytes) as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                        written_mask |= 1u128 << layer_idx;
                    }
                    KernelArg::DeviceBuffer {
                        buffer_id,
                        byte_offset,
                    } => {
                        let b = self.find_live_buffer(buffer_id)?;
                        if byte_offset % 4 != 0 || byte_offset >= b.byte_len {
                            return Err(CortexError::DeviceBufferOutOfBounds {
                                buffer_id,
                                offset: byte_offset,
                                len: 1,
                                capacity: b.byte_len,
                            });
                        }
                        let d_ptr = b.d_ptr + (byte_offset as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                    }
                    KernelArg::U32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::I32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::F32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::U64(v) => {
                        param_buf.bytes[off..off + 8].copy_from_slice(&v.to_ne_bytes());
                    }
                }
                arg_buf_size = off + width;
            }

            unsafe {
                self.bind_ctx_if_needed()?;
                let mut extra: [*mut c_void; 5] = [
                    0x01usize as *mut c_void, // CU_LAUNCH_PARAM_BUFFER_POINTER
                    param_buf.bytes.as_mut_ptr().cast::<c_void>(),
                    0x02usize as *mut c_void, // CU_LAUNCH_PARAM_BUFFER_SIZE
                    (&mut arg_buf_size as *mut usize).cast::<c_void>(),
                    ptr::null_mut(), // CU_LAUNCH_PARAM_END
                ];
                check_cu(
                    "cuLaunchKernel",
                    (self.vt.cu_launch_kernel)(
                        func,
                        spec.grid_dim[0],
                        spec.grid_dim[1],
                        spec.grid_dim[2],
                        spec.block_dim[0],
                        spec.block_dim[1],
                        spec.block_dim[2],
                        spec.shared_mem_bytes,
                        self.active_compute_stream(),
                        ptr::null_mut(),
                        extra.as_mut_ptr(),
                    ),
                )?;
            }
            self.power_state = GpuPowerState::P0Active;
            self.kernel_written_layers_mask |= written_mask;
            self.queued_kernels += 1;
            Ok(())
        }

        fn sync_token_pipeline(
            &mut self,
            out_all_layers: &mut [u8],
        ) -> Result<PipelineSyncTelemetry, CortexError> {
            let required = self.config.total_pipeline_dma_bytes();
            if out_all_layers.len() < required {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_all_layers.len(),
                    min: required,
                });
            }
            let act_bytes = self.config.layer_activation_bytes;
            let n_layers = self.config.num_layers;
            let t0 = Instant::now();
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu(
                    "cuStreamSynchronize(htod_compute)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                )?;
                if !self.stream_low_prio.is_null() {
                    check_cu(
                        "cuStreamSynchronize(low_prio)",
                        (self.vt.cu_stream_synchronize)(self.stream_low_prio),
                    )?;
                }
                self.async_ring.mark_all_synced();
                check_cu(
                    "cuStreamSynchronize(dtoh)",
                    (self.vt.cu_stream_synchronize)(self.stream_dtoh),
                )?;
                if self.kernel_written_layers_mask != 0 {
                    for layer_idx in 0..n_layers {
                        if (self.kernel_written_layers_mask & (1u128 << layer_idx)) != 0 {
                            let off = layer_idx * act_bytes;
                            check_cu(
                                "cuMemcpyDtoHAsync(post_kernel)",
                                (self.vt.cu_memcpy_dtoh_async)(
                                    self.h_pinned_dtoh.add(off).cast(),
                                    self.d_act_out + (off as u64),
                                    act_bytes,
                                    self.stream_dtoh,
                                ),
                            )?;
                        }
                    }
                    check_cu(
                        "cuStreamSynchronize(dtoh_post_kernel)",
                        (self.vt.cu_stream_synchronize)(self.stream_dtoh),
                    )?;
                    self.kernel_written_layers_mask = 0;
                }
                ptr::copy_nonoverlapping(
                    self.h_pinned_dtoh,
                    out_all_layers.as_mut_ptr(),
                    required,
                );
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let queued_layers = self.queued_layers;
            let launched_kernels = self.queued_kernels;
            self.queued_mask = 0;
            self.queued_layers = 0;
            self.queued_kernels = 0;

            Ok(PipelineSyncTelemetry {
                queued_layers,
                launched_kernels,
                stream_sync_calls: 1,
                pipeline_elapsed_ms: elapsed_ms,
                total_p0_kicks: self.p0_kick_count,
            })
        }

        fn stitch_cacheblend_boundary(
            &mut self,
            req: &CacheBlendStitchRequest,
        ) -> Result<CacheBlendStitchReport, CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (effective_alpha, phase_restored) = if req.b_ssd <= 1 {
                (0.0, false)
            } else {
                let footer = req.deltanet_footer.ok_or(
                    CortexError::MissingDeltaNetFooterForDiscontinuousKv { b_ssd: req.b_ssd },
                )?;
                if footer.footer_magic != DELTANET_FOOTER_MAGIC {
                    return Err(CortexError::InvalidDeltaNetFooterMagic {
                        got: footer.footer_magic,
                    });
                }
                let alpha = if req.requested_alpha_cb.is_finite() {
                    req.requested_alpha_cb.clamp(0.08, 0.15)
                } else {
                    0.08
                };
                (alpha, true)
            };
            let bw = if req.vram_bw_gbs > 0.0 {
                req.vram_bw_gbs
            } else {
                self.caps.estimated_vram_bw_gbs.max(100.0)
            };
            let metrics = cacheblend_stitching(
                f64::from(req.b_ssd),
                req.discont_severity,
                effective_alpha,
                bw,
                req.gpu_int4_gops,
            );
            Ok(CacheBlendStitchReport {
                effective_alpha_cb: effective_alpha,
                deltanet_phase_restored: phase_restored,
                stitched_recall: metrics.stitched_recall,
                gpu_cost_ms: metrics.gpu_cost_ms,
            })
        }

        fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
            let &idx = self
                .module_index
                .get(module_id)
                .ok_or_else(|| CortexError::ModuleNotFound(module_id.to_string()))?;
            Ok(self.user_modules[idx].jit_attr.clone())
        }

        fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
            let mut report = Vec::with_capacity(self.user_modules.len());
            for m in &self.user_modules {
                if !m.jit_attr.passes_zero_spill_gate() {
                    return Err(CortexError::PtxKernelZeroSpillGateFailed {
                        module_id: m.jit_attr.module_name.clone(),
                        num_regs: m.jit_attr.num_regs,
                        local_size_bytes: m.jit_attr.local_size_bytes,
                        max_threads_per_block: m.jit_attr.max_threads_per_block,
                    });
                }
                report.push(m.jit_attr.clone());
            }
            Ok(report)
        }
    }
}

/// RAII handle to an imported CUDA external memory mapping (`cuImportExternalMemory` +
/// `cuExternalMemoryGetMappedBuffer`). Automatically releases device mapping and calls
/// `cuDestroyExternalMemory` on `Drop`.
pub struct CudaImportedExternalMemory {
    #[cfg(target_os = "linux")]
    lib: std::sync::Arc<linux_cuda::ExtMemLib>,
    #[cfg(target_os = "linux")]
    ext_mem: *mut core::ffi::c_void,
    device_ptr: u64,
    size_bytes: u64,
    offset_bytes: u64,
    source_fd: i32,
}

#[cfg(target_os = "linux")]
// SAFETY: Owns the unique external memory handle and mapped `CUdeviceptr`; freed once on `Drop`.
unsafe impl Send for CudaImportedExternalMemory {}

impl core::fmt::Debug for CudaImportedExternalMemory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaImportedExternalMemory")
            .field("device_ptr", &self.device_ptr)
            .field("size_bytes", &self.size_bytes)
            .field("offset_bytes", &self.offset_bytes)
            .field("source_fd", &self.source_fd)
            .finish()
    }
}

impl CudaImportedExternalMemory {
    #[inline]
    #[must_use]
    pub const fn device_ptr(&self) -> u64 {
        self.device_ptr
    }

    #[inline]
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    #[inline]
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    #[inline]
    #[must_use]
    pub const fn source_fd(&self) -> i32 {
        self.source_fd
    }
}

impl Drop for CudaImportedExternalMemory {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            self.lib.destroy_mapping(self.ext_mem, self.device_ptr);
            self.ext_mem = core::ptr::null_mut();
            self.device_ptr = 0;
        }
    }
}

/// Safe dynamic CUDA Driver API facade for optional DMA-BUF external memory import.
///
/// Dynamically probes `libcuda.so.1` via `dlopen`/`dlsym` on Linux and degrades gracefully to
/// `supports_dmabuf_external_memory() == false` on Windows or driverless hosts.
pub struct CudaDriverApi {
    #[cfg(target_os = "linux")]
    ext_mem: Option<std::sync::Arc<linux_cuda::ExtMemLib>>,
    #[cfg(not(target_os = "linux"))]
    _non_linux: (),
}

impl CudaDriverApi {
    /// Dynamically probe `libcuda.so.1` for `cuImportExternalMemory`,
    /// `cuExternalMemoryGetMappedBuffer`, and `cuDestroyExternalMemory`.
    #[must_use]
    pub fn probe_runtime() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self {
                ext_mem: linux_cuda::ExtMemLib::try_load(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self { _non_linux: () }
        }
    }

    /// Construct an explicitly unavailable handle (for deterministic fallback testing).
    #[must_use]
    pub const fn unavailable() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self { ext_mem: None }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self { _non_linux: () }
        }
    }

    /// Returns `true` iff all 3 CUDA external memory Driver API symbols were resolved.
    #[must_use]
    pub fn supports_dmabuf_external_memory(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.ext_mem.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Import a Linux DMA-BUF / opaque FD into CUDA device address space.
    ///
    /// Fails closed with a descriptive error if `fd < 0`, `size_bytes == 0`,
    /// `offset_bytes >= size_bytes`, or CUDA external memory symbols are unavailable.
    pub fn import_dmabuf_fd(
        &self,
        fd: i32,
        size_bytes: u64,
        offset_bytes: u64,
    ) -> Result<CudaImportedExternalMemory, String> {
        if fd < 0 {
            return Err(format!("invalid DMA-BUF fd ({fd} < 0)"));
        }
        if size_bytes == 0 {
            return Err("invalid DMA-BUF size_bytes (0)".to_string());
        }
        if offset_bytes >= size_bytes {
            return Err(format!(
                "invalid DMA-BUF offset_bytes ({offset_bytes}) >= size_bytes ({size_bytes})"
            ));
        }
        #[cfg(target_os = "linux")]
        {
            let Some(ref lib) = self.ext_mem else {
                return Err("CUDA external memory symbols unavailable on this host".to_string());
            };
            linux_cuda::ExtMemLib::import_fd(lib, fd, size_bytes, offset_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err("CUDA external memory symbols unavailable on non-Linux host".to_string())
        }
    }
}

/// Cross-platform runtime `libcuda.so.1` Driver API adapter.
///
/// On Linux with NVIDIA Driver loaded, binds `libcuda.so.1` dynamically via `dlopen`/`dlsym`
/// and auto-discovers GPU VRAM/SM capabilities via `cuDeviceGetAttribute` + `cuMemGetInfo_v2`.
/// On Windows or driverless Linux hosts, `try_open` returns `Err(CortexError::CudaDriverUnavailable)`
/// so [`crate::open_hot_cortex_auto`] seamlessly falls back to [`crate::SimHotCortex`].
pub struct CudaDriverCortex {
    #[cfg(target_os = "linux")]
    inner: linux_cuda::LinuxCudaDriverCortex,
    #[cfg(not(target_os = "linux"))]
    stub_caps: GpuDeviceCaps,
    #[cfg(not(target_os = "linux"))]
    stub_cfg: CortexPipelineConfig,
}

impl CudaDriverCortex {
    pub fn try_open(device_ordinal: i32, num_layers: usize) -> Result<Self, CortexError> {
        let cfg = CortexPipelineConfig::default_for_layers(num_layers)?;
        Self::try_open_with_config(device_ordinal, cfg)
    }

    pub fn try_open_with_config(
        device_ordinal: i32,
        config: CortexPipelineConfig,
    ) -> Result<Self, CortexError> {
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                inner: linux_cuda::LinuxCudaDriverCortex::try_open_with_config(
                    device_ordinal,
                    config,
                )?,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (
                device_ordinal,
                CortexPipelineConfig::new(config.num_layers, config.layer_activation_bytes)?,
            );
            let _ = (
                Self {
                    stub_caps: GpuDeviceCaps::simulated_default(),
                    stub_cfg: config,
                }
                .stub_caps
                .sm_arch(),
                config.num_layers,
            );
            Err(CortexError::CudaDriverUnavailable(
                "runtime libcuda.so.1 dlopen requires Linux target; falling back to SimHotCortex",
            ))
        }
    }

    /// Zero `byte_len` bytes in `buffer_id` at `byte_offset` directly on device (`cuMemsetD8Async_v2`).
    pub fn memset_device_buffer_zero(
        &mut self,
        buf: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            HotCortexPort::memset_device_buffer_zero(&mut self.inner, buf, byte_offset, byte_len)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buf, byte_offset, byte_len);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    /// M13: Pin up to `24 MiB` of DeltaNet/KDA recurrent state inside `AD104` `36 MiB` L2.
    /// Gracefully returns `applied: false` on non-Linux or older CUDA drivers.
    pub fn configure_l2_persisting_window(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
        persist_limit_bytes: usize,
        hit_ratio: f32,
    ) -> Result<L2PersistenceReport, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.configure_l2_persisting_window(
                buffer_id,
                byte_offset,
                byte_len,
                persist_limit_bytes,
                hit_ratio,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset);
            let (_, clamped_win, clamped_ratio) =
                clamp_l2_persist_window(persist_limit_bytes, byte_len, hit_ratio);
            Ok(L2PersistenceReport {
                applied: false,
                requested_limit_bytes: persist_limit_bytes,
                applied_limit_bytes: 0,
                window_bytes: clamped_win,
                hit_ratio: clamped_ratio,
            })
        }
    }

    /// M13: Release L2 persisting cache window cleanly (no-op on non-Linux / older drivers).
    pub fn reset_l2_persisting_window(&mut self) -> Result<bool, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.reset_l2_persisting_window()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(false)
        }
    }

    /// M19: Report discovered stream priority range and low-priority prefill stream status.
    #[must_use]
    pub fn stream_priority_info(&self) -> StreamPriorityInfo {
        #[cfg(target_os = "linux")]
        {
            self.inner.stream_priority_info()
        }
        #[cfg(not(target_os = "linux"))]
        {
            StreamPriorityInfo {
                least_priority: 0,
                greatest_priority: 0,
                low_priority_stream_active: false,
            }
        }
    }

    /// M19: Route background prefill launches onto the lowest-priority non-blocking stream.
    pub fn set_use_low_priority_stream(&mut self, enabled: bool) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.set_use_low_priority_stream(enabled)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = enabled;
            false
        }
    }

    /// M18: Returns `true` iff `CUgraph` Driver API symbols are dynamically loaded.
    #[must_use]
    pub fn graph_api_available(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.graph_api_available()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// M18: Begin thread-local stream capture on the compute stream (no-op -> `Ok(false)` if unavailable).
    pub fn begin_stream_capture(&mut self) -> Result<bool, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.begin_stream_capture()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(false)
        }
    }

    /// M18: End stream capture and instantiate a `CUgraphExec` handle (`Ok(None)` if unavailable).
    pub fn end_stream_capture_and_instantiate(
        &mut self,
    ) -> Result<Option<CudaGraphHandle>, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.end_stream_capture_and_instantiate()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(None)
        }
    }

    /// M18: Create and instantiate an empty graph handle via `cuGraphCreate` (`Ok(None)` if unavailable).
    pub fn create_empty_graph_exec(&mut self) -> Result<Option<CudaGraphHandle>, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.create_empty_graph_exec()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(None)
        }
    }

    /// M18: Launch a previously captured `CUgraphExec` on the active compute stream.
    pub fn launch_captured_graph(&mut self, handle: CudaGraphHandle) -> Result<bool, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.launch_captured_graph(handle)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = handle;
            Ok(false)
        }
    }

    /// M18: Destroy a previously captured `CUgraph` + `CUgraphExec`.
    pub fn destroy_captured_graph(&mut self, handle: CudaGraphHandle) -> Result<bool, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.destroy_captured_graph(handle)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = handle;
            Ok(false)
        }
    }

    /// W8-2A: Returns `true` iff `cuImportExternalMemory`, `cuExternalMemoryGetMappedBuffer`, and
    /// `cuDestroyExternalMemory` were dynamically resolved from `libcuda.so.1`.
    #[must_use]
    pub fn supports_dmabuf_external_memory(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.supports_dmabuf_external_memory()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// W8-2A: Safely import a DMA-BUF file descriptor under this cortex's CUDA context.
    pub fn import_dmabuf_fd(
        &mut self,
        fd: i32,
        size_bytes: u64,
        offset_bytes: u64,
    ) -> Result<CudaImportedExternalMemory, String> {
        #[cfg(target_os = "linux")]
        {
            self.inner.import_dmabuf_fd(fd, size_bytes, offset_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            if fd < 0 {
                return Err(format!("invalid DMA-BUF fd ({fd} < 0)"));
            }
            if size_bytes == 0 {
                return Err("invalid DMA-BUF size_bytes (0)".to_string());
            }
            if offset_bytes >= size_bytes {
                return Err(format!(
                    "invalid DMA-BUF offset_bytes ({offset_bytes}) >= size_bytes ({size_bytes})"
                ));
            }
            Err("CUDA external memory symbols unavailable on non-Linux host".to_string())
        }
    }
}

impl HotCortexPort for CudaDriverCortex {
    fn backend_kind(&self) -> CortexBackendKind {
        #[cfg(target_os = "linux")]
        {
            self.inner.backend_kind()
        }
        #[cfg(not(target_os = "linux"))]
        {
            CortexBackendKind::CudaDriver
        }
    }

    fn device_caps(&self) -> &GpuDeviceCaps {
        #[cfg(target_os = "linux")]
        {
            self.inner.device_caps()
        }
        #[cfg(not(target_os = "linux"))]
        {
            &self.stub_caps
        }
    }

    fn pipeline_config(&self) -> CortexPipelineConfig {
        #[cfg(target_os = "linux")]
        {
            self.inner.pipeline_config()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.stub_cfg
        }
    }

    fn live_gpu_telemetry(&self) -> Option<LiveGpuTelemetry> {
        #[cfg(target_os = "linux")]
        {
            self.inner.live_gpu_telemetry()
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    fn query_free_vram_bytes(&mut self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.query_free_vram_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.stub_caps.free_vram_bytes
        }
    }

    fn query_physical_vram_info(&mut self) -> (u64, u64, bool) {
        #[cfg(target_os = "linux")]
        {
            self.inner.query_physical_vram_info()
        }
        #[cfg(not(target_os = "linux"))]
        {
            (
                self.stub_caps.free_vram_bytes,
                self.stub_caps.total_vram_bytes,
                false,
            )
        }
    }

    fn power_state(&self) -> GpuPowerState {
        #[cfg(target_os = "linux")]
        {
            self.inner.power_state()
        }
        #[cfg(not(target_os = "linux"))]
        {
            GpuPowerState::P8LightSleep
        }
    }

    fn resident_vram_bytes(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.resident_vram_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn allocated_device_bytes(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.allocated_device_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn allocated_host_mapped_bytes(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.allocated_host_mapped_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn p0_kick_count(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.p0_kick_count()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn evaluate_power_transition(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .evaluate_power_transition(idle_sec, scanout_active, deep_sleep_thresh_sec)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (idle_sec, scanout_active, deep_sleep_thresh_sec);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.wake_p0_if_needed()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn submit_layer_activation_dma(
        &mut self,
        layer_idx: usize,
        host_act: &[u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.submit_layer_activation_dma(layer_idx, host_act)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_idx, host_act);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.alloc_device_buffer(byte_len)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = byte_len;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn alloc_host_mapped_device_buffer(
        &mut self,
        byte_len: usize,
    ) -> Result<DeviceBufferId, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.alloc_host_mapped_device_buffer(byte_len)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = byte_len;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn is_host_mapped_buffer(&self, buffer_id: DeviceBufferId) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.is_host_mapped_buffer(buffer_id)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buffer_id;
            false
        }
    }

    fn upload_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.upload_device_buffer(buffer_id, byte_offset, src)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, src);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn upload_device_buffer_async(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .upload_device_buffer_async(buffer_id, byte_offset, src, ring_slot)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, src, ring_slot);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn stage_typed_ptr_table_async(
        &mut self,
        dst_buf: DeviceBufferId,
        dst_offset: usize,
        entries: &[(DeviceBufferId, usize, usize)],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .stage_typed_ptr_table_async(dst_buf, dst_offset, entries, ring_slot)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (dst_buf, dst_offset, entries, ring_slot);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn download_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .download_device_buffer(buffer_id, byte_offset, dst)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, dst);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn memset_device_buffer_zero(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CortexError> {
        CudaDriverCortex::memset_device_buffer_zero(self, buffer_id, byte_offset, byte_len)
    }

    fn configure_l2_persisting_window(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
        hit_ratio: f32,
    ) -> Result<bool, CortexError> {
        let rep = CudaDriverCortex::configure_l2_persisting_window(
            self,
            buffer_id,
            byte_offset,
            byte_len,
            byte_len.min(AD104_L2_MAX_PERSIST_BYTES),
            hit_ratio,
        )?;
        Ok(rep.applied)
    }

    fn reset_l2_persisting_window(&mut self) -> Result<bool, CortexError> {
        CudaDriverCortex::reset_l2_persisting_window(self)
    }

    fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.free_device_buffer(buffer_id)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buffer_id;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn load_module_image(
        &mut self,
        module_id: &str,
        ptx_or_cubin: &[u8],
        entry_symbol: &str,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .load_module_image(module_id, ptx_or_cubin, entry_symbol)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (module_id, ptx_or_cubin, entry_symbol);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn launch_kernel_with_args(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.launch_kernel_with_args(spec, args)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (spec, args);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn sync_token_pipeline(
        &mut self,
        out_all_layers: &mut [u8],
    ) -> Result<PipelineSyncTelemetry, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.sync_token_pipeline(out_all_layers)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = out_all_layers;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn stitch_cacheblend_boundary(
        &mut self,
        req: &CacheBlendStitchRequest,
    ) -> Result<CacheBlendStitchReport, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.stitch_cacheblend_boundary(req)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = req;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.query_kernel_jit_attr(module_id)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = module_id;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.audit_hot_kernels_zero_spill()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eng08_async_staging_ring_monotonic_cursor_and_wrap_event_wait() {
        let mut ring = AsyncStagingRingState::new();
        // First full revolution across 128 slots: monotonic slots 0..127 with 0 redundant waits.
        for expected in 0..ASYNC_STAGING_RING_SLOTS {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(!needs_wait, "slot {expected} should not wait on first pass");
            ring.mark_in_flight(slot);
        }
        // Second revolution without full stream sync MUST signal event wait before overwriting!
        for expected in 0..ASYNC_STAGING_RING_SLOTS {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(needs_wait, "ENG-08: slot {expected} wrap MUST synchronize CUevent before reuse");
            ring.mark_slot_synced(slot);
            ring.mark_in_flight(slot);
        }
        // After a stream synchronize, all in-flight flags clear.
        ring.mark_all_synced();
        for expected in 0..16 {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(!needs_wait);
        }
    }

    #[test]
    fn test_eng15_device_buffer_slot_table_reclaims_freed_slots_and_checked_id_overflow() {
        let mut tbl = DeviceBufferSlotTable::with_capacity(4);
        // 1,000 alloc/free cycles must reclaim freed slots via swap_remove (`len <= 2`, 0 tombstones).
        for cycle in 0..1_000u64 {
            let (id_a, next_a) = tbl.reserve_next_id().expect("reserve a");
            tbl.insert(id_a, next_a, 0x1000 + cycle * 16, 256);
            let (id_b, next_b) = tbl.reserve_next_id().expect("reserve b");
            tbl.insert(id_b, next_b, 0x2000 + cycle * 16, 512);
            assert_eq!(tbl.entries.len(), 2);
            assert_eq!(tbl.find(id_a).unwrap().byte_len, 256);
            assert_eq!(tbl.find(id_b).unwrap().byte_len, 512);

            let freed_a = tbl.remove(id_a).expect("free a");
            assert_eq!(freed_a.id, id_a);
            assert!(matches!(tbl.find(id_a), Err(CortexError::InvalidDeviceBuffer(_))));
            assert_eq!(tbl.entries.len(), 1);
            let freed_b = tbl.remove(id_b).expect("free b");
            assert_eq!(freed_b.id, id_b);
            assert_eq!(tbl.entries.len(), 0);
        }

        // Reject allocation if `next_buf_id.checked_add(1)` overflows u32::MAX (0 ID collision!).
        tbl.next_buf_id = u32::MAX;
        assert!(matches!(
            tbl.reserve_next_id(),
            Err(CortexError::InvalidKernelLaunchConfig)
        ));
    }

    #[test]
    fn test_m13_l2_persistence_window_clamp_and_constants() {
        assert_eq!(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0x06);
        assert_eq!(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, 1);
        assert_eq!(CU_ACCESS_PROPERTY_PERSISTING, 2);
        assert_eq!(CU_ACCESS_PROPERTY_STREAMING, 1);
        assert_eq!(AD104_L2_TOTAL_BYTES, 36 * 1024 * 1024);
        assert_eq!(AD104_L2_MAX_PERSIST_BYTES, 24 * 1024 * 1024);

        // Requesting 32 MiB pins strictly clamps to 24 MiB (`AD104_L2_MAX_PERSIST_BYTES`).
        let (lim, win, ratio) = clamp_l2_persist_window(32 * 1024 * 1024, 24 * 1024 * 1024, 1.5);
        assert_eq!(lim, AD104_L2_MAX_PERSIST_BYTES);
        assert_eq!(win, 24 * 1024 * 1024);
        assert!((ratio - 1.0).abs() < 1e-6);

        // Non-finite hit ratio clamps safely to 0.0.
        let (lim2, win2, ratio2) = clamp_l2_persist_window(16 * 1024 * 1024, 64 * 1024 * 1024, f32::NAN);
        assert_eq!(lim2, 16 * 1024 * 1024);
        assert_eq!(win2, AD104_L2_TOTAL_BYTES);
        assert_eq!(ratio2, 0.0);
    }

    #[test]
    fn test_w8c_cuda_driver_api_dmabuf_fail_closed() {
        let api = CudaDriverApi::unavailable();
        assert!(!api.supports_dmabuf_external_memory());
        assert!(api.import_dmabuf_fd(-1, 4096, 0).is_err());
        assert!(api.import_dmabuf_fd(5, 0, 0).is_err());
        assert!(api.import_dmabuf_fd(5, 4096, 4096).is_err());
        assert!(api.import_dmabuf_fd(5, 4096, 0).is_err());
    }
}
