//! Device buffers: model inputs and outputs that stay in device memory.
//!
//! [`InferInstance::infer`] copies every input from host memory and every output
//! back to it. With device buffers the data stays where it is: allocate
//! [`DeviceBuffer`]s on the runner's device, bind regions of them to the model's
//! inputs and outputs with [`BufferTensor`], and run
//! [`InferInstance::infer_buffers`]. The output of one model can feed the next
//! one without ever leaving the GPU.
//!
//! ```no_run
//! # use rsinference::{Engine, EngineType};
//! # use rsinference::buffer::{BufferTensor, MemoryKind};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let engine = Engine::load(EngineType::TensorRT)?;
//! let instance = engine.create_infer_instance(&"model.onnx".into(), None)?;
//!
//! let input_info = instance.input_info(0)?;
//! let shape = vec![1, 3, 224, 224];
//! let mut input = instance.alloc_buffer(MemoryKind::Cuda, input_info.dtype.byte_count(150528))?;
//! input.upload(0, &vec![0u8; input.len()])?;
//!
//! // Ask the model what the outputs will look like, then size the output buffer.
//! let outputs = instance.resolve_output_shapes(&[input_info.with_shape(shape.clone())])?;
//! let elements: i64 = outputs[0].shape.iter().product();
//! let output = instance.alloc_buffer(MemoryKind::Cuda, outputs[0].dtype.byte_count(elements as usize))?;
//!
//! instance.infer_buffers(
//!     &[BufferTensor::new(&input_info.name, input_info.dtype, shape, &input)],
//!     &[BufferTensor::new(&outputs[0].name, outputs[0].dtype, outputs[0].shape.clone(), &output)],
//! )?;
//! let result = output.to_vec()?;
//! # Ok(()) }
//! ```
//!
//! Not every bridge supports buffers yet: [`InferInstance::supports_buffers`]
//! says whether this one does, and [`InferInstance::memory_caps`] which memory
//! kinds it can allocate and import.

use std::ffi::{c_int, c_longlong, c_void, CString};
use std::ptr::{self, NonNull};

use crate::dll::{take_error, BufferApi};
use crate::engine::{InferInstance, RequestId};
use crate::error::{InferError, InferResult};
use crate::ffi::{
    RSInferBuffer, RSInferBufferInfo, RSInferBufferTensor, RSInferError, RSInferExternalMemory, RSInferMemoryKind,
    RSInferTensorArray,
};
use crate::types::{Dtype, Shape, TensorInfo};
use crate::Bridge;

/// Where a buffer's memory lives. Values match the C `RSInferMemoryKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MemoryKind {
    /// Host memory. The TensorRT bridge allocates it pinned, so copies to and
    /// from the GPU are truly asynchronous.
    Host = 0,
    /// CUDA device memory.
    Cuda = 1,
    /// OpenCL `cl_mem`.
    OpenCL = 2,
    /// Level Zero USM device memory.
    LevelZero = 3,
    /// Vulkan `VkBuffer`.
    Vulkan = 4,
    /// Direct3D 12 resource.
    D3D12 = 5,
}

impl MemoryKind {
    fn from_raw(value: RSInferMemoryKind) -> InferResult<Self> {
        Ok(match value {
            0 => MemoryKind::Host,
            1 => MemoryKind::Cuda,
            2 => MemoryKind::OpenCL,
            3 => MemoryKind::LevelZero,
            4 => MemoryKind::Vulkan,
            5 => MemoryKind::D3D12,
            other => return Err(backend(format!("the bridge reported unknown memory kind {other}"))),
        })
    }

    fn raw(self) -> RSInferMemoryKind {
        self as RSInferMemoryKind
    }

    /// This kind's bit in a [`MemoryCaps`] mask.
    pub fn bit(self) -> u32 {
        1u32 << (self as u32)
    }
}

/// Which memory kinds a runner can allocate and import, as bit masks of
/// [`MemoryKind::bit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryCaps {
    pub alloc: u32,
    pub import: u32,
}

impl MemoryCaps {
    /// Whether [`InferInstance::alloc_buffer`] accepts `kind`.
    pub fn can_alloc(&self, kind: MemoryKind) -> bool {
        self.alloc & kind.bit() != 0
    }

    /// Whether `kind` can be imported (for CUDA, [`InferInstance::import_cuda_buffer`]).
    pub fn can_import(&self, kind: MemoryKind) -> bool {
        self.import & kind.bit() != 0
    }
}

/// A buffer's kind, device and size. None of these change after creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferInfo {
    pub kind: MemoryKind,
    /// Backend device ordinal, or `-1` for host memory.
    pub device: i32,
    /// Size in bytes.
    pub bytes: usize,
    /// Whether the memory belongs to the caller ([`InferInstance::import_cuda_buffer`]).
    pub imported: bool,
}

/// A block of memory owned by the bridge, freed when dropped.
///
/// A buffer belongs to its bridge, not to the instance that allocated it: any
/// [`InferInstance`] of the same [`Engine`](crate::Engine) can use it, and it may
/// outlive the instance that made it. It borrows the engine, so it cannot
/// outlive that:
///
/// ```compile_fail,E0597
/// # use rsinference::{Engine, EngineType, MemoryKind};
/// let buffer = {
///     let engine = Engine::load(EngineType::TensorRT).unwrap();
///     let instance = engine.create_infer_instance(&"model.onnx".into(), None).unwrap();
///     instance.alloc_buffer(MemoryKind::Cuda, 16).unwrap()
/// };
/// ```
///
/// Dropping a buffer that an asynchronous request still uses is safe: the bridge
/// holds its own reference until the request finishes.
pub struct DeviceBuffer<'e> {
    ptr: NonNull<RSInferBuffer>,
    api: BufferApi,
    bridge: &'e Bridge,
    info: BufferInfo,
}

// SAFETY: the bridge ABI requires every rs_inference_buffer_* function to be
// thread-safe, and a buffer is not tied to the thread that created it. The
// handle is owned by this value alone and destroyed exactly once, in `Drop`
// (which takes `&mut self`, so no other call can be in flight). Writes from the
// host go through `upload`, which takes `&mut self`. `bridge` borrows the
// Engine, so the DLL stays loaded on whichever thread the buffer is used.
unsafe impl Send for DeviceBuffer<'_> {}
unsafe impl Sync for DeviceBuffer<'_> {}

impl std::fmt::Debug for DeviceBuffer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer").field("ptr", &self.ptr).field("info", &self.info).finish_non_exhaustive()
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        // `bridge` borrows the Engine, so the library is still loaded.
        unsafe { (self.api.buffer_destroy)(self.ptr.as_ptr()) };
    }
}

impl<'e> DeviceBuffer<'e> {
    /// Takes ownership of a handle the bridge just returned, reading its info once.
    fn adopt(ptr: *mut RSInferBuffer, err: &mut RSInferError, api: BufferApi, bridge: &'e Bridge, call: &str) -> InferResult<Self> {
        let Some(ptr) = NonNull::new(ptr) else {
            return Err(take_error(err, bridge).unwrap_or_else(|| backend(format!("{call} returned null"))));
        };
        if let Some(error) = take_error(err, bridge) {
            unsafe { (api.buffer_destroy)(ptr.as_ptr()) };
            return Err(error);
        }
        let mut raw = RSInferBufferInfo { struct_size: size_of::<RSInferBufferInfo>(), ..Default::default() };
        let ret = unsafe { (api.buffer_get_info)(ptr.as_ptr(), &mut raw, err) };
        let info = status(ret, err, bridge, "buffer_get_info").and_then(|()| {
            Ok(BufferInfo {
                kind: MemoryKind::from_raw(raw.kind)?,
                device: raw.device,
                bytes: raw.bytes,
                imported: raw.imported != 0,
            })
        });
        match info {
            Ok(info) => Ok(Self { ptr, api, bridge, info }),
            Err(error) => {
                unsafe { (api.buffer_destroy)(ptr.as_ptr()) };
                Err(error)
            }
        }
    }

    /// Kind, device and size.
    pub fn info(&self) -> &BufferInfo {
        &self.info
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.info.bytes
    }

    /// Always false: the bridge never creates an empty buffer.
    pub fn is_empty(&self) -> bool {
        self.info.bytes == 0
    }

    /// Copies `data` into the buffer at byte `offset`, and waits for the copy.
    ///
    /// Writing a range that an unfinished request reads or writes gives
    /// undefined contents: wait for those requests first.
    pub fn upload(&mut self, offset: usize, data: &[u8]) -> InferResult<()> {
        let mut err = RSInferError::default();
        let ret = unsafe {
            (self.api.buffer_upload)(self.ptr.as_ptr(), offset, data.as_ptr().cast::<c_void>(), data.len(), &mut err)
        };
        status(ret, &mut err, self.bridge, "buffer_upload")
    }

    /// Copies `out.len()` bytes starting at byte `offset` into `out`.
    ///
    /// Waits for any request still writing the buffer first, so it returns what
    /// those requests produce. Such a request's own failure is reported by its
    /// request id, not here.
    pub fn download(&self, offset: usize, out: &mut [u8]) -> InferResult<()> {
        let mut err = RSInferError::default();
        let ret = unsafe {
            (self.api.buffer_download)(self.ptr.as_ptr(), offset, out.as_mut_ptr().cast::<c_void>(), out.len(), &mut err)
        };
        status(ret, &mut err, self.bridge, "buffer_download")
    }

    /// The whole buffer, copied to the host.
    pub fn to_vec(&self) -> InferResult<Vec<u8>> {
        let mut out = vec![0u8; self.len()];
        self.download(0, &mut out)?;
        Ok(out)
    }

    /// The buffer's native handle, for the caller's own GPU code. The handle is
    /// borrowed: it stays valid while this buffer lives and must not be freed.
    ///
    /// Work done through the handle is not ordered with the bridge's requests:
    /// wait for requests using the buffer before touching it, and finish your own
    /// work before passing the buffer to a new request.
    pub fn native_handle(&self) -> InferResult<RSInferExternalMemory> {
        let mut out = RSInferExternalMemory { struct_size: size_of::<RSInferExternalMemory>(), ..Default::default() };
        let mut err = RSInferError::default();
        let ret = unsafe { (self.api.buffer_native_handle)(self.ptr.as_ptr(), &mut out, &mut err) };
        status(ret, &mut err, self.bridge, "buffer_native_handle")?;
        Ok(out)
    }

    /// The device pointer of a [`MemoryKind::Cuda`] buffer (or the pinned host
    /// pointer of a [`MemoryKind::Host`] one). Same rules as [`native_handle`](Self::native_handle).
    pub fn cuda_ptr(&self) -> InferResult<*mut c_void> {
        let handle = self.native_handle()?;
        match MemoryKind::from_raw(handle.kind)? {
            MemoryKind::Cuda => Ok(unsafe { handle.u.cuda.ptr }),
            MemoryKind::Host => Ok(unsafe { handle.u.host.ptr }),
            other => Err(backend(format!("a {other:?} buffer has no CUDA pointer"))),
        }
    }

    /// The `cl_mem` and `cl_context` of a [`MemoryKind::OpenCL`] buffer. Same
    /// rules as [`native_handle`](Self::native_handle).
    pub fn opencl_handle(&self) -> InferResult<(*mut c_void, *mut c_void)> {
        let handle = self.native_handle()?;
        match MemoryKind::from_raw(handle.kind)? {
            MemoryKind::OpenCL => Ok(unsafe { (handle.u.opencl.cl_mem, handle.u.opencl.cl_context) }),
            other => Err(backend(format!("a {other:?} buffer has no OpenCL handle"))),
        }
    }

    /// Whether copying from `src` into this buffer is a direct peer-to-peer copy
    /// (also true on the same device), rather than one staged through host memory.
    pub fn is_peer_copy_from(&self, src: &DeviceBuffer<'_>) -> InferResult<bool> {
        self.same_bridge(src)?;
        let mut is_peer: c_int = 0;
        let mut err = RSInferError::default();
        let ret = unsafe { (self.api.buffer_copy_path)(self.ptr.as_ptr(), src.ptr.as_ptr(), &mut is_peer, &mut err) };
        status(ret, &mut err, self.bridge, "buffer_copy_path")?;
        Ok(is_peer != 0)
    }

    /// Rejects a buffer of another bridge: its handle would be read by C++ code
    /// that did not create it.
    fn same_bridge(&self, other: &DeviceBuffer<'_>) -> InferResult<()> {
        if ptr::eq(self.bridge, other.bridge) {
            Ok(())
        } else {
            Err(backend("the buffers belong to different bridges".to_string()))
        }
    }
}

/// Binds one model input or output to a region of a [`DeviceBuffer`].
///
/// The elements are densely packed in row-major order, starting `offset` bytes
/// into `buffer`.
#[derive(Debug, Clone)]
pub struct BufferTensor<'b> {
    pub name: String,
    pub dtype: Dtype,
    /// Concrete dimensions; inputs must not contain `-1`.
    pub shape: Shape,
    pub buffer: &'b DeviceBuffer<'b>,
    pub offset: usize,
}

impl<'b> BufferTensor<'b> {
    /// Binds the start of `buffer`.
    pub fn new(name: impl Into<String>, dtype: Dtype, shape: Shape, buffer: &'b DeviceBuffer<'b>) -> Self {
        Self { name: name.into(), dtype, shape, buffer, offset: 0 }
    }

    /// The same binding, starting `offset` bytes into the buffer.
    pub fn at_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }
}

/// C views of tensor bindings, valid for one call. Every `Vec` is filled once
/// and never grows, so the pointers into it stay valid when this is moved.
struct CBindings {
    _names: Vec<CString>,
    _tensors: Vec<RSInferBufferTensor>,
    ptrs: Vec<*const RSInferBufferTensor>,
}

impl CBindings {
    /// `entries` yields (name, dtype, shape, buffer, offset); `buffer` may be null.
    fn new<'a>(entries: impl Iterator<Item = (&'a str, Dtype, &'a [i64], *mut RSInferBuffer, usize)>) -> InferResult<Self> {
        let entries: Vec<_> = entries.collect();
        let names = entries
            .iter()
            .map(|(name, ..)| {
                CString::new(*name).map_err(|_| backend(format!("tensor name {name:?} contains a NUL byte")))
            })
            .collect::<InferResult<Vec<_>>>()?;
        let tensors: Vec<RSInferBufferTensor> = entries
            .iter()
            .zip(&names)
            .map(|((_, dtype, shape, buffer, offset), name)| RSInferBufferTensor {
                struct_size: size_of::<RSInferBufferTensor>(),
                name: name.as_ptr(),
                name_length: name.as_bytes().len(),
                dtype: *dtype as crate::ffi::RSInferDataType,
                shape: shape.as_ptr().cast::<c_longlong>(),
                rank: shape.len(),
                buffer: *buffer,
                offset: *offset,
            })
            .collect();
        let ptrs = tensors.iter().map(ptr::from_ref).collect();
        Ok(Self { _names: names, _tensors: tensors, ptrs })
    }

    fn as_ptr(&self) -> *const *const RSInferBufferTensor {
        self.ptrs.as_ptr()
    }

    fn len(&self) -> usize {
        self.ptrs.len()
    }
}

impl<'e> InferInstance<'e> {
    /// Whether this instance's bridge supports device buffers.
    pub fn supports_buffers(&self) -> bool {
        self.bridge().buffers.is_some()
    }

    fn buffer_api(&self) -> InferResult<BufferApi> {
        self.bridge().buffers.ok_or_else(|| {
            backend(format!("the {} bridge does not support device buffers", self.engine_type()))
        })
    }

    /// Which memory kinds this instance can allocate and import.
    pub fn memory_caps(&self) -> InferResult<MemoryCaps> {
        let api = self.buffer_api()?;
        let mut caps = MemoryCaps::default();
        let mut err = RSInferError::default();
        let ret = unsafe { (api.runner_get_memory_caps)(self.runner(), &mut caps.alloc, &mut caps.import, &mut err) };
        status(ret, &mut err, self.bridge(), "runner_get_memory_caps")?;
        Ok(caps)
    }

    /// Allocates `bytes` of uninitialized memory of `kind` on this instance's device.
    pub fn alloc_buffer(&self, kind: MemoryKind, bytes: usize) -> InferResult<DeviceBuffer<'e>> {
        let api = self.buffer_api()?;
        let mut err = RSInferError::default();
        let ptr = unsafe { (api.buffer_alloc)(self.runner(), kind.raw(), bytes, &mut err) };
        DeviceBuffer::adopt(ptr, &mut err, api, self.bridge(), "buffer_alloc")
    }

    /// Wraps CUDA memory you own in a buffer, without copying it.
    ///
    /// # Safety
    /// `ptr` must point to at least `bytes` bytes of device memory on `device`
    /// (this instance's device), and must stay allocated until the returned
    /// buffer is dropped and every request that used it has finished. Dropping
    /// the buffer does not free it.
    pub unsafe fn import_cuda_buffer(&self, ptr: *mut c_void, device: i32, bytes: usize) -> InferResult<DeviceBuffer<'e>> {
        let mut memory = self.external_memory(MemoryKind::Cuda, bytes);
        memory.u.cuda.ptr = ptr;
        memory.u.cuda.device = device;
        self.import(&memory)
    }

    /// Wraps host memory you own in a buffer, without copying it. OpenVINO
    /// accepts host memory and TensorRT does not; check [`MemoryCaps::can_import`].
    ///
    /// # Safety
    /// `ptr` must point to at least `bytes` bytes that stay allocated, and are
    /// not accessed except through the buffer, until the buffer is dropped and
    /// every request that used it has finished.
    pub unsafe fn import_host_buffer(&self, ptr: *mut c_void, bytes: usize) -> InferResult<DeviceBuffer<'e>> {
        let mut memory = self.external_memory(MemoryKind::Host, bytes);
        memory.u.host.ptr = ptr;
        self.import(&memory)
    }

    /// Wraps an OpenCL `cl_mem` you own in a buffer, without copying it. Its
    /// `cl_context` must be the one this instance runs on (OpenVINO on a GPU).
    ///
    /// # Safety
    /// `cl_mem` must be a buffer of at least `bytes` bytes in `cl_context`, and
    /// must stay alive until the returned buffer is dropped and every request
    /// that used it has finished.
    pub unsafe fn import_opencl_buffer(&self, cl_mem: *mut c_void, cl_context: *mut c_void, bytes: usize) -> InferResult<DeviceBuffer<'e>> {
        let mut memory = self.external_memory(MemoryKind::OpenCL, bytes);
        memory.u.opencl.cl_mem = cl_mem;
        memory.u.opencl.cl_context = cl_context;
        self.import(&memory)
    }

    fn external_memory(&self, kind: MemoryKind, bytes: usize) -> RSInferExternalMemory {
        RSInferExternalMemory {
            struct_size: size_of::<RSInferExternalMemory>(),
            kind: kind.raw(),
            bytes,
            ..Default::default()
        }
    }

    /// # Safety
    /// As for the public import functions.
    unsafe fn import(&self, memory: &RSInferExternalMemory) -> InferResult<DeviceBuffer<'e>> {
        let api = self.buffer_api()?;
        let mut err = RSInferError::default();
        let handle = (api.buffer_import)(self.runner(), memory, &mut err);
        DeviceBuffer::adopt(handle, &mut err, api, self.bridge(), "buffer_import")
    }

    /// Names, data types and shapes of the outputs that inputs of the given
    /// shapes produce, so output buffers can be sized before
    /// [`infer_buffers`](Self::infer_buffers). Each input is described by its
    /// name, dtype and concrete shape.
    ///
    /// A dimension that depends on input values, not just shapes, stays `-1`:
    /// allocate for the profile maximum there.
    pub fn resolve_output_shapes(&self, inputs: &[TensorInfo]) -> InferResult<Vec<TensorInfo>> {
        let api = self.buffer_api()?;
        let bindings = CBindings::new(
            inputs.iter().map(|t| (t.name.as_str(), t.dtype, t.shape.as_slice(), ptr::null_mut(), 0)),
        )?;
        let mut err = RSInferError::default();
        let array: *mut RSInferTensorArray =
            unsafe { (api.runner_resolve_output_shapes)(self.runner(), bindings.as_ptr(), bindings.len(), &mut err) };
        Ok(self
            .take_tensor_array(array, &mut err, "runner_resolve_output_shapes")?
            .into_iter()
            .map(TensorInfo::from)
            .collect())
    }

    /// Runs inference from input buffers straight into output buffers, and waits
    /// for it to finish.
    pub fn infer_buffers(&self, inputs: &[BufferTensor], outputs: &[BufferTensor]) -> InferResult<()> {
        let id = self.call_infer_buffers(inputs, outputs, false)?;
        // A finished request still holds its id until it is released.
        self.wait(id)
    }

    /// Queues inference from input buffers into output buffers and returns at
    /// once. Pass the id to [`wait`](Self::wait), or to
    /// [`get_results`](Self::get_results) for host copies of the outputs.
    ///
    /// The bridge keeps every buffer alive until the request finishes, so they
    /// may be dropped early. Reading or writing an output buffer before then
    /// gives undefined contents, except through [`DeviceBuffer::download`],
    /// which waits.
    pub fn infer_buffers_async(&self, inputs: &[BufferTensor], outputs: &[BufferTensor]) -> InferResult<RequestId> {
        self.call_infer_buffers(inputs, outputs, true)
    }

    fn call_infer_buffers(&self, inputs: &[BufferTensor], outputs: &[BufferTensor], async_: bool) -> InferResult<RequestId> {
        let api = self.buffer_api()?;
        let c_inputs = self.bind(inputs)?;
        let c_outputs = self.bind(outputs)?;
        let mut id = 0u64;
        let mut err = RSInferError::default();
        let ret = unsafe {
            (api.runner_infer_buffers)(
                self.runner(),
                c_inputs.as_ptr(),
                c_inputs.len(),
                c_outputs.as_ptr(),
                c_outputs.len(),
                c_int::from(async_),
                &mut id,
                &mut err,
            )
        };
        status(ret, &mut err, self.bridge(), "runner_infer_buffers")?;
        self.request_id(id, "runner_infer_buffers")
    }

    fn bind(&self, tensors: &[BufferTensor]) -> InferResult<CBindings> {
        for tensor in tensors {
            self.own_buffer(tensor.buffer)?;
        }
        CBindings::new(tensors.iter().map(|t| {
            (t.name.as_str(), t.dtype, t.shape.as_slice(), t.buffer.ptr.as_ptr(), t.offset)
        }))
    }

    /// Waits for a request from [`infer_buffers_async`](Self::infer_buffers_async)
    /// or [`copy_buffer_async`](Self::copy_buffer_async) and releases its id.
    /// Returns the request's own error if it failed.
    pub fn wait(&self, id: RequestId) -> InferResult<()> {
        let api = self.buffer_api()?;
        self.check_request_id(id)?;
        let mut err = RSInferError::default();
        let ret = unsafe { (api.runner_wait)(self.runner(), id.as_u64(), &mut err) };
        status(ret, &mut err, self.bridge(), "runner_wait")
    }

    /// Copies `bytes` bytes from `src` to `dst`, which may be on different
    /// devices, and waits for the copy. `dst` must be on this instance's device.
    pub fn copy_buffer(&self, dst: &DeviceBuffer<'_>, dst_offset: usize, src: &DeviceBuffer<'_>, src_offset: usize, bytes: usize) -> InferResult<()> {
        let id = self.call_copy_buffer(dst, dst_offset, src, src_offset, bytes, false)?;
        self.wait(id)
    }

    /// Like [`copy_buffer`](Self::copy_buffer), but returns once the copy is
    /// queued. The copy runs after any request still writing `src`.
    pub fn copy_buffer_async(&self, dst: &DeviceBuffer<'_>, dst_offset: usize, src: &DeviceBuffer<'_>, src_offset: usize, bytes: usize) -> InferResult<RequestId> {
        self.call_copy_buffer(dst, dst_offset, src, src_offset, bytes, true)
    }

    fn call_copy_buffer(&self, dst: &DeviceBuffer<'_>, dst_offset: usize, src: &DeviceBuffer<'_>, src_offset: usize, bytes: usize, async_: bool) -> InferResult<RequestId> {
        let api = self.buffer_api()?;
        self.own_buffer(dst)?;
        self.own_buffer(src)?;
        let mut id = 0u64;
        let mut err = RSInferError::default();
        let ret = unsafe {
            (api.runner_copy_buffer)(
                self.runner(),
                dst.ptr.as_ptr(),
                dst_offset,
                src.ptr.as_ptr(),
                src_offset,
                bytes,
                c_int::from(async_),
                &mut id,
                &mut err,
            )
        };
        status(ret, &mut err, self.bridge(), "runner_copy_buffer")?;
        self.request_id(id, "runner_copy_buffer")
    }

    /// Rejects a buffer that another bridge created.
    fn own_buffer(&self, buffer: &DeviceBuffer<'_>) -> InferResult<()> {
        if ptr::eq(self.bridge(), buffer.bridge) {
            Ok(())
        } else {
            Err(backend("the buffer belongs to a different bridge than this instance".to_string()))
        }
    }
}

fn backend(message: String) -> InferError {
    InferError::Backend { message }
}

/// `c_int` status -> `Result`, including an error reported alongside a 0 status.
fn status(ret: c_int, err: &mut RSInferError, bridge: &Bridge, call: &str) -> InferResult<()> {
    if ret == 0 && err.code == 0 && err.message.is_null() {
        return Ok(());
    }
    Err(take_error(err, bridge).unwrap_or_else(|| backend(format!("{call} failed with code {ret}"))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Tensor;
    use crate::{Engine, EngineType};
    use std::path::PathBuf;

    /// Declares a test that needs real hardware, ignored unless the
    /// `hardware-tests` feature is set (as in `engine.rs`).
    macro_rules! hardware_test {
        ($(#[$meta:meta])* fn $name:ident() $body:block) => {
            #[test]
            #[cfg_attr(
                not(feature = "hardware-tests"),
                ignore = "needs real hardware; run with --features hardware-tests"
            )]
            $(#[$meta])*
            fn $name() $body
        };
    }

    #[test]
    fn memory_kind_bits_match_the_header() {
        assert_eq!(MemoryKind::Host.bit(), 1);
        assert_eq!(MemoryKind::Cuda.bit(), 2);
        assert_eq!(MemoryKind::D3D12.bit(), 32);
        let caps = MemoryCaps { alloc: 0b11, import: 0b10 };
        assert!(caps.can_alloc(MemoryKind::Host) && caps.can_alloc(MemoryKind::Cuda));
        assert!(!caps.can_import(MemoryKind::Host) && caps.can_import(MemoryKind::Cuda));
        assert!(MemoryKind::from_raw(6).is_err());
    }

    #[test]
    fn c_bindings_point_into_the_callers_shapes() {
        let shape = vec![1i64, 3, 480, 640];
        let bindings = CBindings::new(
            [("input", Dtype::F32, shape.as_slice(), ptr::null_mut(), 16)].into_iter(),
        )
        .unwrap();
        let moved = bindings; // the pointers must survive a move
        assert_eq!(moved.len(), 1);
        let tensor = unsafe { &**moved.as_ptr() };
        assert_eq!(tensor.struct_size, size_of::<RSInferBufferTensor>());
        assert_eq!(unsafe { std::ffi::CStr::from_ptr(tensor.name) }.to_bytes(), b"input");
        assert_eq!(tensor.name_length, 5);
        assert_eq!(tensor.shape.cast::<i64>(), shape.as_ptr());
        assert_eq!(tensor.rank, 4);
        assert_eq!(tensor.offset, 16);
        assert!(tensor.buffer.is_null());
    }

    #[test]
    fn name_with_nul_is_rejected() {
        let err = CBindings::new([("in\0put", Dtype::F32, &[1i64][..], ptr::null_mut(), 0)].into_iter())
            .err()
            .unwrap();
        assert!(err.to_string().contains("NUL"), "{err}");
    }

    // ---------------------------------------------------------------------
    // Real inference with the sample model (see models/README.md), on every
    // backend: TensorRT with CUDA buffers, OpenVINO on the CPU with host
    // buffers, and OpenVINO on an Intel GPU with OpenCL buffers.
    // ---------------------------------------------------------------------

    const INPUT_SHAPE: [i64; 4] = [1, 3, 480, 640];
    const INPUT_BYTES: usize = 3 * 480 * 640 * 4;
    const SCORES_BYTES: usize = 17640 * 2 * 4;
    const BOXES_BYTES: usize = 17640 * 4 * 4;

    fn sample_model() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/version-RFB-640.onnx")
    }

    /// One backend to run the shared checks on.
    #[derive(Clone, Copy, Debug)]
    struct Setup {
        engine: EngineType,
        config: Option<&'static str>,
        /// The device memory kind; Host where the backend has none.
        kind: MemoryKind,
    }

    const TENSORRT: Setup = Setup { engine: EngineType::TensorRT, config: None, kind: MemoryKind::Cuda };
    const OPENVINO_CPU: Setup = Setup { engine: EngineType::OpenVINO, config: Some(r#"{"device": "CPU"}"#), kind: MemoryKind::Host };
    const OPENVINO_GPU: Setup = Setup { engine: EngineType::OpenVINO, config: Some(r#"{"device": "GPU"}"#), kind: MemoryKind::OpenCL };

    impl Setup {
        /// The engine, or None when this machine cannot load it (outside CI):
        /// OpenVINO not installed.
        fn engine(self) -> Option<Engine> {
            match Engine::load(self.engine) {
                Ok(engine) => Some(engine),
                Err(err) if std::env::var_os("CI").is_none() => {
                    eprintln!("skipping {self:?}: {err}");
                    None
                }
                Err(err) => panic!("{self:?}: {err}"),
            }
        }

        /// An instance of the sample model, or None when this machine has no
        /// Intel GPU for an OpenCL setup.
        fn instance(self, engine: &Engine) -> Option<InferInstance<'_>> {
            match engine.create_infer_instance(&sample_model(), self.config) {
                Ok(instance) => Some(instance),
                Err(err) if self.kind == MemoryKind::OpenCL => {
                    eprintln!("skipping {self:?}: no OpenVINO GPU ({err})");
                    None
                }
                Err(err) => panic!("{self:?}: {err}"),
            }
        }

        /// Runs `check` on an instance, if this machine can make one.
        fn with_instance(self, check: impl FnOnce(&InferInstance<'_>)) {
            if let Some(engine) = self.engine() {
                if let Some(instance) = self.instance(&engine) {
                    check(&instance);
                }
            }
        }
    }

    fn filled(fill: f32) -> Vec<u8> {
        std::iter::repeat_n(fill.to_ne_bytes(), INPUT_BYTES / 4).flatten().collect()
    }

    /// Outputs of the host path for the same input, to compare against.
    fn host_outputs(instance: &InferInstance, fill: f32) -> (Vec<u8>, Vec<u8>) {
        let input = Tensor { name: "input".into(), shape: INPUT_SHAPE.to_vec(), dtype: Dtype::F32, data: filled(fill) };
        let outputs = instance.get_results(instance.infer(&[input]).unwrap()).unwrap();
        let take = |name: &str| outputs.iter().find(|t| t.name == name).unwrap().data.clone();
        (take("scores"), take("boxes"))
    }

    fn assert_close(got: &[u8], want: &[u8], context: &str) {
        assert_eq!(got.len(), want.len(), "{context}");
        let max_diff = got
            .chunks_exact(4)
            .zip(want.chunks_exact(4))
            .map(|(a, b)| (f32::from_ne_bytes(a.try_into().unwrap()) - f32::from_ne_bytes(b.try_into().unwrap())).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "{context}: max diff {max_diff}");
    }

    struct Io<'e> {
        input: DeviceBuffer<'e>,
        scores: DeviceBuffer<'e>,
        boxes: DeviceBuffer<'e>,
    }

    fn alloc_io<'e>(instance: &InferInstance<'e>, kind: MemoryKind, fill: f32) -> Io<'e> {
        let mut input = instance.alloc_buffer(kind, INPUT_BYTES).unwrap();
        input.upload(0, &filled(fill)).unwrap();
        Io {
            input,
            scores: instance.alloc_buffer(kind, SCORES_BYTES).unwrap(),
            boxes: instance.alloc_buffer(kind, BOXES_BYTES).unwrap(),
        }
    }

    fn bindings<'b>(io: &'b Io<'_>) -> (Vec<BufferTensor<'b>>, Vec<BufferTensor<'b>>) {
        (
            vec![BufferTensor::new("input", Dtype::F32, INPUT_SHAPE.to_vec(), &io.input)],
            vec![
                BufferTensor::new("scores", Dtype::F32, vec![1, 17640, 2], &io.scores),
                BufferTensor::new("boxes", Dtype::F32, vec![1, 17640, 4], &io.boxes),
            ],
        )
    }

    /// Declares one hardware test per setup, each calling `$check(setup)`.
    macro_rules! on_every_backend {
        ($check:ident: $($name:ident => $setup:expr),+ $(,)?) => {
            $(hardware_test! {
                fn $name() {
                    $check($setup);
                }
            })+
        };
    }

    // --- Checks shared by every backend ---------------------------------

    fn round_trip(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        for kind in [MemoryKind::Host, setup.kind] {
            let mut buffer = instance.alloc_buffer(kind, 64).unwrap();
            let info = *buffer.info();
            assert_eq!((info.kind, info.bytes, info.imported), (kind, 64, false));
            if kind == MemoryKind::Host {
                assert_eq!(info.device, -1);
            }

            let data: Vec<u8> = (0..64).collect();
            buffer.upload(0, &data).unwrap();
            assert_eq!(buffer.to_vec().unwrap(), data);
            let mut middle = [0u8; 8];
            buffer.download(10, &mut middle).unwrap();
            assert_eq!(middle, [10, 11, 12, 13, 14, 15, 16, 17]);
            buffer.upload(60, &[1, 2, 3, 4]).unwrap();
            assert_eq!(&buffer.to_vec().unwrap()[60..], &[1, 2, 3, 4]);

            assert!(buffer.upload(60, &[0; 8]).is_err(), "writing past the end must fail");
            assert!(buffer.download(0, &mut [0; 65]).is_err(), "reading past the end must fail");
        }
        assert!(instance.alloc_buffer(setup.kind, 0).is_err());
        assert!(instance.alloc_buffer(MemoryKind::Vulkan, 16).is_err());
    }

    fn resolves_output_shapes(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let input = instance.input_info(0).unwrap().with_shape(INPUT_SHAPE.to_vec());
        let mut outputs = instance.resolve_output_shapes(&[input]).unwrap();
        outputs.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(outputs[0].name, "boxes");
        assert_eq!(outputs[0].shape, vec![1, 17640, 4]);
        assert_eq!(outputs[1].name, "scores");
        assert_eq!(outputs[1].shape, vec![1, 17640, 2]);
        assert!(outputs.iter().all(|o| o.dtype == Dtype::F32));
    }

    fn matches_host_inference(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let (want_scores, want_boxes) = host_outputs(&instance, 0.5);
        for kind in [setup.kind, MemoryKind::Host] {
            let io = alloc_io(&instance, kind, 0.5);
            let (inputs, outputs) = bindings(&io);
            instance.infer_buffers(&inputs, &outputs).unwrap();
            assert_close(&io.scores.to_vec().unwrap(), &want_scores, &format!("{kind:?} scores"));
            assert_close(&io.boxes.to_vec().unwrap(), &want_boxes, &format!("{kind:?} boxes"));
        }
        // A host request after buffer requests must not write into the buffers.
        let (scores, _) = host_outputs(&instance, 0.25);
        assert_close(&scores, &host_outputs(&instance, 0.25).0, "host request after buffers");
    }

    fn keeps_dropped_buffers_alive(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let (want_scores, _) = host_outputs(&instance, 0.25);
        let io = alloc_io(&instance, setup.kind, 0.25);
        let (inputs, outputs) = bindings(&io);
        let first = instance.infer_buffers_async(&inputs, &outputs).unwrap();

        // A second request whose buffers are all dropped before it is waited on.
        let other = alloc_io(&instance, setup.kind, 0.25);
        let (inputs2, outputs2) = bindings(&other);
        let second = instance.infer_buffers_async(&inputs2, &outputs2).unwrap();
        drop((inputs2, outputs2));
        drop(other);

        instance.wait(second).unwrap();
        // download waits for the writer itself, before the id is released.
        assert_close(&io.scores.to_vec().unwrap(), &want_scores, "scores");
        instance.wait(first).unwrap();
        assert!(instance.wait(first).is_err(), "an id is released only once");
    }

    fn get_results_reads_buffers_back(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let (want_scores, want_boxes) = host_outputs(&instance, 0.75);
        let io = alloc_io(&instance, setup.kind, 0.75);
        let (inputs, outputs) = bindings(&io);
        let id = instance.infer_buffers_async(&inputs, &outputs).unwrap();
        let results = instance.get_results(id).unwrap();
        let take = |name: &str| results.iter().find(|t| t.name == name).unwrap().data.clone();
        assert_close(&take("scores"), &want_scores, "scores");
        assert_close(&take("boxes"), &want_boxes, "boxes");
    }

    fn chained_requests_see_earlier_outputs(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        // Request 2 reads what copy 1 writes, both queued without waiting.
        let (want_scores, _) = host_outputs(&instance, 0.5);
        let mut staging = instance.alloc_buffer(MemoryKind::Host, INPUT_BYTES).unwrap();
        staging.upload(0, &filled(0.5)).unwrap();
        let io = alloc_io(&instance, setup.kind, 0.0);
        let copy = instance.copy_buffer_async(&io.input, 0, &staging, 0, INPUT_BYTES).unwrap();
        let (inputs, outputs) = bindings(&io);
        let infer = instance.infer_buffers_async(&inputs, &outputs).unwrap();
        instance.wait(infer).unwrap();
        instance.wait(copy).unwrap();
        assert_close(&io.scores.to_vec().unwrap(), &want_scores, "scores");
    }

    fn copies_between_kinds(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let mut host = instance.alloc_buffer(MemoryKind::Host, 32).unwrap();
        let device = instance.alloc_buffer(setup.kind, 32).unwrap();
        let back = instance.alloc_buffer(MemoryKind::Host, 32).unwrap();
        let data: Vec<u8> = (100..132).collect();
        host.upload(0, &data).unwrap();

        assert!(device.is_peer_copy_from(&host).unwrap());
        instance.copy_buffer(&device, 0, &host, 0, 32).unwrap();
        let id = instance.copy_buffer_async(&back, 8, &device, 0, 24).unwrap();
        instance.wait(id).unwrap();
        assert_eq!(&back.to_vec().unwrap()[8..], &data[..24]);
        assert!(instance.copy_buffer(&device, 16, &host, 0, 32).is_err(), "out of range");
    }

    fn checks_owners(setup: Setup) {
        let Some(engine) = setup.engine() else { return };
        let Some(instance) = setup.instance(&engine) else { return };
        let other = engine.create_infer_instance(&sample_model(), setup.config).unwrap();
        let src = instance.alloc_buffer(setup.kind, 16).unwrap();
        let dst = instance.alloc_buffer(setup.kind, 16).unwrap();
        let id = instance.copy_buffer_async(&dst, 0, &src, 0, 16).unwrap();
        assert!(other.wait(id).is_err(), "an id belongs to the instance that returned it");
        instance.wait(id).unwrap();
        // Buffers belong to the bridge, so another instance of it may use them.
        if setup.kind != MemoryKind::OpenCL {
            other.copy_buffer(&dst, 0, &src, 0, 16).unwrap();
        }

        // A second load of the same DLL is a different Bridge.
        let Some(foreign_engine) = setup.engine() else { return };
        let Some(foreign) = setup.instance(&foreign_engine) else { return };
        assert!(foreign.copy_buffer(&dst, 0, &src, 0, 16).is_err());
    }

    on_every_backend!(round_trip:
        tensorrt_round_trip => TENSORRT,
        openvino_cpu_round_trip => OPENVINO_CPU,
        openvino_gpu_round_trip => OPENVINO_GPU,
    );
    on_every_backend!(resolves_output_shapes:
        tensorrt_resolves_output_shapes => TENSORRT,
        openvino_cpu_resolves_output_shapes => OPENVINO_CPU,
        openvino_gpu_resolves_output_shapes => OPENVINO_GPU,
    );
    on_every_backend!(matches_host_inference:
        tensorrt_matches_host_inference => TENSORRT,
        openvino_cpu_matches_host_inference => OPENVINO_CPU,
        openvino_gpu_matches_host_inference => OPENVINO_GPU,
    );
    on_every_backend!(keeps_dropped_buffers_alive:
        tensorrt_keeps_dropped_buffers_alive => TENSORRT,
        openvino_cpu_keeps_dropped_buffers_alive => OPENVINO_CPU,
        openvino_gpu_keeps_dropped_buffers_alive => OPENVINO_GPU,
    );
    on_every_backend!(get_results_reads_buffers_back:
        tensorrt_get_results_reads_buffers_back => TENSORRT,
        openvino_cpu_get_results_reads_buffers_back => OPENVINO_CPU,
        openvino_gpu_get_results_reads_buffers_back => OPENVINO_GPU,
    );
    on_every_backend!(chained_requests_see_earlier_outputs:
        tensorrt_chained_requests_see_earlier_outputs => TENSORRT,
        openvino_cpu_chained_requests_see_earlier_outputs => OPENVINO_CPU,
        openvino_gpu_chained_requests_see_earlier_outputs => OPENVINO_GPU,
    );
    on_every_backend!(copies_between_kinds:
        tensorrt_copies_between_kinds => TENSORRT,
        openvino_cpu_copies_between_kinds => OPENVINO_CPU,
        openvino_gpu_copies_between_kinds => OPENVINO_GPU,
    );
    on_every_backend!(checks_owners:
        tensorrt_checks_owners => TENSORRT,
        openvino_cpu_checks_owners => OPENVINO_CPU,
        openvino_gpu_checks_owners => OPENVINO_GPU,
    );

    // --- Backend-specific checks ----------------------------------------

    hardware_test! {
        fn memory_caps_per_backend() {
            let all = |kinds: &[MemoryKind]| kinds.iter().fold(0, |mask, kind| mask | kind.bit());
            TENSORRT.with_instance(|instance| {
                assert!(instance.supports_buffers());
                let caps = instance.memory_caps().unwrap();
                assert_eq!(caps, MemoryCaps { alloc: all(&[MemoryKind::Host, MemoryKind::Cuda]), import: all(&[MemoryKind::Cuda]) });
            });
            OPENVINO_CPU.with_instance(|instance| {
                assert!(instance.supports_buffers());
                let caps = instance.memory_caps().unwrap();
                assert_eq!(caps, MemoryCaps { alloc: all(&[MemoryKind::Host]), import: all(&[MemoryKind::Host]) });
                assert!(instance.alloc_buffer(MemoryKind::OpenCL, 16).is_err(), "no OpenCL on the CPU");
            });
            OPENVINO_GPU.with_instance(|instance| {
                let both = all(&[MemoryKind::Host, MemoryKind::OpenCL]);
                assert_eq!(instance.memory_caps().unwrap(), MemoryCaps { alloc: both, import: both });
            });
        }
    }

    hardware_test! {
        fn tensorrt_imported_cuda_memory_aliases_its_owner() {
            let Some(engine) = TENSORRT.engine() else { return };
            let Some(instance) = TENSORRT.instance(&engine) else { return };
            let mut owner = instance.alloc_buffer(MemoryKind::Cuda, 16).unwrap();
            let ptr = owner.cuda_ptr().unwrap();
            // SAFETY: `owner` keeps the memory alive past `alias`, and no request uses it.
            let alias = unsafe { instance.import_cuda_buffer(ptr, 0, 16) }.unwrap();
            assert!(alias.info().imported);
            assert_eq!(alias.cuda_ptr().unwrap(), ptr);
            owner.upload(0, &[9; 16]).unwrap();
            assert_eq!(alias.to_vec().unwrap(), vec![9; 16]);
            drop(alias); // must not free owner's memory
            assert_eq!(owner.to_vec().unwrap(), vec![9; 16]);

            assert!(unsafe { instance.import_cuda_buffer(ptr::null_mut(), 0, 16) }.is_err());
            assert!(unsafe { instance.import_cuda_buffer(ptr, 1, 16) }.is_err(), "wrong device");
        }
    }

    hardware_test! {
        fn tensorrt_instance_on_a_cuda_context_runs_buffers() {
            let Some(engine) = TENSORRT.engine() else { return };
            // SAFETY: a null stream lets the runner use its own streams.
            let instance = unsafe { engine.create_infer_instance_on_cuda(&sample_model(), None, 0, ptr::null_mut()) }.unwrap();
            let (want_scores, _) = host_outputs(&instance, 0.5);
            let io = alloc_io(&instance, MemoryKind::Cuda, 0.5);
            let (inputs, outputs) = bindings(&io);
            instance.infer_buffers(&inputs, &outputs).unwrap();
            assert_close(&io.scores.to_vec().unwrap(), &want_scores, "scores");

            let mismatch = unsafe {
                engine.create_infer_instance_on_cuda(&sample_model(), Some(r#"{"device_id": 1}"#), 0, ptr::null_mut())
            };
            assert!(mismatch.is_err(), "a JSON device must match the context");
        }
    }

    hardware_test! {
        fn openvino_host_buffers_bind_at_offsets() {
            let Some(engine) = OPENVINO_CPU.engine() else { return };
            let Some(instance) = OPENVINO_CPU.instance(&engine) else { return };
            let (want_scores, want_boxes) = host_outputs(&instance, 0.5);
            // Input and both outputs packed into one buffer, each at an offset.
            let total = 64 + INPUT_BYTES + SCORES_BYTES + BOXES_BYTES;
            let mut packed = instance.alloc_buffer(MemoryKind::Host, total).unwrap();
            packed.upload(64, &filled(0.5)).unwrap();
            let scores_at = 64 + INPUT_BYTES;
            let boxes_at = scores_at + SCORES_BYTES;
            instance
                .infer_buffers(
                    &[BufferTensor::new("input", Dtype::F32, INPUT_SHAPE.to_vec(), &packed).at_offset(64)],
                    &[
                        BufferTensor::new("scores", Dtype::F32, vec![1, 17640, 2], &packed).at_offset(scores_at),
                        BufferTensor::new("boxes", Dtype::F32, vec![1, 17640, 4], &packed).at_offset(boxes_at),
                    ],
                )
                .unwrap();
            let all = packed.to_vec().unwrap();
            assert_close(&all[scores_at..boxes_at], &want_scores, "scores");
            assert_close(&all[boxes_at..], &want_boxes, "boxes");
        }
    }

    hardware_test! {
        fn openvino_imported_host_memory_is_used_in_place() {
            let Some(engine) = OPENVINO_CPU.engine() else { return };
            let Some(instance) = OPENVINO_CPU.instance(&engine) else { return };
            let (want_scores, _) = host_outputs(&instance, 0.5);
            let mut input = filled(0.5);
            let mut scores = vec![0u8; SCORES_BYTES];
            let mut boxes = vec![0u8; BOXES_BYTES];
            {
                // SAFETY: the vectors outlive the buffers, and infer_buffers waits.
                let (i, s, b) = unsafe {
                    (
                        instance.import_host_buffer(input.as_mut_ptr().cast(), INPUT_BYTES).unwrap(),
                        instance.import_host_buffer(scores.as_mut_ptr().cast(), SCORES_BYTES).unwrap(),
                        instance.import_host_buffer(boxes.as_mut_ptr().cast(), BOXES_BYTES).unwrap(),
                    )
                };
                assert!(i.info().imported);
                let io = Io { input: i, scores: s, boxes: b };
                let (inputs, outputs) = bindings(&io);
                instance.infer_buffers(&inputs, &outputs).unwrap();
            }
            // The outputs landed straight in the caller's vector.
            assert_close(&scores, &want_scores, "scores");
            assert!(unsafe { instance.import_host_buffer(ptr::null_mut(), 16) }.is_err());
        }
    }

    hardware_test! {
        fn openvino_gpu_opencl_buffers_need_offset_zero() {
            let Some(engine) = OPENVINO_GPU.engine() else { return };
            let Some(instance) = OPENVINO_GPU.instance(&engine) else { return };
            let input = instance.alloc_buffer(MemoryKind::OpenCL, INPUT_BYTES + 64).unwrap();
            let io = alloc_io(&instance, MemoryKind::OpenCL, 0.5);
            let err = instance
                .infer_buffers(
                    &[BufferTensor::new("input", Dtype::F32, INPUT_SHAPE.to_vec(), &input).at_offset(64)],
                    &bindings(&io).1,
                )
                .unwrap_err();
            assert!(err.to_string().contains("offset 0"), "{err}");
        }
    }

    hardware_test! {
        fn openvino_gpu_shares_opencl_memory_and_context() {
            let Some(engine) = OPENVINO_GPU.engine() else { return };
            let Some(instance) = OPENVINO_GPU.instance(&engine) else { return };
            let (want_scores, _) = host_outputs(&instance, 0.5);
            let mut owner = instance.alloc_buffer(MemoryKind::OpenCL, 16).unwrap();
            let (cl_mem, cl_context) = owner.opencl_handle().unwrap();

            // Importing the same cl_mem aliases it, and dropping the alias keeps it.
            // SAFETY: `owner` keeps the cl_mem alive past `alias`.
            let alias = unsafe { instance.import_opencl_buffer(cl_mem, cl_context, 16) }.unwrap();
            assert!(alias.info().imported);
            owner.upload(0, &[7; 16]).unwrap();
            assert_eq!(alias.to_vec().unwrap(), vec![7; 16]);
            drop(alias);
            assert_eq!(owner.to_vec().unwrap(), vec![7; 16]);
            assert!(unsafe { instance.import_opencl_buffer(cl_mem, ptr::null_mut(), 16) }.is_err(), "wrong cl_context");

            // A runner on the same cl_context runs on this instance's buffers.
            // SAFETY: `instance` keeps the plugin's cl_context alive throughout.
            let shared = unsafe { engine.create_infer_instance_on_opencl(&sample_model(), None, cl_context, ptr::null_mut()) }.unwrap();
            let io = alloc_io(&instance, MemoryKind::OpenCL, 0.5);
            let (inputs, outputs) = bindings(&io);
            shared.infer_buffers(&inputs, &outputs).unwrap();
            assert_close(&io.scores.to_vec().unwrap(), &want_scores, "scores");

            let cpu = unsafe {
                engine.create_infer_instance_on_opencl(&sample_model(), Some(r#"{"device": "CPU"}"#), cl_context, ptr::null_mut())
            };
            assert!(cpu.is_err(), "an OpenCL context needs a GPU device");
        }
    }
}
