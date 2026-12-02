//! Engine handling shared by all backends.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::ffi::{CStr, CString, c_int, c_longlong};
use std::hash::Hash;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::ptr;

use crate::dll::take_error;
use crate::error::{DataResult, EngineError, EngineResult, InferError, InferResult};
use crate::ffi::{
    RSInferDataType, RSInferError, RSInferExternalContext, RSInferLLArray, RSInferMemoryKind_RSInferMemory_Cuda,
    RSInferMemoryKind_RSInferMemory_OpenCL,
    RSInferTensor, RSInferTensorArray, RSInferUCharArray, RSInferenceRunner,
};
use crate::Bridge;
use crate::types::*;
use std::os::raw::c_char;

/// Inference backend an [`Engine`] talks to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineType {
    TensorRT,
    OpenVINO,
    ONNX,
}

impl EngineType {
    /// Whether the C++ bridge for this backend exists in this repository.
    ///
    /// Backends without a bridge are rejected with
    /// [`InferError::UnsupportedBackend`] instead of a misleading "file not
    /// found" when the loader looks for a library that was never built.
    ///
    /// The OpenVINO bridge is only built when CMake finds OpenVINO, so on a
    /// machine without it [`Engine::load`] still reports
    /// [`EngineError::BridgeLoad`] for that backend.
    pub const fn is_implemented(self) -> bool {
        matches!(self, EngineType::TensorRT | EngineType::OpenVINO)
    }

    /// CMake target name of the C++ bridge that implements this backend.
    ///
    /// [`Bridge::load_backend`] turns this into `infertensorrt.dll`,
    /// `libinfertensorrt.so`, `libinfertensorrt.dylib`, ... for the
    /// platform the crate was built for.
    const fn bridge_name(self) -> &'static str {
        match self {
            EngineType::TensorRT => "infertensorrt",
            EngineType::OpenVINO => "inferopenvino",
            EngineType::ONNX => "inferonnx",
        }
    }
}

impl std::fmt::Display for EngineType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EngineType::TensorRT => "TensorRT",
            EngineType::OpenVINO => "OpenVINO",
            EngineType::ONNX => "ONNX Runtime",
        })
    }
}

/// A loaded engine and its native backend bridge.
///
/// Every [`InferInstance`] and [`DeviceBuffer`](crate::DeviceBuffer) borrows the
/// engine that made it, so the compiler guarantees the bridge library stays
/// loaded while any of them is alive. To share an instance between threads,
/// borrow it in [`std::thread::scope`]:
///
/// ```no_run
/// # use rsinference::{Engine, EngineType};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let engine = Engine::load(EngineType::TensorRT)?;
/// let instance = engine.create_infer_instance(&"model.onnx".into(), None)?;
/// # let inputs: Vec<rsinference::types::Tensor> = Vec::new();
/// std::thread::scope(|s| {
///     for _ in 0..4 {
///         s.spawn(|| -> rsinference::InferResult<_> {
///             let id = instance.infer(&inputs)?;
///             instance.get_results(id)
///         });
///     }
/// });
/// # Ok(()) }
/// ```
///
/// An instance cannot outlive its engine:
///
/// ```compile_fail,E0597
/// # use rsinference::{Engine, EngineType, InferInstance};
/// let instance: InferInstance<'_> = {
///     let engine = Engine::load(EngineType::TensorRT).unwrap();
///     engine.create_infer_instance(&"model.onnx".into(), None).unwrap()
/// };
/// ```
///
/// nor be moved into a `'static` thread:
///
/// ```compile_fail,E0597
/// # use rsinference::{Engine, EngineType};
/// let engine = Engine::load(EngineType::TensorRT).unwrap();
/// let instance = engine.create_infer_instance(&"model.onnx".into(), None).unwrap();
/// std::thread::spawn(move || drop(instance));
/// ```
#[derive(Debug)]
pub struct Engine {
    engine_type: EngineType,
    bridge: Bridge,
}

// Instances and buffers share `&Bridge` across threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Bridge>();
};

/// A model loaded on a backend, borrowed from the [`Engine`] that created it.
#[derive(Debug)]
pub struct InferInstance<'e> {
    runner: *mut RSInferenceRunner,
    /// Process-unique number of this instance, which its `RequestId`s carry.
    /// Unlike the runner's address, it is never reused by a later instance.
    serial: u64,
    bridge: &'e Bridge,
    model_path: PathBuf,
    engine_type: EngineType,
    inputs: OnceLock<Vec<TensorInfo>>,
    outputs: OnceLock<Vec<TensorInfo>>,
}

/// Identifies one [`infer`](InferInstance::infer) or
/// [`infer_async`](InferInstance::infer_async) call, so that
/// [`get_results`](InferInstance::get_results) returns that call's outputs and
/// no other's.
///
/// An id belongs to the instance that returned it: passing it to another
/// instance is an error, not someone else's results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId {
    id: u64,
    /// Serial of the issuing instance, so an id is rejected by every other
    /// instance, including one created later at the same runner address.
    instance: u64,
}

impl RequestId {
    /// The bridge's number for this request. Unique per instance and never 0.
    pub fn as_u64(self) -> u64 {
        self.id
    }
}

impl std::fmt::Display for RequestId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "request {}", self.id)
    }
}

// Identity is the runner pointer only. Deriving would require Bridge: PartialEq/Eq.
impl PartialEq for InferInstance<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.runner == other.runner
    }
}
impl Eq for InferInstance<'_> {}

impl Hash for InferInstance<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (self.runner as usize).hash(state);
    }
}

impl Drop for InferInstance<'_> {
    fn drop(&mut self) {
        if !self.runner.is_null() {
            // `bridge` borrows the Engine, so the library is still loaded and
            // `runner_destroy` is still callable.
            unsafe { (self.bridge.runner_destroy)(self.runner) };
            self.runner = ptr::null_mut();
        }
    }
}

// SAFETY: `InferInstance` only stops being auto `Send + Sync` because of the
// raw `runner` pointer. That is sound to share and move across threads because:
// - The bridge ABI (`rsinference.h`) requires every `rs_inference_runner_*`
//   function to be thread-safe and callable concurrently on one runner, and
//   no runner is tied to the thread that created it.
// - `runner` is owned by this instance alone: it is never handed out, and it is
//   destroyed exactly once, in `Drop`, which takes `&mut self`, so no other call
//   can be in flight at that point.
// - `bridge` borrows the Engine, so the DLL stays loaded while the instance
//   lives, on whichever thread it is used.
// - All other Rust-side state is `Sync` (`OnceLock`, `PathBuf`, and `&Bridge`
//   since `Bridge: Sync`, asserted above).
//
// Results are looked up by the `RequestId` each infer call returns, so threads
// sharing an instance each get the outputs of their own requests.
unsafe impl Send for InferInstance<'_> {}
unsafe impl Sync for InferInstance<'_> {}

/// C views of caller-owned input tensors, valid for one infer call.
///
/// The bridge ABI lets the bridge only read `input_tensors` while the call runs:
/// it must not free, keep or modify them. So instead of copying every input into
/// arrays allocated by the bridge, these structs point straight into the
/// caller's [`Tensor`] buffers. The pointers are `*mut` only because the C
/// structs declare them that way.
///
/// Only the names are copied, into small NUL-terminated buffers, because the
/// bridge contract has always handed bridges NUL-terminated names.
///
/// Each `Vec` is filled once and never grows afterwards, so the pointers into
/// their heap buffers stay valid when the struct is moved.
pub(crate) struct BorrowedInputs<'t> {
    _names: Vec<Vec<u8>>,
    _shapes: Vec<RSInferLLArray>,
    _data: Vec<RSInferUCharArray>,
    _tensors: Vec<RSInferTensor>,
    _tensor_ptrs: Vec<*mut RSInferTensor>,
    array: RSInferTensorArray,
    _inputs: PhantomData<&'t [Tensor]>,
}

impl<'t> BorrowedInputs<'t> {
    pub(crate) fn new(inputs: &'t [Tensor]) -> Self {
        let names: Vec<Vec<u8>> = inputs
            .iter()
            .map(|t| {
                let mut name = Vec::with_capacity(t.name.len() + 1);
                name.extend_from_slice(t.name.as_bytes());
                name.push(0);
                name
            })
            .collect();
        let mut shapes: Vec<RSInferLLArray> = inputs
            .iter()
            .map(|t| RSInferLLArray { data: t.shape.as_ptr().cast::<c_longlong>().cast_mut(), length: t.shape.len() })
            .collect();
        let mut data: Vec<RSInferUCharArray> = inputs
            .iter()
            .map(|t| RSInferUCharArray { data: t.data.as_ptr().cast_mut(), length: t.data.len() })
            .collect();
        let mut tensors: Vec<RSInferTensor> = inputs
            .iter()
            .zip(names.iter())
            .zip(shapes.iter_mut())
            .zip(data.iter_mut())
            .map(|(((t, name), shape), data)| RSInferTensor {
                name: name.as_ptr().cast::<c_char>().cast_mut(),
                name_length: t.name.len(),
                dtype: t.dtype as RSInferDataType,
                data: ptr::from_mut(data),
                shape: ptr::from_mut(shape),
            })
            .collect();
        let mut tensor_ptrs: Vec<*mut RSInferTensor> = tensors.iter_mut().map(ptr::from_mut).collect();
        let array = RSInferTensorArray { tensors: tensor_ptrs.as_mut_ptr(), length: tensor_ptrs.len() };
        BorrowedInputs {
            _names: names,
            _shapes: shapes,
            _data: data,
            _tensors: tensors,
            _tensor_ptrs: tensor_ptrs,
            array,
            _inputs: PhantomData,
        }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut RSInferTensorArray {
        ptr::from_mut(&mut self.array)
    }
}

impl<'e> InferInstance<'e> {
    /// Name, shape and data type of every model input, in model order.
    /// Dynamic dimensions are `-1`; an empty shape means even the rank is unknown.
    pub fn inputs_info(&self) -> InferResult<Vec<TensorInfo>> {
        self.cached_inputs().map(<[TensorInfo]>::to_vec)
    }

    /// Name, shape and data type of every model output, in model order.
    /// Dynamic dimensions are `-1`; an empty shape means even the rank is unknown.
    pub fn outputs_info(&self) -> InferResult<Vec<TensorInfo>> {
        self.cached_outputs().map(<[TensorInfo]>::to_vec)
    }

    fn cached_inputs(&self) -> InferResult<&[TensorInfo]> {
        self.cached(&self.inputs, self.bridge.runner_get_input_tensors_info, "runner_get_input_tensors_info")
    }

    fn cached_outputs(&self) -> InferResult<&[TensorInfo]> {
        self.cached(&self.outputs, self.bridge.runner_get_output_tensors_info, "runner_get_output_tensors_info")
    }

    /// Returns `cell`'s list, fetching it through `fetch` the first time.
    /// A failed fetch is not cached, so a later call retries.
    fn cached<'s>(
        &self,
        cell: &'s OnceLock<Vec<TensorInfo>>,
        fetch: crate::dll::FnRunnerGetTensorsInfo,
        call: &str,
    ) -> InferResult<&'s [TensorInfo]> {
        if let Some(infos) = cell.get() {
            return Ok(infos);
        }
        let mut err = RSInferError::default();
        let ptr = unsafe { fetch(self.runner, &mut err) };
        let infos = self
            .take_tensor_array(ptr, &mut err, call)?
            .into_iter()
            .map(TensorInfo::from)
            .collect();
        Ok(cell.get_or_init(|| infos))
    }

    /// The runner's effective configuration as a JSON string. It uses the same
    /// keys as the `json_config` passed to [`Engine::create_infer_instance`], so
    /// it can be passed back to create an equivalent instance.
    pub fn json_config(&self) -> InferResult<String> {
        let mut err = RSInferError::default();
        let ptr = unsafe { (self.bridge.runner_get_json_config)(self.runner, &mut err) };
        if ptr.is_null() {
            return Err(take_error(&mut err, self.bridge).unwrap_or(InferError::Backend {
                message: "runner_get_json_config returned null".to_string(),
            }));
        }
        let config = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        // The bridge allocated this; free it with the bridge's C runtime.
        unsafe { (self.bridge.string_free)(ptr) };
        if let Some(error) = take_error(&mut err, self.bridge) {
            return Err(error);
        }
        Ok(config)
    }

    /// Info of the input at `order`.
    pub fn input_info(&self, order: u32) -> InferResult<TensorInfo> {
        nth_info(self.cached_inputs()?, order, "input").cloned()
    }

    /// Info of the output at `order`.
    pub fn output_info(&self, order: u32) -> InferResult<TensorInfo> {
        nth_info(self.cached_outputs()?, order, "output").cloned()
    }

    /// Name of the input tensor, as expected by the engine.
    pub fn input_name(&self, order: u32) -> InferResult<String> {
        Ok(self.input_info(order)?.name)
    }

    /// Name of the output tensor, as expected by the engine.
    pub fn output_name(&self, order: u32) -> InferResult<String> {
        Ok(self.output_info(order)?.name)
    }

    /// Data type of the input or output tensor called `name`.
    pub fn tensor_dtype(&self, name: &str) -> InferResult<Dtype> {
        self.cached_inputs()?
            .iter()
            .chain(self.cached_outputs()?)
            .find(|info| info.name == name)
            .map(|info| info.dtype)
            .ok_or_else(|| InferError::Backend { message: format!("no tensor named {name:?}") })
    }

    /// Converts a bridge-allocated tensor array to Rust and frees it. Handles the
    /// null-on-error and error-alongside-result cases of every array-returning call.
    pub(crate) fn take_tensor_array(
        &self,
        ptr: *mut RSInferTensorArray,
        err: &mut RSInferError,
        call: &str,
    ) -> InferResult<Vec<Tensor>> {
        let bridge = self.bridge;
        if ptr.is_null() {
            return Err(take_error(err, bridge).unwrap_or(InferError::Backend {
                message: format!("{call} returned null"),
            }));
        }
        if let Some(error) = take_error(err, bridge) {
            unsafe { (bridge.tensorarray_destroy)(ptr) };
            return Err(error);
        }

        let tensors = unsafe { tensors_from_array(&*ptr, call) };

        // Release the array even if a tensor fails conversion.
        unsafe { (bridge.tensorarray_destroy)(ptr) };
        tensors.map_err(InferError::from)
    }

    /// Runs inference and waits for it. Returns the id that
    /// [`get_results`](Self::get_results) takes to return the outputs.
    ///
    /// The bridge reads the input data in place for the duration of the call;
    /// nothing is copied on the Rust side.
    pub fn infer(&self, inputs: &[Tensor]) -> InferResult<RequestId> {
        let infer = self.bridge.runner_infer;
        self.call_infer(inputs, "runner_infer", |array, id, err| unsafe { infer(self.runner, array, id, err) })
    }

    /// Queues inference and returns once the bridge has taken a copy of the
    /// inputs. Returns the id that [`get_results`](Self::get_results) takes to
    /// wait for and return the outputs.
    pub fn infer_async(&self, inputs: &[Tensor]) -> InferResult<RequestId> {
        let infer_async = self.bridge.runner_infer_async;
        self.call_infer(inputs, "runner_infer_async", |array, id, err| unsafe {
            infer_async(self.runner, array, id, err)
        })
    }

    fn call_infer(
        &self,
        inputs: &[Tensor],
        name: &str,
        call: impl FnOnce(*mut RSInferTensorArray, *mut u64, *mut RSInferError) -> c_int,
    ) -> InferResult<RequestId> {
        let mut borrowed = BorrowedInputs::new(inputs);
        let mut err = RSInferError::default();
        let mut id = 0u64;
        let ret = call(borrowed.as_mut_ptr(), &mut id, &mut err);
        if ret != 0 || err.code != 0 || !err.message.is_null() {
            return Err(take_error(&mut err, self.bridge).unwrap_or(InferError::Backend {
                message: format!("{name} returned an error"),
            }));
        }
        self.request_id(id, name)
    }

    /// Wraps an id the bridge just returned. A successful call never returns 0.
    pub(crate) fn request_id(&self, id: u64, call: &str) -> InferResult<RequestId> {
        if id == 0 {
            return Err(InferError::Backend { message: format!("{call} succeeded but returned no request id") });
        }
        Ok(RequestId { id, instance: self.serial })
    }

    /// Rejects an id that another instance returned.
    pub(crate) fn check_request_id(&self, id: RequestId) -> InferResult<()> {
        if id.instance != self.serial {
            return Err(InferError::Backend { message: format!("{id} was returned by a different InferInstance") });
        }
        Ok(())
    }

    pub(crate) fn runner(&self) -> *mut RSInferenceRunner {
        self.runner
    }

    /// The engine's bridge, for as long as the engine is borrowed (not just `self`).
    pub(crate) fn bridge(&self) -> &'e Bridge {
        self.bridge
    }

    /// Outputs of the [`infer`](Self::infer) or
    /// [`infer_async`](Self::infer_async) call that returned `id`, waiting for
    /// it to finish if needed.
    ///
    /// Results can be fetched in any order and from any thread: each id only
    /// ever returns its own request's outputs, even when several threads share
    /// this instance or the backend runs requests at once (TensorRT
    /// `n_contexts`, OpenVINO `num_infer_requests`). A request that failed
    /// while running asynchronously is reported here, as the error for its id.
    ///
    /// Each request's results are returned once. Returns an error for an id
    /// whose results were already fetched, or that another instance returned.
    /// Results that are never fetched stay in memory until the instance is
    /// dropped.
    pub fn get_results(&self, id: RequestId) -> InferResult<Vec<Tensor>> {
        self.check_request_id(id)?;
        let mut err = RSInferError::default();
        let ptr = unsafe { (self.bridge.runner_get_results)(self.runner, id.id, &mut err) };
        self.take_tensor_array(ptr, &mut err, "runner_get_results")
    }

    /// Input shape of the engine, in row-major order. Dynamic dimensions are `-1`.
    pub fn input_shape(&self, order: u32) -> InferResult<Shape> {
        Ok(self.input_info(order)?.shape)
    }

    /// Output shape of the engine, in row-major order. Dynamic dimensions are `-1`.
    pub fn output_shape(&self, order: u32) -> InferResult<Shape> {
        Ok(self.output_info(order)?.shape)
    }

    /// Path of the model file.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Backend that runs the model.
    pub fn engine_type(&self) -> EngineType {
        self.engine_type
    }

}

/// Copies every tensor out of a bridge-owned array. A zero-length array may have
/// a NULL tensor list; a non-zero length with a NULL list is malformed.
unsafe fn tensors_from_array(array: &RSInferTensorArray, call: &str) -> DataResult<Vec<Tensor>> {
    if array.length > 0 && array.tensors.is_null() {
        return Err(crate::error::DataError::InvalidStructure {
            datatype: "tensor array".to_string(),
            message: format!("{call} returned {} tensors but a null tensor list", array.length),
        });
    }
    array
        .as_slice()
        .iter()
        .map(|t| Tensor::from_rs_infer_tensor_ptr(t))
        .collect()
}

fn nth_info<'i>(infos: &'i [TensorInfo], order: u32, kind: &str) -> InferResult<&'i TensorInfo> {
    let count = infos.len();
    infos.get(order as usize).ok_or_else(|| InferError::Backend {
        message: format!("{kind} index {order} is out of range; the model has {count} {kind}(s)"),
    })
}

impl Engine {
    /// Load a serialized engine from disk and open its backend bridge.
    pub fn load(engine_type: EngineType) -> EngineResult<Self> {
        // Report unimplemented backends as such, before blaming the filesystem.
        if !engine_type.is_implemented() {
            return Err(EngineError::UnsupportedBackend { engine_type });
        }

        let bridge = Bridge::load_backend(engine_type.bridge_name())?;

        Ok(Self { engine_type, bridge })
    }

    pub fn create_infer_instance(&self, model_path: &PathBuf, json_config: Option<&str>) -> EngineResult<InferInstance<'_>> {
        self.create(model_path, json_config, None)
    }

    /// Like [`create_infer_instance`](Self::create_infer_instance), but the
    /// runner works on CUDA `device` and orders its work after `stream`, so it
    /// shares them with your own CUDA code. Pass a null `stream` to let the
    /// runner use its own streams. A `device_id` in `json_config` must match
    /// `device`.
    ///
    /// # Safety
    /// `stream` must be null or a valid `cudaStream_t` on `device`, and must
    /// outlive the instance and every buffer it allocates.
    pub unsafe fn create_infer_instance_on_cuda(
        &self,
        model_path: &PathBuf,
        json_config: Option<&str>,
        device: i32,
        stream: *mut std::ffi::c_void,
    ) -> EngineResult<InferInstance<'_>> {
        let mut context = RSInferExternalContext {
            struct_size: size_of::<RSInferExternalContext>(),
            kind: RSInferMemoryKind_RSInferMemory_Cuda,
            ..Default::default()
        };
        context.u.cuda.device = device;
        context.u.cuda.stream = stream;
        self.create(model_path, json_config, Some(&context))
    }

    /// Like [`create_infer_instance`](Self::create_infer_instance), but the
    /// runner shares your OpenCL `cl_context` (and `cl_queue`, if not null), so
    /// [`MemoryKind::OpenCL`](crate::MemoryKind::OpenCL) buffers move between it
    /// and your own OpenCL code without copies. OpenVINO only; the device is
    /// `"GPU"` unless `json_config` names another GPU.
    ///
    /// # Safety
    /// `cl_context` must be a valid OpenCL context, `cl_queue` null or a queue
    /// in it, and both must outlive the instance and every buffer it allocates.
    pub unsafe fn create_infer_instance_on_opencl(
        &self,
        model_path: &PathBuf,
        json_config: Option<&str>,
        cl_context: *mut std::ffi::c_void,
        cl_queue: *mut std::ffi::c_void,
    ) -> EngineResult<InferInstance<'_>> {
        let mut context = RSInferExternalContext {
            struct_size: size_of::<RSInferExternalContext>(),
            kind: RSInferMemoryKind_RSInferMemory_OpenCL,
            ..Default::default()
        };
        context.u.opencl.cl_context = cl_context;
        context.u.opencl.cl_queue = cl_queue;
        self.create(model_path, json_config, Some(&context))
    }

    fn create(
        &self,
        model_path: &PathBuf,
        json_config: Option<&str>,
        context: Option<&RSInferExternalContext>,
    ) -> EngineResult<InferInstance<'_>> {
        let metadata = std::fs::metadata(&model_path).map_err(|source| EngineError::Load {
            path: model_path.display().to_string(),
            source,
        })?;

        if !metadata.is_file() {
            return Err(EngineError::Load {
                path: model_path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "path is not a regular file",
                ),
            });
        }

        let model_c = CString::new(model_path.to_string_lossy().as_bytes()).map_err(|_| {
            EngineError::Load {
                path: model_path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "path contains an interior NUL",
                ),
            }
        })?;

        let config_c = json_config
            .map(CString::new)
            .transpose()
            .map_err(|_| EngineError::Engine {
                message: "json config contains an interior NUL".to_string(),
            })?;

        let mut error = RSInferError::default();
        let config_ptr = config_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let runner = match context {
            None => unsafe { (self.bridge.runner_create)(model_c.as_ptr(), config_ptr, &mut error) },
            Some(context) => {
                let api = self.bridge.buffers.ok_or_else(|| EngineError::Engine {
                    message: format!("the {} bridge does not accept an external context", self.engine_type),
                })?;
                unsafe { (api.runner_create_ex)(model_c.as_ptr(), config_ptr, context, &mut error) }
            }
        };

        if runner.is_null() {
            let err = take_error(&mut error, &self.bridge).unwrap_or(InferError::Backend {
                message: "runner_create returned a runner and an error".to_string(),
            });

            return Err(
                EngineError::Engine { message: format!("failed to create runner for model {}: {}", model_path.display(), err) }
            )
        } 

        if error.code != 0 || !error.message.is_null() {
            let err = take_error(&mut error, &self.bridge).unwrap_or(InferError::Backend {
                message: "runner_create returned a runner and an error".to_string(),
            });
            unsafe { (self.bridge.runner_destroy)(runner) };
            return Err(EngineError::Engine { message: format!("failed to create runner for model {}: {}", model_path.display(), err) });
        }


        // Relaxed: the counter only has to hand out distinct values.
        static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);
        Ok(InferInstance {
            runner,
            serial: NEXT_SERIAL.fetch_add(1, Ordering::Relaxed),
            bridge: &self.bridge,
            engine_type: self.engine_type,
            model_path: model_path.clone(),
            inputs: OnceLock::new(),
            outputs: OnceLock::new(),
        })
    }

    /// Backend that runs the model.
    pub fn engine_type(&self) -> EngineType {
        self.engine_type
    }

    /// Unloads the bridge library. Every instance and buffer borrows the
    /// engine, so this only compiles once they are all gone:
    ///
    /// ```compile_fail,E0505
    /// # use rsinference::{Engine, EngineType};
    /// let engine = Engine::load(EngineType::TensorRT).unwrap();
    /// let instance = engine.create_infer_instance(&"model.onnx".into(), None).unwrap();
    /// engine.unload().unwrap();
    /// drop(instance);
    /// ```
    pub fn unload(self) -> EngineResult<()> {
        self.bridge.unload()
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Declares a test that needs real hardware. It is ignored (and listed as such) unless
    /// the `hardware-tests` feature is set: `cargo test --features hardware-tests`.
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

    hardware_test! {
        fn load_missing_model_reports_error() {
            let Some(engine) = tensorrt_engine() else { return };
            let err = engine.create_infer_instance(&PathBuf::from("nonexistent.engine"), None).unwrap_err();
            assert!(matches!(err, EngineError::Load { .. }));
        }
    }

    #[test]
    fn tensor_array_with_null_list_is_rejected() {
        let malformed = RSInferTensorArray { tensors: ptr::null_mut(), length: 2 };
        let err = unsafe { tensors_from_array(&malformed, "runner_get_results") }.unwrap_err();
        assert!(err.to_string().contains("2 tensors but a null tensor list"), "{err}");
    }

    #[test]
    fn empty_tensor_array_may_have_null_list() {
        let empty = RSInferTensorArray { tensors: ptr::null_mut(), length: 0 };
        assert!(unsafe { tensors_from_array(&empty, "runner_get_results") }.unwrap().is_empty());
    }

    #[test]
    fn borrowed_inputs_point_into_caller_tensors() {
        let inputs = vec![
            Tensor { name: "input".into(), shape: vec![1, 3, 2, 2], dtype: Dtype::F32, data: vec![7; 48] },
            Tensor { name: "mask".into(), shape: vec![], dtype: Dtype::U8, data: vec![] },
        ];
        let mut borrowed = BorrowedInputs::new(&inputs);
        // Moving the struct must not invalidate the pointers into its vectors.
        let mut moved = std::mem::replace(&mut borrowed, BorrowedInputs::new(&[]));
        let array = unsafe { &*moved.as_mut_ptr() };
        assert_eq!(array.length, 2);
        for (i, input) in inputs.iter().enumerate() {
            let tensor = unsafe { &**array.tensors.add(i) };
            let name = unsafe { CStr::from_ptr(tensor.name) };
            assert_eq!(name.to_bytes(), input.name.as_bytes());
            assert_eq!(tensor.name_length, input.name.len());
            assert_eq!(tensor.dtype, input.dtype as RSInferDataType);
            let (shape, data) = unsafe { (&*tensor.shape, &*tensor.data) };
            // No copies: the views alias the caller's buffers.
            assert_eq!(shape.data.cast_const().cast::<i64>(), input.shape.as_ptr());
            assert_eq!(shape.length, input.shape.len());
            assert_eq!(data.data.cast_const(), input.data.as_ptr());
            assert_eq!(data.length, input.data.len());
        }
        assert_eq!(unsafe { (*borrowed.as_mut_ptr()).length }, 0);
    }

    #[test]
    fn unimplemented_backend_is_reported() {
        let err = Engine::load(EngineType::ONNX).unwrap_err();
        assert!(matches!(err, EngineError::UnsupportedBackend { .. }));
    }

    // Needs an NVIDIA GPU to build the TensorRT engine.
    hardware_test! {
        fn load_existing_model_succeeds() {
            let engine = Engine::load(EngineType::TensorRT).unwrap();
            let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/version-RFB-640.onnx");
            let instance = engine.create_infer_instance(&model_path, None).unwrap();
            assert_eq!(instance.model_path(), &model_path);
        }
    }

    // OpenVINO runs the sample model on the CPU, so these need no GPU. See
    // models/README.md for the expected tensor names and shapes.

    const OPENVINO_CPU: Option<&str> = Some(r#"{"device": "CPU"}"#);

    /// Loads a backend's bridge. Outside CI, a missing runtime skips the test instead of
    /// failing it; in CI (where `CI` is set) it is a hard failure.
    fn load_or_skip(backend: EngineType, hint: &str) -> Option<Engine> {
        match Engine::load(backend) {
            Ok(engine) => Some(engine),
            Err(EngineError::BridgeLoad { message, .. }) if std::env::var_os("CI").is_none() => {
                eprintln!("skipping: {backend:?} bridge did not load ({message}); {hint}");
                None
            }
            Err(err) => panic!("{backend:?} bridge did not load: {err:?}"),
        }
    }

    fn tensorrt_engine() -> Option<Engine> {
        load_or_skip(
            EngineType::TensorRT,
            "put TensorRT's bin and the CUDA toolkit's bin on PATH (LD_LIBRARY_PATH on Linux)",
        )
    }

    fn openvino_engine() -> Option<Engine> {
        load_or_skip(
            EngineType::OpenVINO,
            r"put OpenVINO's runtime\bin\intel64\Release and runtime\3rdparty\tbb\bin on PATH",
        )
    }

    fn sample_model() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/version-RFB-640.onnx")
    }

    /// A zero-filled `1 x 3 x 480 x 640` float32 input for the sample model.
    fn sample_input() -> Tensor {
        Tensor {
            name: "input".to_string(),
            shape: vec![1, 3, 480, 640],
            dtype: Dtype::F32,
            data: vec![0u8; 3 * 480 * 640 * 4],
        }
    }

    fn as_f32(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(4)
            .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Checks the outputs of one inference of the sample model.
    fn assert_sample_outputs(outputs: &[Tensor]) {
        assert_eq!(outputs.len(), 2);
        let scores = outputs.iter().find(|t| t.name == "scores").expect("scores output");
        let boxes = outputs.iter().find(|t| t.name == "boxes").expect("boxes output");

        assert_eq!(scores.shape, vec![1, 17640, 2]);
        assert_eq!(boxes.shape, vec![1, 17640, 4]);
        assert_eq!(scores.dtype, Dtype::F32);
        assert_eq!(boxes.dtype, Dtype::F32);
        assert_eq!(scores.data.len(), 17640 * 2 * 4);
        assert_eq!(boxes.data.len(), 17640 * 4 * 4);

        // The graph ends in a softmax over [background, face].
        for pair in as_f32(&scores.data).chunks_exact(2) {
            assert!((pair[0] + pair[1] - 1.0).abs() < 1e-3, "scores {pair:?} do not sum to 1");
        }
    }

    hardware_test! {
        fn openvino_load_missing_model_reports_error() {
            let Some(engine) = openvino_engine() else { return };
            assert_eq!(engine.engine_type(), EngineType::OpenVINO);
            let err = engine.create_infer_instance(&PathBuf::from("nonexistent.onnx"), OPENVINO_CPU).unwrap_err();
            assert!(matches!(err, EngineError::Load { .. }));
        }
    }

    hardware_test! {
        fn openvino_rejects_invalid_config() {
            let Some(engine) = openvino_engine() else { return };
            let err = engine.create_infer_instance(&sample_model(), Some(r#"{"device": 5}"#)).unwrap_err();
            match err {
                EngineError::Engine { message } => assert!(message.contains("device must be a string"), "{message}"),
                other => panic!("expected EngineError::Engine, got {other:?}"),
            }

            let err = engine.create_infer_instance(&sample_model(), Some("not json")).unwrap_err();
            assert!(matches!(err, EngineError::Engine { .. }));
        }
    }

    hardware_test! {
        fn openvino_reports_model_io() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            assert_eq!(instance.engine_type(), EngineType::OpenVINO);

            assert_eq!(instance.input_name(0).unwrap(), "input");
            assert_eq!(instance.input_shape(0).unwrap(), vec![1, 3, 480, 640]);
            assert_eq!(instance.tensor_dtype("input").unwrap(), Dtype::F32);

            let mut outputs = [
                (instance.output_name(0).unwrap(), instance.output_shape(0).unwrap()),
                (instance.output_name(1).unwrap(), instance.output_shape(1).unwrap()),
            ];
            outputs.sort();
            assert_eq!(outputs, [
                ("boxes".to_string(), vec![1, 17640, 4]),
                ("scores".to_string(), vec![1, 17640, 2]),
            ]);
            assert_eq!(instance.tensor_dtype("scores").unwrap(), Dtype::F32);

            assert!(instance.input_name(1).is_err());
            assert!(instance.output_shape(2).is_err());
        }
    }

    /// Checks `inputs_info`/`outputs_info` against the sample model.
    fn assert_sample_info(instance: &InferInstance) {
        assert_eq!(instance.inputs_info().unwrap(), vec![TensorInfo {
            name: "input".to_string(),
            shape: vec![1, 3, 480, 640],
            dtype: Dtype::F32,
        }]);
        let mut outputs = instance.outputs_info().unwrap();
        outputs.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(outputs, vec![
            TensorInfo { name: "boxes".to_string(), shape: vec![1, 17640, 4], dtype: Dtype::F32 },
            TensorInfo { name: "scores".to_string(), shape: vec![1, 17640, 2], dtype: Dtype::F32 },
        ]);
        assert!(instance.tensor_dtype("nope").is_err());
    }

    hardware_test! {
        fn openvino_reports_tensors_info() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            assert_sample_info(&instance);
        }
    }

    hardware_test! {
        fn openvino_json_config_round_trips() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            let config = instance.json_config().unwrap();
            // The bridge emits compact JSON (nlohmann `dump()` without indent).
            assert!(config.contains(r#""device":"CPU""#), "{config}");
            // The reported config is accepted back by create.
            let again = engine.create_infer_instance(&sample_model(), Some(&config)).unwrap();
            assert_eq!(again.json_config().unwrap(), config);
        }
    }

    hardware_test! {
        fn tensorrt_reports_tensors_info() {
            let Some(engine) = tensorrt_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), None).unwrap();
            assert_sample_info(&instance);
        }
    }

    hardware_test! {
        fn tensorrt_input_tensor_names_are_used_and_checked() {
            let Some(engine) = tensorrt_engine() else { return };
            let config = r#"{"input_tensor_names": ["input"], "output_tensor_names": ["scores", "boxes"]}"#;
            let instance = engine.create_infer_instance(&sample_model(), Some(config)).unwrap();
            assert_sample_info(&instance);
            let names: Vec<_> = instance.outputs_info().unwrap().into_iter().map(|i| i.name).collect();
            assert_eq!(names, ["scores", "boxes"], "outputs follow output_tensor_names order");

            // A name the engine does not have is rejected when the runner is created.
            let err = engine.create_infer_instance(&sample_model(), Some(r#"{"input_tensor_names": ["imput"]}"#));
            assert!(matches!(err, Err(EngineError::Engine { .. })), "{err:?}");
        }
    }

    hardware_test! {
        fn tensorrt_profile_gets_its_own_engine_cache() {
            let Some(engine) = tensorrt_engine() else { return };
            // The sample input is static, so the only valid range is its own shape.
            let config = r#"{"profile": {"input": {"min": [1,3,480,640], "opt": [1,3,480,640], "max": [1,3,480,640]}}}"#;
            let instance = engine.create_infer_instance(&sample_model(), Some(config)).unwrap();
            let id = instance.infer(&[sample_input()]).unwrap();
            assert_sample_outputs(&instance.get_results(id).unwrap());

            let models = sample_model().parent().unwrap().to_path_buf();
            let cached: Vec<_> = std::fs::read_dir(&models).unwrap()
                .filter_map(|e| e.ok()?.file_name().into_string().ok())
                .filter(|n| n.starts_with("version-RFB-640.dynamic-") && n.ends_with(".engine"))
                .collect();
            assert!(!cached.is_empty(), "no profile-keyed engine cache in {}", models.display());
        }
    }

    hardware_test! {
        fn tensorrt_json_config_round_trips() {
            let Some(engine) = tensorrt_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), Some(r#"{"n_contexts": 2}"#)).unwrap();
            let config = instance.json_config().unwrap();
            // The bridge emits compact JSON (nlohmann `dump()` without indent).
            assert!(config.contains(r#""n_contexts":2"#), "{config}");
            let again = engine.create_infer_instance(&sample_model(), Some(&config)).unwrap();
            assert_eq!(again.json_config().unwrap(), config);
        }
    }

    // These run real inference, which hangs on runners without usable hardware/drivers.
    hardware_test! {
        fn openvino_infer_returns_outputs() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            let id = instance.infer(&[sample_input()]).unwrap();
            assert_sample_outputs(&instance.get_results(id).unwrap());
        }
    }

    hardware_test! {
        fn openvino_infer_async_returns_outputs() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            let first = instance.infer_async(&[sample_input()]).unwrap();
            let second = instance.infer_async(&[sample_input()]).unwrap();
            assert_ne!(first, second);
            // Results do not have to be fetched in submission order.
            assert_sample_outputs(&instance.get_results(second).unwrap());
            assert_sample_outputs(&instance.get_results(first).unwrap());
        }
    }

    hardware_test! {
        fn openvino_rejects_bad_request_ids() {
            let Some(engine) = openvino_engine() else { return };
            assert_bad_request_ids_are_rejected(&engine, OPENVINO_CPU);
        }
    }

    hardware_test! {
        fn unload_succeeds_once_instances_are_dropped() {
            let Some(engine) = openvino_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), OPENVINO_CPU).unwrap();
            drop(instance);
            engine.unload().unwrap();
        }
    }

    // TensorRT builds (or loads the cached) engine for the sample model, which needs an
    // NVIDIA GPU and driver. The first run builds `models/version-RFB-640.engine`.
    hardware_test! {
        fn tensorrt_reports_model_io() {
            let Some(engine) = tensorrt_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), None).unwrap();
            assert_eq!(instance.engine_type(), EngineType::TensorRT);

            assert_eq!(instance.input_name(0).unwrap(), "input");
            assert_eq!(instance.input_shape(0).unwrap(), vec![1, 3, 480, 640]);
            assert_eq!(instance.tensor_dtype("input").unwrap(), Dtype::F32);

            let mut outputs = [
                (instance.output_name(0).unwrap(), instance.output_shape(0).unwrap()),
                (instance.output_name(1).unwrap(), instance.output_shape(1).unwrap()),
            ];
            outputs.sort();
            assert_eq!(outputs, [
                ("boxes".to_string(), vec![1, 17640, 4]),
                ("scores".to_string(), vec![1, 17640, 2]),
            ]);
            assert_eq!(instance.tensor_dtype("scores").unwrap(), Dtype::F32);

            assert!(instance.input_name(1).is_err());
            assert!(instance.output_shape(2).is_err());
        }
    }

    hardware_test! {
        fn tensorrt_infer_returns_outputs() {
            let Some(engine) = tensorrt_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), None).unwrap();
            let id = instance.infer(&[sample_input()]).unwrap();
            assert_sample_outputs(&instance.get_results(id).unwrap());
        }
    }

    hardware_test! {
        fn tensorrt_infer_async_returns_outputs() {
            let Some(engine) = tensorrt_engine() else { return };
            let instance = engine.create_infer_instance(&sample_model(), None).unwrap();
            let first = instance.infer_async(&[sample_input()]).unwrap();
            let second = instance.infer_async(&[sample_input()]).unwrap();
            assert_ne!(first, second);
            // Results do not have to be fetched in submission order.
            assert_sample_outputs(&instance.get_results(second).unwrap());
            assert_sample_outputs(&instance.get_results(first).unwrap());
        }
    }

    /// A sample input filled with one float value, so different requests can
    /// be told apart by their outputs.
    fn filled_input(fill: f32) -> Tensor {
        let mut input = sample_input();
        input.data = std::iter::repeat_n(fill.to_ne_bytes(), 3 * 480 * 640).flatten().collect();
        input
    }

    /// Asserts `got` matches `want` within tolerance. Exact equality would
    /// also hold on TensorRT, but OpenVINO may pick a different kernel per
    /// request.
    fn assert_close(got: &[Tensor], want: &[Tensor], context: &str) {
        assert_eq!(got.len(), want.len(), "{context}");
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.name, w.name, "{context}");
            let (g, w) = (as_f32(&g.data), as_f32(&w.data));
            let max_diff = g.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "{context}: result does not match its input (max diff {max_diff})");
        }
    }

    /// Outputs of one synchronous run of `filled_input(fill)` per fill, from an
    /// instance with the default config.
    fn reference_outputs(engine: &Engine, config: Option<&str>, fills: &[f32]) -> Vec<Vec<Tensor>> {
        let reference = engine.create_infer_instance(&sample_model(), config).unwrap();
        fills
            .iter()
            .map(|&fill| {
                let id = reference.infer(&[filled_input(fill)]).unwrap();
                reference.get_results(id).unwrap()
            })
            .collect()
    }

    /// An unknown id, an id fetched twice and an id from another instance are
    /// all errors, and none of them consumes a pending result.
    fn assert_bad_request_ids_are_rejected(engine: &Engine, config: Option<&str>) {
        let instance = engine.create_infer_instance(&sample_model(), config).unwrap();
        let other = engine.create_infer_instance(&sample_model(), config).unwrap();

        let unknown = RequestId { id: 12345, instance: instance.serial };
        assert!(instance.get_results(unknown).is_err(), "an id the bridge never returned");

        let id = instance.infer_async(&[sample_input()]).unwrap();
        assert!(other.get_results(id).is_err(), "an id from another instance");
        assert_sample_outputs(&instance.get_results(id).unwrap());
        assert!(instance.get_results(id).is_err(), "an id whose results were already fetched");

        // An id of a dropped instance is rejected by a later one, even if the
        // later runner reuses the address and issues the same id numbers.
        let stale = instance.infer_async(&[sample_input()]).unwrap();
        drop(instance);
        let later = engine.create_infer_instance(&sample_model(), config).unwrap();
        let own: Vec<RequestId> = (0..2).map(|_| later.infer_async(&[sample_input()]).unwrap()).collect();
        assert!(own.iter().any(|id| id.as_u64() == stale.as_u64()), "the later instance reuses the id number");
        assert!(later.get_results(stale).is_err(), "an id from a dropped instance");
        for id in own {
            assert_sample_outputs(&later.get_results(id).unwrap());
        }
    }

    /// Submits several different inputs asynchronously to a backend that runs
    /// them concurrently, then fetches them in reverse order: each id must
    /// return its own request's outputs, whatever order they finish in.
    fn assert_async_results_match_their_ids(engine: &Engine, config: &str) {
        let fills = [0.0f32, 0.5, -0.25, 1.0, 0.75, -1.0, 0.25, -0.5];
        let reference = engine.create_infer_instance(&sample_model(), None).unwrap();
        let expected: Vec<Vec<Tensor>> = fills
            .iter()
            .map(|&fill| {
                let id = reference.infer(&[filled_input(fill)]).unwrap();
                reference.get_results(id).unwrap()
            })
            .collect();
        for pair in expected.windows(2) {
            assert_ne!(pair[0], pair[1], "inputs must give distinguishable outputs");
        }

        let concurrent = engine.create_infer_instance(&sample_model(), Some(config)).unwrap();
        for round in 0..3 {
            let ids: Vec<RequestId> = fills.iter().map(|&fill| concurrent.infer_async(&[filled_input(fill)]).unwrap()).collect();
            for (i, (id, want)) in ids.iter().zip(&expected).enumerate().rev() {
                let got = concurrent.get_results(*id).unwrap();
                assert_close(&got, want, &format!("round {round}: result {i}"));
            }
            for id in ids {
                assert!(concurrent.get_results(id).is_err(), "{id} was already fetched");
            }
        }
    }

    /// Several threads share one instance (borrowed in a thread scope), each
    /// submitting its own input with `infer` or `infer_async` and fetching it
    /// by id: every thread must get the outputs for its own input.
    fn assert_threads_get_their_own_results(engine: &Engine, config: &str) {
        let fills = [0.0f32, 0.5, -0.25, 1.0, 0.75, -1.0];
        let expected = reference_outputs(engine, None, &fills);
        let shared = engine.create_infer_instance(&sample_model(), Some(config)).unwrap();

        std::thread::scope(|s| {
            for (t, &fill) in fills.iter().enumerate() {
                let (shared, expected) = (&shared, &expected);
                s.spawn(move || {
                    for round in 0..4 {
                        let input = [filled_input(fill)];
                        let id = if (t + round) % 2 == 0 { shared.infer_async(&input) } else { shared.infer(&input) }
                            .unwrap();
                        let got = shared.get_results(id).unwrap();
                        assert_close(&got, &expected[t], &format!("thread {t}, round {round}"));
                    }
                });
            }
        }); // a panicking worker re-panics here
    }

    /// Alternates synchronous and asynchronous calls on a single context /
    /// infer request, so every call reuses the request the previous one just
    /// released (including one whose completion callback may still be running).
    fn assert_mixed_sync_async_on_one_request(engine: &Engine, config: &str) {
        let fills = [0.0f32, 0.5, -0.25, 1.0];
        let reference = engine.create_infer_instance(&sample_model(), None).unwrap();
        let expected: Vec<Vec<Tensor>> = fills
            .iter()
            .map(|&fill| {
                let id = reference.infer(&[filled_input(fill)]).unwrap();
                reference.get_results(id).unwrap()
            })
            .collect();

        let single = engine.create_infer_instance(&sample_model(), Some(config)).unwrap();
        for round in 0..5 {
            let ids: Vec<RequestId> = fills
                .iter()
                .enumerate()
                .map(|(i, &fill)| {
                    let input = [filled_input(fill)];
                    if (i + round) % 2 == 0 { single.infer_async(&input) } else { single.infer(&input) }.unwrap()
                })
                .collect();
            for (i, (id, want)) in ids.iter().zip(&expected).enumerate() {
                let got = single.get_results(*id).unwrap();
                assert_close(&got, want, &format!("round {round}: result {i}"));
            }
        }
    }

    hardware_test! {
        fn tensorrt_mixed_sync_async_on_one_context() {
            let Some(engine) = tensorrt_engine() else { return };
            assert_mixed_sync_async_on_one_request(&engine, r#"{"n_contexts": 1}"#);
        }
    }

    hardware_test! {
        fn openvino_mixed_sync_async_on_one_request() {
            let Some(engine) = openvino_engine() else { return };
            assert_mixed_sync_async_on_one_request(&engine, r#"{"num_infer_requests": 1}"#);
        }
    }

    hardware_test! {
        fn tensorrt_async_results_match_their_ids() {
            let Some(engine) = tensorrt_engine() else { return };
            assert_async_results_match_their_ids(&engine, r#"{"n_contexts": 4}"#);
        }
    }

    hardware_test! {
        fn openvino_async_results_match_their_ids() {
            let Some(engine) = openvino_engine() else { return };
            assert_async_results_match_their_ids(&engine, r#"{"num_infer_requests": 4}"#);
        }
    }

    hardware_test! {
        fn tensorrt_threads_get_their_own_results() {
            let Some(engine) = tensorrt_engine() else { return };
            assert_threads_get_their_own_results(&engine, r#"{"n_contexts": 4}"#);
        }
    }

    hardware_test! {
        fn openvino_threads_get_their_own_results() {
            let Some(engine) = openvino_engine() else { return };
            assert_threads_get_their_own_results(&engine, r#"{"num_infer_requests": 4}"#);
        }
    }

    hardware_test! {
        // The first request with a shape runs directly and later ones replay a
        // CUDA graph. Replays must read each new input, so a graph instance has
        // to match an instance that never uses graphs, request for request.
        fn tensorrt_cuda_graph_matches_direct_execution() {
            let Some(engine) = tensorrt_engine() else { return };
            let graph = engine.create_infer_instance(&sample_model(), None).unwrap();
            let direct = engine.create_infer_instance(&sample_model(), Some(r#"{"cuda_graph": false}"#)).unwrap();
            assert!(graph.json_config().unwrap().contains(r#""cuda_graph":true"#));
            assert!(direct.json_config().unwrap().contains(r#""cuda_graph":false"#));

            let mut last_scores: Option<Vec<u8>> = None;
            for fill in [0.0f32, 0.5, -0.25, 1.0] {
                let mut input = sample_input();
                input.data = std::iter::repeat_n(fill.to_ne_bytes(), 3 * 480 * 640).flatten().collect();

                let id = graph.infer(&[input.clone()]).unwrap();
                let from_graph = graph.get_results(id).unwrap();
                let id = direct.infer_async(&[input]).unwrap();
                let from_direct = direct.get_results(id).unwrap();

                assert_sample_outputs(&from_graph);
                assert_eq!(from_graph, from_direct, "graph and direct outputs differ for fill {fill}");
                let scores = from_graph.iter().find(|t| t.name == "scores").unwrap().data.clone();
                assert_ne!(last_scores.as_ref(), Some(&scores), "outputs did not change with the input (fill {fill})");
                last_scores = Some(scores);
            }
        }
    }

    hardware_test! {
        fn tensorrt_rejects_bad_request_ids() {
            let Some(engine) = tensorrt_engine() else { return };
            assert_bad_request_ids_are_rejected(&engine, None);
        }
    }
}
