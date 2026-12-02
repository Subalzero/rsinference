//! Runtime loading of the C++ bridge DLL (`infertensorrt.dll`).
//!
//! The DLL is *not* linked at build time: `build.rs` only generates the type
//! declarations in `crate::ffi`, and every exported function is resolved here
//! with `libloading`. The generated `extern "C"` declarations in `crate::ffi`
//! are therefore unused — call the pointers on [`Bridge`] instead.
//!
//! ```no_run
//! use rsinference::dll::Bridge;
//!
//! let bridge = Bridge::load_default_backend().unwrap();
//! unsafe {
//!     let mut error = rsinference::dll::new_error();
//!     let runner = (bridge.runner_create)(
//!         b"demo.engine\0".as_ptr() as *const std::ffi::c_char,
//!         std::ptr::null(),
//!         &mut error,
//!     );
//!     if !runner.is_null() {
//!         (bridge.runner_destroy)(runner);
//!     }
//! }
//! ```
//!
//! Keep the [`Bridge`] alive for the whole program: dropping it unloads the DLL
//! and invalidates every function pointer it handed out.

use libloading::Library;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use crate::error::{EngineError, EngineResult, InferError, InferResult};
use crate::ffi;

// ---------------------------------------------------------------------------
// Helpers on the bindgen-generated C structs (definitions live in crate::ffi,
// generated from cpp/include/public/rsinference.h).
// ---------------------------------------------------------------------------

impl ffi::RSInferLLArray {
    pub unsafe fn as_slice(&self) -> &[i64] {
        if self.data.is_null() || self.length == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.data as *const i64, self.length)
        }
    }

    pub unsafe fn as_mut_slice(&mut self) -> &mut [i64] {
        if self.data.is_null() || self.length == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.data as *mut i64, self.length)
        }
    }
}

impl ffi::RSInferFPArray {
    pub unsafe fn as_slice(&self) -> &[f32] {
        if self.data.is_null() || self.length == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.data as *const f32, self.length)
        }
    }

    pub unsafe fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.data.is_null() || self.length == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.data as *mut f32, self.length)
        }
    }
}

impl ffi::RSInferUCharArray {
    pub unsafe fn as_slice(&self) -> &[u8] {
        if self.data.is_null() || self.length == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.data as *const u8, self.length)
        }
    }

    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.data.is_null() || self.length == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.data as *mut u8, self.length)
        }
    }
}

impl ffi::RSInferIntArray {
    pub unsafe fn as_slice(&self) -> &[i32] {
        if self.data.is_null() || self.length == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.data as *const i32, self.length)
        }
    }

    pub unsafe fn as_mut_slice(&mut self) -> &mut [i32] {
        if self.data.is_null() || self.length == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.data as *mut i32, self.length)
        }
    }
}

impl ffi::RSInferTensorArray {
    /// The tensor slots. Empty when `length == 0`, whose `tensors` may be NULL.
    pub unsafe fn as_slice(&self) -> &[*mut ffi::RSInferTensor] {
        if self.tensors.is_null() || self.length == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.tensors, self.length)
        }
    }

    pub unsafe fn as_mut_slice(&mut self) -> &mut [*mut ffi::RSInferTensor] {
        if self.tensors.is_null() || self.length == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.tensors, self.length)
        }
    }
}

// ---------------------------------------------------------------------------
// Function-pointer types, mirroring cpp/include/public/rsinference.h exactly.
// ---------------------------------------------------------------------------

type FnLlarrayCreate = unsafe extern "C" fn(length: usize) -> *mut ffi::RSInferLLArray;
type FnLlarrayDestroy = unsafe extern "C" fn(array: *mut ffi::RSInferLLArray);

type FnFparrayCreate = unsafe extern "C" fn(length: usize) -> *mut ffi::RSInferFPArray;
type FnFparrayDestroy = unsafe extern "C" fn(array: *mut ffi::RSInferFPArray);

type FnUchararrayCreate = unsafe extern "C" fn(length: usize) -> *mut ffi::RSInferUCharArray;
type FnUchararrayDestroy = unsafe extern "C" fn(array: *mut ffi::RSInferUCharArray);

type FnIntarrayCreate = unsafe extern "C" fn(length: usize) -> *mut ffi::RSInferIntArray;
type FnIntarrayDestroy = unsafe extern "C" fn(array: *mut ffi::RSInferIntArray);

type FnErrorCleanmsg = unsafe extern "C" fn(error: *mut ffi::RSInferError);
type FnAbiVersion = unsafe extern "C" fn() -> u32;

const SUPPORTED_BRIDGE_ABI_VERSION: u32 = 5;

type FnTensorCreate = unsafe extern "C" fn(
    name: *const c_char,
    name_length: usize,
    dtype: ffi::RSInferDataType,
    data: *mut ffi::RSInferUCharArray,
    shape: *mut ffi::RSInferLLArray,
) -> *mut ffi::RSInferTensor;
type FnTensorDestroy = unsafe extern "C" fn(tensor: *mut ffi::RSInferTensor);

type FnTensorarrayCreate = unsafe extern "C" fn(length: usize) -> *mut ffi::RSInferTensorArray;
type FnTensorarrayDestroy = unsafe extern "C" fn(array: *mut ffi::RSInferTensorArray);

type FnRunnerCreate = unsafe extern "C" fn(
    model_path: *const c_char,
    config_path: *const c_char,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferenceRunner;
type FnRunnerDestroy = unsafe extern "C" fn(runner: *mut ffi::RSInferenceRunner);
/// Shared by `infer` and `infer_async`. On success `request_id` receives the id
/// that `get_results` takes; it is 0 on failure.
type FnRunnerInfer = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    input_tensors: *mut ffi::RSInferTensorArray,
    request_id: *mut u64,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnRunnerGetResults = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    request_id: u64,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferTensorArray;
/// Shared by `get_input_tensors_info` and `get_output_tensors_info`: each tensor
/// carries name, dtype and shape (dynamic dims as -1) and an empty data array.
pub type FnRunnerGetTensorsInfo = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferTensorArray;
/// Returns a string owned by the caller; free it with `rs_infer_string_free`.
type FnRunnerGetJsonConfig = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    error: *mut ffi::RSInferError,
) -> *mut c_char;
type FnStringFree = unsafe extern "C" fn(string: *const c_char);

// Device buffers (ABI 5).
type FnRunnerCreateEx = unsafe extern "C" fn(
    model_path: *const c_char,
    json_config_str: *const c_char,
    context: *const ffi::RSInferExternalContext,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferenceRunner;
type FnRunnerGetMemoryCaps = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    alloc_kinds: *mut u32,
    import_kinds: *mut u32,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnBufferAlloc = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    kind: ffi::RSInferMemoryKind,
    bytes: usize,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferBuffer;
type FnBufferImport = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    memory: *const ffi::RSInferExternalMemory,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferBuffer;
type FnBufferDestroy = unsafe extern "C" fn(buffer: *mut ffi::RSInferBuffer);
type FnBufferGetInfo = unsafe extern "C" fn(
    buffer: *const ffi::RSInferBuffer,
    info: *mut ffi::RSInferBufferInfo,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnBufferUpload = unsafe extern "C" fn(
    buffer: *mut ffi::RSInferBuffer,
    offset: usize,
    host: *const c_void,
    bytes: usize,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnBufferDownload = unsafe extern "C" fn(
    buffer: *const ffi::RSInferBuffer,
    offset: usize,
    host: *mut c_void,
    bytes: usize,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnBufferNativeHandle = unsafe extern "C" fn(
    buffer: *mut ffi::RSInferBuffer,
    out: *mut ffi::RSInferExternalMemory,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnRunnerResolveOutputShapes = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    inputs: *const *const ffi::RSInferBufferTensor,
    n_inputs: usize,
    error: *mut ffi::RSInferError,
) -> *mut ffi::RSInferTensorArray;
type FnRunnerInferBuffers = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    inputs: *const *const ffi::RSInferBufferTensor,
    n_inputs: usize,
    outputs: *const *const ffi::RSInferBufferTensor,
    n_outputs: usize,
    async_: c_int,
    request_id: *mut u64,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnRunnerWait = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    request_id: u64,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnRunnerCopyBuffer = unsafe extern "C" fn(
    runner: *mut ffi::RSInferenceRunner,
    dst: *mut ffi::RSInferBuffer,
    dst_offset: usize,
    src: *const ffi::RSInferBuffer,
    src_offset: usize,
    bytes: usize,
    async_: c_int,
    request_id: *mut u64,
    error: *mut ffi::RSInferError,
) -> c_int;
type FnBufferCopyPath = unsafe extern "C" fn(
    dst: *const ffi::RSInferBuffer,
    src: *const ffi::RSInferBuffer,
    is_peer: *mut c_int,
    error: *mut ffi::RSInferError,
) -> c_int;

/// The device-buffer functions of ABI 5. A bridge exports either all of them or
/// none (the OpenVINO bridge has none yet), so [`Bridge::buffers`] is `None`
/// rather than failing the whole load.
#[derive(Clone, Copy)]
pub struct BufferApi {
    pub runner_create_ex: FnRunnerCreateEx,
    pub runner_get_memory_caps: FnRunnerGetMemoryCaps,
    pub buffer_alloc: FnBufferAlloc,
    pub buffer_import: FnBufferImport,
    pub buffer_destroy: FnBufferDestroy,
    pub buffer_get_info: FnBufferGetInfo,
    pub buffer_upload: FnBufferUpload,
    pub buffer_download: FnBufferDownload,
    pub buffer_native_handle: FnBufferNativeHandle,
    pub runner_resolve_output_shapes: FnRunnerResolveOutputShapes,
    pub runner_infer_buffers: FnRunnerInferBuffers,
    pub runner_wait: FnRunnerWait,
    pub runner_copy_buffer: FnRunnerCopyBuffer,
    pub buffer_copy_path: FnBufferCopyPath,
}

impl BufferApi {
    /// Resolves every device-buffer symbol, or returns `None` if any is missing.
    unsafe fn load(lib: &Library, path: &str) -> Option<Self> {
        Some(Self {
            runner_create_ex: lookup(lib, b"rs_inference_runner_create_ex", path).ok()?,
            runner_get_memory_caps: lookup(lib, b"rs_inference_runner_get_memory_caps", path).ok()?,
            buffer_alloc: lookup(lib, b"rs_inference_buffer_alloc", path).ok()?,
            buffer_import: lookup(lib, b"rs_inference_buffer_import", path).ok()?,
            buffer_destroy: lookup(lib, b"rs_inference_buffer_destroy", path).ok()?,
            buffer_get_info: lookup(lib, b"rs_inference_buffer_get_info", path).ok()?,
            buffer_upload: lookup(lib, b"rs_inference_buffer_upload", path).ok()?,
            buffer_download: lookup(lib, b"rs_inference_buffer_download", path).ok()?,
            buffer_native_handle: lookup(lib, b"rs_inference_buffer_native_handle", path).ok()?,
            runner_resolve_output_shapes: lookup(lib, b"rs_inference_runner_resolve_output_shapes", path).ok()?,
            runner_infer_buffers: lookup(lib, b"rs_inference_runner_infer_buffers", path).ok()?,
            runner_wait: lookup(lib, b"rs_inference_runner_wait", path).ok()?,
            runner_copy_buffer: lookup(lib, b"rs_inference_runner_copy_buffer", path).ok()?,
            buffer_copy_path: lookup(lib, b"rs_inference_buffer_copy_path", path).ok()?,
        })
    }
}

/// Every exported symbol of the bridge, resolved once at load time.
///
/// Calling a field is unsafe (`unsafe { (bridge.runner_infer)(...) }`): the
/// pointers themselves are checked, but the arguments and the C++ side effects
/// are your responsibility.
pub struct Bridge {
    /// Keeps the DLL loaded; must outlive every call made through the fields.
    lib: Library,
    /// Path the DLL was loaded from, for diagnostics.
    pub path: PathBuf,

    pub llarray_create: FnLlarrayCreate,
    pub llarray_destroy: FnLlarrayDestroy,

    pub fparray_create: FnFparrayCreate,
    pub fparray_destroy: FnFparrayDestroy,

    pub uchararray_create: FnUchararrayCreate,
    pub uchararray_destroy: FnUchararrayDestroy,

    pub intarray_create: FnIntarrayCreate,
    pub intarray_destroy: FnIntarrayDestroy,

    pub error_cleanmsg: FnErrorCleanmsg,
    pub string_free: FnStringFree,

    pub tensor_create: FnTensorCreate,
    pub tensor_destroy: FnTensorDestroy,

    pub tensorarray_create: FnTensorarrayCreate,
    pub tensorarray_destroy: FnTensorarrayDestroy,

    pub runner_create: FnRunnerCreate,
    pub runner_destroy: FnRunnerDestroy,
    pub runner_infer: FnRunnerInfer,
    pub runner_infer_async: FnRunnerInfer,
    pub runner_get_results: FnRunnerGetResults,
    pub runner_get_input_tensors_info: FnRunnerGetTensorsInfo,
    pub runner_get_output_tensors_info: FnRunnerGetTensorsInfo,
    pub runner_get_json_config: FnRunnerGetJsonConfig,

    /// Device-buffer functions, or `None` if this bridge does not export them.
    pub buffers: Option<BufferApi>,
}

/// Raw function pointers are not `Debug`, so this reports the loaded DLL only.
impl std::fmt::Debug for Bridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bridge")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// Name of the CMake target that produces the bridge, matching `build.rs`.
const DLL_NAME: &str = "infertensorrt";

/// File name the loader looks for on the current platform.
fn library_file_name(backend: &str) -> String {
    format!(
        "{}{}{}",
        std::env::consts::DLL_PREFIX,
        backend,
        std::env::consts::DLL_SUFFIX
    )
}

/// Resolve one exported symbol and copy the function pointer out of the
/// `Symbol`, so the struct never borrows its own `Library` field.
unsafe fn lookup<T: Copy>(lib: &Library, name: &[u8], path: &str) -> EngineResult<T> {
    lib.get::<T>(name)
        .map(|symbol| *symbol)
        .map_err(|source| EngineError::BridgeLoad {
            path: path.to_string(),
            message: format!(
                "missing symbol {} ({source})",
                String::from_utf8_lossy(name)
            ),
        })
}

impl Bridge {
    /// Load the bridge DLL from `path` and resolve every exported symbol.
    pub fn load(path: impl AsRef<Path>) -> EngineResult<Self> {
        let path = path.as_ref().to_path_buf();
        let display = path.display().to_string();

        let lib = unsafe { Library::new(&path) }.map_err(|source| EngineError::BridgeLoad {
            path: display.clone(),
            message: source.to_string(),
        })?;

        let display = display.as_str();
        unsafe {
            let abi_version: FnAbiVersion = lookup(&lib, b"rs_inference_abi_version", display)?;
            let actual_abi_version = abi_version();
            if actual_abi_version != SUPPORTED_BRIDGE_ABI_VERSION {
                return Err(EngineError::BridgeAbiMismatch {
                    path: display.to_string(),
                    expected: SUPPORTED_BRIDGE_ABI_VERSION,
                    actual: actual_abi_version,
                });
            }
            Ok(Self {
                llarray_create: lookup(&lib, b"rs_infer_llarray_create", display)?,
                llarray_destroy: lookup(&lib, b"rs_infer_llarray_destroy", display)?,
                fparray_create: lookup(&lib, b"rs_infer_fparray_create", display)?,
                fparray_destroy: lookup(&lib, b"rs_infer_fparray_destroy", display)?,
                uchararray_create: lookup(&lib, b"rs_infer_uchararray_create", display)?,
                uchararray_destroy: lookup(&lib, b"rs_infer_uchararray_destroy", display)?,
                intarray_create: lookup(&lib, b"rs_infer_intarray_create", display)?,
                intarray_destroy: lookup(&lib, b"rs_infer_intarray_destroy", display)?,
                error_cleanmsg: lookup(&lib, b"rs_infer_error_cleanmsg", display)?,
                string_free: lookup(&lib, b"rs_infer_string_free", display)?,
                tensor_create: lookup(&lib, b"rs_infer_tensor_create", display)?,
                tensor_destroy: lookup(&lib, b"rs_infer_tensor_destroy", display)?,
                tensorarray_create: lookup(&lib, b"rs_infer_tensorarray_create", display)?,
                tensorarray_destroy: lookup(&lib, b"rs_infer_tensorarray_destroy", display)?,
                runner_create: lookup(&lib, b"rs_inference_runner_create", display)?,
                runner_destroy: lookup(&lib, b"rs_inference_runner_destroy", display)?,
                runner_infer: lookup(&lib, b"rs_inference_runner_infer", display)?,
                runner_infer_async: lookup(&lib, b"rs_inference_runner_infer_async", display)?,
                runner_get_results: lookup(&lib, b"rs_inference_runner_get_results", display)?,
                runner_get_input_tensors_info: lookup(
                    &lib,
                    b"rs_inference_runner_get_input_tensors_info",
                    display,
                )?,
                runner_get_output_tensors_info: lookup(
                    &lib,
                    b"rs_inference_runner_get_output_tensors_info",
                    display,
                )?,
                runner_get_json_config: lookup(&lib, b"rs_inference_runner_get_json_config", display)?,
                buffers: BufferApi::load(&lib, display),
                path,
                lib,
            })
        }
    }

    /// Try the executable's directory, then a bare name resolved through the
    /// platform search order (`PATH`).
    ///
    /// Nothing machine-specific is baked into the binary: a published build
    /// works wherever the bridge happens to be installed.
    pub fn load_default_backend() -> EngineResult<Self> {
        Self::load_backend(DLL_NAME)
    }

    /// Like [`Bridge::load_default_backend`], but for the bridge named `backend`
    /// (e.g. `"inferopenvino"`).
    pub fn load_backend(backend: &str) -> EngineResult<Self> {
        let name = library_file_name(backend);
        let mut candidates: Vec<PathBuf> = Vec::new();

        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join(&name));
            }
        }
        candidates.push(PathBuf::from(&name));

        let mut last = EngineError::BridgeLoad {
            path: name.clone(),
            message: "no candidate path existed".to_string(),
        };
        for candidate in candidates {
            let is_bare_name = candidate == PathBuf::from(&name);
            if !candidate.exists() && !is_bare_name {
                last = EngineError::BridgeLoad {
                    path: candidate.display().to_string(),
                    message: "file not found".to_string(),
                };
                continue;
            }
            match Self::load(&candidate) {
                Ok(bridge) => return Ok(bridge),
                Err(err) => last = err,
            }
        }
        Err(last)
    }

    /// Release the DLL handle (`Library::close`). After this call every
    /// function pointer on the struct is dangling, so only call it when the
    /// bridge is truly done; dropping a `Bridge` unloads the DLL too.
    pub fn unload(self) -> EngineResult<()> {
        let path = self.path.display().to_string();
        self.lib.close().map_err(|source| EngineError::BridgeLoad {
            path,
            message: source.to_string(),
        })?;
        Ok(())
    }
}

/// A zeroed `RSInferError` ready to hand to the C++ side.
///
/// The header's C++ default member initializers (`int code = 0; char* message =
/// NULL;`) only apply when C++ constructs the struct; a Rust-side struct must
/// be initialized explicitly.
pub fn new_error() -> ffi::RSInferError {
    ffi::RSInferError {
        code: 0,
        message: std::ptr::null_mut(),
    }
}

/// Read an `RSInferError` written by the bridge into a Rust error, freeing the
/// message through `rs_infer_error_cleanmsg`.
pub fn take_error(error: &mut ffi::RSInferError, bridge: &Bridge) -> Option<InferError> {
    if error.code == 0 && error.message.is_null() {
        return None;
    }
    let message = if error.message.is_null() {
        format!("native error code {}", error.code)
    } else {
        unsafe { std::ffi::CStr::from_ptr(error.message) }
            .to_string_lossy()
            .into_owned()
    };
    unsafe { (bridge.error_cleanmsg)(error) };
    error.code = 0;
    error.message = std::ptr::null_mut();
    Some(InferError::Backend { message })
}

/// `c_int` result -> `Result<()>`, folding in the error struct when non-zero.
pub fn check(code: c_int, error: &mut ffi::RSInferError, bridge: &Bridge) -> InferResult<()> {
    if code == 0 {
        return Ok(());
    }
    match take_error(error, bridge) {
        Some(err) => Err(err),
        None => Err(InferError::Backend {
            message: format!("native call failed with code {code}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // needs the bridge DLL plus its TensorRT/CUDA dependencies reachable
    fn load_default_resolves_every_symbol() {
        let bridge = Bridge::load_default_backend().expect("bridge DLL should load");
        assert!(bridge.path.exists());
        assert!(bridge.buffers.is_some(), "the TensorRT bridge exports every device-buffer function");
    }

    #[test]
    fn missing_dll_reports_bridge_load() {
        let err = Bridge::load("definitely-not-there.dll").unwrap_err();
        assert!(matches!(err, EngineError::BridgeLoad { .. }));
    }

    #[test]
    fn new_error_is_zeroed() {
        let error = new_error();
        assert_eq!(error.code, 0);
        assert!(error.message.is_null());
    }
}
