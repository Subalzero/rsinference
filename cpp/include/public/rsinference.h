#ifndef RS_INFERENCE_H
#define RS_INFERENCE_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
    #if defined(INFERTENSORRT_STATIC) || defined(INFEROPENVINO_STATIC)
        #define BACKEND_EXPORT
    #elif defined(INFERTENSORRT_BUILD) || defined(INFEROPENVINO_BUILD)
        #define BACKEND_EXPORT __declspec(dllexport)
    #else
        #define BACKEND_EXPORT __declspec(dllimport)
    #endif
#else
    #define BACKEND_EXPORT __attribute__((visibility("default")))
#endif

// Increment when a change alters public struct layout or function contracts.
#define RSINFERENCE_ABI_VERSION 5u
BACKEND_EXPORT unsigned int rs_inference_abi_version(void);

// Array helpers below: a zero-length array is valid and has data == NULL (and
// RSInferTensorArray::tensors == NULL), so never treat a NULL data pointer as an
// error when length is 0. A NULL return from a *_create helper means allocation failed.

typedef struct RSInferLLArray {
    long long* data;
    size_t length;
} RSInferLLArray;

// RSInferLLArray helpers
BACKEND_EXPORT RSInferLLArray* rs_infer_llarray_create(size_t length);
BACKEND_EXPORT void rs_infer_llarray_destroy(RSInferLLArray* array);

typedef struct RSInferFPArray {
    float* data;
    size_t length;
} RSInferFPArray;

// RSInferFPArray helpers
BACKEND_EXPORT RSInferFPArray* rs_infer_fparray_create(size_t length);
BACKEND_EXPORT void rs_infer_fparray_destroy(RSInferFPArray* array);

typedef struct RSInferUCharArray {
    unsigned char* data;
    size_t length;
} RSInferUCharArray;

// RSInferUCharArray helpers
BACKEND_EXPORT RSInferUCharArray* rs_infer_uchararray_create(size_t length);
BACKEND_EXPORT void rs_infer_uchararray_destroy(RSInferUCharArray* array);

typedef struct RSInferIntArray {
    int* data;
    size_t length;
} RSInferIntArray;

// RSInferIntArray helpers
BACKEND_EXPORT RSInferIntArray* rs_infer_intarray_create(size_t length);
BACKEND_EXPORT void rs_infer_intarray_destroy(RSInferIntArray* array);

typedef struct RSInferError {
    int code;
    char* message;
} RSInferError;

// Initialize with {0} before passing to an API call. Release any error message
// through this helper, then reset the fields before reusing the structure.
BACKEND_EXPORT void rs_infer_error_cleanmsg(RSInferError* error);

// Frees a string returned by the bridge (for example the JSON from
// rs_inference_runner_get_json_config). Strings must be released with
// this function, not with the host's free(), because the bridge may use a
// different C runtime.
BACKEND_EXPORT void rs_infer_string_free(const char* string);

typedef enum RSInferDataType {
    RSInferDataType_Float32 = 0,
    RSInferDataType_Int32 = 1,
    RSInferDataType_Int64 = 2,
    RSInferDataType_UInt8 = 3,
    RSInferDataType_Bool = 4,
    RSInferDataType_Half = 5,
    // 8-bit float, E4M3 layout (TensorRT kFP8, OpenVINO f8e4m3).
    RSInferDataType_FP8 = 6,
    RSInferDataType_E8M0 = 7,
    RSInferDataType_BF16 = 8,
    // Packed 4-bit types: two elements share one byte, so n elements take
    // (n + 1) / 2 bytes.
    RSInferDataType_Int4 = 9,
    RSInferDataType_FP4 = 10,
    RSInferDataType_Int8 = 11,
    // 8-bit float, E5M2 layout (OpenVINO f8e5m2).
    RSInferDataType_FP8E5M2 = 12,
    RSInferDataType_Unknown = 13
} RSInferDataType;

typedef struct RSInferTensor {
    char* name;
    size_t name_length;
    RSInferDataType dtype;
    RSInferUCharArray* data;
    RSInferLLArray* shape;
} RSInferTensor;

BACKEND_EXPORT RSInferTensor* rs_infer_tensor_create(const char* name, size_t name_length, RSInferDataType dtype, RSInferUCharArray* data, RSInferLLArray* shape);
BACKEND_EXPORT void rs_infer_tensor_destroy(RSInferTensor* tensor);

typedef struct RSInferTensorArray {
    RSInferTensor** tensors;
    size_t length;
} RSInferTensorArray;

// RSInferTensorArray helpers
BACKEND_EXPORT RSInferTensorArray* rs_infer_tensorarray_create(size_t length);
BACKEND_EXPORT void rs_infer_tensorarray_destroy(RSInferTensorArray* array);

// ----------------------------------------------------------------------------
// RSInferenceRunner
// ----------------------------------------------------------------------------
typedef enum RSInferenceBackend {
    RSInferenceBackend_TensorRT = 0,
    RSInferenceBackend_ONNXRuntime = 1,
    RSInferenceBackend_OpenVINO = 2,
    RSInferenceBackend_OpenCV = 3
} RSInferenceBackend;

/**
 * RSInferenceRunner is a typedef for a structure that encapsulates an inference runner instance, 
 * containing a pointer to the actual runner (such as TensorRTRunner) and an associated inference backend 
 * of type RSInferenceBackend. 
 * This structure is likely used to manage and execute inference tasks in a machine learning context.
 */
typedef struct RSInferenceRunner {
    void* runner; // Pointer to the actual inference runner instance (e.g., TensorRTRunner)
    RSInferenceBackend backend;
} RSInferenceRunner;

/**
 * Creates an RSInferenceRunner instance based on the provided model and configuration paths.
 * @param model_path: Path to the model file (e.g., ONNX, TensorRT engine).
 * @param json_config_str: JSON string containing the configuration (if applicable).
 * @param error: Pointer to an RSInferError structure to capture any errors during creation.
 * @return Pointer to the created RSInferenceRunner instance, or nullptr if creation fails.
 * 
 * @attention Implementation Note: This function is called by the Rust engine to create an inference runner.
 * In creating your own inference runner, you should implement this function to initialize the runner 
 * based on the specified model and configuration.
 * DO NOT CONSUME or FREE the model_path, json_config_str, or error parameter; they are managed by the Rust side. 
 * You should only populate the error parameter with error information if needed.
 * THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 */
BACKEND_EXPORT RSInferenceRunner* rs_inference_runner_create(const char* model_path, const char* json_config_str, RSInferError* error);
/**
 * Destroys an RSInferenceRunner instance, releasing any associated resources.
 * @param runner: Pointer to the RSInferenceRunner instance to be destroyed.
 * 
 * @attention Implementation Note: This function is called by the Rust engine to destroy an inference runner.
 * In creating your own inference runner, you should implement this function to clean up and free 
 * any resources associated with the runner.
 * THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 */
BACKEND_EXPORT void rs_inference_runner_destroy(RSInferenceRunner* runner);
/**
 * Performs inference using the provided RSInferenceRunner instance and input tensors, and waits for it.
 * @param runner: Pointer to the RSInferenceRunner instance to be used for inference.
 * @param input_tensors: Pointer to an RSInferTensorArray containing the input tensors for inference.
 * @param request_id: Out parameter, must not be NULL. On success it receives the id of this request, which
 * rs_inference_runner_get_results takes to return this request's outputs. It is set to 0 on failure; 0 never
 * names a request.
 * @param error: Pointer to an RSInferError structure to capture any errors during inference.
 * @return An integer status code indicating the success or failure of the inference operation.
 * 
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 *
 * 
 * @attention Implementation Note: This function is called by the Rust engine to perform inference.
 * In creating your own inference runner, you should implement this function to execute the inference process
 * using the provided input tensors and return the appropriate status code.
 * input_tensors and error are passed in from the Rust side, and you should NOT CONSUME or FREE them.
 * The Rust side will handle their memory management. You should only read from these structures and not attempt to free or modify them.
 * They may be allocated by the caller rather than with the rs_infer_* helpers (the Rust crate points them straight at its own
 * buffers), and they are only valid until this function returns: copy whatever you need before returning, including for
 * the asynchronous call. Tensor names are NUL-terminated, and name_length excludes the terminator.
 * If you need to return results, use the rs_inference_runner_get_results function to retrieve the inference results.
 * If you need to return an error message, populate the RSInferError structure pointed to by the error parameter, 
 * but do not free it. The Rust side will handle the memory management of the error structure.
 */
BACKEND_EXPORT int rs_inference_runner_infer(RSInferenceRunner* runner, RSInferTensorArray* input_tensors, uint64_t* request_id, RSInferError* error);
/**
 * Performs asynchronous inference using the provided RSInferenceRunner instance and input tensors.
 * @param runner: Pointer to the RSInferenceRunner instance to be used for inference.
 * @param input_tensors: Pointer to an RSInferTensorArray containing the input tensors for inference.
 * @param request_id: Out parameter, must not be NULL. On success it receives the id of this request, which
 * rs_inference_runner_get_results takes to wait for and return this request's outputs. It is set to 0 on
 * failure; 0 never names a request.
 * @param error: Pointer to an RSInferError structure to capture any errors during inference.
 * @return An integer status code indicating the success or failure of the asynchronous inference operation.
 * 
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 *
 * @attention Implementation Note: This function is called by the Rust engine to perform asynchronous inference.
 * In creating your own inference runner, you should implement this function to execute the inference process
 * using the provided input tensors and return the appropriate status code.
 * input_tensors and error are passed in from the Rust side, and you should NOT CONSUME or FREE them.
 * The Rust side will handle their memory management. You should only read from these structures and not attempt to free or modify them.
 * They may be allocated by the caller rather than with the rs_infer_* helpers (the Rust crate points them straight at its own
 * buffers), and they are only valid until this function returns: copy whatever you need before returning, including for
 * the asynchronous call. Tensor names are NUL-terminated, and name_length excludes the terminator.
 * If you need to return results, use the rs_inference_runner_get_results function to retrieve the inference results.
 * If you need to return an error message, populate the RSInferError structure pointed to by the error parameter, 
 * but do not free it. The Rust side will handle the memory management of the error structure.
 */
BACKEND_EXPORT int rs_inference_runner_infer_async(RSInferenceRunner* runner, RSInferTensorArray* input_tensors, uint64_t* request_id, RSInferError* error);
/**
 * Retrieves the results of one inference request from the provided RSInferenceRunner instance.
 * @param runner: Pointer to the RSInferenceRunner instance from which to retrieve results.
 * @param request_id: Id returned by rs_inference_runner_infer or rs_inference_runner_infer_async on this runner.
 * Waits for that request to finish if it is still running. Each request's results are returned once: a second
 * call with the same id, or an id this runner never returned, fails as an invalid argument.
 * Results may be retrieved in any order and from any thread, independently of other requests.
 * A request that failed while running asynchronously is reported here, as the error for its id.
 * Results that are never retrieved stay stored until the runner is destroyed.
 * @param error: Pointer to an RSInferError structure to capture any errors during retrieval.
 * @return Pointer to an RSInferTensorArray containing the inference results, or nullptr if retrieval fails.
 * 
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 * 
 * Implementation Note: This function is called by the Rust engine to retrieve inference results.
 * In creating your own inference runner, you should implement this function to return the results of the inference process.
 * The returned RSInferTensorArray should be allocated and populated with the inference results.
 * The Rust side will handle the memory management of the returned RSInferTensorArray, so you should not free it.
 * If you encounter an error while retrieving results, you can populate the RSInferError structure pointed to by the error parameter,
 * but do not free it. The Rust side will handle the memory management of the error structure.
 */
BACKEND_EXPORT RSInferTensorArray* rs_inference_runner_get_results(RSInferenceRunner* runner, uint64_t request_id, RSInferError* error);
/**
 * Retrieves the input tensor information from the provided RSInferenceRunner instance.
 * @param runner: Pointer to the RSInferenceRunner instance from which to retrieve input tensor information
 * @param error: Pointer to an RSInferError structure to capture any errors during retrieval
 * @return Pointer to an RSInferTensorArray containing the input tensor information, or nullptr if retrieval fails.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 *
 * @attention Implementation Note: This function is called by the Rust engine to describe every model input, in model order.
 * Return one RSInferTensor per input with its name, data type and shape. Use -1 for a dynamic dimension, and an empty
 * shape when even the rank is unknown. Leave each tensor's data array empty (length 0); it carries no tensor data.
 * The returned RSInferTensorArray must be freshly allocated with the rs_infer_* helpers; the caller takes ownership and
 * frees it with rs_infer_tensorarray_destroy, so do not free or reuse it.
 * If you encounter an error, return nullptr and populate the RSInferError structure pointed to by the error parameter,
 * but do not free it. The Rust side will handle the memory management of the error structure.
 */
BACKEND_EXPORT RSInferTensorArray* rs_inference_runner_get_input_tensors_info(RSInferenceRunner* runner, RSInferError* error);
/**
 * Retrieves the output tensor information from the provided RSInferenceRunner instance.
 * @param runner: Pointer to the RSInferenceRunner instance from which to retrieve output tensor information
 * @param error: Pointer to an RSInferError structure to capture any errors during retrieval
 * @return Pointer to an RSInferTensorArray containing the output tensor information, or nullptr if retrieval fails.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 *
 * @attention Implementation Note: Same contract as rs_inference_runner_get_input_tensors_info, for the model outputs:
 * one RSInferTensor per output with name, data type and shape (-1 for dynamic dimensions, empty for an unknown rank),
 * an empty data array, and a freshly allocated array that the caller frees with rs_infer_tensorarray_destroy.
 */
BACKEND_EXPORT RSInferTensorArray* rs_inference_runner_get_output_tensors_info(RSInferenceRunner* runner, RSInferError* error);
/**
 * Retrieves the JSON configuration string from the provided RSInferenceRunner instance.
 * @param runner: Pointer to the RSInferenceRunner instance from which to retrieve the JSON configuration string
 * @param error: Pointer to an RSInferError structure to capture any errors during retrieval
 * @return Pointer to a dynamically allocated string containing the JSON configuration, or nullptr if retrieval fails.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently, so ensure that your implementation is safe for concurrent execution.
 *
 * @attention Implementation Note: This function is called by the Rust engine to retrieve the JSON configuration string.
 * In creating your own inference runner, you should implement this function to return the JSON configuration string associated with the runner.
 * The returned string should be dynamically allocated and must be freed by the caller using rs_infer_string_free.
 * If you encounter an error while retrieving the JSON configuration, you can populate the RSInferError structure pointed to by the error parameter, 
 * but do not free it. The Rust side will handle the memory management of the error structure.
 */
BACKEND_EXPORT char* rs_inference_runner_get_json_config(RSInferenceRunner* runner, RSInferError* error);

// ----------------------------------------------------------------------------
// Device buffers
//
// Device buffers let inputs and outputs stay in device memory (CUDA, OpenCL,
// Level Zero, Vulkan, D3D12) instead of going through host RSInferTensorArray
// copies. Buffers are opaque and owned by the bridge. Any runner of the same
// bridge can use a buffer, so the output of one model can feed another (for
// example the stages of an LLM pipeline) without leaving the device.
//
// Every extensible struct below starts with struct_size, which the caller sets
// to sizeof(the struct) as it was compiled. The bridge reads only the fields
// that fit in struct_size and treats any missing trailing field as zero. New
// fields are only ever appended, and each union has a fixed size (_reserved),
// so adding a memory kind never moves an existing field.
//
// Status codes: functions returning int return 0 on success. Otherwise they
// return a non-zero error code and fill *error, as the runner functions above do.
// ----------------------------------------------------------------------------

/**
 * Where a buffer's memory lives.
 *
 * Append-only: a new kind gets a new value, and values are never reused or renumbered.
 * Capability masks (rs_inference_runner_get_memory_caps) use bit RSINFER_MEMORY_KIND_BIT(kind),
 * so there can be at most 32 kinds.
 */
typedef enum RSInferMemoryKind {
    RSInferMemory_Host          = 0,    // Pageable or pinned host memory.
    RSInferMemory_Cuda          = 1,    // CUDA device memory (cudaMalloc).
    RSInferMemory_OpenCL        = 2,    // OpenCL cl_mem (OpenVINO GPU plugin).
    RSInferMemory_LevelZero     = 3,    // Level Zero USM device memory (OpenVINO GPU / NPU).
    RSInferMemory_Vulkan        = 4,    // Vulkan VkBuffer (ncnn).
    RSInferMemory_D3D12         = 5     // Direct3D 12 resource (ONNX Runtime DirectML).
} RSInferMemoryKind;

// Bit for one memory kind in a capability mask.
#define RSINFER_MEMORY_KIND_BIT(kind) (1u << (unsigned int)(kind))

/**
 * A native device context that the caller already owns, passed to rs_inference_runner_create_ex
 * so that the runner and the caller's own GPU code share one context, device and (optionally) queue.
 *
 * Set struct_size to sizeof(RSInferExternalContext) and kind to the member of u that is filled in.
 * All handles are borrowed: the bridge never releases them, and the caller must keep them alive
 * until every runner and buffer created on them has been destroyed.
 */
typedef struct RSInferExternalContext {
    size_t struct_size;
    RSInferMemoryKind kind;
    union {
        struct {
            int device;                 // CUDA device ordinal.
            void* stream;               // cudaStream_t to order work after, or NULL for the runner's own streams.
        } cuda;
        struct {
            void* cl_context;           // cl_context.
            void* cl_queue;             // cl_command_queue, or NULL to let the runner create one.
        } opencl;
        struct {
            void* ze_context;           // ze_context_handle_t.
            void* ze_device;            // ze_device_handle_t.
        } level_zero;
        struct {
            void* vk_instance;          // VkInstance.
            void* vk_physical_device;   // VkPhysicalDevice.
            void* vk_device;            // VkDevice.
            uint32_t queue_family;      // Compute queue family index on vk_device.
        } vulkan;
        struct {
            void* d3d12_device;         // ID3D12Device*.
            void* command_queue;        // ID3D12CommandQueue*, or NULL to let the runner create one.
        } d3d12;
        uint64_t _reserved[8];          // Fixes the union's size; never read.
    } u;
} RSInferExternalContext;

/**
 * Creates a runner like rs_inference_runner_create, on a native context the caller already owns.
 * JSON cannot carry pointers, so the context is passed separately.
 * @param model_path: Same as rs_inference_runner_create.
 * @param json_config_str: Same as rs_inference_runner_create. A device chosen in the JSON must match the context.
 * @param context: The caller's native context, or NULL to behave exactly like rs_inference_runner_create.
 * @param error: Pointer to an RSInferError structure to capture any errors during creation.
 * @return Pointer to the created RSInferenceRunner instance, or nullptr if creation fails. A context kind the
 * backend cannot use (see rs_inference_runner_get_memory_caps) fails as an invalid argument.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 *
 * @attention Implementation Note: Borrow the context's handles and never release them. Read only the first
 * context->struct_size bytes of the structure. DO NOT CONSUME or FREE model_path, json_config_str, context or error.
 */
BACKEND_EXPORT RSInferenceRunner* rs_inference_runner_create_ex(const char* model_path, const char* json_config_str,
    const RSInferExternalContext* context, RSInferError* error);

/**
 * Reports which memory kinds a runner can allocate and import.
 * @param runner: Pointer to the RSInferenceRunner instance to query.
 * @param alloc_kinds: Out parameter, must not be NULL. Receives a mask of RSINFER_MEMORY_KIND_BIT(kind) for every
 * kind rs_inference_buffer_alloc accepts on this runner.
 * @param import_kinds: Out parameter, must not be NULL. Receives the same kind of mask for rs_inference_buffer_import.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT int rs_inference_runner_get_memory_caps(RSInferenceRunner* runner,
    uint32_t* alloc_kinds, uint32_t* import_kinds, RSInferError* error);

/**
 * An opaque, bridge-owned block of memory on one device.
 *
 * A buffer belongs to the bridge's device context, not to the runner that created it: it can be used by any
 * runner of the same bridge and may outlive the runner that created it. It must be destroyed before the
 * bridge library is unloaded, and before the caller's context if it was created with rs_inference_runner_create_ex.
 */
typedef struct RSInferBuffer RSInferBuffer;

/**
 * Allocates a buffer on the runner's device.
 * @param runner: Pointer to the RSInferenceRunner instance whose device and context the buffer is allocated on.
 * @param kind: Memory kind to allocate. Must be in the runner's alloc_kinds mask.
 * @param bytes: Size in bytes. Must not be 0.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return The new buffer, to be released with rs_inference_buffer_destroy, or nullptr on failure.
 * Its contents are uninitialized.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT RSInferBuffer* rs_inference_buffer_alloc(RSInferenceRunner* runner,
    RSInferMemoryKind kind, size_t bytes, RSInferError* error);

/**
 * Describes memory owned by someone else, for importing it (rs_inference_buffer_import) or
 * exporting a buffer's handle (rs_inference_buffer_native_handle).
 *
 * Set struct_size to sizeof(RSInferExternalMemory) and kind to the member of u that is filled in.
 * bytes comes before u so that u can grow without moving it.
 */
typedef struct RSInferExternalMemory {
    size_t struct_size;
    RSInferMemoryKind kind;
    size_t bytes;                       // Size of the memory in bytes.
    union {
        struct {
            void* ptr;                  // Device pointer (CUdeviceptr / cudaMalloc result).
            int device;                 // CUDA device ordinal that owns ptr.
        } cuda;
        struct {
            void* cl_mem;               // cl_mem.
            void* cl_context;           // cl_context that owns cl_mem.
        } opencl;
        struct {
            void* usm_ptr;              // USM device pointer.
            void* ze_context;           // ze_context_handle_t that owns usm_ptr.
            void* ze_device;            // ze_device_handle_t the memory is resident on.
        } level_zero;
        struct {
            uint64_t vk_buffer;         // VkBuffer.
            uint64_t offset;            // Byte offset of the memory inside vk_buffer.
            void* vk_device;            // VkDevice that owns vk_buffer.
        } vulkan;
        struct {
            void* resource;             // ID3D12Resource* (a buffer resource).
        } d3d12;
        struct {
            void* ptr;                  // Host pointer.
        } host;
        uint64_t _reserved[8];          // Fixes the union's size; never read.
    } u;
} RSInferExternalMemory;

/**
 * Wraps memory the caller already owns in a buffer, without copying it.
 * @param runner: Pointer to the RSInferenceRunner instance whose device the memory must be on.
 * @param memory: The memory to wrap. Its kind must be in the runner's import_kinds mask.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return The new buffer, to be released with rs_inference_buffer_destroy, or nullptr on failure.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 *
 * @attention The memory stays owned by the caller: destroying the buffer does not free it, and the caller
 * must keep it alive until the buffer has been destroyed and every request using it has finished. Read only the first memory->struct_size bytes.
 */
BACKEND_EXPORT RSInferBuffer* rs_inference_buffer_import(RSInferenceRunner* runner,
    const RSInferExternalMemory* memory, RSInferError* error);

/**
 * Releases the caller's reference to a buffer, without blocking. NULL is ignored.
 * The bridge holds its own reference on every buffer an in-flight request or copy uses, on any runner,
 * so destroying a buffer early is safe: the memory is freed once no such request still uses it.
 * Memory the bridge allocated is freed; imported memory is left to its owner.
 * @param buffer: The buffer to release. The caller must not use it afterwards.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE, but a buffer must be destroyed only once, and not while
 * another thread is passing it to a new call.
 */
BACKEND_EXPORT void rs_inference_buffer_destroy(RSInferBuffer* buffer);

/**
 * Describes a buffer.
 * Set struct_size to sizeof(RSInferBufferInfo) before calling rs_inference_buffer_get_info.
 */
typedef struct RSInferBufferInfo {
    size_t struct_size;
    RSInferMemoryKind kind;             // Memory kind.
    int device;                         // Backend device ordinal, or -1 for host memory.
    size_t bytes;                       // Size in bytes.
    int imported;                       // Non-zero if the memory belongs to the caller (rs_inference_buffer_import).
} RSInferBufferInfo;

/**
 * Reports a buffer's kind, device and size.
 * @param buffer: The buffer to describe.
 * @param info: Out parameter, must not be NULL, with struct_size set. Only the first info->struct_size bytes are written.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT int rs_inference_buffer_get_info(const RSInferBuffer* buffer, RSInferBufferInfo* info, RSInferError* error);

/**
 * Copies host memory into a buffer, and blocks until the copy has finished.
 * @param buffer: Destination buffer.
 * @param offset: Byte offset in the buffer to write at. offset + bytes must not exceed the buffer's size.
 * @param host: Source host memory, at least bytes long. Only read during the call.
 * @param bytes: Number of bytes to copy.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 * Uploading into a range that an in-flight request or copy reads or writes gives undefined contents:
 * wait for those requests first.
 */
BACKEND_EXPORT int rs_inference_buffer_upload(RSInferBuffer* buffer, size_t offset,
    const void* host, size_t bytes, RSInferError* error);

/**
 * Copies part of a buffer into host memory, and blocks until the copy has finished.
 * The copy is ordered after any in-flight request or copy still writing the buffer, as with
 * rs_inference_runner_copy_buffer, so it returns the data those requests produce.
 * @param buffer: Source buffer.
 * @param offset: Byte offset in the buffer to read from. offset + bytes must not exceed the buffer's size.
 * @param host: Destination host memory, at least bytes long.
 * @param bytes: Number of bytes to copy.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code. A failed in-flight writer is not reported here: its
 * error belongs to its own request id.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT int rs_inference_buffer_download(const RSInferBuffer* buffer, size_t offset,
    void* host, size_t bytes, RSInferError* error);

/**
 * Exports a buffer's native handle so other code (the caller's CUDA, OpenCL, Level Zero, Vulkan or D3D12 code)
 * can read or write it directly.
 * @param buffer: The buffer to export.
 * @param out: Out parameter, must not be NULL, with struct_size set. Receives the kind, size and handle.
 * Only the first out->struct_size bytes are written.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 * The handle is borrowed: it stays valid until the buffer is destroyed and must not be freed by the caller.
 * Work the caller does on it is not ordered with the bridge's requests: wait for requests that use the
 * buffer before touching it, and finish the caller's own work before passing the buffer to a new request.
 */
BACKEND_EXPORT int rs_inference_buffer_native_handle(RSInferBuffer* buffer,
    RSInferExternalMemory* out, RSInferError* error);

/**
 * Binds one model input or output to a region of a buffer.
 * Set struct_size to sizeof(RSInferBufferTensor). Functions take arrays of pointers to this struct,
 * so a caller compiled against a different struct size is never indexed with the wrong stride.
 */
typedef struct RSInferBufferTensor {
    size_t struct_size;
    const char* name;                   // Tensor name, NUL-terminated.
    size_t name_length;                 // Length of name, excluding the terminator.
    RSInferDataType dtype;              // Element type. Must match the model's tensor.
    const long long* shape;             // Dimensions, rank entries long. No -1 for inputs.
    size_t rank;                        // Number of dimensions.
    RSInferBuffer* buffer;              // Memory holding the tensor's elements, densely packed in row-major order.
    size_t offset;                      // Byte offset of the first element inside buffer.
} RSInferBufferTensor;

/**
 * Resolves the output names, data types and shapes that the given input shapes produce, so output
 * buffers can be sized before rs_inference_runner_infer_buffers.
 * @param runner: Pointer to the RSInferenceRunner instance to query.
 * @param inputs: Array of n_inputs pointers, one per model input. Only name, dtype, shape and rank are read;
 * buffer may be NULL.
 * @param n_inputs: Number of entries in inputs.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return One RSInferTensor per output, in the format of rs_inference_runner_get_output_tensors_info (empty data,
 * freshly allocated, freed by the caller with rs_infer_tensorarray_destroy), or nullptr on failure.
 * A dimension that depends on input values rather than shapes stays -1: allocate for the profile maximum there.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT RSInferTensorArray* rs_inference_runner_resolve_output_shapes(RSInferenceRunner* runner,
    const RSInferBufferTensor* const* inputs, size_t n_inputs, RSInferError* error);

/**
 * Runs inference reading inputs from buffers and writing outputs straight into buffers.
 * @param runner: Pointer to the RSInferenceRunner instance to run.
 * @param inputs: Array of n_inputs pointers, one per model input.
 * @param n_inputs: Number of entries in inputs.
 * @param outputs: Array of n_outputs pointers, one per model output, each large enough for its resolved shape.
 * @param n_outputs: Number of entries in outputs.
 * @param async: 0 to return once the outputs have been written; non-zero to return as soon as the request is queued.
 * @param request_id: Out parameter, must not be NULL. Receives the request's id, or 0 on failure. In both modes the
 * id stays held until it is released by rs_inference_runner_wait (which returns at once for a finished request)
 * or rs_inference_runner_get_results, so a synchronous caller must still release it.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 * The tensor structs and names are only read during the call. The bridge holds its own reference on each
 * buffer until the request finishes, so destroying one early is safe. Buffers on a device other than the runner's are rejected
 * unless the runner was created with "cross_device_inputs": "copy", in which case inputs are copied as with
 * rs_inference_runner_copy_buffer. Reading or writing a buffer the request writes, before the request finishes,
 * gives undefined contents.
 */
BACKEND_EXPORT int rs_inference_runner_infer_buffers(RSInferenceRunner* runner,
    const RSInferBufferTensor* const* inputs, size_t n_inputs,
    const RSInferBufferTensor* const* outputs, size_t n_outputs,
    int async, uint64_t* request_id, RSInferError* error);

/**
 * Waits until a buffer request (rs_inference_runner_infer_buffers or rs_inference_runner_copy_buffer) has finished
 * writing its outputs, then releases its id.
 * @param runner: Pointer to the RSInferenceRunner instance that returned the id.
 * @param request_id: Id of the request to wait for.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 if the request succeeded, otherwise its error code with its error in *error. An id this runner never
 * returned, or one already released, fails as an invalid argument.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 * rs_inference_runner_get_results also accepts a buffer request: it waits the same way and returns host copies of
 * the outputs. Each id is released exactly once, by either function.
 */
BACKEND_EXPORT int rs_inference_runner_wait(RSInferenceRunner* runner, uint64_t request_id, RSInferError* error);

/**
 * Copies a byte range between two buffers of the same bridge, which may be on different devices.
 * @param runner: Pointer to the RSInferenceRunner instance that issues the copy. dst must be on its device.
 * @param dst: Destination buffer.
 * @param dst_offset: Byte offset in dst. dst_offset + bytes must not exceed dst's size.
 * @param src: Source buffer, on any device.
 * @param src_offset: Byte offset in src. src_offset + bytes must not exceed src's size.
 * @param bytes: Number of bytes to copy.
 * @param async: 0 to return once the copy has finished; non-zero to return as soon as it is queued.
 * @param request_id: Out parameter, must not be NULL. Receives the copy's id, or 0 on failure, released by
 * rs_inference_runner_wait as for rs_inference_runner_infer_buffers.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 * Uses a peer-to-peer copy (NVLink / PCIe P2P, Level Zero peer access) when the devices allow it and stages through
 * host memory otherwise (see rs_inference_buffer_copy_path). The copy is ordered after any in-flight request still
 * writing src. Overlapping ranges of the same buffer give undefined contents.
 */
BACKEND_EXPORT int rs_inference_runner_copy_buffer(RSInferenceRunner* runner,
    RSInferBuffer* dst, size_t dst_offset,
    const RSInferBuffer* src, size_t src_offset, size_t bytes,
    int async, uint64_t* request_id, RSInferError* error);

/**
 * Reports how a copy from src's device to dst's device would travel.
 * @param dst: Destination buffer.
 * @param src: Source buffer.
 * @param is_peer: Out parameter, must not be NULL. Set to 1 for a direct peer-to-peer copy (also when both buffers
 * are on the same device), or 0 when the copy is staged through host memory.
 * @param error: Pointer to an RSInferError structure to capture any errors.
 * @return 0 on success, otherwise an error code.
 *
 * @attention THIS FUNCTION MUST BE THREAD-SAFE: It may be called from multiple threads concurrently.
 */
BACKEND_EXPORT int rs_inference_buffer_copy_path(const RSInferBuffer* dst, const RSInferBuffer* src,
    int* is_peer, RSInferError* error);

#ifdef __cplusplus
}
#endif

#endif // RS_INFERENCE_H
