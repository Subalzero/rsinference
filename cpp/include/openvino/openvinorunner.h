#ifndef OPENVINO_RUNNER_H
#define OPENVINO_RUNNER_H

#include "common/requestcompletions.h"
#include "common/tensor.h"
#include "ovbuffer.h"

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <mutex>
#include <expected>

#include "openvino/openvino.hpp"

namespace rsinfer
{
    struct OpenVINORunnerParams
    {
        std::string modelXmlPath; //!< Required OpenVINO IR XML model path.
        std::string modelWeightsPath; //!< Optional BIN weights path when it is not beside the XML.
        std::string device{ "CPU" }; //!< Device name, e.g. CPU, GPU, NPU, AUTO, or HETERO:...
        uint32_t numInferRequests{ 0 }; //!< 0 uses OpenVINO's optimal request count.

        // Portable performance and execution hints.
        //! LATENCY gives each request the whole device, which is fastest for
        //! single calls; THROUGHPUT splits it into streams for many concurrent
        //! requests (pair it with a higher num_infer_requests).
        std::optional<ov::hint::PerformanceMode> performanceMode{ ov::hint::PerformanceMode::LATENCY };
        std::optional<ov::element::Type> inferencePrecision{ ov::element::f32 };
        std::optional<ov::hint::ExecutionMode> executionMode;
        std::optional<ov::hint::Priority> modelPriority;
        std::optional<uint32_t> performanceHintNumRequests;

        // Common scheduling, profiling, and cache settings. Support depends on device/plugin.
        std::optional<ov::streams::Num> numStreams;
        std::optional<int32_t> inferenceNumThreads;
        std::optional<int32_t> compilationNumThreads;
        std::optional<ov::hint::SchedulingCoreType> schedulingCoreType;
        std::optional<bool> enableCpuPinning;
        std::optional<bool> enableHyperThreading;
        std::optional<bool> enableProfiling;
        std::optional<std::string> cacheDir;

        // Any additional common, plugin-specific, or future compile property.
        // Explicit fields above override matching entries in this map.
        ov::AnyMap compileProperties;

        //! A cl_context (and optionally a cl_command_queue) the caller owns, from
        //! rs_inference_runner_create_ex. Borrowed, never released. Requires a GPU device.
        void* externalClContext{ nullptr };
        void* externalClQueue{ nullptr };
    };

    //! Binds one model input or output to a region of a buffer. An empty name
    //! matches the tensor at the binding's position.
    struct OVBufferBinding
    {
        std::string_view name;
        ov::Shape shape;
        rsinfer::DataType dtype{ rsinfer::DataType::FP32 };
        OVBufferRef buffer;
        size_t offset{ 0 };
    };

    //! Where a buffer request left one output, for get() to read back.
    struct OVBufferOutput
    {
        std::string name;
        ov::Shape shape;
        rsinfer::DataType dtype{ rsinfer::DataType::FP32 };
        OVBufferRef buffer;
        size_t offset{ 0 };
        size_t bytes{ 0 };
    };
    using OVBufferOutputs = std::vector<OVBufferOutput>;

    //! Borrowed view of one input tensor. process() runs inference directly on
    //! `data`; process_async() copies it into the request's own buffer before
    //! returning. Either way the caller may free it once the call returns.
    //! An empty name matches the input at the view's position.
    struct OpenVINOInputView
    {
        std::string_view name;
        ov::Shape shape;
        rsinfer::DataType dtype{ rsinfer::DataType::FP32 };
        std::span<const unsigned char> data;
    };

    class OpenVINORunner
    {
    public:
        OpenVINORunner();
        ~OpenVINORunner();

        explicit OpenVINORunner(const OpenVINORunnerParams& params);
        OpenVINORunner(const std::string& xml_path, const std::string& default_device);

        // Not copyable or movable: each infer request's completion callback
        // points at its slot, which points back at this runner.
        OpenVINORunner(OpenVINORunner&& temp) = delete;
        OpenVINORunner& operator=(OpenVINORunner&& temp) = delete;
        OpenVINORunner(const OpenVINORunner& copy) = delete;
        OpenVINORunner& operator=(const OpenVINORunner& copy) = delete;

        std::vector<int> get_input_shape(uint32_t index) const;
        std::vector<int> get_output_shape(uint32_t index) const;
        std::string get_input_tensor_name(uint32_t index) const;
        std::string get_output_tensor_name(uint32_t index) const;
        size_t get_number_of_inputs() const;
        size_t get_number_of_outputs() const;
        ov::element::Type get_tensor_element_type(const std::string& tensor_name) const;
        rsinfer::DataType get_tensor_data_type(const std::string& tensor_name) const;
        size_t get_tensor_data_size(const rsinfer::DataType& data_type) const;

        std::expected<std::vector<rsinfer::Tensor>, std::string> get_input_tensors_info() const;
        std::expected<std::vector<rsinfer::Tensor>, std::string> get_output_tensors_info() const;

        OpenVINORunnerParams get_config() const;

        //! Runs inference on the caller's buffers (no input copy) and waits for it.
        //! Returns the request id that get() takes to return the outputs.
        uint64_t process(std::span<const OpenVINOInputView> input_tensors);
        uint64_t process(const std::vector<rsinfer::Tensor>& input_tensors);
        //! Validates the inputs, copies them into a free infer request's own
        //! buffers and starts it with start_async before returning. Waits for a
        //! free request when all of them are busy. Returns the request id that
        //! get() takes to return the outputs.
        uint64_t process_async(std::span<const OpenVINOInputView> input_tensors);
        uint64_t process_async(const std::vector<rsinfer::Tensor>& input_tensors);

        //! Returns the results of request `id`, waiting for it if it is still
        //! running. Each request's results are returned once. Throws
        //! std::invalid_argument for an id that is unknown or already fetched.
        void get(uint64_t id, std::vector<rsinfer::Tensor>& output_tensors);

        static std::vector<std::string> get_available_devices();
        static std::string get_device_name(const std::string& device);

        // ------------------------------------------------------------------
        // Device buffers
        // ------------------------------------------------------------------

        //! Masks of RSINFER_MEMORY_KIND_BIT for the kinds alloc_buffer and import_* accept.
        void memory_caps(uint32_t& alloc_kinds, uint32_t& import_kinds) const;
        OVBufferRef alloc_buffer(RSInferMemoryKind kind, size_t bytes);
        OVBufferRef import_host(void* ptr, size_t bytes);
        OVBufferRef import_opencl(void* cl_mem, void* cl_context, size_t bytes);

        //! Output names, types and shapes for inputs of the given shapes. Only
        //! name, shape and dtype of each binding are read.
        std::vector<rsinfer::Tensor> resolve_output_shapes(std::span<const OVBufferBinding> inputs) const;

        //! Runs inference from input buffers into output buffers. Returns the
        //! request id, which wait() or get() releases, also when `async` is false.
        uint64_t process_buffers(std::span<const OVBufferBinding> inputs, std::span<const OVBufferBinding> outputs, bool async);

        //! Waits for request `id` and releases it; throws its error if it failed.
        void wait(uint64_t id);

        //! Copies between two buffers, after any request still writing either of
        //! them. The copy is done when this returns; the id still has to be released.
        uint64_t copy_buffer(const OVBufferRef& dst, size_t dst_offset, const OVBufferRef& src, size_t src_offset, size_t bytes);

        //! GPU index of the device ("GPU.1" -> 1, "GPU" -> 0), or -1 for others.
        int device_index() const { return _device_index; }

    private:
        // Process-wide Core, intentionally never destroyed. A static ov::Core
        // would be destroyed from DllMain(DLL_PROCESS_DETACH) under the loader
        // lock; its destructor unloads device plugins (e.g. the GPU plugin) and
        // joins their worker threads, which deadlocks on Windows.
        static ov::Core& core();

        //! A copy has no outputs.
        struct CopyDone {};
        using RequestResult = std::variant<std::vector<rsinfer::Tensor>, OVBufferOutputs, CopyDone>;
        using Completions = RequestCompletions<RequestResult>;
        using Completion = Completions::Completion;

        //! One infer request plus the input buffers it owns for async runs.
        struct Slot
        {
            OpenVINORunner* owner{ nullptr };
            ov::InferRequest request;
            //! Used only for buffer requests, so their bindings never leak into a
            //! host request's outputs. Created the first time it is needed.
            ov::InferRequest buffer_request;
            //! The request the last start_async ran on.
            ov::InferRequest* running{ nullptr };
            //! Buffer request: every buffer it uses, released when it finishes.
            std::vector<OVBufferRef> held;
            //! Buffer request: where its outputs went; its completion result.
            OVBufferOutputs buffer_outputs;
            bool buffer_mode{ false };
            //! Per model input; reused while the shape and type stay the same.
            std::vector<ov::Tensor> owned_inputs;
            //! Request id (ticket) of the running async request. The completion callback only
            //! acts while `async_pending` is set, so a callback raised by a
            //! synchronous infer() (if the plugin does that) is ignored.
            uint64_t ticket{ 0 };
            bool async_pending{ false };
            //! start_async was called since the slot was last waited on.
            bool started_async{ false };
        };

        //! Takes the request's id (completion ticket) and counts it as an active call.
        uint64_t begin_request();
        void finish_request() noexcept;
        void complete_request(uint64_t ticket, Completion completion) noexcept;
        void cancel_request(uint64_t ticket) noexcept;

        Slot* acquire_slot();
        void return_slot(Slot* slot) noexcept;
        //! Validates the inputs and binds them to the slot's request: wrapping
        //! the caller's memory (borrow) or copying into the slot's own tensors.
        void bind_inputs(Slot& slot, std::span<const OpenVINOInputView> input_tensors, bool borrow);
        std::vector<rsinfer::Tensor> collect_outputs(Slot& slot) const;
        void on_async_complete(Slot& slot, std::exception_ptr error) noexcept;
        //! Ends a buffer request's writes and drops its buffers.
        void release_buffers(Slot& slot) noexcept;
        //! Binds buffers to the slot's buffer request and records its outputs.
        void bind_buffers(Slot& slot, std::span<const OVBufferBinding> inputs, std::span<const OVBufferBinding> outputs);
        //! A buffer region as a tensor of `type` and `shape`, sharing its memory.
        ov::Tensor buffer_view(const OVBufferBinding& binding, ov::element::Type type) const;
        //! The port index of the input (or output) a binding names.
        size_t port_index(std::string_view name, size_t position, bool input) const;
        std::vector<rsinfer::Tensor> download_outputs(const OVBufferOutputs& outputs) const;
        static std::vector<OpenVINOInputView> views_of(const std::vector<rsinfer::Tensor>& tensors);

        OpenVINORunnerParams _params;

        ov::CompiledModel _compiled_model;
        //! Kept only when an input is dynamic, for resolve_output_shapes.
        std::shared_ptr<ov::Model> _model;
        //! The GPU plugin's context, empty on other devices.
        ov::RemoteContext _context;
        void* _cl_context{ nullptr };
        int _device_index{ -1 };

        std::vector<std::unique_ptr<Slot>> _slots;
        std::queue<Slot*> _idle_slots;

        Completions _completions; //!< Results by request id; guarded by _completions_mut.

        std::mutex _idle_slots_mut;
        std::condition_variable _idle_slots_cond;

        std::mutex _completions_mut;
        std::condition_variable _completions_cond;
        size_t _active_calls{ 0 };
    };
}


#endif // OPENVINO_RUNNER_H
