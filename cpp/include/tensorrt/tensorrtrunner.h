#pragma once

#include "common/requestcompletions.h"
#include "common/tensor.h"
#include "devicebuffer.h"

#include "argsParser.h"
#include "buffers.h"
#include "common.h"
#include "logger.h"
#include "parserOnnxConfig.h"

#include "NvInfer.h"
#include <cuda_runtime_api.h>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <expected>

namespace rsinfer
{
    using namespace nvinfer1;

    struct RunnerParams
    {
        int32_t dlaCore{ -1 };               //!< Specify the DLA core to run network on.
        // Legacy compatibility fields. TensorRT 11 uses strongly typed networks,
        // so these do not override the ONNX graph's tensor precision.
        bool int8{ false };
        bool fp16{ false };
        bool bf16{ false };
        std::vector<std::string> dataDirs; //!< Directory paths where sample data files are stored
        std::vector<std::string> inputTensorNames;
        std::vector<std::string> outputTensorNames;
        std::string timingCacheFile; //!< Path to timing cache file
        std::string onnxFileName;  //!< REQUIRED: Model file in ONNX format.
        uint32_t nContexts{ 1 };  //!< Number of contexts tensorrt will generate
        bool dynamic{ false };
        //! Record each context's copy-in, execution and copy-out as a CUDA graph
        //! and replay it while the input shapes stay the same. A context whose
        //! engine cannot be captured falls back to plain enqueueV3.
        bool cudaGraph{ true };

        // TensorRT builder configuration. Empty optionals preserve TensorRT defaults.
        std::vector<nvinfer1::BuilderFlag> builderFlags;
        std::optional<int32_t> builderOptimizationLevel;
        std::optional<int32_t> avgTimingIterations;
        std::optional<int32_t> maxAuxStreams;
        std::optional<int32_t> maxThreads;
        std::optional<uint32_t> tacticSources;
        std::optional<nvinfer1::ProfilingVerbosity> profilingVerbosity;
        std::optional<nvinfer1::EngineCapability> engineCapability;
        std::optional<nvinfer1::HardwareCompatibilityLevel> hardwareCompatibilityLevel;
        std::optional<nvinfer1::DeviceType> defaultDeviceType;
        std::optional<nvinfer1::RuntimePlatform> runtimePlatform;
        std::optional<nvinfer1::TilingOptimizationLevel> tilingOptimizationLevel;
        std::optional<int64_t> tilingL2Limit;
        std::vector<std::pair<nvinfer1::PreviewFeature, bool>> previewFeatures;
        std::vector<std::string> pluginsToSerialize;
        std::map<std::string, nvinfer1::DeviceType> layerDeviceTypes;
        bool allowGpuFallback{ true };
        std::map<nvinfer1::MemoryPoolType, size_t> memoryPoolLimits;

        // Optional engine cache path overrides the default model-derived filename.
        std::string engineFile;

        //! Optimization profile shapes per input tensor, as given in the "profile" config.
        //! Kept so the effective configuration can be reported back.
        struct ProfileDims
        {
            nvinfer1::Dims min, opt, max;
        };
        std::map<std::string, ProfileDims> profile;

        //! CUDA device the runner, its slots and its Cuda buffers live on ("device_id").
        int device{ 0 };
        //! Caller's stream from rs_inference_runner_create_ex; borrowed, may be null.
        //! Buffer requests wait for work already queued on it.
        cudaStream_t externalStream{ nullptr };
        //! "cross_device_inputs": "copy". Accept Cuda buffers on other devices.
        bool crossDeviceInputs{ false };
    };

    //! Copies a shape in from any integer type, so callers never alias it.
    //! Throws std::invalid_argument for a rank above Dims::MAX_DIMS, or a null
    //! shape with a non-zero rank. `name` is only used in the message.
    template <class Dim>
    nvinfer1::Dims make_dims(std::string_view name, const Dim* shape, size_t rank)
    {
        if (rank > static_cast<size_t>(nvinfer1::Dims::MAX_DIMS) || (rank && !shape))
            throw std::invalid_argument("Tensor '" + std::string(name) + "' has an invalid shape (rank "
                + std::to_string(rank) + ", at most " + std::to_string(nvinfer1::Dims::MAX_DIMS) + ")");
        nvinfer1::Dims dims{};
        dims.nbDims = static_cast<int32_t>(rank);
        for (size_t d = 0; d < rank; ++d)
            dims.d[d] = static_cast<int64_t>(shape[d]);
        return dims;
    }

    //! A tensor stored in a region of a buffer: the inputs and outputs the
    //! caller passes to a buffer request, and the outputs it hands back.
    //! name, shape and dtype match TensorView, so templates take either.
    struct BufferBinding
    {
        std::string_view name;
        nvinfer1::Dims shape{};
        rsinfer::DataType dtype{ rsinfer::DataType::FP32 };
        BufferRef buffer;  //!< may be empty for resolve_output_shapes
        size_t offset{ 0 };
        size_t bytes{ 0 }; //!< set on the outputs a request hands back
    };

    //! Outputs of a finished buffer request, with their resolved shapes. Each
    //! name points at the runner's own copy, and each reference keeps the
    //! output memory alive until the request id is released.
    using BufferOutputs = std::vector<BufferBinding>;

    //! Result of a finished copy_buffer request.
    struct CopyDone
    {
    };

    //! What a finished request stores under its id.
    using RequestResult = std::variant<std::vector<Tensor>, BufferOutputs, CopyDone>;

    //! Borrowed view of one input tensor. The runner reads `data` while the call
    //! that receives the view runs (it copies the bytes into pinned memory before
    //! returning, also for process_async), so the caller may free it afterwards.
    //! The shape is copied in, so views can be built from any integer type
    //! without aliasing it (see make()).
    struct TensorView
    {
        std::string_view name;
        nvinfer1::Dims shape{};
        rsinfer::DataType dtype{ rsinfer::DataType::FP32 };
        std::span<const unsigned char> data;

        //! Throws std::invalid_argument when the rank exceeds Dims::MAX_DIMS.
        template <class Dim>
        static TensorView make(std::string_view name, const Dim* shape, size_t rank, rsinfer::DataType dtype,
            std::span<const unsigned char> data)
        {
            return { name, make_dims(name, shape, rank), dtype, data };
        }
    };

    class TensorRTRunner
    {
    public:
        TensorRTRunner();
        ~TensorRTRunner();

        TensorRTRunner(const RunnerParams& params);

        // Not copyable or movable: execution slots point back at their runner,
        // and their execution contexts must not outlive its engine.
        TensorRTRunner(const TensorRTRunner& copy) = delete;
        TensorRTRunner& operator=(const TensorRTRunner& copy) = delete;
        TensorRTRunner(TensorRTRunner&& temp) = delete;
        TensorRTRunner& operator=(TensorRTRunner&& temp) = delete;

        bool build(const std::function<bool(IOptimizationProfile*)>& optimization = {});

        //! Runs inference and waits for it. Returns the request id that get()
        //! takes to return the outputs.
        uint64_t process(std::span<const TensorView> input_tensors);
        uint64_t process(const std::vector<Tensor>& input_tensors);

        //! Validates the inputs, copies them into an execution slot's pinned
        //! buffers and queues the work on the slot's stream before returning.
        //! Waits for a free slot when all n_contexts slots are busy. Returns the
        //! request id that get() takes to return the outputs.
        uint64_t process_async(std::span<const TensorView> input_tensors);
        uint64_t process_async(const std::vector<Tensor>& input_tensors);

        //! Returns the results of request `id`, waiting for it if it is still
        //! running. Each request's results are returned once. Throws
        //! std::invalid_argument for an id that is unknown or already fetched.
        void get(uint64_t id, std::vector<Tensor>& result);

        //! Runs a request on buffers. Inputs are copied from, and outputs written
        //! to, the given regions. Returns the request id, which wait() or get()
        //! releases, also when `async` is false.
        uint64_t process_buffers(std::span<const BufferBinding> inputs, std::span<const BufferBinding> outputs, bool async);

        //! Waits for a buffer or copy request and releases its id. Throws
        //! std::invalid_argument for a host request (use get) or an unknown id.
        void wait(uint64_t id);

        //! Output name, dtype and shape for these input shapes. Only name, shape
        //! and dtype of each input are read. Value-dependent dimensions stay -1.
        std::vector<Tensor> resolve_output_shapes(std::span<const BufferBinding> inputs);

        //! Copies `bytes` from `src` into `dst`, which must be Host or on this
        //! runner's device. Returns an id that wait() releases.
        uint64_t copy_buffer(const BufferRef& dst, size_t dst_offset, const BufferRef& src, size_t src_offset,
            size_t bytes, bool async);

        int device() const { return _params.device; }

        std::vector<int> get_input_shape(uint32_t index) const;
        std::vector<int> get_output_shape(uint32_t index) const;
        nvinfer1::DataType get_tensor_data_type(const std::string& name) const;
        size_t get_tensor_data_size(const nvinfer1::DataType& data_type) const;
        std::string get_input_tensor_name(uint32_t index) const;
        std::string get_output_tensor_name(uint32_t index) const;
        size_t get_number_of_inputs() const;
        size_t get_number_of_outputs() const;

        std::expected<std::vector<Tensor>, std::string> get_input_tensors_info() const;
        std::expected<std::vector<Tensor>, std::string> get_output_tensors_info() const;

        RunnerParams get_config() const;

        static nvinfer1::Dims vector_to_dims(const std::vector<int>& vec);

        static std::vector<int> dims_to_vector(const nvinfer1::Dims& dims);

    private:
        RunnerParams _params;

        std::shared_ptr<nvinfer1::IRuntime> _runtime;   //!< The TensorRT runtime used to deserialize the engine
        std::shared_ptr<nvinfer1::ICudaEngine> _engine; //!< The TensorRT engine used to run the network

        //! One engine I/O tensor, in engine order.
        struct IOTensor
        {
            std::string name;
            bool is_input{ false };
            nvinfer1::DataType type{ nvinfer1::DataType::kFLOAT };
        };

        //! Device buffer plus its pinned host staging buffer. Grown, never
        //! shrunk, so steady-state requests do no allocation.
        struct IOBuffer
        {
            void* device{ nullptr };
            void* host{ nullptr };
            size_t capacity{ 0 }; //!< Bytes allocated in both buffers.
            size_t bytes{ 0 };    //!< Bytes used by the current request.
            nvinfer1::Dims shape{}; //!< Resolved shape of the current request.

            //! Where copy-in reads from: `host` for host requests, the caller's
            //! buffer for buffer requests.
            const void* copy_src{ nullptr };
            //! Where copy-out writes to, likewise.
            void* copy_dst{ nullptr };
        };

        //! Everything one in-flight request needs: an execution context, its own
        //! stream, and persistent buffers for every I/O tensor (indexed like _io).
        struct Slot
        {
            TensorRTRunner* owner{ nullptr };
            std::unique_ptr<nvinfer1::IExecutionContext> context;
            cudaStream_t stream{ nullptr };
            std::vector<IOBuffer> buffers;

            //! Replayable copy-in + enqueueV3 + copy-out for `graph_key`.
            cudaGraphExec_t graph{ nullptr };
            //! Input shapes the graph (or the last direct run) was made for.
            std::vector<int64_t> graph_key;
            //! The last request ran directly with `graph_key`, so TensorRT has done
            //! its deferred work for these shapes and the next one may be captured.
            bool ran_direct{ false };
            //! Capture is not possible for this engine (or failed too often);
            //! this context always runs directly.
            bool graph_unsupported{ false };
            //! Captures that failed for reasons that may pass (e.g. out of memory).
            uint32_t transient_capture_failures{ 0 };
            //! Request id (completion ticket) of the async request running on this slot.
            uint64_t ticket{ 0 };

            //! Buffers the request in flight uses. Released on an API thread, or
            //! through defer_release from the stream callback.
            BufferRefs held;
            //! Outputs of the buffer request in flight; empty for host requests.
            std::optional<BufferOutputs> buffer_outputs;
            //! Records the caller's external stream so this slot can wait on it.
            cudaEvent_t external_ready{ nullptr };
        };

        std::vector<IOTensor> _io;
        std::vector<size_t> _input_order;  //!< _io indices in get_input_tensor_name order.
        std::vector<size_t> _output_order; //!< _io indices in get_output_tensor_name order.

        std::vector<std::unique_ptr<Slot>> _slots;
        std::queue<Slot*> _idle_slots;
        std::mutex _idle_slots_mut;
        std::condition_variable _idle_slots_cond;

        using Completions = RequestCompletions<RequestResult>;
        using Completion = Completions::Completion;
        Completions _completions; //!< Guarded by _completions_mut.
        std::mutex _completions_mut;
        std::condition_variable _completions_cond;

                //! Shape-only context for resolve_output_shapes; never enqueued.
        std::unique_ptr<nvinfer1::IExecutionContext> _shape_context;
        std::mutex _shape_mut;

        //! Stream for copy_buffer, so copies do not take an inference slot.
        cudaStream_t _copy_stream{ nullptr };
        std::mutex _copy_mut;

        //! Requests whose stream callback has not run yet; the destructor waits for them.
        int _inflight = 0;
        std::mutex _inflight_mut;
        std::condition_variable _inflight_cond;

        bool init_slots();
        void release_slots() noexcept;
        Slot* acquire_slot();
        void return_slot(Slot* slot) noexcept;
        //! Validates the inputs and queues copy-in, execution and copy-out on a
        //! slot's stream. Returns the slot, still owned by the caller.
        Slot* enqueue(std::span<const TensorView> input_tensors);
        void ensure_capacity(IOBuffer& buffer, size_t bytes);
        //! Queues copy-in, enqueueV3 and copy-out on the slot's stream.
        void record_work(Slot& slot);
        //! Runs the queued request through the slot's graph when possible.
        void launch(Slot& slot, std::vector<int64_t>&& key, bool buffers_moved);
        enum class CaptureResult { Captured, Unsupported, Transient };
        CaptureResult capture_graph(Slot& slot);
        static void destroy_graph(Slot& slot) noexcept;
        std::vector<Tensor> collect_outputs(const Slot& slot) const;
                //! The _io index of the input (or output) called `name`. Checks its data
        //! type, and marks it in `seen` so a second binding of it is rejected.
        size_t find_tensor(std::string_view name, rsinfer::DataType dtype, bool input, std::vector<bool>& seen) const;
        //! Sets the input shapes on `context`. Returns the _io index of each input.
        template <class Desc>
        std::vector<size_t> set_input_shapes(nvinfer1::IExecutionContext& context, std::span<const Desc> inputs) const;
        //! Sizes and binds the slot's buffers from the resolved shapes. Returns
        //! true if any buffer moved (which invalidates the slot's CUDA graph).
        bool size_buffers(Slot& slot);
        //! The CUDA graph key: input shapes, copy addresses and the cross-device flag.
        std::vector<int64_t> make_key(const Slot& slot, bool cross_device) const;
        //! The steps every request shares: take a slot, set shapes, size buffers,
        //! call `bind_copies` for the request's own memory, and launch.
        template <class Desc, class BindCopies>
        Slot* enqueue_with(std::span<const Desc> inputs, BindCopies&& bind_copies);
        //! enqueue() for buffer requests; the outputs go to slot->buffer_outputs.
        Slot* enqueue_buffers(std::span<const BufferBinding> inputs, std::span<const BufferBinding> outputs);
        //! Reserves an id, enqueues, and finishes the slot now (sync) or from
        //! the stream callback (async). Sync errors are thrown, not stored.
        template <class Enqueue>
        uint64_t run_on_slot(bool async, Enqueue&& enqueue);
        //! The request's result. Returns the slot and parks its references; safe
        //! on the callback thread.
        Completion finish_slot(Slot& slot, cudaError_t status) noexcept;
        //! Counts an in-flight request and registers `callback` on `stream`.
        void add_callback(cudaStream_t stream, cudaStreamCallback_t callback, void* data);
        void end_inflight() noexcept;
        //! Waits for `id`, then takes it. `for_wait` selects which result kinds
        //! are accepted; a wrong kind throws std::invalid_argument and stays stored.
        Completion take_completion(uint64_t id, bool for_wait);
        static std::vector<Tensor> download_outputs(const BufferOutputs& outputs);

        struct CopyContext
        {
            TensorRTRunner* runner;
            uint64_t ticket;
            BufferRefs held;
        };
        static void CUDART_CB on_copy_complete(cudaStream_t stream, cudaError_t status, void* user_data);
        uint64_t reserve_ticket();
        void complete_ticket(uint64_t ticket, Completion completion) noexcept;
        void cancel_ticket(uint64_t ticket) noexcept;
        static void CUDART_CB on_stream_complete(cudaStream_t stream, cudaError_t status, void* user_data);
        static std::vector<TensorView> views_of(const std::vector<Tensor>& tensors);

        bool construct_network(std::unique_ptr<nvinfer1::IBuilder>& builder, std::unique_ptr<nvinfer1::INetworkDefinition>& network, std::unique_ptr<nvinfer1::IBuilderConfig>& config,
            std::unique_ptr<nvonnxparser::IParser>& parser, std::unique_ptr<nvinfer1::ITimingCache>& timingCache);

        //!
        //! \brief Load plan file
        //! 
        bool load_engine(std::vector<char>& data);

        //!
        //! \brief Save engine to .plan file
        //! 
        bool save_engine_to_plan_file(nvinfer1::IHostMemory* plan);
    };
}

