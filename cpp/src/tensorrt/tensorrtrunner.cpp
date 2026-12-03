#include <stdexcept>

#include "tensorrtrunner.h"
#include "cudautil.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rsinfer
{
	namespace
	{
		//! Maps a TensorRT element type onto the public rsinfer::DataType enum.
		rsinfer::DataType to_inferrs_data_type(nvinfer1::DataType data_type) noexcept
		{
			switch (data_type)
			{
			case nvinfer1::DataType::kFLOAT: return rsinfer::DataType::FP32;
			case nvinfer1::DataType::kHALF:  return rsinfer::DataType::FP16;
			case nvinfer1::DataType::kINT8:  return rsinfer::DataType::INT8;
			case nvinfer1::DataType::kINT32: return rsinfer::DataType::INT32;
			case nvinfer1::DataType::kBOOL:  return rsinfer::DataType::BOOL;
			case nvinfer1::DataType::kUINT8: return rsinfer::DataType::UINT8;
			case nvinfer1::DataType::kFP8:   return rsinfer::DataType::FP8;
			case nvinfer1::DataType::kE8M0:  return rsinfer::DataType::E8M0;
			case nvinfer1::DataType::kINT64: return rsinfer::DataType::INT64;
			case nvinfer1::DataType::kBF16:  return rsinfer::DataType::BF16;
			case nvinfer1::DataType::kINT4:  return rsinfer::DataType::INT4;
			case nvinfer1::DataType::kFP4:   return rsinfer::DataType::FP4;
			default:                         return rsinfer::DataType::UNKNOWN;
			}
		}

		//! Stable 64-bit FNV-1a hash of the optimization profile, so each set of
		//! min/opt/max ranges gets its own cache file. std::hash is not used
		//! because its value is not guaranteed to be stable between builds.
		uint64_t profile_hash(const std::map<std::string, RunnerParams::ProfileDims>& profile)
		{
			uint64_t h = 14695981039346656037ull;
			auto mix = [&h](const void* bytes, size_t n)
			{
				const auto* p = static_cast<const unsigned char*>(bytes);
				for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
			};
			for (const auto& [name, dims] : profile)
			{
				mix(name.data(), name.size() + 1); // include the NUL as a separator
				for (const nvinfer1::Dims* d : { &dims.min, &dims.opt, &dims.max })
				{
					const int64_t rank = d->nbDims;
					mix(&rank, sizeof(rank));
					for (int32_t i = 0; i < d->nbDims; ++i)
					{
						const int64_t v = d->d[i];
						mix(&v, sizeof(v));
					}
				}
			}
			return h;
		}

		//! Transient graph capture failures after which a context stops trying.
		constexpr uint32_t kMaxTransientCaptureFailures = 3;

		int64_t volume(const nvinfer1::Dims& dims)
		{
			int64_t v = 1;
			for (int32_t i = 0; i < dims.nbDims; ++i)
				v *= dims.d[i];
			return v;
		}

		//! "<model>.engine" for static builds, "<model>.dynamic-<profile hash>.engine"
		//! for dynamic ones, so changing the profile never reuses an engine built
		//! for other shape ranges. Splits at the last '.', not the first, so
		//! "./models/foo.onnx" works.
		std::string engine_path_for(const RunnerParams& params)
		{
			const std::string& onnx_file = params.onnxFileName;
			const auto slash = onnx_file.find_last_of("/\\");
			const auto dot = onnx_file.rfind('.');
			const std::string base = (dot == std::string::npos || (slash != std::string::npos && dot < slash))
				? onnx_file
				: onnx_file.substr(0, dot);
			if (!params.dynamic)
				return base + ".engine";
			char hash[17];
			std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(profile_hash(params.profile)));
			return base + ".dynamic-" + hash + ".engine";
		}

		// The engine cache has no metadata sidecar, so it cannot prove that a
		// serialized plan was built with the current builder options. Only reuse
		// it when all build settings are at their defaults.
		bool has_builder_overrides(const RunnerParams& params)
		{
			return params.dlaCore != -1 || params.int8 || params.fp16 || params.bf16 || !params.builderFlags.empty()
				|| params.builderOptimizationLevel || params.avgTimingIterations || params.maxAuxStreams
				|| params.maxThreads || params.tacticSources || params.profilingVerbosity
				|| params.engineCapability || params.hardwareCompatibilityLevel || params.defaultDeviceType
				|| params.runtimePlatform || params.tilingOptimizationLevel || params.tilingL2Limit
				|| !params.previewFeatures.empty() || !params.pluginsToSerialize.empty()
				|| !params.layerDeviceTypes.empty() || !params.allowGpuFallback
				|| !params.memoryPoolLimits.empty() || !params.timingCacheFile.empty();
		}
	} // namespace

	TensorRTRunner::TensorRTRunner()
	{

	}

	TensorRTRunner::~TensorRTRunner()
	{
		// Stream callbacks of process_async requests still use `this`.
		{
			std::unique_lock<std::mutex> lock(_inflight_mut);
			_inflight_cond.wait(lock, [&]() { return _inflight == 0; });
		}
		release_slots();
	}

	TensorRTRunner::TensorRTRunner(const RunnerParams& params) :
		_params(params)
	{

	}

	bool TensorRTRunner::build(const std::function<bool(IOptimizationProfile*)>& optimization)
	{
		// The engine, contexts, streams and slot buffers all belong to one device.
		DeviceGuard device_guard(_params.device);
		auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(sample::gLogger.getTRTLogger()));
		if (!builder)
		{
			return false;
		}
		if (_params.maxThreads && !builder->setMaxThreads(*_params.maxThreads))
			return false;

		std::vector<char> plan_data;
		bool load_engine_success = false;
		if (!has_builder_overrides(_params) && load_engine(plan_data))
		{
			_runtime = std::shared_ptr<nvinfer1::IRuntime>(createInferRuntime(sample::gLogger.getTRTLogger()));
			if (_runtime)
			{
				_engine = std::shared_ptr<nvinfer1::ICudaEngine>(
					_runtime->deserializeCudaEngine(plan_data.data(), plan_data.size()));
			}

			if (_runtime && _engine)
			{
				sample::gLogInfo << "Loaded model from .engine file." << std::endl;
				load_engine_success = true;
			}
		}

		if (!load_engine_success)
		{
			auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
			if (!network)
			{
				return false;
			}

			auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
			if (!config)
			{
				return false;
			}

			for (const auto flag : _params.builderFlags)
				config->setFlag(flag);
			if (_params.builderOptimizationLevel)
				config->setBuilderOptimizationLevel(*_params.builderOptimizationLevel);
			if (_params.avgTimingIterations)
				config->setAvgTimingIterations(*_params.avgTimingIterations);
			if (_params.maxAuxStreams && !config->setMaxAuxStreams(*_params.maxAuxStreams))
				return false;
			if (_params.tacticSources && !config->setTacticSources(*_params.tacticSources))
				return false;
			if (_params.profilingVerbosity)
				config->setProfilingVerbosity(*_params.profilingVerbosity);
			if (_params.engineCapability)
				config->setEngineCapability(*_params.engineCapability);
			if (_params.hardwareCompatibilityLevel)
				config->setHardwareCompatibilityLevel(*_params.hardwareCompatibilityLevel);
			if (_params.defaultDeviceType)
				config->setDefaultDeviceType(*_params.defaultDeviceType);
			if (_params.runtimePlatform)
				config->setRuntimePlatform(*_params.runtimePlatform);
			if (_params.tilingOptimizationLevel && !config->setTilingOptimizationLevel(*_params.tilingOptimizationLevel))
				return false;
			if (_params.tilingL2Limit && !config->setL2LimitForTiling(*_params.tilingL2Limit))
				return false;
			for (const auto& [feature, enabled] : _params.previewFeatures)
				config->setPreviewFeature(feature, enabled);
			if (!_params.pluginsToSerialize.empty())
			{
				std::vector<const char*> plugin_paths;
				plugin_paths.reserve(_params.pluginsToSerialize.size());
				for (const auto& path : _params.pluginsToSerialize)
					plugin_paths.push_back(path.c_str());
				config->setPluginsToSerialize(plugin_paths.data(), static_cast<int32_t>(plugin_paths.size()));
			}
			for (const auto& [pool, size] : _params.memoryPoolLimits)
				config->setMemoryPoolLimit(pool, size);

			auto parser
				= std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, sample::gLogger.getTRTLogger()));
			if (!parser)
			{
				return false;
			}

			if (optimization)
			{
				nvinfer1::IOptimizationProfile* optimization_profile = builder->createOptimizationProfile();
				bool ret = optimization(optimization_profile);
				if (!ret)
				{
					return false;
				}
				config->addOptimizationProfile(optimization_profile);
			}

			auto timingCache = std::unique_ptr<nvinfer1::ITimingCache>();

			auto constructed = construct_network(builder, network, config, parser, timingCache);
			if (!constructed)
			{
				return false;
			}

			// CUDA stream used for profiling by the builder.
			auto profileStream = samplesCommon::makeCudaStream();
			if (!profileStream)
			{
				return false;
			}
			config->setProfileStream(*profileStream);

			std::unique_ptr<IHostMemory> plan{ builder->buildSerializedNetwork(*network, *config) };
			if (!plan)
			{
				return false;
			}

			if (save_engine_to_plan_file(plan.get()))
			{
				sample::gLogInfo << "Saved engine as plan file" << std::endl;
			}

			if (timingCache != nullptr && !_params.timingCacheFile.empty())
			{
				samplesCommon::updateTimingCacheFile(
					sample::gLogger.getTRTLogger(), _params.timingCacheFile, timingCache.get(), *builder);
			}

			_runtime = std::shared_ptr<nvinfer1::IRuntime>(createInferRuntime(sample::gLogger.getTRTLogger()));
			if (!_runtime)
			{
				return false;
			}

			_engine = std::shared_ptr<nvinfer1::ICudaEngine>(
				_runtime->deserializeCudaEngine(plan->data(), plan->size()));
			if (!_engine)
			{
				return false;
			}
		}

		if (_params.nContexts == 0)
		{
			return false;
		}
		if ((!_params.inputTensorNames.empty() && _params.inputTensorNames.size() != get_number_of_inputs()) ||
			(!_params.outputTensorNames.empty() && _params.outputTensorNames.size() != get_number_of_outputs()))
		{
			return false;
		}
		for (const auto& name : _params.inputTensorNames)
		{
			if (_engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kINPUT)
				return false;
		}
		for (const auto& name : _params.outputTensorNames)
		{
			if (_engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kOUTPUT)
				return false;
		}

		return init_slots();
	}

	bool TensorRTRunner::init_slots()
	{
		release_slots();
		_io.clear();
		_input_order.clear();
		_output_order.clear();

		for (int32_t i = 0, n = _engine->getNbIOTensors(); i < n; ++i)
		{
			const char* name = _engine->getIOTensorName(i);
			// Buffers are sized and filled as dense row-major tensors. Vectorized
			// or channel-last I/O formats need padded buffers and a different
			// data layout, so refuse them instead of reading or writing out of bounds.
			if (_engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR
				|| _engine->getTensorVectorizedDim(name) != -1)
			{
				sample::gLogError << "I/O tensor '" << name << "' uses the non-linear format "
					<< _engine->getTensorFormatDesc(name)
					<< "; only linear (row-major) I/O tensors are supported" << std::endl;
				return false;
			}
			_io.push_back({ name, _engine->getTensorIOMode(name) == TensorIOMode::kINPUT, _engine->getTensorDataType(name) });
		}
		auto index_of = [this](const std::string& name) -> std::optional<size_t>
		{
			for (size_t i = 0; i < _io.size(); ++i)
				if (_io[i].name == name) return i;
			return std::nullopt;
		};
		for (uint32_t i = 0, n = static_cast<uint32_t>(get_number_of_inputs()); i < n; ++i)
		{
			auto idx = index_of(get_input_tensor_name(i));
			if (!idx) return false;
			_input_order.push_back(*idx);
		}
		for (uint32_t i = 0, n = static_cast<uint32_t>(get_number_of_outputs()); i < n; ++i)
		{
			auto idx = index_of(get_output_tensor_name(i));
			if (!idx) return false;
			_output_order.push_back(*idx);
		}

		try
		{
			for (uint32_t i = 0; i < _params.nContexts; ++i)
			{
				auto slot = std::make_unique<Slot>();
				slot->owner = this;
				slot->context.reset(_engine->createExecutionContext());
				if (!slot->context)
				{
					release_slots();
					return false;
				}
				check_cuda(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
				check_cuda(cudaEventCreateWithFlags(&slot->external_ready, cudaEventDisableTiming), "cudaEventCreateWithFlags");
				slot->buffers.resize(_io.size());
				// Pre-allocate buffers for tensors whose shape is static, so the first
				// request does not pay for allocation. Dynamic ones grow on demand.
				for (size_t t = 0; t < _io.size(); ++t)
				{
					const nvinfer1::Dims dims = _engine->getTensorShape(_io[t].name.c_str());
					bool is_static = true;
					for (int32_t d = 0; d < dims.nbDims; ++d)
						is_static = is_static && dims.d[d] >= 0;
					if (is_static)
						ensure_capacity(slot->buffers[t], samplesCommon::getNbBytes(_io[t].type, volume(dims)));
				}
				_idle_slots.push(slot.get());
				_slots.push_back(std::move(slot));
			}
			// Shape queries get their own context, so they never disturb a slot.
			// User-managed allocation: it is never enqueued, so it needs no memory.
			_shape_context.reset(_engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
			if (!_shape_context)
			{
				release_slots();
				return false;
			}
			check_cuda(cudaStreamCreateWithFlags(&_copy_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
		}
		catch (const std::exception& e)
		{
			sample::gLogError << "Failed to create execution slots: " << e.what() << std::endl;
			release_slots();
			return false;
		}
		return true;
	}

	void TensorRTRunner::release_slots() noexcept
	{
		for (auto& slot : _slots)
		{
			if (slot->stream)
				cudaStreamSynchronize(slot->stream);
			destroy_graph(*slot);
			for (auto& buffer : slot->buffers)
			{
				if (buffer.device) cudaFree(buffer.device);
				if (buffer.host) cudaFreeHost(buffer.host);
				buffer = {};
			}
			slot->context.reset();
			if (slot->stream)
				cudaStreamDestroy(slot->stream);
			if (slot->external_ready)
				cudaEventDestroy(slot->external_ready);
			slot->held.clear();
			slot->buffer_outputs.reset();
		}
		_slots.clear();
		_idle_slots = {};
		_shape_context.reset();
		if (_copy_stream)
		{
			cudaStreamSynchronize(_copy_stream);
			cudaStreamDestroy(_copy_stream);
			_copy_stream = nullptr;
		}
	}

	void TensorRTRunner::ensure_capacity(IOBuffer& buffer, size_t bytes)
	{
		// TensorRT wants a valid address even for an empty tensor.
		const size_t needed = bytes == 0 ? 1 : bytes;
		if (needed <= buffer.capacity)
			return;
		// The slot is owned exclusively and its stream is idle, so the old
		// buffers are no longer in use.
		if (buffer.device) cudaFree(buffer.device);
		if (buffer.host) cudaFreeHost(buffer.host);
		buffer.device = nullptr;
		buffer.host = nullptr;
		buffer.capacity = 0;
		check_cuda(cudaMalloc(&buffer.device, needed), "cudaMalloc");
		check_cuda(cudaHostAlloc(&buffer.host, needed, cudaHostAllocDefault), "cudaHostAlloc");
		buffer.capacity = needed;
	}

	TensorRTRunner::Slot* TensorRTRunner::acquire_slot()
	{
		std::unique_lock<std::mutex> lock(_idle_slots_mut);
		if (_slots.empty())
			throw std::runtime_error("TensorRT runner has no execution contexts");
		_idle_slots_cond.wait(lock, [&]() { return !_idle_slots.empty(); });
		Slot* slot = _idle_slots.front();
		_idle_slots.pop();
		return slot;
	}

	void TensorRTRunner::return_slot(Slot* slot) noexcept
	{
		{
			std::lock_guard<std::mutex> lock(_idle_slots_mut);
			_idle_slots.push(slot);
		}
		_idle_slots_cond.notify_one();
	}

	size_t TensorRTRunner::find_tensor(std::string_view name, rsinfer::DataType dtype, bool input,
		std::vector<bool>& seen) const
	{
		const std::string role = input ? "Input" : "Output";
		for (size_t i : input ? _input_order : _output_order)
		{
			if (_io[i].name != name)
				continue;
			if (seen[i])
				throw std::invalid_argument(role + " tensor given twice: " + _io[i].name);
			if (dtype != to_inferrs_data_type(_io[i].type))
				throw std::invalid_argument(role + " tensor '" + _io[i].name + "' has a data type that does not match the engine");
			seen[i] = true;
			return i;
		}
		throw std::invalid_argument("Unknown " + std::string(input ? "input" : "output") + " tensor: " + std::string(name));
	}

	template <class Desc>
	std::vector<size_t> TensorRTRunner::set_input_shapes(nvinfer1::IExecutionContext& context,
		std::span<const Desc> inputs) const
	{
		auto dims_text = [](const nvinfer1::Dims& d)
		{
			std::string text = "[";
			for (int32_t i = 0; i < d.nbDims; ++i)
				text += (i ? ", " : "") + std::to_string(d.d[i]);
			return text + "]";
		};

		std::vector<bool> seen(_io.size(), false);
		std::vector<size_t> view_io;
		view_io.reserve(inputs.size());
		for (const Desc& input : inputs)
		{
			const size_t idx = find_tensor(input.name, input.dtype, true, seen);
			const char* name = _io[idx].name.c_str();
			if (!context.setInputShape(name, input.shape))
			{
				const int32_t profile = context.getOptimizationProfile();
				const auto min = _engine->getProfileShape(name, profile, nvinfer1::OptProfileSelector::kMIN);
				const auto max = _engine->getProfileShape(name, profile, nvinfer1::OptProfileSelector::kMAX);
				throw std::invalid_argument("Input '" + _io[idx].name + "' shape " + dims_text(input.shape)
					+ " is outside the optimization profile " + dims_text(min) + " to " + dims_text(max));
			}
			view_io.push_back(idx);
		}
		if (!context.allInputDimensionsSpecified())
			throw std::invalid_argument("Not all input shapes were given");
		return view_io;
	}

	bool TensorRTRunner::size_buffers(Slot& slot)
	{
		nvinfer1::IExecutionContext* context = slot.context.get();
		bool buffers_moved = false;
		for (size_t i = 0; i < _io.size(); ++i)
		{
			IOBuffer& buffer = slot.buffers[i];
			buffer.shape = context->getTensorShape(_io[i].name.c_str());
			for (int32_t d = 0; d < buffer.shape.nbDims; ++d)
			{
				if (buffer.shape.d[d] < 0)
					throw std::runtime_error("Unresolved dynamic dimension in tensor: " + _io[i].name);
			}
			buffer.bytes = samplesCommon::getNbBytes(_io[i].type, volume(buffer.shape));
			const void* previous = buffer.device;
			ensure_capacity(buffer, buffer.bytes);
			buffers_moved = buffers_moved || buffer.device != previous;
			if (!context->setTensorAddress(_io[i].name.c_str(), buffer.device))
				throw std::runtime_error("setTensorAddress failed for tensor: " + _io[i].name);
		}
		return buffers_moved;
	}

	std::vector<int64_t> TensorRTRunner::make_key(const Slot& slot, bool cross_device) const
	{
		// A CUDA graph replays exact shapes and addresses, so the key covers both.
		std::vector<int64_t> key;
		for (size_t i : _input_order)
		{
			const nvinfer1::Dims& shape = slot.buffers[i].shape;
			key.push_back(shape.nbDims);
			key.insert(key.end(), shape.d, shape.d + shape.nbDims);
		}
		for (size_t i : _input_order)
			key.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(slot.buffers[i].copy_src)));
		for (size_t i : _output_order)
			key.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(slot.buffers[i].copy_dst)));
		key.push_back(cross_device ? 1 : 0); // last element: launch() reads it
		return key;
	}

	template <class Desc, class BindCopies>
	TensorRTRunner::Slot* TensorRTRunner::enqueue_with(std::span<const Desc> inputs, BindCopies&& bind_copies)
	{
		if (inputs.size() != _input_order.size())
			throw std::invalid_argument("Expected " + std::to_string(_input_order.size()) + " input tensors, got "
				+ std::to_string(inputs.size()));

		Slot* slot = acquire_slot();
		// On any failure, wait out whatever was already queued on the stream
		// before the slot (and its buffers) can be reused.
		struct SlotGuard
		{
			TensorRTRunner* self;
			Slot* slot;
			~SlotGuard()
			{
				if (!slot) return;
				cudaStreamSynchronize(slot->stream);
				slot->buffer_outputs.reset();
				slot->held.clear(); // API thread: freeing is allowed
				self->return_slot(slot);
			}
		} guard{ this, slot };

		const std::vector<size_t> view_io = set_input_shapes(*slot->context, inputs);
		const bool buffers_moved = size_buffers(*slot);
		// The request-specific part: point copy_src / copy_dst of every buffer
		// at the request's memory. Returns true if any of it is on another device.
		const bool cross_device = bind_copies(*slot, view_io);
		launch(*slot, make_key(*slot, cross_device), buffers_moved);

		// Later readers of the output buffers wait for this request.
		if (slot->buffer_outputs)
		{
			for (const BufferBinding& output : *slot->buffer_outputs)
				output.buffer->record_write(slot->stream, _params.device);
		}

		guard.slot = nullptr; // queued; run_on_slot finishes the slot from here
		return slot;
	}

	TensorRTRunner::Slot* TensorRTRunner::enqueue(std::span<const TensorView> input_tensors)
	{
		return enqueue_with(input_tensors, [&](Slot& slot, const std::vector<size_t>& view_io)
		{
			// Copy in, step 1: caller memory -> pinned. The device copies are queued
			// by record_work (directly or inside the slot's CUDA graph).
			for (size_t v = 0; v < input_tensors.size(); ++v)
			{
				IOBuffer& buffer = slot.buffers[view_io[v]];
				const auto& data = input_tensors[v].data;
				if (data.size() != buffer.bytes)
				{
					throw std::invalid_argument("Input tensor '" + _io[view_io[v]].name + "' has "
						+ std::to_string(data.size()) + " bytes, expected " + std::to_string(buffer.bytes));
				}
				if (!data.empty())
					std::memcpy(buffer.host, data.data(), data.size());
			}
			// Host requests copy through the slot's own pinned buffers.
			for (IOBuffer& buffer : slot.buffers)
				buffer.copy_src = buffer.copy_dst = buffer.host;
			return false;
		});
	}

	TensorRTRunner::Slot* TensorRTRunner::enqueue_buffers(std::span<const BufferBinding> inputs,
		std::span<const BufferBinding> outputs)
	{
		if (outputs.size() != _output_order.size())
			throw std::invalid_argument("Expected " + std::to_string(_output_order.size()) + " output tensors, got "
				+ std::to_string(outputs.size()));

		return enqueue_with(inputs, [&](Slot& slot, const std::vector<size_t>& view_io)
		{
			bool cross_device = false;
			// Checks where a binding's memory lives, keeps it alive for the
			// request, and returns the address of its `bytes`-long region.
			auto locate = [&](const BufferBinding& binding, size_t bytes)
			{
				if (!binding.buffer)
					throw std::invalid_argument("Tensor '" + std::string(binding.name) + "' has no buffer");
				const BufferStorage& storage = *binding.buffer;
				if (storage.kind != RSInferMemory_Host && storage.kind != RSInferMemory_Cuda)
					throw std::invalid_argument("Tensor '" + std::string(binding.name)
						+ "' uses a memory kind the TensorRT bridge does not support");
				if (storage.kind == RSInferMemory_Cuda && storage.device != _params.device)
				{
					if (!_params.crossDeviceInputs)
						throw std::invalid_argument("Tensor '" + std::string(binding.name) + "' is on device "
							+ std::to_string(storage.device) + " but this runner uses device " + std::to_string(_params.device)
							+ "; copy it with copy_buffer first, or create the runner with \"cross_device_inputs\": \"copy\"");
					ensure_peer_access(_params.device, storage.device);
					cross_device = true;
				}
				slot.held.push_back(binding.buffer);
				return binding.buffer->at(binding.offset, bytes); // throws if the buffer is too small
			};

			for (size_t v = 0; v < inputs.size(); ++v)
			{
				IOBuffer& buffer = slot.buffers[view_io[v]];
				buffer.copy_src = locate(inputs[v], buffer.bytes);
			}

			BufferOutputs& result = slot.buffer_outputs.emplace();
			std::vector<bool> seen(_io.size(), false);
			for (const BufferBinding& output : outputs)
			{
				const size_t idx = find_tensor(output.name, output.dtype, false, seen);
				IOBuffer& buffer = slot.buffers[idx];
				buffer.copy_dst = locate(output, buffer.bytes);
				// The name points at the runner's copy, so it outlives this call.
				result.push_back({ _io[idx].name, buffer.shape, output.dtype, output.buffer, output.offset, buffer.bytes });
			}

			// Ordering, all on the GPU: after the caller's stream, and after
			// whatever last wrote each buffer this request touches.
			if (_params.externalStream)
			{
				check_cuda(cudaEventRecord(slot.external_ready, _params.externalStream), "cudaEventRecord");
				check_cuda(cudaStreamWaitEvent(slot.stream, slot.external_ready, 0), "cudaStreamWaitEvent");
			}
			for (const BufferRef& ref : slot.held)
				ref->wait_on_stream(slot.stream);
			return cross_device;
		});
	}

	void TensorRTRunner::record_work(Slot& slot)
	{
		for (size_t i : _input_order)
		{
			IOBuffer& buffer = slot.buffers[i];
			check_cuda(cudaMemcpyAsync(buffer.device, buffer.copy_src, buffer.bytes, cudaMemcpyDefault, slot.stream),
				"cudaMemcpyAsync (copy in)");
		}

		if (!slot.context->enqueueV3(slot.stream))
			throw std::runtime_error("enqueueV3 failed");

		for (size_t i : _output_order)
		{
			IOBuffer& buffer = slot.buffers[i];
			check_cuda(cudaMemcpyAsync(buffer.copy_dst, buffer.device, buffer.bytes, cudaMemcpyDefault, slot.stream),
				"cudaMemcpyAsync (copy out)");
		}
	}

	void TensorRTRunner::launch(Slot& slot, std::vector<int64_t>&& key, bool buffers_moved)
	{
		if (!key.empty() && key.back() != 0)
		{
			// Requests with an endpoint on another device run without a graph:
			// the peer copy dominates their cost anyway.
			destroy_graph(slot);
			slot.graph_key = std::move(key);
			slot.ran_direct = false;
			record_work(slot);
			return;
		}
		const bool same_shapes = key == slot.graph_key;
		if (!same_shapes || buffers_moved)
		{
			// New shapes or new buffers: the recorded graph no longer applies.
			destroy_graph(slot);
			slot.ran_direct = false;
			slot.graph_key = std::move(key);
		}

		if (slot.graph)
		{
			check_cuda(cudaGraphLaunch(slot.graph, slot.stream), "cudaGraphLaunch");
			return;
		}

		// TensorRT may do deferred setup in the first enqueueV3 after a shape
		// change, so a shape is captured only once it has run directly.
		if (_params.cudaGraph && !slot.graph_unsupported && slot.ran_direct)
		{
			switch (capture_graph(slot))
			{
			case CaptureResult::Captured:
				check_cuda(cudaGraphLaunch(slot.graph, slot.stream), "cudaGraphLaunch");
				return;
			case CaptureResult::Unsupported:
				slot.graph_unsupported = true;
				sample::gLogWarning << "CUDA graph capture is not supported for this engine; using enqueueV3 directly" << std::endl;
				break;
			case CaptureResult::Transient:
				// Retry on a later request, but stop trying if it keeps failing.
				if (++slot.transient_capture_failures >= kMaxTransientCaptureFailures)
				{
					slot.graph_unsupported = true;
					sample::gLogWarning << "CUDA graph capture failed " << kMaxTransientCaptureFailures
						<< " times; using enqueueV3 directly" << std::endl;
				}
				break;
			}
		}

		record_work(slot);
		slot.ran_direct = true;
	}

	TensorRTRunner::CaptureResult TensorRTRunner::capture_graph(Slot& slot)
	{
		// Thread-local mode: other threads may allocate (other slots growing
		// their buffers) while this stream is being captured.
		if (cudaStreamBeginCapture(slot.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
		{
			cudaGetLastError();
			return CaptureResult::Transient;
		}

		bool recorded = true;
		try
		{
			record_work(slot);
		}
		catch (const std::exception& e)
		{
			sample::gLogWarning << "CUDA graph capture failed: " << e.what() << std::endl;
			recorded = false;
		}

		// Always end the capture, or the stream stays unusable.
		cudaGraph_t graph = nullptr;
		const cudaError_t end_status = cudaStreamEndCapture(slot.stream, &graph);
		if (!recorded || end_status != cudaSuccess || !graph)
		{
			// The engine's work itself could not be recorded (e.g. it calls
			// something capture does not allow): retrying will not help.
			if (graph)
				cudaGraphDestroy(graph);
			cudaGetLastError(); // capture errors are not sticky; clear them
			return CaptureResult::Unsupported;
		}

		cudaGraphExec_t exec = nullptr;
		const cudaError_t instantiate_status = cudaGraphInstantiate(&exec, graph, 0);
		cudaGraphDestroy(graph);
		if (instantiate_status != cudaSuccess)
		{
			if (exec)
				cudaGraphExecDestroy(exec);
			cudaGetLastError();
			sample::gLogWarning << "cudaGraphInstantiate failed: " << cudaGetErrorString(instantiate_status) << std::endl;
			return CaptureResult::Transient;
		}
		slot.graph = exec;
		return CaptureResult::Captured;
	}

	void TensorRTRunner::destroy_graph(Slot& slot) noexcept
	{
		if (slot.graph)
		{
			cudaGraphExecDestroy(slot.graph);
			slot.graph = nullptr;
		}
	}

	std::vector<Tensor> TensorRTRunner::collect_outputs(const Slot& slot) const
	{
		std::vector<Tensor> outputs;
		outputs.reserve(_output_order.size());
		for (size_t i : _output_order)
		{
			const IOBuffer& buffer = slot.buffers[i];
			const auto* bytes = static_cast<const unsigned char*>(buffer.host);
			Tensor out;
			out.name = _io[i].name;
			out.shape.assign(buffer.shape.d, buffer.shape.d + buffer.shape.nbDims);
			out.data.assign(bytes, bytes + buffer.bytes);
			out.dtype = to_inferrs_data_type(_io[i].type);
			outputs.push_back(std::move(out));
		}
		return outputs;
	}

	uint64_t TensorRTRunner::reserve_ticket()
	{
		std::lock_guard<std::mutex> lock(_completions_mut);
		return _completions.reserve();
	}

	void TensorRTRunner::complete_ticket(uint64_t ticket, Completion completion) noexcept
	{
		{
			std::lock_guard<std::mutex> lock(_completions_mut);
			try
			{
				_completions.complete(ticket, std::move(completion));
			}
			catch (...)
			{
				// Could not store the result: drop the request rather than
				// leaving get() waiting for this id forever.
				_completions.cancel(ticket);
				sample::gLogError << "Could not store an inference result" << std::endl;
			}
		}
		_completions_cond.notify_all();
	}

	void TensorRTRunner::cancel_ticket(uint64_t ticket) noexcept
	{
		{
			std::lock_guard<std::mutex> lock(_completions_mut);
			_completions.cancel(ticket);
		}
		_completions_cond.notify_all();
	}

	std::vector<TensorView> TensorRTRunner::views_of(const std::vector<Tensor>& tensors)
	{
		std::vector<TensorView> views;
		views.reserve(tensors.size());
		for (const auto& t : tensors)
			views.push_back(TensorView::make(t.name, t.shape.data(), t.shape.size(), t.dtype, t.data));
		return views;
	}

	uint64_t TensorRTRunner::process(const std::vector<Tensor>& input_tensors)
	{
		const auto views = views_of(input_tensors);
		return process(std::span<const TensorView>(views));
	}

	uint64_t TensorRTRunner::process_async(const std::vector<Tensor>& input_tensors)
	{
		const auto views = views_of(input_tensors);
		return process_async(std::span<const TensorView>(views));
	}

	void TensorRTRunner::add_callback(cudaStream_t stream, cudaStreamCallback_t callback, void* data)
	{
		{
			std::lock_guard<std::mutex> lock(_inflight_mut);
			++_inflight;
		}
		// The callback runs on a CUDA driver thread once the stream reaches it.
		// If it cannot be registered, finish the request here instead.
		if (cudaStreamAddCallback(stream, callback, data, 0) != cudaSuccess)
			callback(stream, cudaStreamSynchronize(stream), data);
	}

	void TensorRTRunner::end_inflight() noexcept
	{
		std::lock_guard<std::mutex> lock(_inflight_mut);
		--_inflight;
		_inflight_cond.notify_all();
	}

	TensorRTRunner::Completion TensorRTRunner::finish_slot(Slot& slot, cudaError_t status) noexcept
	{
		// Runs on the callback thread for async requests, so it calls no CUDA
		// function and frees no CUDA memory.
		Completion completion;
		try
		{
			check_cuda(status, "TensorRT inference");
			if (slot.buffer_outputs)
				completion = RequestResult{ std::move(*slot.buffer_outputs) }; // moves references: frees nothing
			else
				completion = RequestResult{ collect_outputs(slot) };
		}
		catch (const std::exception& e)
		{
			completion = std::string(e.what());
		}
		// `held` still references every buffer, so this frees nothing either.
		slot.buffer_outputs.reset();
		defer_release(std::move(slot.held));
		return_slot(&slot);
		return completion;
	}

	template <class Enqueue>
	uint64_t TensorRTRunner::run_on_slot(bool async, Enqueue&& enqueue)
	{
		DeviceGuard device_guard(_params.device);
		drain_deferred_releases(); // about to take a slot: free what callbacks parked
		// The ticket is the request id that get() or wait() releases.
		const uint64_t ticket = reserve_ticket();
		Slot* slot = nullptr;
		try
		{
			slot = enqueue();
		}
		catch (...)
		{
			// The error goes to this caller, which never sees the id.
			cancel_ticket(ticket);
			throw;
		}
		slot->ticket = ticket;

		if (async)
		{
			add_callback(slot->stream, &TensorRTRunner::on_stream_complete, slot);
			return ticket;
		}

		Completion completion = finish_slot(*slot, cudaStreamSynchronize(slot->stream));
		drain_deferred_releases(); // an API thread: free what finish_slot parked
		if (const auto* error = std::get_if<std::string>(&completion))
		{
			cancel_ticket(ticket);
			throw std::runtime_error(*error);
		}
		complete_ticket(ticket, std::move(completion));
		return ticket;
	}

	uint64_t TensorRTRunner::process(std::span<const TensorView> input_tensors)
	{
		return run_on_slot(false, [&] { return enqueue(input_tensors); });
	}

	uint64_t TensorRTRunner::process_async(std::span<const TensorView> input_tensors)
	{
		return run_on_slot(true, [&] { return enqueue(input_tensors); });
	}

	uint64_t TensorRTRunner::process_buffers(std::span<const BufferBinding> inputs,
		std::span<const BufferBinding> outputs, bool async)
	{
		return run_on_slot(async, [&] { return enqueue_buffers(inputs, outputs); });
	}

	void CUDART_CB TensorRTRunner::on_stream_complete(cudaStream_t, cudaError_t status, void* user_data)
	{
		Slot* slot = static_cast<Slot*>(user_data);
		TensorRTRunner* self = slot->owner;
		// Read the ticket first: finish_slot hands the slot to the next request.
		const uint64_t ticket = slot->ticket;
		self->complete_ticket(ticket, self->finish_slot(*slot, status));
		self->end_inflight();
	}

	TensorRTRunner::Completion TensorRTRunner::take_completion(uint64_t id, bool for_wait)
	{
		drain_deferred_releases(); // the caller is releasing a request: free what callbacks parked
		std::unique_lock<std::mutex> lock(_completions_mut);
		_completions_cond.wait(lock, [&]() { return _completions.state(id) != Completions::State::Pending; });

		// Check the kind before taking it, so a wrong call leaves it for the right one.
		if (const Completion* stored = _completions.peek(id))
		{
			if (const auto* result = std::get_if<RequestResult>(stored))
			{
				if (for_wait && std::holds_alternative<std::vector<Tensor>>(*result))
					throw std::invalid_argument("Request " + std::to_string(id)
						+ " is a host request; fetch it with get_results");
				if (!for_wait && std::holds_alternative<CopyDone>(*result))
					throw std::invalid_argument("Request " + std::to_string(id)
						+ " is a copy and has no outputs; release it with wait");
			}
		}

		std::optional<Completion> completion = _completions.take(id);
		if (!completion)
			throw std::invalid_argument("No request with id " + std::to_string(id)
				+ " is waiting to be released (unknown id, or it was already released)");
		return std::move(*completion);
	}

	void TensorRTRunner::get(uint64_t id, std::vector<Tensor>& result)
	{
		Completion completion = take_completion(id, false);
		if (auto* error = std::get_if<std::string>(&completion))
			throw std::runtime_error(*error);
		RequestResult& stored = std::get<RequestResult>(completion);
		if (auto* host = std::get_if<std::vector<Tensor>>(&stored))
		{
			result = std::move(*host);
			return;
		}
		DeviceGuard device_guard(_params.device);
		result = download_outputs(std::get<BufferOutputs>(stored));
	}   // a BufferOutputs is dropped here, on the caller's thread

	void TensorRTRunner::wait(uint64_t id)
	{
		Completion completion = take_completion(id, true);
		if (auto* error = std::get_if<std::string>(&completion))
			throw std::runtime_error(*error);
	}   // the buffer references are dropped here, on the caller's thread

	std::vector<Tensor> TensorRTRunner::download_outputs(const BufferOutputs& outputs)
	{
		std::vector<Tensor> tensors;
		tensors.reserve(outputs.size());
		for (const BufferBinding& output : outputs)
		{
			Tensor tensor;
			tensor.name = output.name;
			tensor.shape.assign(output.shape.d, output.shape.d + output.shape.nbDims);
			tensor.dtype = output.dtype;
			tensor.data.resize(output.bytes);
			// The request has finished, so a plain synchronous copy is enough.
			if (output.bytes != 0)
				check_cuda(cudaMemcpy(tensor.data.data(), output.buffer->at(output.offset, output.bytes), output.bytes,
					cudaMemcpyDefault), "cudaMemcpy (download output)");
			tensors.push_back(std::move(tensor));
		}
		return tensors;
	}

	std::vector<Tensor> TensorRTRunner::resolve_output_shapes(std::span<const BufferBinding> inputs)
	{
		std::lock_guard<std::mutex> lock(_shape_mut);
		if (!_shape_context)
			throw std::runtime_error("The runner has not been built");
		set_input_shapes(*_shape_context, inputs);

		std::vector<Tensor> outputs;
		for (size_t i : _output_order)
		{
			const nvinfer1::Dims d = _shape_context->getTensorShape(_io[i].name.c_str());
			Tensor tensor;
			tensor.name = _io[i].name;
			tensor.shape.assign(d.d, d.d + d.nbDims); // -1 where values decide the size
			tensor.dtype = to_inferrs_data_type(_io[i].type);
			outputs.push_back(std::move(tensor));
		}
		return outputs;
	}

	uint64_t TensorRTRunner::copy_buffer(const BufferRef& dst, size_t dst_offset, const BufferRef& src,
		size_t src_offset, size_t bytes, bool async)
	{
		if (!dst || !src)
			throw std::invalid_argument("copy_buffer needs two buffers");
		for (const BufferRef* ref : { &dst, &src })
		{
			if ((*ref)->kind != RSInferMemory_Host && (*ref)->kind != RSInferMemory_Cuda)
				throw std::invalid_argument("copy_buffer supports Host and Cuda buffers only");
		}
		if (dst->kind == RSInferMemory_Cuda && dst->device != _params.device)
			throw std::invalid_argument("The destination of copy_buffer must be on the runner's device ("
				+ std::to_string(_params.device) + "), not device " + std::to_string(dst->device));
		unsigned char* d = dst->at(dst_offset, bytes);
		const unsigned char* s = src->at(src_offset, bytes);
		if (dst == src && d < s + bytes && s < d + bytes)
			throw std::invalid_argument("copy_buffer source and destination ranges overlap");

		DeviceGuard device_guard(_params.device);
		drain_deferred_releases();
		const uint64_t ticket = reserve_ticket();
		try
		{
			std::lock_guard<std::mutex> lock(_copy_mut);
			src->wait_on_stream(_copy_stream); // do not read what is still being written
			dst->wait_on_stream(_copy_stream); // do not race an earlier write
			if (bytes != 0)
			{
				if (dst->kind == RSInferMemory_Cuda && src->kind == RSInferMemory_Cuda && dst->device != src->device)
				{
					ensure_peer_access(dst->device, src->device); // otherwise CUDA stages through host
					check_cuda(cudaMemcpyPeerAsync(d, dst->device, s, src->device, bytes, _copy_stream), "cudaMemcpyPeerAsync");
				}
				else
				{
					check_cuda(cudaMemcpyAsync(d, s, bytes, cudaMemcpyDefault, _copy_stream), "cudaMemcpyAsync");
				}
			}
			dst->record_write(_copy_stream, _params.device);

			if (async)
			{
				// The context owns the references until on_copy_complete parks them.
				add_callback(_copy_stream, &TensorRTRunner::on_copy_complete, new CopyContext{ this, ticket, { dst, src } });
				return ticket;
			}
			check_cuda(cudaStreamSynchronize(_copy_stream), "copy_buffer");
		}
		catch (...)
		{
			cancel_ticket(ticket);
			throw;
		}
		complete_ticket(ticket, Completion{ RequestResult{ CopyDone{} } });
		return ticket;
	}

	void CUDART_CB TensorRTRunner::on_copy_complete(cudaStream_t, cudaError_t status, void* user_data)
	{
		auto* context = static_cast<CopyContext*>(user_data);
		TensorRTRunner* self = context->runner;
		defer_release(std::move(context->held)); // no freeing on this thread
		if (status == cudaSuccess)
			self->complete_ticket(context->ticket, Completion{ RequestResult{ CopyDone{} } });
		else
			self->complete_ticket(context->ticket, Completion{ std::string("Copy failed: ") + cudaGetErrorString(status) });
		delete context; // holds no references any more, so this frees no CUDA memory
		self->end_inflight();
	}

	std::vector<int> TensorRTRunner::get_input_shape(uint32_t index) const
	{
		std::vector<int> vect{};

		nvinfer1::Dims dims = _engine->getTensorShape(get_input_tensor_name(index).c_str());
		for (int i = 0; i < dims.nbDims; ++i)
		{
			vect.push_back(static_cast<int>(dims.d[i]));
		}
		return vect;
	}

	std::vector<int> TensorRTRunner::get_output_shape(uint32_t index) const
	{
		std::vector<int> vect{};

		nvinfer1::Dims dims = _engine->getTensorShape(get_output_tensor_name(index).c_str());
		for (int i = 0; i < dims.nbDims; ++i)
		{
			vect.push_back(static_cast<int>(dims.d[i]));
		}
		return vect;
	}

	nvinfer1::DataType TensorRTRunner::get_tensor_data_type(const std::string& name) const
	{
		nvinfer1::DataType data_type = _engine->getTensorDataType(name.c_str());
		return data_type;
	}

	size_t TensorRTRunner::get_tensor_data_size(const nvinfer1::DataType& data_type) const
	{
		switch (data_type)
		{
		case nvinfer1::DataType::kFLOAT:      return 4;
		case nvinfer1::DataType::kHALF:       return 2;
		case nvinfer1::DataType::kINT8:       return 1;
		case nvinfer1::DataType::kINT32:      return 4;
		case nvinfer1::DataType::kBOOL:       return 1;
		case nvinfer1::DataType::kUINT8:      return 1;
		case nvinfer1::DataType::kFP8:        return 1;
		case nvinfer1::DataType::kE8M0:       return 1;
		case nvinfer1::DataType::kBF16:       return 2;
		case nvinfer1::DataType::kINT64:      return 8;
		// 4-bit types are packed two elements per byte; report the one-byte
		// storage unit, matching the public API contract.
		case nvinfer1::DataType::kINT4:       return 1;
		case nvinfer1::DataType::kFP4:        return 1;
		default:                              return 0;
		}
	}

	std::string TensorRTRunner::get_input_tensor_name(uint32_t index) const
	{
		if (!_params.inputTensorNames.empty())
		{
			if (index >= _params.inputTensorNames.size())
				throw std::out_of_range("Input tensor index is outside input_tensor_names");
			return _params.inputTensorNames[index];
		}

		std::vector<std::string> input_names;

		int numIOTensors = _engine->getNbIOTensors();

		for (int i = 0; i < numIOTensors; ++i) {
			const char* tensorName = _engine->getIOTensorName(i);

			if (_engine->getTensorIOMode(tensorName) == TensorIOMode::kINPUT) {
				input_names.push_back(tensorName);
			}
		}

		if (index >= input_names.size())
			throw std::out_of_range("Input tensor index is outside the engine's input tensors");
		return input_names[index];
	}

	std::string TensorRTRunner::get_output_tensor_name(uint32_t index) const
	{
		if (!_params.outputTensorNames.empty())
		{
			if (index >= _params.outputTensorNames.size())
				throw std::out_of_range("Output tensor index is outside output_tensor_names");
			return _params.outputTensorNames[index];
		}

		std::vector<std::string> output_names;

		int numIOTensors = _engine->getNbIOTensors();

		for (int i = 0; i < numIOTensors; ++i) {
			const char* tensorName = _engine->getIOTensorName(i);

			if (_engine->getTensorIOMode(tensorName) == TensorIOMode::kOUTPUT) {
				output_names.push_back(tensorName);
			}
		}

		if (index >= output_names.size())
			throw std::out_of_range("Output tensor index is outside the engine's output tensors");
		return output_names[index];
	}

	size_t TensorRTRunner::get_number_of_inputs() const
	{
		// Step 1: Get the number of I/O tensors
		int numIOTensors = _engine->getNbIOTensors();
		int numInputLayers = 0;

		// Step 2: Loop through all tensors and count the inputs
		for (int i = 0; i < numIOTensors; ++i) {
			// Get the tensor name at index i
			const char* tensorName = _engine->getIOTensorName(i);

			// Step 3: Check if this tensor is an input
			if (_engine->getTensorIOMode(tensorName) == TensorIOMode::kINPUT) {
				numInputLayers++;
			}
		}

		return numInputLayers;
	}

	size_t TensorRTRunner::get_number_of_outputs() const
	{
		// Step 1: Get the number of I/O tensors
		int numIOTensors = _engine->getNbIOTensors();
		int numOutputLayers = 0;

		// Step 2: Loop through all tensors and count the outputs
		for (int i = 0; i < numIOTensors; ++i) {
			// Get the tensor name at index i
			const char* tensorName = _engine->getIOTensorName(i);

			// Step 3: Check if this tensor is an output
			if (_engine->getTensorIOMode(tensorName) == TensorIOMode::kOUTPUT) {
				numOutputLayers++;
			}
		}

		return numOutputLayers;
	}

	bool TensorRTRunner::construct_network(std::unique_ptr<nvinfer1::IBuilder>& builder, std::unique_ptr<nvinfer1::INetworkDefinition>& network, std::unique_ptr<nvinfer1::IBuilderConfig>& config, std::unique_ptr<nvonnxparser::IParser>& parser, std::unique_ptr<nvinfer1::ITimingCache>& timingCache)
	{
		// The network type is configured by the parser; kept for signature compatibility.
		(void)network;

		auto parsed = parser->parseFromFile(samplesCommon::locateFile(_params.onnxFileName, _params.dataDirs).c_str(),
			static_cast<int>(sample::gLogger.getReportableSeverity()));
		if (!parsed)
		{
			return false;
		}
		for (const auto& [layer_name, device_type] : _params.layerDeviceTypes)
		{
			bool found = false;
			for (int32_t i = 0; i < network->getNbLayers(); ++i)
			{
				auto* layer = network->getLayer(i);
				if (layer_name == layer->getName())
				{
					config->setDeviceType(layer, device_type);
					found = true;
					break;
				}
			}
			if (!found)
				throw std::runtime_error("Unknown TensorRT layer in layer_device_types: " + layer_name);
		}

		// TensorRT 11 removed the weak-typing builder flags (kFP16/kBF16/kINT8):
		// strongly typed networks are always enabled, so the precision of every
		// tensor is determined by the ONNX graph. RunnerParams::fp16/bf16/int8
		// are therefore not applied here.

		if (_params.timingCacheFile.size())
		{
			timingCache = samplesCommon::buildTimingCacheFromFile(
				sample::gLogger.getTRTLogger(), *config, _params.timingCacheFile);
		}

			samplesCommon::enableDLA(builder.get(), config.get(), _params.dlaCore, _params.allowGpuFallback);

		return true;
	}

	bool TensorRTRunner::load_engine(std::vector<char>& data) {
		std::string engineFilePath = _params.engineFile.empty()
			? engine_path_for(_params)
			: _params.engineFile;
		std::ifstream file(engineFilePath, std::ios::binary);
		if (!file) {
			sample::gLogWarning << "Could not open engine file: " + engineFilePath << std::endl;
			sample::gLogInfo << "Will attempt to create engine file from .onnx model." << std::endl;
			return false;
		}

		file.seekg(0, std::ifstream::end);
		size_t fileSize = static_cast<size_t>(file.tellg());
		file.seekg(0, std::ifstream::beg);

		std::vector<char> engineData(fileSize);
		file.read(engineData.data(), static_cast<std::streamsize>(fileSize));
		file.close();

		data = engineData;
		return true;
	}

	bool TensorRTRunner::save_engine_to_plan_file(nvinfer1::IHostMemory* plan)
	{
		std::string planFilePath = _params.engineFile.empty()
			? engine_path_for(_params)
			: _params.engineFile;
		std::ofstream planFile(planFilePath, std::ios::binary);
		planFile.write(reinterpret_cast<const char*>(plan->data()), plan->size());
		planFile.close();
		return true;
	}

	nvinfer1::Dims TensorRTRunner::vector_to_dims(const std::vector<int>& vec)
	{
		assert(vec.size() <= 8);
		nvinfer1::Dims dims;
		dims.nbDims = static_cast<int32_t>(vec.size());
		for (int32_t i = 0; i < dims.nbDims; ++i)
		{
			dims.d[i] = vec[i];
		}

		return dims;
	}

	std::vector<int> TensorRTRunner::dims_to_vector(const nvinfer1::Dims& dims)
	{
		std::vector<int> vec;
		vec.reserve(8);
		for (int32_t i = 0; i < dims.nbDims; ++i)
		{
			vec.push_back(static_cast<int>(dims.d[i]));
		}
		return vec;
	}

	std::expected<std::vector<Tensor>, std::string> TensorRTRunner::get_input_tensors_info() const
	{
		try
		{
			// get_input_tensor_name() reads input_tensor_names when it is set,
			// so iterate that list rather than the engine's input count.
			const size_t n_inputs = _params.inputTensorNames.empty()
				? get_number_of_inputs() : _params.inputTensorNames.size();
			std::vector<Tensor> tensors;
			tensors.reserve(n_inputs);

			for (uint32_t i = 0; i < n_inputs; ++i)
			{
				Tensor t;
				t.name = get_input_tensor_name(i);
				auto dims = get_input_shape(i);
				t.shape.assign(dims.begin(), dims.end());
				t.dtype = to_inferrs_data_type(get_tensor_data_type(t.name));
				tensors.push_back(std::move(t));
			}

			return tensors;
		}
		catch(const std::exception& e)
		{
			return std::unexpected(e.what());
		}
	}

	std::expected<std::vector<Tensor>, std::string> TensorRTRunner::get_output_tensors_info() const
	{
		try
		{
			// get_output_tensor_name() reads output_tensor_names when it is set,
			// so iterate that list rather than the engine's output count.
			const size_t n_outputs = _params.outputTensorNames.empty()
				? get_number_of_outputs() : _params.outputTensorNames.size();
			std::vector<Tensor> tensors;
			tensors.reserve(n_outputs);

			for (uint32_t i = 0; i < n_outputs; ++i)
			{
				Tensor t;
				t.name = get_output_tensor_name(i);
				auto dims = get_output_shape(i);
				t.shape.assign(dims.begin(), dims.end());
				t.dtype = to_inferrs_data_type(get_tensor_data_type(t.name));
				tensors.push_back(std::move(t));
			}

			return tensors;
		}
		catch(const std::exception& e)
		{
			return std::unexpected(e.what());
		}
	}

	RunnerParams TensorRTRunner::get_config() const
	{
		return _params;
	}
	
} // namespace inferrs
