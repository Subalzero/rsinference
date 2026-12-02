#include "ovbuffer.h"
#include "common/errorcodes.h"

#include "openvino/runtime/intel_gpu/remote_properties.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsinfer
{
    namespace
    {
        constexpr size_t kHostAlignment = 64;

        void* aligned_alloc_bytes(size_t bytes)
        {
#ifdef _WIN32
            return _aligned_malloc(bytes, kHostAlignment);
#else
            // aligned_alloc wants a size that is a multiple of the alignment.
            return std::aligned_alloc(kHostAlignment, (bytes + kHostAlignment - 1) / kHostAlignment * kHostAlignment);
#endif
        }

        void aligned_free_bytes(void* ptr)
        {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }

        void check_size(size_t bytes)
        {
            if (bytes == 0)
                throw std::invalid_argument("buffer size must not be 0");
        }

        //! Params that wrap an existing cl_mem as a remote tensor.
        ov::AnyMap wrap_cl_mem(void* cl_mem)
        {
            return {
                { ov::intel_gpu::shared_mem_type.name(), ov::intel_gpu::SharedMemType::OCL_BUFFER },
                { ov::intel_gpu::mem_handle.name(), cl_mem },
            };
        }

        void* cl_mem_of(const ov::RemoteTensor& tensor)
        {
            return tensor.get_params().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>();
        }

        //! A region of an OpenCL buffer, as a u8 remote tensor that shares its memory.
        ov::RemoteTensor remote_region(const OVBufferStorage& storage, size_t offset, size_t bytes)
        {
            return ov::RemoteTensor(storage.remote, ov::Coordinate{ offset }, ov::Coordinate{ offset + bytes });
        }
    }

    void ov_copy_host(OVBufferStorage& storage, size_t offset, void* host, size_t bytes, bool to_buffer)
    {
        if (bytes == 0)
            return;
        if (storage.kind == RSInferMemory_Host)
        {
            unsigned char* mem = static_cast<unsigned char*>(storage.host) + offset;
            if (to_buffer)
                std::memcpy(mem, host, bytes);
            else
                std::memcpy(host, mem, bytes);
            return;
        }
        ov::Tensor staging(ov::element::u8, ov::Shape{ bytes }, host);
        ov::RemoteTensor region = remote_region(storage, offset, bytes);
        if (to_buffer)
            region.copy_from(staging);
        else
            region.copy_to(staging);
    }

    OVBufferStorage::~OVBufferStorage()
    {
        if (kind == RSInferMemory_Host && host && !imported)
            aligned_free_bytes(host);
        // An OpenCL buffer's RemoteTensor releases its own reference to cl_mem.
    }

    void OVBufferStorage::begin_write()
    {
        std::lock_guard lock(_mut);
        ++_writers;
    }

    void OVBufferStorage::end_write() noexcept
    {
        {
            std::lock_guard lock(_mut);
            --_writers;
        }
        _cond.notify_all();
    }

    void OVBufferStorage::wait_for_writes()
    {
        std::unique_lock lock(_mut);
        _cond.wait(lock, [this] { return _writers == 0; });
    }

    OVBufferRef ov_allocate_host(size_t bytes)
    {
        check_size(bytes);
        auto storage = std::make_shared<OVBufferStorage>();
        storage->kind = RSInferMemory_Host;
        storage->bytes = bytes;
        storage->host = aligned_alloc_bytes(bytes);
        if (!storage->host)
            throw std::bad_alloc();
        return storage;
    }

    OVBufferRef ov_import_host(void* ptr, size_t bytes)
    {
        if (!ptr)
            throw std::invalid_argument("imported pointer is null");
        check_size(bytes);
        auto storage = std::make_shared<OVBufferStorage>();
        storage->kind = RSInferMemory_Host;
        storage->bytes = bytes;
        storage->imported = true;
        storage->host = ptr;
        return storage;
    }

    void* ov_cl_context_of(const ov::RemoteContext& context)
    {
        if (!context)
            return nullptr;
        const ov::AnyMap params = context.get_params();
        const auto type = params.find(ov::intel_gpu::context_type.name());
        const auto handle = params.find(ov::intel_gpu::ocl_context.name());
        if (type == params.end() || handle == params.end()
            || type->second.as<ov::intel_gpu::ContextType>() != ov::intel_gpu::ContextType::OCL)
            return nullptr;
        return handle->second.as<ov::intel_gpu::gpu_handle_param>();
    }

    OVBufferRef ov_allocate_opencl(ov::RemoteContext& context, int device, size_t bytes)
    {
        check_size(bytes);
        void* cl_context = ov_cl_context_of(context);
        if (!cl_context)
            throw std::invalid_argument("the runner has no OpenCL context to allocate on");
        auto storage = std::make_shared<OVBufferStorage>();
        storage->kind = RSInferMemory_OpenCL;
        storage->device = device;
        storage->bytes = bytes;
        // Empty params: the GPU plugin allocates a cl_mem buffer.
        storage->remote = context.create_tensor(ov::element::u8, ov::Shape{ bytes }, {});
        storage->cl_mem = cl_mem_of(storage->remote);
        storage->cl_context = cl_context;
        return storage;
    }

    OVBufferRef ov_import_opencl(ov::RemoteContext& context, int device, void* cl_mem, void* cl_context, size_t bytes)
    {
        if (!cl_mem)
            throw std::invalid_argument("imported cl_mem is null");
        check_size(bytes);
        void* own_context = ov_cl_context_of(context);
        if (!own_context)
            throw std::invalid_argument("the runner has no OpenCL context to import into");
        if (cl_context != own_context)
            throw std::invalid_argument("imported cl_mem belongs to a different cl_context than the runner's");
        auto storage = std::make_shared<OVBufferStorage>();
        storage->kind = RSInferMemory_OpenCL;
        storage->device = device;
        storage->bytes = bytes;
        storage->imported = true;
        storage->remote = context.create_tensor(ov::element::u8, ov::Shape{ bytes }, wrap_cl_mem(cl_mem));
        storage->cl_mem = cl_mem;
        storage->cl_context = cl_context;
        return storage;
    }

    void ov_check_range(const OVBufferStorage& storage, size_t offset, size_t bytes, const char* what)
    {
        if (offset > storage.bytes || bytes > storage.bytes - offset)
            throw std::invalid_argument(std::string(what) + ": range [" + std::to_string(offset) + ", "
                + std::to_string(offset) + " + " + std::to_string(bytes) + ") exceeds the buffer's "
                + std::to_string(storage.bytes) + " bytes");
    }

    void ov_copy_buffer(OVBufferStorage& dst, size_t dst_offset, OVBufferStorage& src, size_t src_offset, size_t bytes)
    {
        ov_check_range(dst, dst_offset, bytes, "destination");
        ov_check_range(src, src_offset, bytes, "source");
        src.wait_for_writes();
        dst.wait_for_writes();
        if (bytes == 0)
            return;

        if (src.kind == RSInferMemory_Host)
            ov_copy_host(dst, dst_offset, static_cast<unsigned char*>(src.host) + src_offset, bytes, /*to_buffer=*/true);
        else if (dst.kind == RSInferMemory_Host)
            ov_copy_host(src, src_offset, static_cast<unsigned char*>(dst.host) + dst_offset, bytes, /*to_buffer=*/false);
        else if (dst.cl_context == src.cl_context)
        {
            ov::RemoteTensor to = remote_region(dst, dst_offset, bytes);
            remote_region(src, src_offset, bytes).copy_to(to);
        }
        else
        {
            // Different OpenCL contexts cannot see each other's memory.
            std::vector<unsigned char> staging(bytes);
            ov_copy_host(src, src_offset, staging.data(), bytes, /*to_buffer=*/false);
            ov_copy_host(dst, dst_offset, staging.data(), bytes, /*to_buffer=*/true);
        }
    }

    const OVBufferRef& ov_validate_buffer(const RSInferBuffer* buffer)
    {
        if (!buffer || buffer->magic != kOVBufferMagic || !buffer->storage)
            throw std::invalid_argument("buffer is null or was not created by the OpenVINO bridge");
        return buffer->storage;
    }
}

// ----------------------------------------------------------------------------
// C API: functions that take only buffers
// ----------------------------------------------------------------------------

void rs_inference_buffer_destroy(RSInferBuffer* buffer)
{
    if (!buffer || buffer->magic != rsinfer::kOVBufferMagic)
        return;
    buffer->magic = 0;
    // Requests still using the memory hold their own reference.
    delete buffer;
}

int rs_inference_buffer_get_info(const RSInferBuffer* buffer, RSInferBufferInfo* info, RSInferError* error)
{
    return guarded_call(error, "Failed to get buffer info", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& storage = *rsinfer::ov_validate_buffer(buffer);
        if (!info)
            throw std::invalid_argument("info must not be null");
        if (fits(info, info->kind)) info->kind = storage.kind;
        if (fits(info, info->device)) info->device = storage.device;
        if (fits(info, info->bytes)) info->bytes = storage.bytes;
        if (fits(info, info->imported)) info->imported = storage.imported ? 1 : 0;
    });
}

int rs_inference_buffer_upload(RSInferBuffer* buffer, size_t offset, const void* host, size_t bytes, RSInferError* error)
{
    return guarded_call(error, "Buffer upload failed", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        auto& storage = *rsinfer::ov_validate_buffer(buffer);
        if (!host && bytes)
            throw std::invalid_argument("host pointer is null");
        rsinfer::ov_check_range(storage, offset, bytes, "upload");
        // The copy only reads `host`; ov::Tensor just has no const constructor.
        rsinfer::ov_copy_host(storage, offset, const_cast<void*>(host), bytes, /*to_buffer=*/true);
    });
}

int rs_inference_buffer_download(const RSInferBuffer* buffer, size_t offset, void* host, size_t bytes, RSInferError* error)
{
    return guarded_call(error, "Buffer download failed", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        auto& storage = *rsinfer::ov_validate_buffer(buffer);
        if (!host && bytes)
            throw std::invalid_argument("host pointer is null");
        rsinfer::ov_check_range(storage, offset, bytes, "download");
        // Return what in-flight requests produce, not what was there before.
        storage.wait_for_writes();
        rsinfer::ov_copy_host(storage, offset, host, bytes, /*to_buffer=*/false);
    });
}

int rs_inference_buffer_native_handle(RSInferBuffer* buffer, RSInferExternalMemory* out, RSInferError* error)
{
    return guarded_call(error, "Failed to export buffer", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& storage = *rsinfer::ov_validate_buffer(buffer);
        if (!out)
            throw std::invalid_argument("out must not be null");
        if (!fits(out, out->u))
            throw std::invalid_argument("out->struct_size is too small");
        out->kind = storage.kind;
        out->bytes = storage.bytes;
        std::memset(&out->u, 0, sizeof(out->u));
        if (storage.kind == RSInferMemory_Host)
            out->u.host.ptr = storage.host;
        else
        {
            out->u.opencl.cl_mem = storage.cl_mem;
            out->u.opencl.cl_context = storage.cl_context;
        }
    });
}

int rs_inference_buffer_copy_path(const RSInferBuffer* dst, const RSInferBuffer* src, int* is_peer, RSInferError* error)
{
    return guarded_call(error, "Failed to get copy path", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& d = *rsinfer::ov_validate_buffer(dst);
        const auto& s = *rsinfer::ov_validate_buffer(src);
        if (!is_peer)
            throw std::invalid_argument("is_peer must not be null");
        // Host memory is reachable from every device; two OpenCL buffers copy
        // directly only within one cl_context.
        *is_peer = d.kind == RSInferMemory_Host || s.kind == RSInferMemory_Host || d.cl_context == s.cl_context ? 1 : 0;
    });
}
