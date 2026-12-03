#include "devicebuffer.h"
#include "cudautil.h"
#include "common/errorcodes.h"

#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace rsinfer
{
    // ------------------------------------------------------------------
    // BufferStorage
    // ------------------------------------------------------------------

    BufferStorage::~BufferStorage()
    {
        // A destructor cannot throw, so this uses the raw calls instead of
        // DeviceGuard / check_cuda and ignores their errors.
        int previous = -1;
        cudaGetDevice(&previous);
        if (_last_write)
        {
            if (_event_device >= 0) cudaSetDevice(_event_device);
            cudaEventDestroy(_last_write);
        }
        if (ptr && !imported)
        {
            if (kind == RSInferMemory_Host)
            {
                cudaFreeHost(ptr);
            }
            else
            {
                cudaSetDevice(device);
                cudaFree(ptr);
            }
        }
        if (previous >= 0) cudaSetDevice(previous);
        cudaGetLastError(); // do not leave an error behind for the next CUDA call
    }

    unsigned char* BufferStorage::at(size_t offset, size_t n) const
    {
        // Written this way round because offset + n can overflow.
        if (offset > bytes || n > bytes - offset)
            throw std::invalid_argument("range of " + std::to_string(n) + " bytes at offset " + std::to_string(offset)
                + " is outside a buffer of " + std::to_string(bytes) + " bytes");
        return static_cast<unsigned char*>(ptr) + offset;
    }

    void BufferStorage::record_write(cudaStream_t stream, int stream_device)
    {
        std::lock_guard lock(_write_mut);
        // An event can only be recorded on a stream of its own device. A Host
        // buffer may be written from runners on different GPUs, so recreate it.
        if (_last_write && _event_device != stream_device)
        {
            DeviceGuard old_device(_event_device);
            cudaEventDestroy(_last_write);
            _last_write = nullptr;
        }
        DeviceGuard guard(stream_device);
        if (!_last_write)
        {
            check_cuda(cudaEventCreateWithFlags(&_last_write, cudaEventDisableTiming), "cudaEventCreateWithFlags");
            _event_device = stream_device;
        }
        check_cuda(cudaEventRecord(_last_write, stream), "cudaEventRecord");
    }

    void BufferStorage::wait_on_stream(cudaStream_t stream)
    {
        std::lock_guard lock(_write_mut);
        if (_last_write)
            check_cuda(cudaStreamWaitEvent(stream, _last_write, 0), "cudaStreamWaitEvent");
    }

    void BufferStorage::wait_for_writes()
    {
        // Holding the lock while blocking stops a concurrent record_write from
        // destroying the event under us. A concurrent writer is a caller error
        // anyway, so making it wait costs nothing in correct programs.
        std::lock_guard lock(_write_mut);
        if (_last_write)
            check_cuda(cudaEventSynchronize(_last_write), "cudaEventSynchronize");
    }

    // ------------------------------------------------------------------
    // Allocation
    // ------------------------------------------------------------------

    namespace
    {
        //! Storage with its description filled in and no memory yet.
        BufferRef make_storage(RSInferMemoryKind kind, int device, size_t bytes)
        {
            if (bytes == 0)
                throw std::invalid_argument("buffer size must not be 0");
            // About to allocate: first free what stream callbacks have parked.
            drain_deferred_releases();
            auto storage = std::make_shared<BufferStorage>();
            storage->kind = kind;
            storage->device = device;
            storage->bytes = bytes;
            return storage;
        }
    }

    BufferRef allocate_host(size_t bytes)
    {
        auto storage = make_storage(RSInferMemory_Host, -1, bytes);
        // Pinned, so copies to and from it are truly asynchronous; Portable, so
        // every GPU can use it.
        check_cuda(cudaHostAlloc(&storage->ptr, bytes, cudaHostAllocPortable), "cudaHostAlloc");
        return storage;
    }

    BufferRef allocate_cuda(int device, size_t bytes)
    {
        auto storage = make_storage(RSInferMemory_Cuda, device, bytes);
        DeviceGuard guard(device);
        check_cuda(cudaMalloc(&storage->ptr, bytes), "cudaMalloc");
        return storage;
    }

    BufferRef import_cuda(void* ptr, int device, size_t bytes)
    {
        if (!ptr)
            throw std::invalid_argument("imported pointer is null");
        auto storage = make_storage(RSInferMemory_Cuda, device, bytes);

        cudaPointerAttributes attributes{};
        const cudaError_t status = cudaPointerGetAttributes(&attributes, ptr);
        if (status != cudaSuccess)
        {
            cudaGetLastError();
            throw std::invalid_argument("imported pointer is not CUDA memory");
        }
        if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)
            throw std::invalid_argument("imported pointer is not device memory");
        if (attributes.device != device)
            throw std::invalid_argument("imported pointer is on device " + std::to_string(attributes.device)
                + ", not device " + std::to_string(device));

        storage->imported = true;
        storage->ptr = ptr;
        return storage;
    }

    const BufferRef& validate_buffer(const RSInferBuffer* buffer)
    {
        if (!buffer)
            throw std::invalid_argument("buffer is null");
        if (buffer->magic != kBufferMagic || !buffer->storage)
            throw std::invalid_argument("buffer was not created by the TensorRT bridge");
        return buffer->storage;
    }

    // ------------------------------------------------------------------
    // Deferred releases
    // ------------------------------------------------------------------

    namespace
    {
        std::mutex g_deferred_mut;
        BufferRefs g_deferred;
    }

    void defer_release(BufferRefs&& refs) noexcept
    {
        std::lock_guard lock(g_deferred_mut);
        // Moves the nodes over: no allocation, no destructor runs, cannot fail.
        g_deferred.splice(g_deferred.end(), refs);
    }

    void drain_deferred_releases() noexcept
    {
        BufferRefs released;
        {
            std::lock_guard lock(g_deferred_mut);
            released.swap(g_deferred);
        }
        // `released` is destroyed here, outside the lock, on an API thread.
    }

    // ------------------------------------------------------------------
    // Peer access
    // ------------------------------------------------------------------

    bool ensure_peer_access(int dst, int src)
    {
        if (dst == src)
            return true;
        static std::mutex mut;
        static std::map<std::pair<int, int>, bool> known;
        std::lock_guard lock(mut);
        if (const auto it = known.find({ dst, src }); it != known.end())
            return it->second;

        int can = 0;
        check_cuda(cudaDeviceCanAccessPeer(&can, dst, src), "cudaDeviceCanAccessPeer");
        if (can)
        {
            DeviceGuard guard(dst);
            const cudaError_t status = cudaDeviceEnablePeerAccess(src, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled)
                cudaGetLastError();
            else
                check_cuda(status, "cudaDeviceEnablePeerAccess");
        }
        known[{ dst, src }] = can != 0;
        return can != 0;
    }
}

// ----------------------------------------------------------------------
// C entry points that take only buffers
// ----------------------------------------------------------------------

namespace
{
    //! Copies between a buffer and host memory, picking memcpy or cudaMemcpy.
    void copy_bytes(const rsinfer::BufferStorage& storage, void* dst, const void* src, size_t n)
    {
        if (n == 0)
            return;
        if (storage.kind == RSInferMemory_Host)
        {
            std::memcpy(dst, src, n);
            return;
        }
        rsinfer::DeviceGuard guard(storage.device);
        rsinfer::check_cuda(cudaMemcpy(dst, src, n, cudaMemcpyDefault), "cudaMemcpy");
    }
}

void rs_inference_buffer_destroy(RSInferBuffer* buffer)
{
    rsinfer::drain_deferred_releases();
    if (buffer && buffer->magic == rsinfer::kBufferMagic)
        delete buffer; // drops one reference; requests still running keep theirs
}

int rs_inference_buffer_get_info(const RSInferBuffer* buffer, RSInferBufferInfo* info, RSInferError* error)
{
    return guarded_call(error, "Failed to get buffer info", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& storage = *rsinfer::validate_buffer(buffer);
        if (!info || !fits(info, info->kind))
            throw std::invalid_argument("info is null or its struct_size is too small");
        info->kind = storage.kind;
        if (fits(info, info->device)) info->device = storage.device;
        if (fits(info, info->bytes)) info->bytes = storage.bytes;
        if (fits(info, info->imported)) info->imported = storage.imported ? 1 : 0;
    });
}

int rs_inference_buffer_upload(RSInferBuffer* buffer, size_t offset, const void* host, size_t bytes, RSInferError* error)
{
    return guarded_call(error, "Buffer upload failed", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& storage = *rsinfer::validate_buffer(buffer);
        if (!host && bytes)
            throw std::invalid_argument("host is null");
        copy_bytes(storage, storage.at(offset, bytes), host, bytes);
    });
}

int rs_inference_buffer_download(const RSInferBuffer* buffer, size_t offset, void* host, size_t bytes, RSInferError* error)
{
    return guarded_call(error, "Buffer download failed", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        auto& storage = *rsinfer::validate_buffer(buffer);
        if (!host && bytes)
            throw std::invalid_argument("host is null");
        const unsigned char* src = storage.at(offset, bytes);
        storage.wait_for_writes(); // never read what a request is still writing
        copy_bytes(storage, host, src, bytes);
    });
}

int rs_inference_buffer_native_handle(RSInferBuffer* buffer, RSInferExternalMemory* out, RSInferError* error)
{
    return guarded_call(error, "Failed to export buffer", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& storage = *rsinfer::validate_buffer(buffer);
        if (!out || !fits(out, out->bytes))
            throw std::invalid_argument("out is null or its struct_size is too small");
        out->kind = storage.kind;
        out->bytes = storage.bytes;
        if (storage.kind == RSInferMemory_Host && fits(out, out->u.host))
        {
            out->u.host.ptr = storage.ptr;
        }
        else if (storage.kind == RSInferMemory_Cuda && fits(out, out->u.cuda))
        {
            out->u.cuda.ptr = storage.ptr;
            out->u.cuda.device = storage.device;
        }
        else
        {
            throw std::invalid_argument("out is too small for this buffer's handle");
        }
    });
}

int rs_inference_buffer_copy_path(const RSInferBuffer* dst, const RSInferBuffer* src, int* is_peer, RSInferError* error)
{
    return guarded_call(error, "Failed to get copy path", ERROR_CODE_INFERENCE_FAILED, [&]
    {
        const auto& d = *rsinfer::validate_buffer(dst);
        const auto& s = *rsinfer::validate_buffer(src);
        if (!is_peer)
            throw std::invalid_argument("is_peer is null");
        // Host <-> device is one direct DMA; same device needs no peer link.
        if (d.kind == RSInferMemory_Host || s.kind == RSInferMemory_Host || d.device == s.device)
            *is_peer = 1;
        else
            *is_peer = rsinfer::ensure_peer_access(d.device, s.device) ? 1 : 0;
    });
}
