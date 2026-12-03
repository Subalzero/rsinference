#pragma once

#include "rsinference.h"

#include "NvInfer.h"
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <mutex>
#include <memory>
#include <vector>
#include <list>

namespace rsinfer
{
    struct BufferStorage {
        RSInferMemoryKind kind { RSInferMemoryKind::RSInferMemory_Host };
        int device{-1};    // -1 for Host
        size_t bytes{0};
        bool imported {false};; // caller owns ptr; never free it
        void* ptr{nullptr};     // pinned host or device pointer

        BufferStorage() = default;
        BufferStorage(const BufferStorage&) = delete;
        BufferStorage& operator=(const BufferStorage&) = delete;
        //! Frees the memory (unless imported). Must not run on a CUDA callback thread.
        ~BufferStorage();

        //! Address of byte `offset`, after checking that [offset, offset + n) fits.
        //! Throws std::invalid_argument otherwise.
        unsigned char* at(size_t offset, size_t n) const;

        //! Marks the end of a write queued on `stream`, which runs on `stream_device`.
        void record_write(cudaStream_t stream, int stream_device);
        //! Makes `stream` wait, on the GPU, for the last recorded write.
        void wait_on_stream(cudaStream_t stream);
        //! Blocks the calling thread until the last recorded write has finished.
        void wait_for_writes();

    private:
        std::mutex _write_mut;
        cudaEvent_t _last_write { nullptr }; // created lazily, cudaEventDisableTiming
        int _event_device { -1 }; // device the event was created on, or -1 if none
    };

    using BufferRef = std::shared_ptr<BufferStorage>;
    using BufferRefs = std::list<BufferRef>; // for deferred release

    constexpr uint32_t kBufferMagic = 0x54525442; // 'TRTB'

    //! Allocators. Each throws std::invalid_argument for bad arguments and
    //! std::runtime_error when CUDA fails.
    BufferRef allocate_host(size_t bytes);
    BufferRef allocate_cuda(int device, size_t bytes);
    BufferRef import_cuda(void* ptr, int device, size_t bytes);

    //! The storage behind a handle. Throws std::invalid_argument for a null
    //! handle or one this bridge did not create.
    const BufferRef& validate_buffer(const RSInferBuffer* buffer);

    //! Stream-callback side: parks references so their memory is not freed there.
    void defer_release(BufferRefs&& refs) noexcept;
    //! API side: drops parked references. Call at the start of every exported function.
    void drain_deferred_releases() noexcept;

    //! Enables peer access from `dst` to `src` once per pair. True if the
    //! devices are the same or can reach each other directly.
    bool ensure_peer_access(int dst, int src);
}

//! The caller's handle. Defined in the global namespace because the public header
//! declares `struct RSInferBuffer` there.
struct RSInferBuffer
{
    uint32_t magic{ rsinfer::kBufferMagic };
    rsinfer::BufferRef storage;
};