#pragma once

#include "rsinference.h"

#include "openvino/openvino.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace rsinfer
{
    //! The memory behind one RSInferBuffer of the OpenVINO bridge. Shared: the
    //! caller's handle holds one reference and every request using the buffer
    //! holds another, so the memory is freed only when the last of them lets go.
    //!
    //! Host memory is a plain pointer. OpenCL memory is a cl_mem owned by the
    //! GPU plugin, kept as a u8 RemoteTensor of `bytes` elements.
    struct OVBufferStorage
    {
        RSInferMemoryKind kind{ RSInferMemory_Host };
        int device{ -1 };              //!< GPU index for OpenCL; -1 for Host
        size_t bytes{ 0 };
        bool imported{ false };        //!< the caller owns the memory; never free it
        void* host{ nullptr };         //!< Host: the memory itself
        ov::RemoteTensor remote;       //!< OpenCL: u8 tensor of `bytes` elements
        void* cl_mem{ nullptr };       //!< OpenCL: the cl_mem behind `remote`
        void* cl_context{ nullptr };   //!< OpenCL: the cl_context that owns cl_mem

        OVBufferStorage() = default;
        OVBufferStorage(const OVBufferStorage&) = delete;
        OVBufferStorage& operator=(const OVBufferStorage&) = delete;
        ~OVBufferStorage();

        //! A request that writes this buffer has started / finished.
        void begin_write();
        void end_write() noexcept;
        //! Blocks until no started request still writes this buffer.
        void wait_for_writes();

    private:
        std::mutex _mut;
        std::condition_variable _cond;
        int _writers{ 0 };
    };

    using OVBufferRef = std::shared_ptr<OVBufferStorage>;

    constexpr uint32_t kOVBufferMagic = 0x4F564246; // 'OVBF'

    //! 64-byte-aligned host memory.
    OVBufferRef ov_allocate_host(size_t bytes);
    //! Wraps host memory the caller owns.
    OVBufferRef ov_import_host(void* ptr, size_t bytes);
    //! A new cl_mem allocated by the GPU plugin on `context`.
    OVBufferRef ov_allocate_opencl(ov::RemoteContext& context, int device, size_t bytes);
    //! Wraps a cl_mem the caller owns. Its cl_context must be `context`'s.
    OVBufferRef ov_import_opencl(ov::RemoteContext& context, int device, void* cl_mem, void* cl_context, size_t bytes);

    //! The cl_context of an OpenCL remote context, or nullptr for any other kind.
    void* ov_cl_context_of(const ov::RemoteContext& context);

    //! Throws std::invalid_argument unless [offset, offset + bytes) lies inside the buffer.
    void ov_check_range(const OVBufferStorage& storage, size_t offset, size_t bytes, const char* what);

    //! Copies between host memory and a buffer; `to_buffer` picks the direction.
    //! The range must already be checked. Does not wait for writers.
    void ov_copy_host(OVBufferStorage& storage, size_t offset, void* host, size_t bytes, bool to_buffer);

    //! Copies `bytes` bytes between two buffers, staging through host memory when
    //! they live on different OpenCL contexts. Waits for writers of both first.
    void ov_copy_buffer(OVBufferStorage& dst, size_t dst_offset, OVBufferStorage& src, size_t src_offset, size_t bytes);

    //! The storage behind a handle. Throws std::invalid_argument for a null
    //! handle or one this bridge did not create.
    const OVBufferRef& ov_validate_buffer(const RSInferBuffer* buffer);
}

//! The opaque handle the C API hands out.
struct RSInferBuffer
{
    uint32_t magic{ rsinfer::kOVBufferMagic };
    rsinfer::OVBufferRef storage;
};
