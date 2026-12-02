#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace rsinfer
{
    inline void check_cuda(cudaError_t status, const char* what)
    {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(status));
    }

    class DeviceGuard
    {
    public:
        explicit DeviceGuard(int device)
        {
            check_cuda(cudaGetDevice(&_previous), "cudaGetDevice");
            if (device >= 0 && device != _previous)
            {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
            }
        }

        ~DeviceGuard()
        {
            if (_previous >= 0)
                cudaSetDevice(_previous); // ignore errors in destructor
        }

        DeviceGuard(const DeviceGuard&) = delete;
        DeviceGuard& operator=(const DeviceGuard&) = delete;

    private:
        int _previous { -1 };
    };
}