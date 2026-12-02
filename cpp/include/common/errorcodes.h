#pragma once

#include "rsinference.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

enum ErrorCodes
{
    ERROR_CODE_SUCCESS = 0,
    ERROR_CODE_INVALID_ARGUMENTS = 1,
    ERROR_CODE_CREATION_FAILED = 2,
    ERROR_CODE_INFERENCE_FAILED = 3,
    ERROR_CODE_UNKNOWN_BACKEND = 4
};

inline void set_error(RSInferError* error, int code, const std::string& message)
{
    if (!error) return;
    error->code = code;
    error->message = strdup(message.c_str());
}

template <class Body>
int guarded_call(RSInferError* error, const char* what, int failure_code, Body&& body)
{
    try
    {
        body();
        return ERROR_CODE_SUCCESS;
    }
    catch (const std::invalid_argument& e)
    {
        set_error(error, ERROR_CODE_INVALID_ARGUMENTS, std::string(what) + ": " + e.what());
        return ERROR_CODE_INVALID_ARGUMENTS;
    }
    catch (const std::exception& e)
    {
        set_error(error, failure_code, std::string(what) + ": " + e.what());
        return failure_code;
    }
}

//! guarded_call for functions that return a value, such as a new handle: the
//! body's result on success, a value-initialized one (nullptr) on failure.
template <class Body>
auto guarded_value(RSInferError* error, const char* what, int failure_code, Body&& body)
{
    decltype(body()) result{};
    guarded_call(error, what, failure_code, [&] { result = body(); });
    return result;
}

//! guarded_call for functions that hand out a request id: clears *request_id
//! first, rejects a null one, and stores the id the body returns.
template <class Body>
int guarded_request(RSInferError* error, const char* what, uint64_t* request_id, Body&& body)
{
    if (request_id)
        *request_id = 0;
    return guarded_call(error, what, ERROR_CODE_INFERENCE_FAILED, [&]
    {
        if (!request_id)
            throw std::invalid_argument("request_id must not be null");
        *request_id = body();
    });
}

//! True if `field` of `*s` lies inside the s->struct_size bytes the caller
//! passed, so an older caller's smaller struct is never read past its end.
template <class Struct, class Field>
bool fits(const Struct* s, const Field& field)
{
    const auto end = reinterpret_cast<const char*>(&field) + sizeof(Field);
    return static_cast<size_t>(end - reinterpret_cast<const char*>(s)) <= s->struct_size;
}
