#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

namespace rsinfer
{
    //! Results of inference requests, looked up by request id.
    //!
    //! Each request takes an id when it is submitted (reserve), which the
    //! runner hands back to its caller. The request later either completes it
    //! with a result or an error message (complete), or cancels it when the
    //! submitting call failed and the id was never handed out (cancel).
    //! take(id) hands each completed result out exactly once, in whatever
    //! order the caller asks for them, so concurrent callers each get the
    //! result of their own request.
    //!
    //! Ids start at 1, so 0 never names a request.
    //!
    //! Not thread-safe: the owner guards every call with its own mutex.
    template <class Result>
    class RequestCompletions
    {
    public:
        using Completion = std::variant<Result, std::string>;

        enum class State
        {
            Unknown, //!< Never reserved, cancelled, or already taken.
            Pending, //!< Reserved and still running.
            Done,    //!< Completed and waiting for take().
        };

        uint64_t reserve()
        {
            const uint64_t id = _next_id++;
            _entries.emplace(id, std::nullopt);
            return id;
        }

        //! Stores the result of a pending request. The entry already exists, so
        //! this does not allocate.
        void complete(uint64_t id, Completion completion)
        {
            const auto it = _entries.find(id);
            if (it != _entries.end())
                it->second.emplace(std::move(completion));
        }

        void cancel(uint64_t id)
        {
            _entries.erase(id);
        }

        State state(uint64_t id) const
        {
            const auto it = _entries.find(id);
            if (it == _entries.end())
                return State::Unknown;
            return it->second ? State::Done : State::Pending;
        }

        //! The result of `id` if it is done, removing it; nullopt otherwise.
        std::optional<Completion> take(uint64_t id)
        {
            const auto it = _entries.find(id);
            if (it == _entries.end() || !it->second)
                return std::nullopt;
            Completion completion = std::move(*it->second);
            _entries.erase(it);
            return completion;
        }

        //! Requests that are running or whose results have not been taken yet.
        size_t size() const
        {
            return _entries.size();
        }

        const Completion* peek(uint64_t id) const
        {
            const auto it = _entries.find(id);
            if (it == _entries.end() || !it->second)
                return nullptr;
            return &*it->second;
        }

    private:
        //! nullopt while the request is running.
        std::unordered_map<uint64_t, std::optional<Completion>> _entries;
        uint64_t _next_id{ 1 };
    };
}
