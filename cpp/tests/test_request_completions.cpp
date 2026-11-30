#include "common/requestcompletions.h"

#include <gtest/gtest.h>

#include <string>
#include <variant>

namespace
{
    using Completions = rsinfer::RequestCompletions<int>;
    using State = Completions::State;

    int take_value(Completions& completions, uint64_t id)
    {
        auto completion = completions.take(id);
        EXPECT_TRUE(completion.has_value());
        EXPECT_TRUE(std::holds_alternative<int>(*completion));
        return std::get<int>(*completion);
    }
}

TEST(RequestCompletions, IdsAreUniqueAndNeverZero)
{
    Completions completions;
    const auto first = completions.reserve();
    const auto second = completions.reserve();
    EXPECT_NE(first, 0u);
    EXPECT_NE(second, 0u);
    EXPECT_NE(first, second);
}

TEST(RequestCompletions, UnknownIdHasNothing)
{
    Completions completions;
    EXPECT_EQ(completions.state(42), State::Unknown);
    EXPECT_FALSE(completions.take(42).has_value());
}

TEST(RequestCompletions, PendingUntilCompleted)
{
    Completions completions;
    const auto id = completions.reserve();
    EXPECT_EQ(completions.state(id), State::Pending);
    EXPECT_FALSE(completions.take(id).has_value());
    EXPECT_EQ(completions.state(id), State::Pending); // a failed take keeps it

    completions.complete(id, 7);
    EXPECT_EQ(completions.state(id), State::Done);
    EXPECT_EQ(take_value(completions, id), 7);
}

TEST(RequestCompletions, ResultsCanBeTakenInAnyOrder)
{
    Completions completions;
    const auto first = completions.reserve();
    const auto second = completions.reserve();
    const auto third = completions.reserve();

    completions.complete(second, 2);
    // A later request can be taken while an earlier one is still running.
    EXPECT_EQ(take_value(completions, second), 2);
    EXPECT_EQ(completions.state(first), State::Pending);

    completions.complete(first, 1);
    completions.complete(third, 3);
    EXPECT_EQ(take_value(completions, third), 3);
    EXPECT_EQ(take_value(completions, first), 1);
    EXPECT_EQ(completions.size(), 0u);
}

TEST(RequestCompletions, EachResultIsTakenOnce)
{
    Completions completions;
    const auto id = completions.reserve();
    completions.complete(id, 5);
    EXPECT_EQ(take_value(completions, id), 5);
    EXPECT_EQ(completions.state(id), State::Unknown);
    EXPECT_FALSE(completions.take(id).has_value());
}

TEST(RequestCompletions, CancelledIdsAreUnknown)
{
    Completions completions;
    const auto cancelled = completions.reserve();
    const auto kept = completions.reserve();
    completions.cancel(cancelled);

    EXPECT_EQ(completions.state(cancelled), State::Unknown);
    // Completing a cancelled id is ignored instead of resurrecting it.
    completions.complete(cancelled, 1);
    EXPECT_EQ(completions.state(cancelled), State::Unknown);

    completions.complete(kept, 2);
    EXPECT_EQ(take_value(completions, kept), 2);
}

TEST(RequestCompletions, ErrorsAreReturnedForTheirId)
{
    Completions completions;
    const auto failed = completions.reserve();
    const auto ok = completions.reserve();
    completions.complete(ok, 2);
    completions.complete(failed, std::string("failed"));

    EXPECT_EQ(take_value(completions, ok), 2);
    auto error = completions.take(failed);
    ASSERT_TRUE(error.has_value());
    ASSERT_TRUE(std::holds_alternative<std::string>(*error));
    EXPECT_EQ(std::get<std::string>(*error), "failed");
}
