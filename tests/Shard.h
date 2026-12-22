#pragma once

#include <boost/ut.hpp>

#include <cstdlib>
#include <format>
#include <sys/stat.h>

// With MESHEDITOR_TEST_SHARDS set to a folder, run only the top-level tests this process is first to claim there, so processes sharing an empty folder split the tests.
struct ShardRunner : boost::ut::runner<boost::ut::reporter_junit<boost::ut::printer>> {
    using runner::on;
    using runner::operator=;
    template<class... Ts> auto on(boost::ut::events::test<Ts...> test) {
        // Claim each test by its definition order, which is the same in every process of the program.
        if (Depth == 0u && Claims && mkdir(std::format("{}/{}", Claims, Next++).c_str(), 0700) != 0) return;
        ++Depth;
        runner::on(test);
        --Depth;
    }

private:
    const char *Claims{std::getenv("MESHEDITOR_TEST_SHARDS")};
    unsigned Next{0}, Depth{0};
};

template<class... Ts> inline auto boost::ut::cfg<boost::ut::override, Ts...> = ShardRunner{};
