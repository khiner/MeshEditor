#pragma once

#include <boost/ut.hpp>

#include <algorithm>
#include <cstdlib>
#include <format>
#include <iostream>
#include <sys/stat.h>

// With MESHEDITOR_TEST_SHARDS set to a folder, run only the top-level tests this process is first to claim there, so processes sharing an empty folder split the tests.
struct ShardRunner : boost::ut::runner<boost::ut::reporter_junit<boost::ut::printer>> {
    using runner::on;
    auto operator=(const boost::ut::options &options) {
        Filter = options.filter;
        runner::operator=(options);
    }
    template<class... Ts> auto on(boost::ut::events::test<Ts...> test) {
        // Claim each test by its definition order, which is the same in every process of the program.
        if (Depth == 0u && Claims && mkdir(std::format("{}/{}", Claims, Next++).c_str(), 0700) != 0) return;
        // A filter names one test at the depth of its last part.
        path_[level_] = test.name;
        Matched |= level_ == size_t(std::ranges::count(Filter, '.')) && filter_(level_, path_);
        ++Depth;
        runner::on(test);
        --Depth;
    }
    // Fail a filter that matches no test. A process that shares its tests cannot tell, since another one can run the match.
    [[nodiscard]] bool run(boost::ut::run_cfg rc = {}) {
        const bool failed = runner::run(rc);
        if (Filter.empty() || Matched || Claims) return failed;
        std::cerr << "\nNo test matches '" << Filter << "'.\n";
        return true;
    }

private:
    const char *Claims{std::getenv("MESHEDITOR_TEST_SHARDS")};
    unsigned Next{0}, Depth{0};
    std::string_view Filter;
    bool Matched{false};
};

template<class... Ts> inline auto boost::ut::cfg<boost::ut::override, Ts...> = ShardRunner{};
