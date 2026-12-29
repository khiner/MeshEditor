#pragma once

#include <cstdint>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

// Includes and expression references read different fields even when the referenced collection forces a mode.
enum class CollectionMode : uint8_t { Automatic,
                                      Relationship,
                                      Expression };
enum class Expansion : uint8_t { Prims,
                                 Exact,
                                 Properties };

template<class Target> struct CollectionData {
    std::optional<bool> IncludeRoot;
    CollectionMode Mode{};
    Expansion Expand{};
    std::vector<Target> Includes, Excludes;
    std::string Expression;
    std::vector<Target> References; // Sdf expression atoms %:r0, %:r1, ...

    auto Transform(auto &&map) const {
        using T = decltype(map(std::declval<const Target &>()));
        const auto convert = [&](const auto &list) { return list | std::views::transform(map) | std::ranges::to<std::vector>(); };
        return CollectionData<T>{IncludeRoot, Mode, Expand, convert(Includes), convert(Excludes), Expression, convert(References)};
    }
    auto &Targets(this auto &self, bool include) { return include ? self.Includes : self.Excludes; }
    const auto &Inputs(bool pattern) const { return pattern ? References : Includes; }
    void ForEachReference(this auto &self, auto &&visit) {
        for (auto &ref : self.Includes) visit(ref, false);
        for (auto &ref : self.References) visit(ref, true);
    }
    bool Root(bool fallback) const { return Expand != Expansion::Exact && IncludeRoot.value_or(fallback); }
    bool operator==(const CollectionData &) const = default;
};
