#pragma once

namespace state {
// Visits entity references in native component records and their nested values.
void ForEachEntity(auto &value, auto &&visit) {
    using T = std::remove_cvref_t<decltype(value)>;
    if constexpr (std::same_as<T, Entity>) visit(value);
    else if constexpr (requires { std::variant_size<T>::value; }) std::visit([&](auto &v) { ForEachEntity(v, visit); }, value);
    else if constexpr (requires { value.has_value(); }) {
        if (value) ForEachEntity(*value, visit);
    } else if constexpr (requires { value.data(); value.size(); }) {
        for (auto &v : value) ForEachEntity(v, visit);
    } else if constexpr (requires { value.extract(value.begin()); }) {
        // An associative container's entries leave it to have their keys visited, and go back in the order of their visited keys.
        T visited;
        while (!value.empty()) {
            auto entry = value.extract(value.begin());
            if constexpr (requires { entry.mapped(); }) {
                ForEachEntity(entry.key(), visit);
                ForEachEntity(entry.mapped(), visit);
            } else {
                ForEachEntity(entry.value(), visit);
            }
            visited.insert(std::move(entry));
        }
        value = std::move(visited);
    } else if constexpr (field::Walkable<T>) field::ForEach(value, [&](auto &v, auto) { ForEachEntity(v, visit); });
}
} // namespace state
