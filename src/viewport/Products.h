#pragma once
#include "state/Entity.h"
#include <array>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace state {
struct Registry;
}

struct ProductRequest {
    std::filesystem::path Directory;
    std::string Settings, Product, Pass;
    state::Entity Camera{state::Null};
    std::optional<std::array<int, 2>> Frames;
    bool Overwrite{};
};
std::expected<std::string, std::string> ProductSettings(const state::Registry &, const ProductRequest &);
using ProductProgress = std::function<bool(const std::string &)>;
std::expected<std::string, std::string> DescribeProducts(const state::Registry &, state::Entity viewport, const ProductRequest &);
std::expected<void, std::string> WriteProducts(state::Registry &, state::Entity viewport, const ProductRequest &, const ProductProgress & = {});
