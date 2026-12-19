#pragma once

#include "materialx/Library.h"

namespace mx {
std::string Literal(const Port &, const Value &);

struct FlatNode {
    uint32_t Declaration;
    std::vector<Source> Inputs; // By declaration input index
};

// Inline graph definitions in dependency order with interface inputs indexed by declaration.
// Replace unconnected geometric inputs with property nodes.
struct FlatGraph {
    std::vector<FlatNode> Nodes;
    std::vector<Source> Outputs; // By declaration output index

    // Instantiate the same typed implementation with either graph links or compiler expressions.
    template<class T>
    std::vector<T> Instantiate(const Library &lib, uint32_t declaration, std::span<const T> args, const auto &literal, const auto &emit) const {
        std::vector<std::vector<T>> outputs;
        outputs.reserve(Nodes.size());
        const auto resolve = [&](const Source &source, const Port &port) -> T {
            if (auto *in = std::get_if<InterfaceInput>(&source)) return args[in->Input];
            if (auto *out = std::get_if<NodeOutput>(&source)) return outputs[out->Node][out->Output];
            return literal(port, std::get<Value>(source));
        };
        for (const auto &node : Nodes) {
            const auto &d = lib.Declarations[node.Declaration];
            std::vector<T> in;
            in.reserve(node.Inputs.size());
            for (size_t i = 0; i < node.Inputs.size(); ++i) in.push_back(resolve(node.Inputs[i], d.Inputs[i]));
            outputs.emplace_back();
            emit(node.Declaration, d, in, outputs.back());
            if (outputs.back().empty()) return {};
        }
        std::vector<T> result;
        for (size_t o = 0; o < Outputs.size(); ++o) result.push_back(resolve(Outputs[o], lib.Declarations[declaration].Outputs[o]));
        return result;
    }
};

FlatGraph Flatten(const Library &, uint32_t declaration);
// One precompiled graph for the common Schlick-over-diffuse material, with optional metal.
FlatGraph LayeredBase(const Library &);

// Compose BSDFs in dependency order. The renderer needs each distinct leaf's share of the
// surface response for light integration and sampling, including leaves shared by many layers.
struct Composition {
    struct Operation {
        const Declaration *Decl{};
        std::string_view Function;
        std::vector<std::string> Inputs;
        std::vector<std::pair<uint32_t, uint32_t>> Children; // Input index and BSDF node
        const std::string &Arg(std::string_view port) const { return Inputs.at(PortOf(*Decl, port)); }
        std::string Emit(std::string_view result, bool transmission = false) const;
        std::string Fresnel() const;
    };
    explicit Composition(size_t count) : Nodes(count) {}
    std::vector<Operation> Nodes;
    std::vector<std::string> Weights(uint32_t root, std::string &code) const;
};
} // namespace mx
