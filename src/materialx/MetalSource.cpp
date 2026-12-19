#include "materialx/MetalSource.h"

#include <format>

namespace mx {
std::string MetalSource(const Library &lib, std::span<const uint32_t> definitions, std::string_view declarations, std::string_view guard) {
    // Earlier-only dependencies allow a single reverse pass.
    std::vector<bool> used(lib.Definitions.size());
    for (const auto d : definitions) used[d] = true;
    for (auto d = uint32_t(used.size()); d-- > 0u;) {
        if (used[d])
            for (const auto use : lib.Definitions[d].Uses) used[use] = true;
    }
    std::string out{"#include <metal_stdlib>\nusing namespace metal;\n"};
    out += declarations;
    for (uint32_t d = 0; d < used.size(); ++d) {
        if (used[d]) out += std::format("#ifndef {2}_{0}\n#define {2}_{0}\n{1}#endif\n", d, lib.Definitions[d].Text, guard);
    }
    return out;
}

std::string Call(const Library &lib, uint32_t declaration, std::span<const std::string> arguments, std::span<const std::string> results, std::vector<uint32_t> &definitions) {
    const auto &implementation = lib.Implementations[declaration];
    if (const auto *fn = std::get_if<FunctionCall>(&implementation)) {
        definitions.append_range(fn->Definitions);
        std::string call{fn->Function + "("};
        for (const auto &argument : arguments) call += argument + ", ";
        for (const auto &result : results) call += result + ", ";
        call.resize(call.size() - 2);
        return call + ");";
    }
    const auto &d = lib.Declarations[declaration];
    const auto &op = std::get<InlineExpression>(implementation);
    definitions.append_range(op.Definitions);
    std::string expression;
    const std::string_view source{op.Source};
    size_t pos = 0;
    for (auto open = source.find("{{"); open != std::string_view::npos; open = source.find("{{", pos)) {
        const auto close = source.find("}}", open);
        const auto input = PortOf(d, source.substr(open + 2, close - open - 2));
        expression += std::format("{}({})", source.substr(pos, open - pos), arguments[input]);
        pos = close + 2;
    }
    expression += source.substr(pos);
    return std::format("{} = {};", results.front(), expression);
}
} // namespace mx
