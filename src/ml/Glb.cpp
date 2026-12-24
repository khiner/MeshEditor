#include "ml/Models.h"

#include "File.h"

#include <format>
#include <ostream>

namespace ml {
bool WriteRuns(const std::filesystem::path &file, std::span<const std::span<const std::byte>> runs) {
    return File::WriteAtomic(file, [&](std::ostream &out) {
               for (const auto run : runs) out.write(reinterpret_cast<const char *>(run.data()), std::streamsize(run.size()));
               return bool(out);
           })
        .has_value();
}

bool WriteGlb(const std::filesystem::path &file, std::string_view members, std::span<const std::span<const std::byte>> runs) {
    constexpr uint32_t Magic{0x46546C67u}, JsonChunk{0x4E4F534Au}, BinaryChunk{0x004E4942u};
    size_t size = 0u;
    std::vector<std::string> views;
    for (const auto run : runs) {
        views.push_back(std::format(R"({{"buffer":0,"byteOffset":{},"byteLength":{}}})", size, run.size()));
        size += run.size();
    }
    auto json = std::format(R"({{"asset":{{"version":"2.0"}},{},"buffers":[{{"byteLength":{}}}],"bufferViews":{::s}}})", members, size, views);
    json.resize((json.size() + 3u) / 4u * 4u, ' ');
    const std::string padding((4u - size % 4u) % 4u, '\0');
    size += padding.size();
    const uint32_t header[]{Magic, 2u, uint32_t(28u + json.size() + size), uint32_t(json.size()), JsonChunk}, binary[]{uint32_t(size), BinaryChunk};
    std::vector parts{std::as_bytes(std::span<const uint32_t>{header}), std::as_bytes(std::span<const char>{json}), std::as_bytes(std::span<const uint32_t>{binary})};
    parts.append_range(runs);
    parts.push_back(std::as_bytes(std::span<const char>{padding}));
    return WriteRuns(file, parts);
}
} // namespace ml
