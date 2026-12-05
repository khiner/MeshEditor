#include "usd/LayerFormats.h"

#include "File.h"

#include <arm_acle.h>

#include <ctime>
#include <format>
#include <ostream>

// The package format of the AOUSD Core Specification 1.0.1, section 16.4: an uncompressed zip without ZIP64, with each member's data 64-byte aligned.
namespace usd {
namespace {
uint32_t Crc32(uint32_t crc, std::span<const std::byte> bytes) {
    const auto *at = bytes.data();
    auto size = bytes.size();
    for (; size >= 8; size -= 8, at += 8) {
        uint64_t word;
        std::memcpy(&word, at, sizeof word);
        crc = __crc32d(crc, word);
    }
    for (; size > 0; --size, ++at) crc = __crc32b(crc, uint8_t(*at));
    return crc;
}

constexpr size_t DataAlignment = 64;
// The extra field that pads a member's data to the alignment: an unreserved header ID, the padding size, then zeros.
constexpr uint16_t PaddingId = 0x1986, PaddingHeaderSize = 4;

struct Member {
    std::string Name;
    uint32_t Crc, Size, Offset;
    uint16_t Padding;
};
} // namespace

bool WriteUsdz(const Layer &layer, const std::filesystem::path &path, std::span<const std::filesystem::path> files) {
    std::vector<std::byte> buffer;
    const auto layer_runs = CrateRuns(layer, buffer);
    if (!layer_runs) return false;
    std::vector<std::vector<std::byte>> contents;
    for (const auto &file : files) {
        auto bytes = File::Read(file);
        if (!bytes) return false;
        contents.push_back(std::move(*bytes));
    }

    // A package past the format's 4 GiB or 65,535 members fails and leaves the file at the path as it was.
    return bool(File::WriteAtomic(path, [&](std::ostream &out) {
        bool ok = files.size() < UINT16_MAX;
        uint64_t offset = 0;
        const auto write = [&](const void *data, size_t size) {
            out.write(static_cast<const char *>(data), std::streamsize(size));
            offset += size;
        };
        const auto put = [&](auto v) { write(&v, sizeof v); };
        // Modification times are the save's local time in MS-DOS form.
        const auto now = std::time(nullptr);
        std::tm local{};
        localtime_r(&now, &local);
        const auto dos_time = uint16_t(local.tm_hour << 11 | local.tm_min << 5 | local.tm_sec / 2);
        const auto dos_date = uint16_t((local.tm_year - 80) << 9 | (local.tm_mon + 1) << 5 | local.tm_mday);

        const auto padding = [&](uint16_t size) {
            if (size == 0) return;
            std::array<std::byte, DataAlignment + PaddingHeaderSize> extra{};
            const auto padding_size = uint16_t(size - PaddingHeaderSize);
            std::memcpy(extra.data(), &PaddingId, 2);
            std::memcpy(extra.data() + 2, &padding_size, 2);
            write(extra.data(), size);
        };
        // The fields a local header and a central directory entry share, from the version needed to extract to the extra field's length.
        const auto fields = [&](const Member &m) {
            put(uint16_t{10}); // Version needed to extract
            put(uint16_t{0}); // Flags
            put(uint16_t{0}); // Stored
            put(dos_time);
            put(dos_date);
            put(m.Crc);
            put(m.Size);
            put(m.Size);
            put(uint16_t(m.Name.size()));
            put(m.Padding);
        };
        std::vector<Member> members;
        const auto member = [&](std::string name, std::span<const std::span<const std::byte>> runs) {
            uint64_t size = 0;
            uint32_t crc = ~0u;
            for (const auto run : runs) crc = Crc32(crc, run), size += run.size();
            const auto data_offset = offset + 30 + name.size();
            auto pad = uint16_t((DataAlignment - data_offset % DataAlignment) % DataAlignment);
            if (pad > 0 && pad < PaddingHeaderSize) pad += DataAlignment;
            members.push_back({std::move(name), ~crc, uint32_t(size), uint32_t(offset), pad});
            ok = ok && size <= UINT32_MAX && offset <= UINT32_MAX;
            const auto &m = members.back();
            put(uint32_t{0x04034b50});
            fields(m);
            write(m.Name.data(), m.Name.size());
            padding(m.Padding);
            for (const auto run : runs) write(run.data(), run.size());
        };
        member(std::format("{}.usdc", path.stem().string()), *layer_runs);
        for (size_t i = 0; i < files.size(); ++i) member(files[i].filename().string(), std::array{std::span<const std::byte>{contents[i]}});

        const auto directory = offset;
        for (const auto &m : members) {
            put(uint32_t{0x02014b50});
            put(uint16_t{0}); // Version made by
            fields(m);
            put(uint16_t{0}); // Comment length
            put(uint16_t{0}); // Disk number
            put(uint16_t{0}); // Internal attributes
            put(uint32_t{0}); // External attributes
            put(m.Offset);
            write(m.Name.data(), m.Name.size());
            padding(m.Padding);
        }
        const auto directory_size = offset - directory;
        put(uint32_t{0x06054b50});
        put(uint16_t{0});
        put(uint16_t{0});
        put(uint16_t(members.size()));
        put(uint16_t(members.size()));
        put(uint32_t(directory_size));
        put(uint32_t(directory));
        put(uint16_t{0});
        ok = ok && directory + directory_size <= UINT32_MAX;
        return ok && bool(out);
    }));
}
} // namespace usd
