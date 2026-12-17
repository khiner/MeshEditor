#include "render/Photometry.h"
#include "File.h"
#include "usd/Package.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <sstream>

namespace {
std::expected<std::string, std::string> Read(const std::filesystem::path &path) {
    if (path.native().ends_with(']')) {
        if (auto member = usd::MapPackageMember(path.native()))
            return std::string(reinterpret_cast<const char *>(member->Bytes.data()), member->Bytes.size());
    }
    return File::ReadAsString(path);
}

// Exact integral of a linearly interpolated column with the spherical area measure.
double Integral(std::span<const float> axis, std::span<const float> values, bool polar, size_t stride) {
    constexpr double radians = std::numbers::pi / 180;
    double sum = 0;
    for (size_t i = 1; i < axis.size(); ++i) {
        const double a = axis[i - 1] * radians, b = axis[i] * radians;
        const auto x = values[(i - 1) * stride], y = values[i * stride];
        const double slope = (y - x) / (b - a);
        if (polar) sum += x * std::cos(a) - y * std::cos(b) + slope * (std::sin(b) - std::sin(a));
        else sum += y * std::sin(b) - x * std::sin(a) + slope * (std::cos(b) - std::cos(a));
    }
    return sum;
}
} // namespace

std::expected<Photometry, std::string> ReadPhotometry(const std::filesystem::path &path) {
    auto file = Read(path);
    if (!file) return std::unexpected{file.error()};
    const auto fail = [&](std::string_view why) { return std::unexpected{path.string() + ": " + std::string(why)}; };
    const std::string_view version = std::string_view{*file}.substr(0, file->find_first_of("\r\n"));
    const bool legacy = version == "IESNA91" || version == "IESNA:LM-63-1995" || !version.starts_with("IES");
    if (!legacy && version != "IESNA:LM-63-2002" && version != "IES:LM-63-2019") return fail("Unsupported LM-63 revision");
    const auto begin = file->find("\nTILT=");
    if (begin == std::string::npos) return fail("Missing TILT line");
    const auto end = file->find_first_of("\r\n", begin + 6);
    if (end == std::string::npos) return fail("Missing photometric data");
    auto tilt = file->substr(begin + 6, end - begin - 6);
    tilt.erase(tilt.find_last_not_of(" \t") + 1);
    auto numbers = [](std::string text) {
        std::ranges::replace(text, ',', ' ');
        std::istringstream input{std::move(text)};
        input.imbue(std::locale::classic());
        return input;
    };
    auto input = numbers(file->substr(end));
    const auto read = [](std::istream &in, std::span<float> out, bool axis = false) {
        for (auto &x : out)
            if (!(in >> x) || !std::isfinite(x) || (!axis && x < 0)) return false;
        return !axis || std::ranges::adjacent_find(out, std::greater_equal{}) == out.end();
    };
    int geometry = 0, nt = 0;
    std::vector<float> factors;
    if (tilt != "NONE") {
        std::istringstream external;
        if (tilt != "INCLUDE") {
            const auto inner = usd::InnermostPath(path.native());
            const auto relative = (std::filesystem::path{inner}.parent_path() / tilt).lexically_normal();
            const auto target = path.native().ends_with(']') ? path.native().substr(0, path.native().rfind('[') + 1) + relative.string() + "]" : relative.string();
            auto dependency = Read(target);
            if (!dependency) return fail("Cannot read tilt file " + target);
            external = numbers(std::move(*dependency));
        }
        auto &stream = tilt == "INCLUDE" ? input : external;
        if (!(stream >> geometry >> nt) || geometry < 1 || geometry > 3 || nt <= 0 || nt > 65536) return fail("Invalid lamp tilt header");
        factors.resize(nt * 2);
        if (!read(stream, std::span{factors}.first(nt), true) || !read(stream, std::span{factors}.subspan(nt))) return fail("Invalid tilt table");
    }
    int lamps, nv, nh, type, units;
    double lumens, multiplier, width, length, height, ballast, reserved, watts;
    if (!(input >> lamps >> lumens >> multiplier >> nv >> nh >> type >> units >> width >> length >> height >> ballast >> reserved >> watts) ||
        lamps < 1 || nv < 2 || nh < 1 || type < 1 || type > 3 || units < 1 || units > 2 || uint64_t(nv) * nh > std::min<size_t>(file->size(), 1u << 24))
        return fail("Invalid LM-63 header");
    // LM-63-02 sections 5.14-15 reserve the old ballast-lamp photometric factor.
    multiplier *= ballast * (legacy ? reserved : 1.);
    if (!(multiplier >= 0) || !std::isfinite(multiplier)) return fail("Invalid intensity multiplier");
    Photometry profile{{float(type), float(nv), float(nh), float(geometry), float(nt)}};
    profile.Table.resize(5 + nv + nh + nv * nh);
    const auto data = std::span{profile.Table}.subspan(5);
    const auto vertical = data.first(nv), horizontal = data.subspan(nv, nh), values = data.subspan(nv + nh);
    if (!read(input, vertical, true) || !read(input, horizontal, true) || !read(input, values)) return fail("Invalid angles or candela values");
    if (vertical.front() < (type == 1 ? 0 : -90) || vertical.back() > (type == 1 ? 180 : 90) ||
        horizontal.front() < (type == 1 ? 0 : -90) || horizontal.back() > (type == 1 ? 360 : 90)) return fail("Angles outside photometric domain");
    for (auto &value : values) {
        value = float(value * multiplier);
        if (!std::isfinite(value)) return fail("Intensity overflow");
    }
    constexpr double radians = std::numbers::pi / 180;
    double power = 0;
    const bool lateral = type == 2;
    const auto &angle = lateral ? vertical : horizontal;
    const int count = int(angle.size());
    // Type B integrates along columns. The other types follow contiguous rows.
    for (int i = 0; i < count; ++i) {
        double width_rad = 2 * std::numbers::pi;
        if (count > 1) {
            width_rad = .5 * radians * (angle[std::min(i + 1, count - 1)] - angle[std::max(i - 1, 0)]);
            if (type == 1 && horizontal.front() == 0 && horizontal.back() == 90) width_rad *= 4;
            else if ((type == 1 && horizontal.back() - horizontal.front() == 180) || (type != 1 && horizontal.front() == 0)) width_rad *= 2;
        }
        if (type != 1 && vertical.front() == 0) width_rad *= 2;
        power += width_rad * Integral(lateral ? horizontal : vertical, values.subspan(lateral ? i : i * nv), type == 1, lateral ? nv : 1);
    }
    profile.Gain = power > 0 ? float(4 * std::numbers::pi / power) : 0;
    profile.Table.append_range(factors);
    return profile;
}
