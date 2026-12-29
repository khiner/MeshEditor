#pragma once

// Adapted .npy reader from libnpy (MIT).
// https://github.com/llohse/libnpy/blob/master/include/npy.hpp

#include <charconv>
#include <format>
#include <fstream>
#include <ranges>

namespace npy {
struct header_t {
    std::vector<uint64_t> shape;
    bool fortran_order;
};

inline std::string read_header(std::istream &istream) {
    constexpr std::string_view magic_string{"\x93NUMPY"};
    std::array<char, magic_string.size()> magic{};
    std::array<uint8_t, 2> version{};
    istream.read(magic.data(), magic.size()).read(reinterpret_cast<char *>(version.data()), version.size());
    if (!istream) throw std::runtime_error("io error: failed reading file");
    if (!std::ranges::equal(magic_string, magic)) throw std::runtime_error("this file does not have a valid npy format.");
    if ((version[0] != 1 && version[0] != 2) || version[1] != 0) throw std::runtime_error("unsupported file format version");

    // The file and the machine are little-endian.
    uint32_t header_length = 0;
    istream.read(reinterpret_cast<char *>(&header_length), version[0] == 1 ? 2 : 4);
    std::string header(header_length, '\0');
    istream.read(header.data(), header_length);
    return header;
}

constexpr std::string_view trim(std::string_view str) {
    constexpr std::string_view whitespace = " \t";

    const auto begin = str.find_first_not_of(whitespace);
    if (begin == std::string_view::npos) return "";

    const auto end = str.find_last_not_of(whitespace);
    return str.substr(begin, end - begin + 1);
}

// Return the text of a key's value in a Python dictionary with these keys, which do not occur in its values.
inline std::string_view get_value(std::string_view dict, std::string_view key) {
    const auto begin = dict.find(key);
    if (begin == std::string_view::npos) throw std::runtime_error(std::format("Missing {} key.", key));

    auto end = dict.size();
    for (const std::string_view other : {"'descr'", "'fortran_order'", "'shape'"}) {
        if (const auto at = dict.find(other); at > begin && at < end) end = at;
    }
    auto entry = trim(dict.substr(begin, end - begin));
    if (entry.ends_with(',')) entry.remove_suffix(1);
    return trim(entry.substr(entry.find(':') + 1));
}

// std::stoul throws inside the standard library, which a handler for std::exception in code built without RTTI does not catch.
constexpr uint64_t parse_size(std::string_view in) {
    in = trim(in);
    uint64_t value{};
    if (std::from_chars(in.data(), in.data() + in.size(), value).ec != std::errc{}) throw std::runtime_error("Invalid number.");
    return value;
}

inline std::vector<uint64_t> parse_shape(std::string_view in) {
    if (in.size() < 2 || in.front() != '(' || in.back() != ')') throw std::runtime_error("Invalid Python tuple.");

    in = trim(in.substr(1, in.length() - 2));
    // A tuple can end with a comma.
    if (in.ends_with(',')) in.remove_suffix(1);
    return in | std::views::split(',') | std::views::transform([](auto item) { return parse_size(std::string_view{item}); }) | std::ranges::to<std::vector>();
}

// Leave the stream immediately after the header.
template<typename Scalar> inline header_t read_header(std::istream &in) {
    const auto header = read_header(in);
    auto dict = trim(header.ends_with('\n') ? std::string_view{header}.substr(0, header.length() - 1) : header);
    if (dict.size() < 2 || dict.front() != '{' || dict.back() != '}') throw std::runtime_error("Not a Python dictionary.");

    dict = dict.substr(1, dict.length() - 2);
    if (get_value(dict, "'descr'") != std::format("'<{}{}'", std::floating_point<Scalar> ? 'f' : 'i', sizeof(Scalar))) throw std::runtime_error("Formatting error: typestrings do not match.");
    const auto fortran_order = get_value(dict, "'fortran_order'");
    if (fortran_order != "True" && fortran_order != "False") throw std::runtime_error("Invalid python boolan.");

    return {parse_shape(get_value(dict, "'shape'")), fortran_order == "True"};
}

// Advance from the current stream position and leave the stream after the data.
template<typename Scalar> inline std::vector<Scalar> read_npy(std::istream &in, const header_t &header, size_t advance = 0, size_t size = SIZE_MAX) {
    size_t total_size = 1;
    for (const auto extent : header.shape) {
        if (__builtin_mul_overflow(total_size, extent, &total_size)) throw std::runtime_error("The file is shorter than its header's shape.");
    }
    const size_t read_size = std::min(size, total_size - advance);
    // Compare the read with the stream's length before allocating, since a header can name any shape.
    const auto begin = in.tellg();
    const auto stored = size_t(in.seekg(0, std::ios_base::end).tellg() - begin) / sizeof(Scalar);
    in.seekg(begin);
    if (!in || advance > total_size || advance > stored || read_size > stored - advance) throw std::runtime_error("The file is shorter than its header's shape.");

    std::vector<Scalar> data(read_size);
    in.seekg(std::streamoff(sizeof(Scalar)) * std::streamoff(advance), std::ios_base::cur);
    in.read(reinterpret_cast<char *>(data.data()), sizeof(Scalar) * read_size);
    return data;
}

// Version 1.0 preamble and header, 128 bytes, for little-endian 32-bit floats in C order.
inline std::string encode_header(std::span<const uint32_t> shape) {
    std::string dims;
    for (const auto extent : shape) dims += std::format("{}, ", extent);
    const auto header = std::format("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}), }}", dims);
    return std::string{"\x93NUMPY\1\0\x76\0", 10} + std::format("{:117}\n", header);
}
} // namespace npy
