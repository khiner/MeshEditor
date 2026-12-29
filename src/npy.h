#pragma once

// Adapted .npy reader from libnpy (MIT).
// https://github.com/llohse/libnpy/blob/master/include/npy.hpp

#include <algorithm>
#include <charconv>
#include <complex>
#include <format>
#include <fstream>
#include <ranges>

namespace npy {
#if defined(__BYTE_ORDER) && __BYTE_ORDER == __BIG_ENDIAN || defined(__BIG_ENDIAN__) || defined(__ARMEB__) || \
    defined(__THUMBEB__) || defined(__AARCH64EB__) || defined(_MIBSEB) || defined(__MIBSEB) || defined(__MIBSEB__)
constexpr bool big_endian = true;
#else
constexpr bool big_endian = false;
#endif

using ndarray_len_t = uint64_t;
using shape_t = std::vector<ndarray_len_t>;
using version_t = std::pair<char, char>;

template<typename Scalar> struct npy_data {
    shape_t shape = {};
    bool fortran_order = false;
    std::vector<Scalar> data = {};
};

constexpr size_t magic_string_length = 6;
constexpr std::array<char, magic_string_length> magic_string{'\x93', 'N', 'U', 'M', 'P', 'Y'};

inline version_t read_magic(std::istream &istream) {
    std::array<char, magic_string_length + 2> buf{};
    istream.read(buf.data(), sizeof(buf));
    if (!istream) throw std::runtime_error("io error: failed reading file");
    if (!std::ranges::equal(magic_string, std::span{buf}.first(magic_string.size()))) throw std::runtime_error("this file does not have a valid npy format.");

    return {buf[magic_string_length], buf[magic_string_length + 1]};
}

inline std::string read_header(std::istream &istream) {
    const version_t version = read_magic(istream);
    uint32_t header_length = 0;
    if (version == version_t{1, 0}) {
        std::array<uint8_t, 2> header_len_le16{};
        istream.read(reinterpret_cast<char *>(header_len_le16.data()), 2);
        header_length = (header_len_le16[0] << 0) | (header_len_le16[1] << 8);

        if ((magic_string_length + 2 + 2 + header_length) % 16 != 0) {
            // TODO(llohse): display warning
        }
    } else if (version == version_t{2, 0}) {
        std::array<uint8_t, 4> header_len_le32{};
        istream.read(reinterpret_cast<char *>(header_len_le32.data()), 4);
        header_length = (header_len_le32[0] << 0) | (header_len_le32[1] << 8) | (header_len_le32[2] << 16) | (header_len_le32[3] << 24);

        if ((magic_string_length + 2 + 4 + header_length) % 16 != 0) {
            // TODO(llohse): display warning
        }
    } else {
        throw std::runtime_error("unsupported file format version");
    }

    auto buf_v = std::vector<char>(header_length);
    istream.read(buf_v.data(), header_length);
    return {buf_v.data(), header_length};
}

constexpr std::string_view trim(std::string_view str) {
    constexpr std::string_view whitespace = " \t";

    const auto begin = str.find_first_not_of(whitespace);
    if (begin == std::string_view::npos) return "";

    const auto end = str.find_last_not_of(whitespace);
    return str.substr(begin, end - begin + 1);
}

constexpr std::string_view get_value_from_map(std::string_view mapstr) {
    const size_t sep_pos = mapstr.find_first_of(':');
    if (sep_pos == std::string::npos) return "";

    return trim(mapstr.substr(sep_pos + 1));
}

// Parse a Python dictionary with known keys that do not occur in its values.
inline std::unordered_map<std::string_view, std::string_view> parse_dict(std::string_view in, std::span<const std::string_view> keys) {
    if (keys.empty()) return {};

    in = trim(in);
    if (in.size() < 2 || in.front() != '{' || in.back() != '}') throw std::runtime_error("Not a Python dictionary.");

    in = in.substr(1, in.length() - 2);

    std::vector<std::pair<size_t, std::string_view>> positions;
    for (auto value : keys) {
        const size_t pos = in.find(std::format("'{}'", value));
        if (pos == std::string::npos) throw std::runtime_error(std::format("Missing '{}' key.", value));

        positions.emplace_back(pos, std::move(value));
    }

    std::ranges::sort(positions);
    std::unordered_map<std::string_view, std::string_view> map;
    for (size_t i = 0; i < positions.size(); ++i) {
        const size_t begin{positions[i].first};
        size_t end{std::string_view::npos};
        auto key = positions[i].second;
        if (i + 1 < positions.size()) end = positions[i + 1].first;

        const auto raw_value = trim(in.substr(begin, end - begin));
        map.emplace(key, get_value_from_map(raw_value.back() == ',' ? raw_value.substr(0, raw_value.length() - 1) : raw_value));
    }

    return map;
}

constexpr bool parse_bool(std::string_view in) {
    if (in == "True") return true;
    if (in == "False") return false;

    throw std::runtime_error("Invalid python boolan.");
}

constexpr std::string_view parse_str(std::string_view in) {
    if (in.size() < 2 || in.front() != '\'' || in.back() != '\'') throw std::runtime_error("Invalid python string.");

    return in.substr(1, in.length() - 2);
}

inline std::vector<std::string> parse_tuple(std::string_view in) {
    in = trim(in);
    if (in.size() < 2 || in.front() != '(' || in.back() != ')') throw std::runtime_error("Invalid Python tuple.");

    std::istringstream iss(std::string{in.substr(1, in.length() - 2)});
    std::vector<std::string> v;
    for (std::string token; std::getline(iss, token, ',');) v.emplace_back(token);
    // A tuple can end with a comma.
    if (!v.empty() && trim(v.back()).empty()) v.pop_back();
    return v;
}

// std::stoul throws inside the standard library, which a handler for std::exception in code built without RTTI does not catch.
constexpr uint64_t parse_size(std::string_view in) {
    in = trim(in);
    uint64_t value{};
    if (std::from_chars(in.data(), in.data() + in.size(), value).ec != std::errc{}) throw std::runtime_error("Invalid number.");
    return value;
}

constexpr char little_endian_char = '<', big_endian_char = '>', no_endian_char = '|';
constexpr std::array<char, 3> endian_chars{little_endian_char, big_endian_char, no_endian_char};
constexpr std::array<char, 4> numtype_chars{'f', 'i', 'u', 'c'};

struct dtype_t {
    char byteorder, kind;
    uint32_t itemsize;

    auto operator<=>(const dtype_t &) const = default;
};

constexpr dtype_t parse_descr(std::string_view typestring) {
    if (typestring.length() < 3) throw std::runtime_error("Invalid typestring (length)");

    const char byteorder_c = typestring.at(0);
    const char kind_c = typestring.at(1);
    const auto itemsize_s = typestring.substr(2);
    if (!std::ranges::contains(endian_chars, byteorder_c)) throw std::runtime_error("Invalid typestring (byteorder)");
    if (!std::ranges::contains(numtype_chars, kind_c)) throw std::runtime_error("Invalid typestring (kind)");
    if (!std::ranges::all_of(itemsize_s, ::isdigit)) throw std::runtime_error("Invalid typestring (itemsize)");

    return {byteorder_c, kind_c, uint32_t(parse_size(itemsize_s))};
}

struct header_t {
    dtype_t dtype;
    shape_t shape;
    bool fortran_order;
};

constexpr header_t parse_header(std::string_view header) {
    static const std::vector<std::string_view> keys{"descr", "fortran_order", "shape"};
    auto dict_map = parse_dict(header.ends_with('\n') ? header.substr(0, header.length() - 1) : header, keys);
    if (dict_map.empty()) throw std::runtime_error("Invalid dictionary in header");

    shape_t shape;
    for (const auto &item : parse_tuple(dict_map["shape"])) shape.emplace_back(parse_size(item));

    return {parse_descr(parse_str(dict_map["descr"])), shape, parse_bool(dict_map["fortran_order"])};
}

constexpr char endian_char = (big_endian ? big_endian_char : little_endian_char);

template<typename T> constexpr bool is_complex_v = false;
template<typename T> constexpr bool is_complex_v<std::complex<T>> = true;

// Resolve NumPy dtypes at compile time without RTTI, mapping char to signed 'i'.
template<typename T>
constexpr dtype_t dtype_for() {
    constexpr char byteorder = sizeof(T) == 1 ? no_endian_char : endian_char;
    if constexpr (is_complex_v<T>) return {byteorder, 'c', sizeof(T)};
    else if constexpr (std::is_floating_point_v<T>) return {byteorder, 'f', sizeof(T)};
    else if constexpr (std::same_as<T, char> || std::is_signed_v<T>) return {byteorder, 'i', sizeof(T)};
    else return {byteorder, 'u', sizeof(T)};
}

// Leave the stream immediately after the header.
template<typename Scalar> inline header_t read_header(std::istream &in) {
    auto header = parse_header(read_header(in));
    if (const auto dtype = dtype_for<Scalar>(); header.dtype != dtype) throw std::runtime_error("Formatting error: typestrings do not match.");

    return header;
}

// Advance from the current stream position and leave the stream after the data.
template<typename Scalar> inline npy_data<Scalar> read_npy(std::istream &in, const header_t &header, size_t advance = 0, size_t size = 0) {
    const auto &shape = header.shape;
    size_t total_size = 1;
    for (const auto extent : shape) {
        if (__builtin_mul_overflow(total_size, extent, &total_size)) throw std::runtime_error("The file is shorter than its header's shape.");
    }
    const size_t read_size = size == 0 || size > total_size - advance ? total_size - advance : size;
    // Compare the read with the stream's length before allocating, since a header can name any shape.
    const auto begin = in.tellg();
    const auto stored = size_t(in.seekg(0, std::ios_base::end).tellg() - begin) / sizeof(Scalar);
    in.seekg(begin);
    if (!in || advance > total_size || advance > stored || read_size > stored - advance) throw std::runtime_error("The file is shorter than its header's shape.");

    npy_data<Scalar> data{shape, header.fortran_order, std::vector<Scalar>(read_size)};
    in.seekg(std::streamoff(sizeof(Scalar)) * std::streamoff(advance), std::ios_base::cur);
    in.read(reinterpret_cast<char *>(data.data.data()), sizeof(Scalar) * read_size);
    return data;
}
template<typename Scalar> inline npy_data<Scalar> read_npy(std::istream &in, size_t advance = 0, size_t size = 0) {
    return read_npy<Scalar>(in, read_header<Scalar>(in), advance, size);
}

template<typename Scalar> inline npy_data<Scalar> read_npy(const std::filesystem::path &path, size_t offset = 0, size_t size = 0) {
    std::ifstream in{path, std::ifstream::binary};
    if (!in) throw std::runtime_error(std::format("IO error: failed to open file: {}", path.string()));

    return read_npy<Scalar>(in, offset, size);
}

// Version 1.0 preamble and header, 128 bytes, for little-endian 32-bit floats in C order.
inline std::string encode_header(std::span<const uint32_t> shape) {
    std::string dims;
    for (const auto extent : shape) dims += std::format("{}, ", extent);
    const auto header = std::format("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}), }}", dims);
    return std::string{"\x93NUMPY\1\0\x76\0", 10} + std::format("{:117}\n", header);
}
} // namespace npy
