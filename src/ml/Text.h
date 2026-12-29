#pragma once

#include "CFOwned.h"

#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <string_view>

namespace ml {
// Null if the text is not UTF-8
inline CFOwned<CFMutableStringRef> StringOf(std::string_view text) {
    const CFOwned<CFStringRef> read{CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(text.data()), CFIndex(text.size()), kCFStringEncodingUTF8, false)};
    return CFOwned<CFMutableStringRef>{read ? CFStringCreateMutableCopy(nullptr, 0, read.get()) : nullptr};
}

inline std::string Utf8(char32_t c) {
    std::string bytes(U8_LENGTH(c), '\0');
    size_t at = 0u;
    U8_APPEND_UNSAFE(bytes.data(), at, c);
    return bytes;
}
// Empty if the text is not UTF-8
inline std::u32string Characters(std::string_view text) {
    std::u32string characters;
    for (size_t at = 0u; at < text.size();) {
        UChar32 c;
        U8_NEXT(text.data(), at, text.size(), c);
        if (c < 0) return {};
        characters.push_back(char32_t(c));
    }
    return characters;
}
// Whether the text has a letter or a number. Bytes that are not UTF-8 count as neither.
inline bool HasWords(std::string_view text) {
    for (size_t at = 0u; at < text.size();) {
        UChar32 c;
        U8_NEXT(text.data(), at, text.size(), c);
        if (c >= 0 && U_GET_GC_MASK(c) & (U_GC_L_MASK | U_GC_N_MASK)) return true;
    }
    return false;
}
// Whether the byte continues a character of UTF-8
inline bool Continues(char byte) { return (uint8_t(byte) & 0xC0u) == 0x80u; }
} // namespace ml
