#pragma once

#include <CoreFoundation/CoreFoundation.h>

#include <memory>
#include <string>

struct CFReleaser {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template<typename T> using CFOwned = std::unique_ptr<std::remove_pointer_t<T>, CFReleaser>;

inline std::string Utf8(CFStringRef text) {
    std::string bytes(size_t(CFStringGetMaximumSizeForEncoding(CFStringGetLength(text), kCFStringEncodingUTF8)) + 1u, '\0');
    return CFStringGetCString(text, bytes.data(), CFIndex(bytes.size()), kCFStringEncodingUTF8) ? bytes.c_str() : "";
}
