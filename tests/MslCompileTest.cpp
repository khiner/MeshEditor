// Checks that the app loads each named shader's offline library and compiles none of them from source.
#include "metal/MslSource.h"

#include <print>

namespace fs = std::filesystem;

int main(int argc, char **argv) {
    if (argc < 3) {
        std::println(stderr, "Usage: {} SHADER_DIRECTORY SOURCE...", argv[0]);
        return 1;
    }
    const fs::path root = argv[1];
    try {
        for (int i = 2; i < argc; ++i) {
            const fs::path source = argv[i];
            auto binary = root / source;
            binary.replace_extension(".metallib");
            if (!msl::Load(root, source).CanLoadBinary(root, binary)) {
                std::println(stderr, "MeshEditor would recompile {} from source", (root / source).string());
                return 1;
            }
        }
    } catch (const std::exception &error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    return 0;
}
