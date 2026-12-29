#include "project/Assets.h"

#include "File.h"
#include "Paths.h"
#include "project/store/Hash.h"

#include "state/Registry.h"

#include <cstdio>
#include <sys/clonefile.h>

namespace project {
namespace fs = std::filesystem;

bool Assets::IsReference(const fs::path &path) { return !path.empty() && path.is_relative(); }

fs::path Assets::Resolve(const fs::path &path) const {
    if (!IsReference(path)) return path;
    return path.native().starts_with("asset:/") ? Directory / DirectoryName / path.native().substr(7) : Paths::Repo() / path;
}

fs::path Assets::Reference(const fs::path &path) const {
    if (IsReference(path)) return path;
    if (!Directory.empty()) {
        const auto relative = fs::absolute(path).lexically_normal().lexically_relative(fs::absolute(Directory / DirectoryName).lexically_normal());
        if (!relative.empty() && *relative.begin() != "..") return fs::path{"asset:"} / relative;
    }
    std::error_code ec;
    const auto relative = fs::weakly_canonical(path, ec).lexically_relative(Paths::Repo());
    return ec || Paths::Repo().empty() || relative.empty() || *relative.begin() == ".." ? path : relative;
}

namespace {
std::expected<fs::path, std::string> StoreAsset(const Assets &assets, const fs::path &name, const store::Hash128 &hash, auto &&write) {
    auto reference = fs::path{"asset:"} / store::Hex(hash) / name.filename();
    const auto path = assets.Resolve(reference);
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) return reference;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return std::unexpected{"Cannot create asset directory: " + ec.message()};
    return write(path).transform([&] { return reference; });
}
} // namespace

std::expected<fs::path, std::string> Assets::Store(std::string_view name, std::span<const std::byte> bytes, const std::optional<store::Hash128> &hash) { // NOLINT(readability-make-member-function-const)
    return StoreAsset(*this, name, hash ? *hash : store::HashBytes(bytes), [&](const fs::path &path) { return File::WriteAtomic(path, bytes); });
}
std::expected<fs::path, std::string> Assets::Clone(const fs::path &file, const store::Hash128 &hash) { // NOLINT(readability-make-member-function-const)
    return StoreAsset(*this, file, hash, [&](const fs::path &path) -> std::expected<void, std::string> {
        if (clonefile(file.c_str(), path.c_str(), 0)) return std::unexpected{std::string{}};
        // The file cache holds a file just written, but not its clone, so keep the written one as the asset.
        renamex_np(file.c_str(), path.c_str(), RENAME_SWAP);
        return {};
    });
}

fs::path ResolveAsset(const state::Registry &r, const fs::path &path) {
    return Assets::IsReference(path) ? r.Resources.get<const Assets>().Resolve(path) : path;
}

fs::path AssetReference(const state::Registry &r, const fs::path &path) {
    const auto *assets = r.Resources.find<const Assets>();
    return assets ? assets->Reference(path) : path;
}
} // namespace project
