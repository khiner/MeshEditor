#pragma once

#include "metal/Command.h"
#include "metal/Image.h"
#include "metal/MetalSchema.h"
#include "metal/MslSource.h"

#include <future>

#include <Metal/MTLComputePipeline.hpp>
#include <Metal/MTLLibrary.hpp>
#include <Metal/MTLRenderPipeline.hpp>

namespace MTL4 {
class PipelineDescriptor;
class ComputePipelineDescriptor;
class Compiler;
class CompilerTaskOptions;
class PipelineDataSetSerializer;
class Archive;
} // namespace MTL4

namespace mtl {
inline constexpr uint32_t MaxMeshThreadgroupsPerGrid{1'048'575};

struct FunctionConstant {
    uint32_t Index;
    MTL::DataType Type;
    uint32_t Value; // Stores a bool, uint, or float bit pattern interpreted according to Type.
};

enum class ArchiveMode : uint8_t {
    Read,
    ReadOnly, // Leave state empty for archive misses.
    Write, // Reuse archived binaries and compile compute pipelines concurrently before WriteArchive.
};

// Invalidate shader libraries on source or include changes.
struct LibraryCache {
    // Leave sets empty to disable per-set archive writes.
    LibraryCache(const Context &ctx, std::filesystem::path shaders_dir, std::filesystem::path archive = {}, ArchiveMode mode = ArchiveMode::Read, std::filesystem::path sets = {});
    ~LibraryCache();
    LibraryCache(const LibraryCache &) = delete;
    LibraryCache &operator=(const LibraryCache &) = delete;
    LibraryCache(LibraryCache &&) noexcept;

    MTL::Library *Get(const std::filesystem::path &relative_path, const std::vector<std::string> &defines = {});
    LibraryCache BackgroundCache() const { return {Ctx, ShadersDir}; }
    // Independent read-only cache of the same archive, for background pipeline creation.
    std::unique_ptr<LibraryCache> PrewarmCache() const;
    // Return true only if the set or cache archive supplied every requested pipeline.
    bool LoadSet(std::string_view name, const std::function<void()> &create);
    // Return whether the set archive was written from pipelines created through the supplied cache on any thread.
    // Delete set archives after 30 days without a load.
    bool CompileSet(std::string_view name, const std::function<void(LibraryCache &)> &create) const;
    void Clear();
    // Replace the archive once after creating all pipelines and throw on compilation failure.
    bool WriteArchive();

    MTL4::Compiler *PipelineCompiler() const { return Compiler.get(); }
    MTL4::CompilerTaskOptions *CompileOptions() const { return Lookup.get(); }
    bool ArchiveOnly() const { return Mode == ArchiveMode::ReadOnly || LoadingSet; }
    // Write-mode pipelines compile only into the archive.
    bool BindsPipelines() const { return Mode != ArchiveMode::Write; }
    // WriteArchive waits for background compute compilation.
    // `what` identifies the pipeline in a compile error.
    void CompileInBackground(MTL4::ComputePipelineDescriptor *, std::string what);
    NS::SharedPtr<MTL::ComputePipelineState> FindComputePipeline(const MTL4::ComputePipelineDescriptor *) const;
    NS::SharedPtr<MTL::RenderPipelineState> FindRenderPipeline(const MTL4::PipelineDescriptor *) const;
    void NotePipelineCreated() { ++CompileMisses; }
    void NotePipelineAbsent() { Absent = true; }
    uint32_t ArchiveHitCount() const { return ArchiveHits; }
    uint32_t CompileMissCount() const { return CompileMisses; }
    uint32_t BinaryLibraryLoadCount() const { return BinaryLibraries; }
    uint32_t SourceLibraryCompileCount() const { return SourceLibraries; }

    const Context &Ctx;
    uint64_t Epoch{}; // Clears invalidate all pipelines compiled from these libraries.

private:
    struct Entry {
        NS::SharedPtr<MTL::Library> Library;
        std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> Deps;
    };
    std::filesystem::path ShadersDir;
    std::unordered_map<std::string, Entry> Entries;
    std::filesystem::path ArchivePath, SetsDir;
    ArchiveMode Mode;
    bool LoadingSet{false};
    bool Absent{false};
    NS::SharedPtr<MTL4::PipelineDataSetSerializer> Serializer;
    NS::SharedPtr<MTL4::Compiler> Compiler;
    NS::SharedPtr<MTL4::Archive> Archive;
    NS::SharedPtr<MTL4::Archive> SetArchive; // Search the loading set's archive first.
    NS::SharedPtr<MTL4::CompilerTaskOptions> Lookup;
    std::vector<std::future<std::string>> Compiles;
    mutable uint32_t ArchiveHits{};
    uint32_t CompileMisses{};
    uint32_t BinaryLibraries{}, SourceLibraries{};
};

struct ProgramRegistry;
// Retain the linked binaries across compilation. Bind their tables on the render thread.
struct IntersectionTables {
    Resident<MTL::IntersectionFunctionTable> Table;
    Resident<MTL::VisibleFunctionTable> Programs;
    void Bind(MTL4::ArgumentTable *) const;
};
struct IntersectionPrograms {
    NS::SharedPtr<NS::Array> Binaries;
    std::vector<std::function<void(const ProgramRegistry &)>> Bind;
};
struct FunctionRef {
    std::filesystem::path Path; // Relative to the shaders directory.
    std::string Name;
    std::vector<FunctionConstant> Constants{};
    std::vector<std::string> Defines{};
    // The compute or fragment function calls binary functions linked into its pipeline.
    bool BinaryLinking{false};
    // Link the intersection function from the same library as the calling compute or fragment function.
    std::string Intersection{};
    IntersectionPrograms *Programs{};
};

struct PassFormats {
    std::vector<MTL::PixelFormat> Color{};
    MTL::PixelFormat Depth{MTL::PixelFormatInvalid};
    bool operator==(const PassFormats &) const = default;
};

struct BlendState {
    bool Enabled{true};
    bool WriteMask{true}; // False writes no channels, for passes that target one attachment of several.
    MTL::BlendFactor SourceRgb{MTL::BlendFactorSourceAlpha};
    MTL::BlendFactor DestRgb{MTL::BlendFactorOneMinusSourceAlpha};
    MTL::BlendFactor SourceAlpha{MTL::BlendFactorOne};
    MTL::BlendFactor DestAlpha{MTL::BlendFactorOneMinusSourceAlpha};
};

inline constexpr BlendState Blend{};
inline constexpr BlendState NoBlend{.Enabled = false};
inline constexpr BlendState NoWrite{.Enabled = false, .WriteMask = false};
inline constexpr BlendState AdditiveBlend{
    .SourceRgb = MTL::BlendFactorOne, .DestRgb = MTL::BlendFactorOne, .SourceAlpha = MTL::BlendFactorOne, .DestAlpha = MTL::BlendFactorOne
};
inline constexpr BlendState PremultipliedBlend{.SourceRgb = MTL::BlendFactorOne};

struct DepthState {
    bool Test{true};
    bool Write{true};
    MTL::CompareFunction Compare{MTL::CompareFunctionGreater};
    bool operator==(const DepthState &) const = default;
};

struct RenderPipeline {
    void Bind(RenderEncoder) const;
    uint32_t ImageblockSampleLength() const { return uint32_t(PipelineState->imageblockSampleLength()); }

    NS::SharedPtr<MTL::RenderPipelineState> PipelineState;
    NS::SharedPtr<MTL::DepthStencilState> DepthStencilState;
    // Bind the fragment intersection table at BufferIndex_Intersections except in write mode.
    std::shared_ptr<const IntersectionTables> Intersections;
};

// Link binary functions in the fragment stage outside the archive.
RenderPipeline MakeRenderPipeline(
    LibraryCache &, FunctionRef vertex, std::optional<FunctionRef> fragment, const PassFormats &,
    const std::vector<BlendState> &blends = {}, std::optional<DepthState> depth = {}, const NS::Array *fragment_functions = nullptr
);
RenderPipeline MakeMeshPipeline(
    LibraryCache &, FunctionRef mesh, std::optional<FunctionRef> fragment, const PassFormats &,
    const std::vector<BlendState> &blends = {}, std::optional<DepthState> depth = {}, const NS::Array *fragment_functions = nullptr
);

struct ComputePipeline {
    // Link binary functions outside the archive.
    ComputePipeline(LibraryCache &, FunctionRef, const NS::Array *functions = nullptr);

    void Bind(ComputeEncoder) const;

    NS::SharedPtr<MTL::ComputePipelineState> PipelineState;
    // Bind the intersection table at BufferIndex_Intersections except in write mode.
    std::shared_ptr<const IntersectionTables> Intersections;
};

} // namespace mtl
