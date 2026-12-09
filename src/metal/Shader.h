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
    Read, // Creates pipelines from the archive and compiles the rest.
    ReadOnly, // Creates pipelines from the archive only, and leaves one it lacks without a state.
    Write, // Compiles every pipeline, compute pipelines concurrently, reusing the archive's binaries, for `WriteArchive` to replace the archive with.
};

// Caches shader libraries until their source or included files change, and creates Metal 4 pipelines through one pipeline archive.
struct LibraryCache {
    // `sets` is the directory of the per-set archives this cache writes, or empty to write none.
    LibraryCache(const Context &ctx, std::filesystem::path shaders_dir, std::filesystem::path archive = {}, ArchiveMode mode = ArchiveMode::Read, std::filesystem::path sets = {});
    ~LibraryCache();
    LibraryCache(const LibraryCache &) = delete;
    LibraryCache &operator=(const LibraryCache &) = delete;
    LibraryCache(LibraryCache &&) noexcept;

    MTL::Library *Get(const std::filesystem::path &relative_path, const std::vector<std::string> &defines = {});
    // Independent read-only cache of the same archive, for background pipeline creation.
    std::unique_ptr<LibraryCache> PrewarmCache() const;
    // Runs `create` with pipelines created only from the set's archive or this cache's, and returns whether none was absent.
    bool LoadSet(std::string_view name, const std::function<void()> &create);
    // Writes the set's archive from the pipelines `create` makes through the cache it receives, on any thread, and returns whether it wrote one.
    // Set archives not loaded within the last 30 days are deleted.
    bool CompileSet(std::string_view name, const std::function<void(LibraryCache &)> &create) const;
    void Clear();
    // Replaces the archive with every pipeline this write-mode cache created, and throws for a pipeline that failed to compile.
    // Call it once, after the last pipeline.
    bool WriteArchive();

    MTL4::Compiler *PipelineCompiler() const { return Compiler.get(); }
    MTL4::CompilerTaskOptions *CompileOptions() const { return Lookup.get(); }
    bool ArchiveOnly() const { return Mode == ArchiveMode::ReadOnly || LoadingSet; }
    // False for a write-mode cache, whose pipelines compile only into its archive.
    bool BindsPipelines() const { return Mode != ArchiveMode::Write; }
    // Starts compiling a compute pipeline for the archive, which `WriteArchive` waits for.
    // `what` identifies the pipeline in a compile error.
    void CompileInBackground(MTL4::ComputePipelineDescriptor *, std::string what);
    NS::SharedPtr<MTL::ComputePipelineState> FindComputePipeline(const MTL4::ComputePipelineDescriptor *) const;
    NS::SharedPtr<MTL::RenderPipelineState> FindRenderPipeline(const MTL4::PipelineDescriptor *) const;
    void NotePipelineCreated() { ++CompileMisses; }
    // An archive-only cache leaves a pipeline its archives lack without a state.
    void NotePipelineAbsent() { Absent = true; }
    uint32_t ArchiveHitCount() const { return ArchiveHits; }
    uint32_t CompileMissCount() const { return CompileMisses; }
    uint32_t BinaryLibraryLoadCount() const { return BinaryLibraries; }
    uint32_t SourceLibraryCompileCount() const { return SourceLibraries; }

    const Context &Ctx;
    uint64_t Epoch{}; // Counts the clears, each of which outdates everything compiled from the libraries.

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
    bool Absent{false}; // Whether the set that is loading lacks a pipeline.
    NS::SharedPtr<MTL4::PipelineDataSetSerializer> Serializer;
    NS::SharedPtr<MTL4::Compiler> Compiler;
    NS::SharedPtr<MTL4::Archive> Archive; // Read modes look pipelines up here.
    NS::SharedPtr<MTL4::Archive> SetArchive; // The archive of the set that is loading, which lookups try first.
    NS::SharedPtr<MTL4::CompilerTaskOptions> Lookup; // Write mode compiles with the archive as a lookup archive.
    std::vector<std::future<std::string>> Compiles; // Each background compile's error, or empty.
    mutable uint32_t ArchiveHits{};
    uint32_t CompileMisses{};
    uint32_t BinaryLibraries{}, SourceLibraries{};
};

struct FunctionRef {
    std::filesystem::path Path; // Relative to the shaders directory.
    std::string Name;
    std::vector<FunctionConstant> Constants{};
    std::vector<std::string> Defines{};
    // The compute or fragment function calls binary functions linked into its pipeline.
    bool BinaryLinking{false};
    // The intersection function of the same library that the compute or fragment function's intersectors call, linked into its pipeline.
    std::string Intersection{};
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

// A render or mesh pipeline state with the depth-stencil state its passes bind alongside it.
struct RenderPipeline {
    void Bind(RenderEncoder) const;
    uint32_t ImageblockSampleLength() const { return uint32_t(PipelineState->imageblockSampleLength()); }

    NS::SharedPtr<MTL::RenderPipelineState> PipelineState;
    NS::SharedPtr<MTL::DepthStencilState> DepthStencilState;
    // The table of the fragment function's intersection function, which `Bind` binds at `BufferIndex_Intersections`.
    // A write-mode cache's pipeline has none.
    std::shared_ptr<const Resident<MTL::IntersectionFunctionTable>> Intersections;
};

// A pipeline with binary functions links them into its fragment stage as it compiles, outside the archive.
RenderPipeline MakeRenderPipeline(
    LibraryCache &, FunctionRef vertex, std::optional<FunctionRef> fragment, const PassFormats &,
    const std::vector<BlendState> &blends = {}, std::optional<DepthState> depth = {}, const NS::Array *fragment_functions = nullptr
);
RenderPipeline MakeMeshPipeline(
    LibraryCache &, FunctionRef mesh, std::optional<FunctionRef> fragment, const PassFormats &,
    const std::vector<BlendState> &blends = {}, std::optional<DepthState> depth = {}, const NS::Array *fragment_functions = nullptr
);

struct ComputePipeline {
    // A pipeline with binary functions links them as it compiles, outside the archive.
    ComputePipeline(LibraryCache &, FunctionRef, const NS::Array *functions = nullptr);

    void Bind(ComputeEncoder) const;

    NS::SharedPtr<MTL::ComputePipelineState> PipelineState;
    // The table of the function's intersection function, which `Bind` binds at `BufferIndex_Intersections`.
    // A write-mode cache's pipeline has none.
    std::shared_ptr<const Resident<MTL::IntersectionFunctionTable>> Intersections;
};

} // namespace mtl
