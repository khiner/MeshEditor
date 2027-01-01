#include "metal/Shader.h"
#include "gpu/BindlessBindings.h"
#include "metal/AutoreleaseScope.h"
#include "metal/Program.h"

#include "metal/MetalCpp.h"

#include <format>

namespace mtl {
LibraryCache::LibraryCache(LibraryCache &&) noexcept = default;
void LibraryCache::Clear() {
    const AutoreleaseScope pool;
    Entries.clear();
    ++Epoch;
}

void IntersectionTables::Bind(MTL4::ArgumentTable *arguments) const {
    if (Table) arguments->setResource(Table->gpuResourceID(), BufferIndex_Intersections);
    if (Programs) arguments->setResource(Programs->gpuResourceID(), BufferIndex_BoundaryPrograms);
}

void RenderPipeline::Bind(RenderEncoder encoder) const {
    auto &state = encoder.Cmd->State;
    if (state.Pipeline != PipelineState.get()) {
        encoder->setRenderPipelineState(PipelineState.get());
        state.Pipeline = PipelineState.get();
    }
    if (state.DepthStencil != DepthStencilState.get()) {
        encoder->setDepthStencilState(DepthStencilState.get());
        state.DepthStencil = DepthStencilState.get();
    }
    if (Intersections) Intersections->Bind(encoder.Cmd->FragmentArguments());
}

void ComputePipeline::Bind(ComputeEncoder encoder) const {
    auto &state = encoder.Cmd->State;
    if (state.Pipeline == PipelineState.get()) return;
    encoder->setComputePipelineState(PipelineState.get());
    state.Pipeline = PipelineState.get();
    if (Intersections) Intersections->Bind(encoder.Cmd->Arguments());
}

namespace {
constexpr std::chrono::days SetArchiveLifetime{30};

const char *ErrorText(const NS::Error *error) { return error ? error->localizedDescription()->utf8String() : "unknown"; }

bool DepsUnchanged(std::span<const std::pair<std::filesystem::path, std::filesystem::file_time_type>> deps, const std::filesystem::path &root) {
    std::error_code ec;
    for (const auto &[relative, mtime] : deps) {
        const auto current = std::filesystem::last_write_time(root / relative, ec);
        if (ec || current != mtime) return false;
    }
    return true;
}

void ConfigureColorAttachments(MTL4::RenderPipelineColorAttachmentDescriptorArray *attachments, const PassFormats &formats, std::span<const BlendState> blends) {
    for (size_t i = 0; i < formats.Color.size(); ++i) {
        auto *attachment = attachments->object(i);
        attachment->setPixelFormat(formats.Color[i]);
        const auto blend = i < blends.size() ? blends[i] : NoBlend;
        attachment->setWriteMask(blend.WriteMask ? MTL::ColorWriteMaskAll : MTL::ColorWriteMaskNone);
        attachment->setBlendingState(blend.Enabled ? MTL4::BlendStateEnabled : MTL4::BlendStateDisabled);
        if (!blend.Enabled) continue;
        attachment->setSourceRGBBlendFactor(blend.SourceRgb);
        attachment->setDestinationRGBBlendFactor(blend.DestRgb);
        attachment->setRgbBlendOperation(MTL::BlendOperationAdd);
        attachment->setSourceAlphaBlendFactor(blend.SourceAlpha);
        attachment->setDestinationAlphaBlendFactor(blend.DestAlpha);
        attachment->setAlphaBlendOperation(MTL::BlendOperationAdd);
    }
}

NS::SharedPtr<MTL::DepthStencilState> MakeDepthState(LibraryCache &cache, const std::optional<DepthState> &depth) {
    const auto descriptor = NS::TransferPtr(MTL::DepthStencilDescriptor::alloc()->init());
    descriptor->setDepthCompareFunction(depth && depth->Test ? depth->Compare : MTL::CompareFunctionAlways);
    descriptor->setDepthWriteEnabled(depth && depth->Write);
    return NS::TransferPtr(cache.Ctx.Device->newDepthStencilState(descriptor.get()));
}

NS::SharedPtr<MTL::FunctionConstantValues> MakeConstantValues(const FunctionRef &ref) {
    auto values = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    for (const auto &constant : ref.Constants) {
        if (constant.Type == MTL::DataTypeBool) {
            const bool value = constant.Value != 0;
            values->setConstantValue(&value, constant.Type, NS::UInteger(constant.Index));
        } else {
            values->setConstantValue(&constant.Value, constant.Type, NS::UInteger(constant.Index));
        }
    }
    return values;
}

NS::SharedPtr<MTL4::FunctionDescriptor> MakeFunctionDescriptor(LibraryCache &cache, const FunctionRef &ref) {
    const auto *library = cache.Get(ref.Path, ref.Defines);
    auto function = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
    function->setName(Str(ref.Name).get());
    function->setLibrary(library);
    // Specialize functions from libraries declaring constants even when passing no values.
    const auto values = MakeConstantValues(ref);
    auto specialized = NS::TransferPtr(MTL4::SpecializedFunctionDescriptor::alloc()->init());
    specialized->setFunctionDescriptor(function.get());
    specialized->setConstantValues(values.get());
    return specialized;
}

// Return an empty descriptor when ref has no intersection function.
NS::SharedPtr<MTL4::StaticLinkingDescriptor> MakeIntersectionLinking(LibraryCache &cache, const FunctionRef &ref) {
    if (ref.Intersection.empty()) return {};
    auto function = ref;
    function.Name = ref.Intersection;
    auto linking = NS::TransferPtr(MTL4::StaticLinkingDescriptor::alloc()->init());
    const auto triangles = MakeFunctionDescriptor(cache, function);
    function.Name = "RayPointAccepted";
    const auto points = MakeFunctionDescriptor(cache, function);
    const NS::Object *descriptors[]{triangles.get(), points.get()};
    linking->setFunctionDescriptors(NS::TransferPtr(NS::Array::alloc()->init(descriptors, 2)).get());
    return linking;
}

// Modify residency for new tables only on the pipeline binding thread.
std::shared_ptr<const IntersectionTables> MakeIntersectionTable(const LibraryCache &cache, const FunctionRef &ref, auto *state, auto... stage) {
    if (!cache.BindsPipelines()) return {};
    if (ref.Intersection.empty()) {
        // Unshadowed mesh lights evaluate the same boundary programs on sampled surfaces.
        if (!ref.Programs) return {};
        auto linked = std::make_shared<IntersectionTables>();
        ref.Programs->Bind.emplace_back([linked, state](const ProgramRegistry &registry) { linked->Programs = registry.Table(state); });
        return linked;
    }
    const auto descriptor = NS::TransferPtr(MTL::IntersectionFunctionTableDescriptor::alloc()->init());
    descriptor->setFunctionCount(2);
    auto table = NS::TransferPtr(state->newIntersectionFunctionTable(descriptor.get(), stage...));
    table->setFunction(state->functionHandle(Str(ref.Intersection).get(), stage...), 0);
    table->setFunction(state->functionHandle(Str("RayPointAccepted").get(), stage...), 1);
    auto linked = std::make_shared<IntersectionTables>();
    if (ref.Programs) {
        ref.Programs->Bind.emplace_back([linked, state, table = std::move(table)](const ProgramRegistry &registry) mutable {
            linked->Programs = registry.Table(state);
            table->setVisibleFunctionTable(linked->Programs.get(), 0);
            linked->Table = {registry.Ctx, std::move(table)};
        });
    } else linked->Table = {cache.Ctx, std::move(table)};
    return linked;
}

// Return an empty archive for a missing or rejected file.
NS::SharedPtr<MTL4::Archive> OpenArchive(const Context &ctx, const std::filesystem::path &path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return {};
    NS::Error *error = nullptr;
    return NS::TransferPtr(ctx.Device->newArchive(NS::URL::fileURLWithPath(Str(path.string()).get()), &error));
}

// Remove Metal's capture directory from the user cache after use.
// Read the private binary archive path after the first pipeline creates its directory.
// Accept only paths matching a capture directory.
std::filesystem::path CaptureDirectory(MTL4::PipelineDataSetSerializer *serializer) {
    const auto send = [](void *object, const char *name, auto... args) -> void * {
        auto *const selector = sel_registerName(name);
        if (!object || !class_respondsToSelector(object_getClass(id(object)), selector)) return nullptr;
        return reinterpret_cast<void *(*)(void *, SEL, decltype(args)...)>(objc_msgSend)(object, selector, args...);
    };
    NS::Error *error = nullptr;
    auto *const reported = send(send(serializer, "destinationBinaryArchive"), "getArchiveIDWithError:", &error);
    const auto *const text = static_cast<const char *>(send(reported, "UTF8String"));
    if (!text) return {};
    const auto path = std::filesystem::path{text}.lexically_normal();
    const bool capture = path.filename().string().starts_with("gpuarchiver-") && path.parent_path().filename() == "com.apple.gpuarchiver";
    return capture ? path : std::filesystem::path{};
}
} // namespace

LibraryCache::LibraryCache(const Context &ctx, std::filesystem::path shaders_dir, std::filesystem::path archive, ArchiveMode mode, std::filesystem::path sets)
    : Ctx(ctx), ShadersDir(std::move(shaders_dir)), ArchivePath(std::move(archive)), SetsDir(std::move(sets)), Mode(mode) {
    const AutoreleaseScope pool;
    // Shader validation requires live instrumentation and cannot use binary pipeline archives.
    if (const auto *validation = std::getenv("MTL_SHADER_VALIDATION"); validation && std::atoi(validation) != 0) {
        ArchivePath.clear();
        SetsDir.clear();
        Mode = ArchiveMode::Read;
    }
    auto opened = OpenArchive(Ctx, ArchivePath);
    const auto compiler_descriptor = NS::TransferPtr(MTL4::CompilerDescriptor::alloc()->init());
    if (Mode == ArchiveMode::Write) {
        // Use the system compile cache read-only with a serializer.
        const auto serializer_descriptor = NS::TransferPtr(MTL4::PipelineDataSetSerializerDescriptor::alloc()->init());
        serializer_descriptor->setConfiguration(MTL4::PipelineDataSetSerializerConfigurationCaptureBinaries);
        Serializer = NS::TransferPtr(Ctx.Device->newPipelineDataSetSerializer(serializer_descriptor.get()));
        compiler_descriptor->setPipelineDataSetSerializer(Serializer.get());
        // Include pipelines loaded from a lookup archive in the capture.
        if (opened) {
            Lookup = NS::TransferPtr(MTL4::CompilerTaskOptions::alloc()->init());
            Lookup->setLookupArchives(NS::Array::array(opened.get()));
        }
    } else {
        Archive = std::move(opened);
    }
    NS::Error *error = nullptr;
    Compiler = NS::TransferPtr(Ctx.Device->newCompiler(compiler_descriptor.get(), &error));
    if (!Compiler) {
        throw std::runtime_error(std::format("Failed to create the Metal pipeline compiler:\n{}", ErrorText(error)));
    }
}

bool LibraryCache::LoadSet(std::string_view name, const std::function<void()> &create) {
    if (Mode != ArchiveMode::Read) return false;
    const AutoreleaseScope pool;
    const auto path = SetsDir.empty() ? std::filesystem::path{} : SetsDir / std::format("{}.mtl4a", name);
    SetArchive = OpenArchive(Ctx, path);
    LoadingSet = true;
    Absent = false;
    // Treat set creation errors as misses and report them during compilation.
    try {
        create();
    } catch (...) {
        Absent = true;
    }
    LoadingSet = false;
    const bool complete = !Absent;
    std::error_code ec;
    if (SetArchive && complete) std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
    SetArchive.reset();
    return complete;
}

bool LibraryCache::CompileSet(std::string_view name, const std::function<void(LibraryCache &)> &create) const {
    if (SetsDir.empty()) return false;
    {
        // LoadSet already missed. Do not feed a stale set back to concurrent
        // Metal compiles as a lookup archive while replacing it.
        LibraryCache cache{Ctx, ShadersDir, {}, ArchiveMode::Write};
        cache.ArchivePath = SetsDir / std::format("{}.mtl4a", name);
        create(cache);
        if (!cache.WriteArchive()) return false;
    }
    const auto oldest = std::filesystem::file_time_type::clock::now() - SetArchiveLifetime;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator{SetsDir, ec}) {
        if (entry.path().extension() == ".mtl4a" && entry.last_write_time(ec) < oldest) std::filesystem::remove(entry.path(), ec);
    }
    return true;
}

std::unique_ptr<LibraryCache> LibraryCache::PrewarmCache() const {
    if (!Archive) throw std::runtime_error("Offline pipeline archive is unavailable.");
    return std::make_unique<LibraryCache>(Ctx, ShadersDir, ArchivePath, ArchiveMode::ReadOnly);
}

LibraryCache::~LibraryCache() {
    const AutoreleaseScope pool;
    for (auto &compile : Compiles) compile.wait();
    if (Serializer) {
        std::error_code ec;
        std::filesystem::remove_all(CaptureDirectory(Serializer.get()), ec);
    }
    AutoreleaseScope::Release(Entries, Archive, SetArchive, Lookup, Compiler, Serializer);
}

bool LibraryCache::WriteArchive() {
    const AutoreleaseScope pool;
    std::string failures;
    for (auto &compile : Compiles) failures += compile.get();
    Compiles.clear();
    if (!failures.empty()) throw std::runtime_error(failures);
    if (!Serializer) return true;
    std::error_code ec;
    std::filesystem::create_directories(ArchivePath.parent_path(), ec);
    auto tmp = ArchivePath;
    tmp += std::format(".tmp.{}", getpid());
    NS::Error *error = nullptr;
    // Serialization reads the capture directory and moves the serializer to a new one for later pipelines.
    const auto capture_directory = CaptureDirectory(Serializer.get());
    const bool serialized = Serializer->serializeAsArchiveAndFlushToURL(NS::URL::fileURLWithPath(Str(tmp.string()).get()), &error);
    std::filesystem::remove_all(capture_directory, ec);
    if (serialized) std::filesystem::rename(tmp, ArchivePath, ec);
    const bool saved = serialized && !ec;
    std::filesystem::remove(tmp, ec);
    return saved;
}

// Compile synchronously on a worker to avoid connection queue crashes from asynchronous compilation.
void LibraryCache::CompileInBackground(MTL4::ComputePipelineDescriptor *descriptor, std::string what) {
    auto *task = new std::packaged_task<std::string()>([compiler = Compiler, options = Lookup, descriptor = NS::RetainPtr(descriptor), what = std::move(what)] {
        const AutoreleaseScope pool;
        NS::Error *error = nullptr;
        const bool compiled = bool(NS::TransferPtr(compiler->newComputePipelineState(descriptor.get(), options.get(), &error)));
        return compiled ? std::string{} : std::format("Failed to create the {}:\n{}\n", what, ErrorText(error));
    });
    Compiles.push_back(task->get_future());
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), task, [](void *context) {
        auto *task = static_cast<std::packaged_task<std::string()> *>(context);
        (*task)();
        delete task;
    });
}

NS::SharedPtr<MTL::ComputePipelineState> LibraryCache::FindComputePipeline(const MTL4::ComputePipelineDescriptor *descriptor) const {
    const AutoreleaseScope pool;
    for (auto *archive : {SetArchive.get(), Archive.get()}) {
        NS::Error *error = nullptr;
        if (auto state = archive ? NS::TransferPtr(archive->newComputePipelineState(descriptor, &error)) : NS::SharedPtr<MTL::ComputePipelineState>{}) {
            ++ArchiveHits;
            return state;
        }
    }
    return {};
}

NS::SharedPtr<MTL::RenderPipelineState> LibraryCache::FindRenderPipeline(const MTL4::PipelineDescriptor *descriptor) const {
    const AutoreleaseScope pool;
    for (auto *archive : {SetArchive.get(), Archive.get()}) {
        NS::Error *error = nullptr;
        if (auto state = archive ? NS::TransferPtr(archive->newRenderPipelineState(descriptor, &error)) : NS::SharedPtr<MTL::RenderPipelineState>{}) {
            ++ArchiveHits;
            return state;
        }
    }
    return {};
}

MTL::Library *LibraryCache::Get(const std::filesystem::path &relative_path, const std::vector<std::string> &defines) {
    const AutoreleaseScope pool;
    auto key = relative_path.string();
    for (const auto &define : defines) key += "|" + define;
    auto &entry = Entries[key];
    if (entry.Library && DepsUnchanged(entry.Deps, ShadersDir)) return entry.Library.get();

    const auto source = msl::Load(ShadersDir, relative_path, defines);
    auto binary = ShadersDir / relative_path;
    binary.replace_extension(".metallib");
    const bool fresh = defines.empty() && source.CanLoadBinary(ShadersDir, binary);
    if (Mode == ArchiveMode::ReadOnly && !fresh) throw std::runtime_error(std::format("Offline shader library is stale or missing: '{}'", relative_path.string()));
    NS::Error *error = nullptr;
    auto library = fresh ?
        NS::TransferPtr(Ctx.Device->newLibrary(Str(binary.string()).get(), &error)) :
        NS::TransferPtr(Ctx.Device->newLibrary(Str(source.Text).get(), msl::CompileOptions().get(), &error));
    if (!library) {
        throw std::runtime_error(std::format("Failed to load shader '{}' from {}:\n{}", relative_path.string(), fresh ? binary.string() : "source", ErrorText(error)));
    }
    if (fresh) ++BinaryLibraries;
    else ++SourceLibraries;
    decltype(entry.Deps) deps;
    deps.reserve(source.Files.size());
    std::error_code ec;
    for (const auto &file : source.Files) deps.emplace_back(file, std::filesystem::last_write_time(ShadersDir / file, ec));
    entry = Entry{std::move(library), std::move(deps)};
    return entry.Library.get();
}

namespace {
// `set_primary` installs the vertex or mesh function and its stage settings on the descriptor.
// Compile linked fragment functions outside the archive.
template<typename Descriptor>
RenderPipeline MakeRenderPipeline(
    LibraryCache &cache, const FunctionRef &primary, const std::optional<FunctionRef> &fragment, const PassFormats &formats,
    std::span<const BlendState> blends, std::optional<DepthState> depth, const char *family, auto &&set_primary, const NS::Array *fragment_functions = nullptr
) {
    const AutoreleaseScope pool;
    const auto descriptor = NS::TransferPtr(Descriptor::alloc()->init());
    descriptor->setLabel(Str(fragment ? std::format("{}/{}", primary.Name, fragment->Name) : std::string{primary.Name}).get());
    const auto primary_function = MakeFunctionDescriptor(cache, primary);
    set_primary(descriptor.get(), primary_function.get());
    NS::SharedPtr<MTL4::FunctionDescriptor> fragment_function;
    if (fragment) {
        fragment_function = MakeFunctionDescriptor(cache, *fragment);
        descriptor->setFragmentFunctionDescriptor(fragment_function.get());
        if (fragment->Programs) fragment_functions = fragment->Programs->Binaries.get();
        descriptor->setSupportFragmentBinaryLinking(fragment->BinaryLinking || fragment_functions);
        if (const auto linking = MakeIntersectionLinking(cache, *fragment)) descriptor->setFragmentStaticLinkingDescriptor(linking.get());
    }
    ConfigureColorAttachments(descriptor->colorAttachments(), formats, blends);
    NS::Error *error = nullptr;
    auto state = fragment_functions ? NS::SharedPtr<MTL::RenderPipelineState>{} : cache.FindRenderPipeline(descriptor.get());
    const auto archive_hit = bool(state);
    if (fragment_functions) {
        const auto linking = NS::TransferPtr(MTL4::RenderPipelineDynamicLinkingDescriptor::alloc()->init());
        linking->fragmentLinkingDescriptor()->setBinaryLinkedFunctions(fragment_functions);
        state = NS::TransferPtr(cache.PipelineCompiler()->newRenderPipelineState(descriptor.get(), linking.get(), cache.CompileOptions(), &error));
    } else if (!state) {
        if (cache.ArchiveOnly()) {
            cache.NotePipelineAbsent();
            return {};
        }
        // Serialize render pipeline compilation to prevent archive corruption.
        state = NS::TransferPtr(cache.PipelineCompiler()->newRenderPipelineState(descriptor.get(), cache.CompileOptions(), &error));
    }
    if (!state) throw std::runtime_error(std::format("Failed to create the {} pipeline for '{}':\n{}", family, primary.Name, ErrorText(error)));
    if (!archive_hit) cache.NotePipelineCreated();
    auto intersections = fragment ? MakeIntersectionTable(cache, *fragment, state.get(), MTL::RenderStageFragment) : nullptr;
    return {std::move(state), MakeDepthState(cache, depth), std::move(intersections)};
}
} // namespace

RenderPipeline MakeRenderPipeline(
    LibraryCache &cache, FunctionRef vertex, std::optional<FunctionRef> fragment, const PassFormats &formats,
    const std::vector<BlendState> &blends, std::optional<DepthState> depth, const NS::Array *fragment_functions
) {
    const auto set_vertex = [](auto *descriptor, auto *function) { descriptor->setVertexFunctionDescriptor(function); };
    return MakeRenderPipeline<MTL4::RenderPipelineDescriptor>(cache, vertex, fragment, formats, blends, depth, "render", set_vertex, fragment_functions);
}

RenderPipeline MakeMeshPipeline(
    LibraryCache &cache, FunctionRef mesh, std::optional<FunctionRef> fragment, const PassFormats &formats,
    const std::vector<BlendState> &blends, std::optional<DepthState> depth, const NS::Array *fragment_functions
) {
    const auto set_mesh = [](auto *descriptor, auto *function) {
        descriptor->setMeshFunctionDescriptor(function);
        descriptor->setMaxTotalThreadsPerMeshThreadgroup(160);
        descriptor->setMeshThreadgroupSizeIsMultipleOfThreadExecutionWidth(true);
        descriptor->setMaxTotalThreadgroupsPerMeshGrid(MaxMeshThreadgroupsPerGrid);
    };
    return MakeRenderPipeline<MTL4::MeshRenderPipelineDescriptor>(cache, mesh, fragment, formats, blends, depth, "mesh render", set_mesh, fragment_functions);
}

ComputePipeline::ComputePipeline(LibraryCache &cache, FunctionRef fn, const NS::Array *functions) {
    const AutoreleaseScope pool;
    const auto descriptor = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
    descriptor->setLabel(Str(fn.Name).get());
    const auto function = MakeFunctionDescriptor(cache, fn);
    descriptor->setComputeFunctionDescriptor(function.get());
    if (fn.Programs) functions = fn.Programs->Binaries.get();
    descriptor->setSupportBinaryLinking(fn.BinaryLinking || functions);
    if (const auto linking = MakeIntersectionLinking(cache, fn)) descriptor->setStaticLinkingDescriptor(linking.get());
    NS::Error *error = nullptr;
    if (!functions) PipelineState = cache.FindComputePipeline(descriptor.get());
    const auto archive_hit = bool(PipelineState);
    if (functions) {
        const auto linking = NS::TransferPtr(MTL4::PipelineStageDynamicLinkingDescriptor::alloc()->init());
        linking->setBinaryLinkedFunctions(functions);
        PipelineState = NS::TransferPtr(cache.PipelineCompiler()->newComputePipelineState(descriptor.get(), linking.get(), cache.CompileOptions(), &error));
    } else if (!PipelineState) {
        if (cache.ArchiveOnly()) {
            cache.NotePipelineAbsent();
            return;
        }
        if (!cache.BindsPipelines()) {
            cache.CompileInBackground(descriptor.get(), std::format("compute pipeline for '{}'", fn.Name));
            cache.NotePipelineCreated();
            return;
        }
        PipelineState = NS::TransferPtr(cache.PipelineCompiler()->newComputePipelineState(descriptor.get(), cache.CompileOptions(), &error));
    }
    if (!PipelineState) {
        throw std::runtime_error(std::format("Failed to create the compute pipeline for '{}':\n{}", fn.Name, ErrorText(error)));
    }
    if (!archive_hit) cache.NotePipelineCreated();
    Intersections = MakeIntersectionTable(cache, fn, PipelineState.get());
}
} // namespace mtl
