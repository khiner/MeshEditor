#include "viewport/Products.h"
#include "File.h"
#include "action/Errors.h"
#include "image/ImageEncode.h"
#include "mesh/MeshComponents.h"
#include "metal/MetalCpp.h"
#include "project/Assets.h"
#include "project/Project.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "scene/Collections.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "timeline/Timeline.h"
#include "usd/SceneImport.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"

#include <deque>
#include <future>
#include <print>
#include <ranges>
#include <set>
#include <stop_token>
#include <thread>

namespace fs = std::filesystem;

std::expected<std::string, std::string> ProductSettings(const state::Registry &r, const ProductRequest &request) {
    const auto *outputs = r.try_get<const RenderOutputs>(state::Document);
    if (!outputs) return std::unexpected{"No render outputs in the document"};
    const auto &name = request.Pass;
    if (name.empty()) return request.Settings.empty() || request.Settings == "active" ? outputs->Active : request.Settings;
    if (!request.Settings.empty()) return std::unexpected{"Choose a pass or render settings"};
    const auto *pass = OutputAt(r, name);
    if (!pass || pass->Kind != OutputKind::Pass) return std::unexpected{"Expected a RenderPass at " + name};
    if (pass->External()) return std::unexpected{name + " is an external job. MeshEditor never executes imported commands."};
    const auto source = OutputTargets(r, pass->Source);
    if (source.size() != 1) return std::unexpected{name + " requires one renderSource"};
    const auto *shot = OutputAt(r, source.front());
    if (!shot || shot->Kind != OutputKind::Settings) return std::unexpected{name + " requires local RenderSettings at " + source.front()};
    return source.front();
}

namespace {
struct Product {
    OutputDefinition Naming;
    std::vector<ExrChannel> Channels;
    uint64_t Mask{};
    bool Default{};
    void Add(OutputLayout &layout, std::string_view path, OutputField field, bool color = false) {
        Mask |= field.Mask();
        const auto source = field.Source;
        const auto type = field.Type;
        const auto offset = layout.Add(std::move(field)) * 4u;
        const std::string name{path.substr(path.rfind('/') + 1)};
        if (source == OutputChannel::Color) {
            for (unsigned i = 0; i < 3; ++i) Channels.push_back({(name == "color" ? std::string{} : name + ".") + "RGB"[i], ExrType::HalfToFloat, offset + 2u * i});
        } else if (source == OutputChannel::Alpha) Channels.push_back({name == "alpha" ? "A" : name, ExrType::HalfToFloat, offset + 6});
        else {
            const auto count = AttributeComponents(type);
            const auto format = type == AttributeType::Int || type == AttributeType::Bool ? ExrType::UInt : ExrType::Float;
            for (uint32_t i = 0; i < count; ++i)
                Channels.push_back({count == 1 ? name : name + "." + (color ? "RGBA" : "XYZW")[i], format, offset + i * 4u});
        }
    }
};
struct Group {
    std::string Pass;
    OutputChoice Choice;
    OutputFrame Frame;
    OutputLayout Layout;
    std::vector<Product> Products;
};

// Walk the dependency graph once on the registry thread. Only values leave the registry.
std::vector<Group> Plan(const state::Registry &r, state::Entity viewport, const ProductRequest &request) {
    const auto &device = r.Resources.get<const mtl::Context>().Device;
    const auto buffer_limit = std::bit_floor(uint64_t(device->maxBufferLength()));
    const auto working_set = device->recommendedMaxWorkingSetSize();
    const auto links = [&](const OutputDefinition &def) {
        auto paths = OutputTargets(r, def.Links);
        if (paths.empty() && def.Links && !def.Links->empty()) throw std::runtime_error(def.Path + ": No terminal target through " + def.Links->front());
        return paths;
    };
    std::vector<Group> plan;
    std::map<std::string, bool> finished;
    // Revisit a pass after its inputs. Shared prerequisites render once in authored order.
    struct Visit {
        std::string Path, Settings;
    };
    std::vector<Visit> pending{{request.Pass}};
    while (!pending.empty()) {
        auto [path, settings] = std::move(pending.back());
        pending.pop_back();
        if (settings.empty()) {
            auto [it, first] = finished.try_emplace(path, false);
            if (it->second) continue;
            if (!first) throw std::runtime_error("Pass dependency cycle at " + path);
            const auto source = path == request.Pass ? ProductSettings(r, request) : ProductSettings(r, {.Pass = path});
            if (!source) throw std::runtime_error(source.error());
            if (!path.empty()) {
                const auto e = OutputId(r, path);
                for (auto role : PassRoles) {
                    const auto &q = CachedQuery(r, {e, role});
                    if (!q.Error.empty()) throw std::runtime_error(CollectionPath(r, {e, role}) + ": " + q.Error);
                }
                pending.emplace_back(path, *source);
                const auto deps = links(r.get<const OutputDefinition>(e));
                for (const auto &dep : deps | std::views::reverse) pending.emplace_back(dep);
                continue;
            }
            settings = *source;
        } else finished.at(path) = true;

        const auto first = plan.size();
        const auto *shot = OutputAt(r, settings);
        if (!shot || shot->Kind != OutputKind::Settings) throw std::runtime_error("Missing render settings " + settings);
        auto products = links(*shot);
        if (!request.Product.empty() && path == request.Pass) {
            if (!std::ranges::contains(products, request.Product)) throw std::runtime_error(settings + " does not reference " + request.Product);
            products = {request.Product};
        }
        if (products.empty()) products.emplace_back();
        for (const auto &product : products) {
            auto choice = SelectOutput(r, settings, product, path);
            choice.OverrideCamera = request.Camera != state::Null;
            auto frame = ResolveOutput(r, choice);
            auto &f = frame.Fields;
            if (choice.OverrideCamera) f.Camera = request.Camera;
            if (!frame.Valid || !r.valid(f.Camera) || !r.all_of<CameraOptics>(f.Camera) || !InScene(r, f.Camera, SceneOf(r, viewport)))
                throw std::runtime_error(settings + " " + product + ": invalid camera or image window");
            if (choice.Pass != state::Null) {
                const auto &prune = CachedQuery(r, {choice.Pass, CollectionRole::Prune});
                for (auto site = f.Camera; site != state::Null; site = ParentOrNull(r, site))
                    if (prune.Contains(r, site)) throw std::runtime_error(path + ": pruned camera " + usd::PrimPathOf(r, f.Camera));
            }
            f.Window.reset(); // Extent and origin already contain the rounded window.
            auto group = std::ranges::find(plan.begin() + first, plan.end(), frame, &Group::Frame);
            if (group == plan.end()) group = plan.emplace(plan.end(), path, choice, std::move(frame));
            auto &file = group->Products.emplace_back();
            file.Naming.Path = product.empty() ? settings : product;
            if (!product.empty()) {
                const auto &p = r.get<const OutputDefinition>(choice.Product);
                if (p.ProductType && *p.ProductType != "raster") throw std::runtime_error("Expected a raster product at " + product);
                file.Naming.ProductName = p.ProductName;
                file.Naming.Names = p.Names;
                for (const auto &v : links(p)) {
                    const auto *def = OutputAt(r, v);
                    if (!def || def->Kind != OutputKind::Variable) throw std::runtime_error(product + ": missing RenderVar " + v);
                    auto field = def->Field();
                    if (!field) throw std::runtime_error(std::format("{}: unsupported {} {} ({})", v, def->SourceType.value_or("raw"), def->SourceName.value_or(""), def->TypeName()));
                    file.Add(group->Layout, v, std::move(field), def->TypeName().starts_with("color"));
                }
            }
            file.Default = file.Channels.empty();
            if (file.Default) file.Add(group->Layout, "color", {OutputChannel::Color, AttributeType::Vec3});
            std::set<std::string_view> names;
            for (const auto &ch : file.Channels)
                if (ch.Name.empty() || ch.Name.size() > 255 || !names.insert(ch.Name).second) throw std::runtime_error(file.Naming.Path + ": invalid or duplicate channel " + ch.Name);
        }
        for (const auto &group : plan | std::views::drop(first)) {
            const auto [w, h] = group.Frame.Extent;
            const auto bytes = (group.Layout.RowBytes(w) + 4u * w) * group.Layout.Rows(w, h);
            // Two working sets for readback and the minimum screen color, depth and visibility targets.
            if (bytes > buffer_limit || uint64_t(w) * h * 20 + 2 * bytes > working_set)
                throw std::runtime_error(settings + ": image exceeds the Metal buffer or working set limit");
        }
    }
    return plan;
}

std::string Extension(const fs::path &path) {
    auto ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return ext;
}

fs::path Destination(double fps, const Group &g, const Product &product, double frame, const ProductRequest &request) {
    std::string name = product.Naming.NameAt((frame - 1) / fps);
    const auto &site = product.Naming.Path;
    if (name.empty()) name = site.substr(site.rfind('/') + 1);
    fs::path p{name};
    if (p.is_absolute() || p.filename().empty() || p.filename() == "." || p.filename() == ".." || name.contains('\0') || std::ranges::find(p, "..") != p.end())
        throw std::runtime_error(site + ": unsafe filename " + name);
    if (!p.has_extension()) p += ".exr";
    const auto ext = Extension(p);
    if (ext != ".exr") {
        const bool jpeg = ext == ".jpeg" || ext == ".jpg";
        if (ext != ".png" && ext != ".webp" && !jpeg) throw std::runtime_error(site + ": expected EXR, PNG, WebP or JPEG");
        const auto [w, h] = g.Frame.Extent;
        if (ext == ".webp" && std::max(w, h) > 16383) throw std::runtime_error(site + ": WebP exceeds 16383 pixels per side");
        const bool rgb = product.Channels.size() == 3 && product.Mask == OutputBit(OutputChannel::Color);
        const bool rgba = product.Channels.size() == 4 && product.Mask == ColorPlanes;
        if (!rgb && (jpeg || !rgba))
            throw std::runtime_error(site + (jpeg ? ": JPEG requires RGB" : ": PNG and WebP require RGB with optional alpha"));
    }
    if (request.Frames && request.Frames->front() != request.Frames->back() && product.Naming.Names.empty())
        p = p.parent_path() / std::format("{}.{:04}{}", p.stem().string(), int(frame), p.extension().string());
    if (!g.Pass.empty()) p = fs::path{g.Pass}.relative_path() / p;
    return request.Directory / p.lexically_normal();
}

void CheckDestination(const ProductRequest &request, const fs::path &file) {
    const auto relative = file.lexically_relative(request.Directory);
    auto current = request.Directory;
    for (const auto &part : relative) {
        current /= part;
        if (part == ".." || fs::is_symlink(current) || (current != file && fs::exists(current) && !fs::is_directory(current))) throw std::runtime_error("Unsafe output path " + file.string());
    }
    if (fs::exists(file) && (!request.Overwrite || !fs::is_regular_file(file))) throw std::runtime_error("Output already exists: " + file.string());
}

struct PendingFile : File::AtomicOutput {
    using AtomicOutput::AtomicOutput;
    ExrImage Image{};
    void Open(const ProductRequest &request) {
        CheckDestination(request, Path);
        fs::create_directories(Path.parent_path());
        AtomicOutput::Open();
    }
    void Publish(const ProductRequest &request, std::stop_token stop) {
        CheckDestination(request, Path);
        if (stop.stop_requested()) throw std::runtime_error("Cancelled");
        AtomicOutput::Publish(request.Overwrite);
        std::println("Wrote {}", Path.string());
    }
};

struct FrameFiles {
    std::deque<PendingFile> Files;
    std::vector<std::byte> Pixels;
    void Write(const ProductRequest &request, std::stop_token stop, const OutputLayout &layout, std::span<const std::byte> bytes, uint32_t row, uint32_t rows) {
        const auto w = Files.front().Image.Width, h = Files.front().Image.Height;
        const bool last = row + rows == h;
        std::span<const std::byte> display;
        if (layout.Display) {
            display = bytes.last(size_t(w) * rows * 4);
            if (row || !last) {
                if (!row) Pixels.reserve(size_t(w) * h * 4);
                Pixels.append_range(display);
                display = Pixels;
            }
        }
        std::vector<std::byte> opaque;
        for (auto &file : Files) {
            if (stop.stop_requested()) throw std::runtime_error("Cancelled");
            if (!row) file.Open(request);
            const auto ext = Extension(file.Path);
            if (ext == ".exr") {
                if (auto result = WriteExr(file.Out, file.Image, bytes, row, rows); !result) throw std::runtime_error(result.error());
            } else if (last) {
                const auto name = file.Path.string();
                const bool rgb = file.Image.Channels.size() == 3 && ext != ".jpg" && ext != ".jpeg";
                if (rgb && opaque.empty()) {
                    opaque.assign_range(display);
                    for (size_t i = 3; i < opaque.size(); i += 4) opaque[i] = std::byte{255};
                }
                const auto pixels = rgb ? std::span<const std::byte>{opaque} : display;
                const auto encoded = ext == ".png" ? EncodeImagePngRgba8(pixels, w, h, name, file.Image.Aspect) :
                    ext == ".webp"                 ? EncodeImageWebpRgba8(pixels, w, h, name) :
                                                     EncodeImageJpegRgba8(pixels, w, h, 95, name);
                if (!encoded) throw std::runtime_error(encoded.error());
                file.Out.write(reinterpret_cast<const char *>(encoded->data()), std::streamsize(encoded->size()));
            }
        }
        if (last)
            for (auto &file : Files) file.Publish(request, stop);
    }
};
} // namespace

std::expected<std::string, std::string> DescribeProducts(const state::Registry &r, state::Entity viewport, const ProductRequest &request) try {
    const auto plan = Plan(r, viewport, request);
    const double frame = request.Frames ? request.Frames->front() : r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const double fps = r.get<const TimelineRange>(state::Document).Fps;
    std::string description;
    for (const auto &group : plan)
        for (const auto &file : group.Products) {
            description += Destination(fps, group, file, frame, request).string();
            if (request.Frames && frame != request.Frames->back()) description += " … " + Destination(fps, group, file, request.Frames->back(), request).string();
            description += "  ";
            for (const auto &channel : file.Channels) description += " " + channel.Name;
            if (file.Default) description += " (default)";
            description += '\n';
        }
    return description;
} catch (const std::exception &error) { return std::unexpected{error.what()}; }

std::expected<void, std::string> WriteProducts(state::Registry &r, state::Entity viewport, const ProductRequest &request, const ProductProgress &progress) try {
    auto &session = project::Session(r);
    if (session.HasStaged()) return std::unexpected{"Finish the current edit before rendering"};
    if (request.Directory.empty()) return std::unexpected{"Select an output folder"};
    auto plan = Plan(r, viewport, request);
    const double current = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const double start = request.Frames ? request.Frames->front() : current, end = request.Frames ? request.Frames->back() : current;
    if (end < start || start < INT_MIN || end > INT_MAX || !std::isfinite(end) || !std::isfinite(start)) return std::unexpected{"Invalid frame range"};
    std::stop_source cancel;
    // Shutter sampling restores temporary pins and advances the registry epoch within this same history node.
    const auto node = session.History.Present;
    auto poll_at = std::chrono::steady_clock::time_point{};
    const auto proceed = [&](double frame) {
        if (progress && std::chrono::steady_clock::now() >= poll_at) {
            poll_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            if (!progress(std::format("Writing products   Frame {} of {}   Esc to cancel", frame, end))) cancel.request_stop();
        }
        if (session.History.Present != node || !r.valid(viewport)) cancel.request_stop();
        if (cancel.stop_requested()) throw std::runtime_error("Cancelled");
    };
    proceed(start);
    std::set<std::string> files;
    bool ids = false;
    const auto canonical = [](const fs::path &file) {
        auto key = fs::weakly_canonical(fs::absolute(file)).string();
        std::ranges::transform(key, key.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return key;
    };
    const auto check = [&](const fs::path &file) {
        CheckDestination(request, file);
        if (!files.insert(canonical(file)).second) throw std::runtime_error("Duplicate output " + file.string());
    };
    const double fps = r.get<const TimelineRange>(state::Document).Fps;
    const auto legend = request.Directory / "object-ids.tsv";
    const auto await = [&](std::future<void> &worker, double frame) {
        if (!worker.valid()) return;
        while (worker.wait_for(std::chrono::milliseconds(30)) != std::future_status::ready) proceed(frame);
        worker.get();
    };
    // Preflight every filename before rendering. Animated product names can switch formats.
    auto preflight = std::async(std::launch::async, [&] {
        for (auto &group : plan) {
            auto &layout = group.Layout;
            ids |= (layout.Mask & OutputBit(OutputChannel::Id)) != 0;
            bool linear = false;
            for (auto &product : group.Products) {
                std::ranges::sort(product.Channels, {}, &ExrChannel::Name);
                if (product.Default) std::println("Using default RGB for {}", product.Naming.Path);
                for (double frame = start; frame <= end; frame += 1) {
                    if (cancel.stop_requested()) throw std::runtime_error("Cancelled");
                    const auto file = Destination(fps, group, product, frame, request);
                    check(file);
                    (Extension(file) == ".exr" ? linear : layout.Display) = true;
                }
            }
            if (!linear) layout.Words = 0; // Display-only groups just need the packed RGBA8 plane.
        }
        if (ids) check(legend);
        for (const auto &file : files) {
            const auto prefix = file + "/";
            if (const auto child = files.lower_bound(prefix); child != files.end() && child->starts_with(prefix))
                throw std::runtime_error("Output file also used as a directory: " + file);
        }
    });
    await(preflight, start);
    std::map<uint32_t, std::pair<state::Entity, std::string>> owners;
    if (ids)
        for (auto e : r.view<const ObjectKind>(state::Documents))
            owners.emplace(ObjectId(e), std::pair{e, usd::PrimPathOf(r, e)});
    const auto check_inputs = [&] {
        for (const auto &[_, image] : r.Resources.get<const TextureStore>().Inputs)
            if (image && !image->Key.Image.File.empty()) {
                auto path = project::ResolveAsset(r, image->Key.Image.File);
                if (files.contains(canonical(path))) throw std::runtime_error("Output is a scene input: " + path.string());
            }
    };
    check_inputs();
    WaitForRender(r);
    project::RenderSnapshot snapshot{session};
    auto &state = r.Resources.get<FrameState>();
    const bool still = std::exchange(state.RenderingStill, true);
    std::expected<void, std::string> result;
    try {
        r.patch<ViewportDisplay>(viewport, [](auto &display) {
            display.ShowOverlays = false;
            display.ViewportShading = ViewportShadingMode::Rendered;
            display.DebugChannel = DebugChannel::None;
        });
        const bool ray_enabled = r.get<const ViewportDisplay>(viewport).RayTracing.Enabled;
        // Retain the previous GPU buffer on this thread until its ZIP worker releases the bytes.
        std::unique_ptr<mtl::Buffer> writing;
        std::future<void> worker;
        const auto write = [&](const Group &group, double frame) {
            const auto &view = r.get<const Viewport>(viewport).FrameView;
            const auto &output = view.Output;
            const auto size = *output.Fields.Resolution;
            const auto w = output.Extent.x, h = output.Extent.y;
            const auto top = size[1] - int(output.Origin.y) - int(h); // ResolveOutput checked the window bounds.
            auto batch = std::make_shared<FrameFiles>();
            for (const auto &file : group.Products) {
                auto &job = batch->Files.emplace_back(Destination(fps, group, file, frame, request));
                job.Image = {w, h, size, {int(output.Origin.x), top}, view.Camera.PixelAspect, file.Channels, group.Layout.Words * 4u};
            }
            const auto step = group.Layout.Rows(w, h);
            for (uint32_t row = 0; row < h; row += step) {
                proceed(frame);
                const auto count = std::min(step, h - row);
                if (auto read = ReadOutputRows(r, viewport, row, count); !read) throw std::runtime_error(read.error());
                await(worker, frame);
                writing.swap(r.edit<Viewport>(viewport).OutputPixels);
                const auto bytes = writing->GetSpan<std::byte>();
                worker = std::async(std::launch::async, [&request, &group, bytes, batch, row, count, stop = cancel.get_token()] {
                    batch->Write(request, stop, group.Layout, bytes, row, count);
                });
            }
        };
        state::Entity previous = state::Null;
        for (double frame = start; frame <= end; frame += 1) {
            r.patch<TimelinePlayback>(state::Document, [&](auto &t) {
                t.CurrentFrame = frame;
                t.Playing = false;
            });
            ProcessComponentEvents(r, EventPass::Settle);
            check_inputs();
            for (const auto &[_, owner] : owners)
                if (!r.valid(owner.first)) throw std::runtime_error("Object identity changed during render: " + owner.second);
            for (const auto &group : plan) {
                const auto &choice = group.Choice;
                // Publish a prerequisite before starting its dependent pass.
                if (std::exchange(previous, choice.Pass) != choice.Pass) await(worker, frame);
                const auto &site = group.Products.front().Naming.Path;
                if (!r.valid(group.Frame.Fields.Camera) || !InScene(r, group.Frame.Fields.Camera, SceneOf(r, viewport))) throw std::runtime_error(site + ": camera unavailable");
                const bool need_rays = (group.Layout.Mask & (ColorPlanes | LightingPlanes)) && ray_enabled;
                if (r.get<const ViewportDisplay>(viewport).RayTracing.Enabled != need_rays)
                    r.patch<ViewportDisplay>(viewport, [&](auto &d) { d.RayTracing.Enabled = need_rays; });
                r.patch<ViewCameraState>(viewport, [&](auto &camera) {
                    SetLookThrough(r, camera, group.Frame.Fields.Camera);
                    camera.Output = choice;
                    camera.Active.StopMoving();
                });
                auto &target = r.edit<Viewport>(viewport);
                target.Writing = &group.Layout;
                target.Targets.RestartAccumulation();
                RequestFrame(r, viewport);
                bool written = false;
                const auto &errors = r.Resources.get<const action::Errors>().Messages;
                const auto capture = [&] {
                    const auto &live = r.get<const Viewport>(viewport);
                    if (live.Compiling || ViewportOverflowed(live) || !errors.empty() || !live.FrameView.Output.Valid) return;
                    if (!live.SurfaceError.empty()) throw std::runtime_error(site + " " + live.SurfaceError);
                    if (live.RecordedPhase == RenderPhase::Full && live.Accumulating(live.FrameView.Display.RayTracing)) return;
                    write(group, frame);
                    written = true;
                };
                while (!written) {
                    proceed(frame);
                    PresentViewport(r, viewport, capture);
                    if (!errors.empty()) throw std::runtime_error(errors.back());
                    const auto &live = r.get<const Viewport>(viewport);
                    if (live.Compiling) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    else if (!ViewportImageReady(live) || !live.FrameView.Output.Valid) throw std::runtime_error("Output unavailable for " + site);
                }
            }
        }
        await(worker, end);
        if (ids) {
            PendingFile file{legend};
            file.Open(request);
            file.Out << "id\tsite\n";
            for (const auto &[id, owner] : owners) file.Out << id << '\t' << owner.second << '\n';
            file.Publish(request, cancel.get_token());
        }
    } catch (const std::exception &error) { result = std::unexpected{error.what()}; }
    WaitForRender(r);
    auto &live = r.edit<Viewport>(viewport);
    live.Writing = nullptr;
    live.Motion.reset();
    live.OutputPixels.reset();
    live.Targets.RestartAccumulation();
    state.RenderingStill = still;
    if (auto restored = snapshot.Restore(); !restored) result = std::move(restored);
    ProcessComponentEvents(r, EventPass::Settle);
    RequestFrame(r, viewport);
    return result;
} catch (const std::exception &error) {
    return std::unexpected{error.what()};
}
