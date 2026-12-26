#include "File.h"
#include "GeometryFixture.h"
#include "MeshProperties.h"
#include "TestPaths.h"
#include "TransformMath.h"
#include "mesh/Primitives.h"
#include "metal/Dispatch.h"
#include "volume/VolumeEdit.h"

#include <boost/ut.hpp>
#include <random>

using namespace boost::ut;

namespace {
int RunOracle(std::string_view command, const std::filesystem::path &dir) {
    return std::system(std::format("DYLD_LIBRARY_PATH='{}' '{}' -I '{}/script/VdbOracle.py' {} '{}'", MESHEDITOR_VDB_LIBRARIES, MESHEDITOR_VDB_PYTHON, MESHEDITOR_SOURCE_DIR, command, dir.string()).c_str());
}

// Put the grids of a file in the store.
std::vector<VoxelGrid> Load(VolumeStore &store, const std::filesystem::path &path) {
    const auto bytes = File::Read(path).value();
    const auto file = vdb::Read(bytes).value();
    expect(file.Unread.empty()) << path.string();
    std::vector<VoxelGrid> grids;
    for (uint32_t g = 0; g < file.Grids.size(); ++g) {
        const auto key = std::format("{} {}", path.string(), g);
        auto &grid = grids.emplace_back(file.Grids[g].Name, store::HashBytes(std::as_bytes(std::span{key})));
        auto placed = PlaceGrid(store, grid.Content, file, g).value();
        const bool decoded = DecodeValues(placed, bytes, file);
        expect(fatal(decoded)) << path.string();
        PublishGrid(store, std::move(placed), decoded);
    }
    return grids;
}

// Run a conversion or an edit to its end.
template<typename T> T Run(GeometryFixture &f, auto *record, const auto &...args) {
    auto made = mtl::Drained<std::optional<T>>(f.Buffers, [&](auto &chain, auto then) { record(f.Scene, chain, args..., then); });
    expect(fatal(made.has_value()));
    return std::move(*made);
}
} // namespace

const boost::ut::suite Volumes = [] {
    "volumes match OpenVDB"_test = [] {
        const TestDir dir{"MeshEditor-vdb"};
        for (const auto *name : {"written", "rewritten"}) std::filesystem::create_directories(dir.Path / name);
        expect(fatal(RunOracle("write", dir) == 0_i));
        GeometryFixture f;
        auto &store = f.Scene.Resources.emplace<VolumeStore>(f.Buffers);
        std::map<std::string, VoxelGrid> grids;
        for (const auto &entry : std::filesystem::directory_iterator{dir.Path / "written"}) {
            const auto held = Load(store, entry.path());
            expect(bool(File::WriteAtomic(dir.Path / "rewritten" / entry.path().filename(), WriteGrids(store, held).value())));
            for (const auto &grid : held) grids.insert_or_assign(grid.Name, grid);
        }

        // Each edit adds a grid, which the oracle compares with the formula for its name.
        const auto add = [&](std::string name, VoxelGrid grid) {
            grid.Name = name;
            return grids[std::move(name)] = std::move(grid);
        };
        const auto edit = [&](std::string name, auto *record, const auto &...args) { return add(std::move(name), Run<VoxelGrid>(f, record, args...)); };
        const auto turned = ToMatrix64(Affine{{vec3{.8f, .6f, .1f}, vec3{-.6f, .8f, 0}, vec3{0, .3f, 1.1f}}, {.3f, .1f, -.2f}});
        for (const auto *name : {"other", "wind"}) grids[name].Transform = turned;
        const auto fog = grids["fog"], other = grids["other"], wind = grids["wind"], faces = grids["faces"], count = grids["count"];
        // The name and the type of vectors decide how they change with their volume.
        const auto velocity = add("velocity", wind);
        for (const auto &[name, type] : {std::pair{"places", vdb::VectorType::Position}, std::pair{"normals", vdb::VectorType::Covariant}, std::pair{"units", vdb::VectorType::CovariantNormalized}}) {
            add(name, wind);
            grids[name].Vectors = type;
        }
        add("faces turned", faces);
        grids["faces turned"].Transform = turned;
        edit("fog coarse", RecordResample, fog, .23f);
        edit("fog fine", RecordResample, fog, .06f);
        edit("velocity coarse", RecordResample, velocity, .3f);
        edit("faces coarse", RecordResample, faces, .23f);
        edit("fog smooth", RecordSmooth, fog, .25f);
        edit("wind smooth", RecordSmooth, wind, .3f);
        const vec3 low{-.53f, .33f, .17f}, high{1.64f, 2.13f, 2.24f};
        edit("fog clip", RecordClip, fog, low, high, false);
        edit("count clip", RecordClip, count, low, high, true);
        edit("count deactivate", RecordDeactivate, count, 3.f);
        edit("fog grown", RecordActivate, fog, 9u);
        for (const auto &[name, operation] : {std::pair{"fog add", VolumeCombine::Add}, std::pair{"fog subtract", VolumeCombine::Subtract}, std::pair{"fog multiply", VolumeCombine::Multiply}, std::pair{"fog minimum", VolumeCombine::Minimum}, std::pair{"fog maximum", VolumeCombine::Maximum}})
            edit(name, RecordCombine, operation, fog, other);
        edit("fog velocity", RecordCombine, VolumeCombine::Multiply, fog, velocity);
        edit("gradient", RecordDerivative, VolumeDerivative::Gradient, other, "");
        edit("laplacian", RecordDerivative, VolumeDerivative::Laplacian, other, "");
        edit("divergence", RecordDerivative, VolumeDerivative::Divergence, velocity, "");
        edit("curl", RecordDerivative, VolumeDerivative::Curl, velocity, "");
        edit("faces divergence", RecordDerivative, VolumeDerivative::Divergence, faces, "");
        edit("fog advect", RecordAdvect, fog, velocity, .13f, 3u);
        edit("faces advect", RecordAdvect, faces, faces, -.2f, 1u);

        const std::array centers{vec3{.1f, 0, 0}, vec3{.5f, .2f, .1f}};
        const auto from_points = [&](std::string name, std::span<const vec3> at, VoxelizeOptions options) {
            const auto id = f.Create(primitive::PointSource({at.begin(), at.end()}, .5f, PointBasis::Points, false));
            return edit(std::move(name), RecordPointsToVolume, f.Get(id), f.Store().Points(id), options);
        };
        const auto from_meshes = [&](std::string name, const MeshData &shape, std::array<vec3, 2> at, VoxelizeOptions options) {
            MeshData both;
            for (uint32_t i = 0; i < 2; ++i) {
                for (const auto p : shape.Positions) both.Positions.push_back(p + at[i]);
                for (uint32_t face = 0; face < shape.FaceCount(); ++face) both.AddFace(shape.Face(face) | std::views::transform([&](uint32_t v) { return v + i * uint32_t(shape.Positions.size()); }) | std::ranges::to<std::vector>());
            }
            return edit(std::move(name), RecordMeshToVolume, f.Get(f.Create(std::move(both))), options);
        };
        const VoxelizeOptions surface{true, .04f, 1, 0}, filled{false, .04f, 2, .11f};
        const auto ball = from_points("ball", {&centers[0], 1}, surface);
        // The voxels of the second ball lie between those of the first.
        const auto near = from_points("near", {&centers[1], 1}, {true, .03f, 1, 0});
        from_points("balls", centers, surface);
        from_points("balls fog", centers, filled);
        from_meshes("ball meshes", primitive::CreateMesh(primitive::IcoSphere{.Radius = .5f, .Subdivisions = 5}).Data, centers, surface);
        const auto cube = primitive::CreateMesh(primitive::Cube{}).Data;
        from_meshes("cubes", cube, {vec3{0}, vec3{6}}, {true, .06f, 1, 0});
        edit("cube", RecordMeshToVolume, f.Get(f.Create(MeshData{cube})), surface);
        edit("cube fog", RecordMeshToVolume, f.Get(f.Create(MeshData{cube})), filled);
        edit("ball union", RecordCombine, VolumeCombine::Union, ball, near);
        edit("ball intersection", RecordCombine, VolumeCombine::Intersection, ball, near);
        edit("ball difference", RecordCombine, VolumeCombine::Difference, ball, near);
        edit("ball offset", RecordOffset, ball, .37f);
        edit("ball smooth", RecordSmooth, ball, .3f);
        edit("ball coarse", RecordResample, ball, .07f);
        edit("ball clip", RecordClip, ball, vec3{-2}, vec3{.2f, 2, 2}, false);
        edit("ball advect", RecordAdvect, ball, grids["steady"], .5f, 2u);
        add("ball scaled", ball);
        for (const int i : {0, 5, 10}) grids["ball scaled"].Transform[i] = 3;
        expect(bool(File::WriteAtomic(dir.Path / "edited.vdb", WriteVolume(f.Scene, grids | std::views::values | std::ranges::to<std::vector>()).value())));
        expect(RunOracle("check", dir) == 0_i);

        // The surfaces around random voxels include every ambiguous cube.
        const auto &held = *FindGrid(std::as_const(store), fog.Content);
        const auto words = BrickValues(store, held);
        const std::span halves{reinterpret_cast<const _Float16 *>(words.data()), words.size() * 2};
        for (const float threshold : {.1f, .3f, .7f, .9f}) {
            const auto inside = std::ranges::count_if(halves, [&](_Float16 v) { return float(v) > threshold; }) + vdb::BrickVoxels * ((threshold < .25f) + (threshold < .75f));
            const Mesh mesh{f.Store(), f.Create(Run<MeshData>(f, RecordVolumeToMesh, fog, threshold))};
            const auto voxels = test::EnclosedVolume(mesh).value_or(0) * 1e3;
            expect(mesh.HasClosedSurface() && voxels > 0 && voxels < 1.5 * double(inside)) << voxels << inside;
            // The points of a regular grid lie at the centers of the voxels.
            expect(Run<std::vector<vec3>>(f, RecordVolumeToPoints, fog, ScatterOptions{.Spacing = .1f, .Threshold = threshold}).size() == size_t(inside));
        }
        const auto scatter = [&](uint32_t seed) { return Run<std::vector<vec3>>(f, RecordVolumeToPoints, fog, ScatterOptions{.Density = 7e3f, .Seed = seed}); };
        const auto sum = 7 * std::ranges::fold_left(halves, double(vdb::BrickVoxels), [](double s, _Float16 v) { return s + float(v); });
        const auto points = scatter(3);
        const bool repeats = points == scatter(3) && points != scatter(4);
        expect(repeats && std::abs(double(points.size()) - sum) < .02 * sum) << points.size() << sum;

        // Releasing grids keeps those that are held, and frees all storage of the others.
        store.Budget = 0;
        ReleaseGrids(store, GridsOverBudget(store, {&fog.Content, 1}));
        expect(store.Contents.size() == 1u && store.Contents.contains(fog.Content));
        ReleaseGrids(store, GridsOverBudget(store, {}));
        for (auto *arena : {&store.Index, &store.Values}) expect(arena->Allocate(arena->HighWaterMark()).Offset == 0_u);

        // Damaged files must fail without reading outside their bytes.
        std::mt19937 rng{1};
        const auto bytes = File::Read(dir.Path / "written" / "several.vdb").value();
        for (uint32_t i = 0; i < 400; ++i) {
            auto damaged = bytes;
            if (i % 2) damaged.resize(rng() % bytes.size());
            else
                for (uint32_t k = 0; k < 4; ++k) damaged[rng() % bytes.size()] = std::byte(rng());
            const auto file = vdb::Read(damaged);
            for (uint32_t g = 0; file && g < file->Grids.size(); ++g) {
                std::vector<uint32_t> values(file->Topologies[file->Grids[g].Topology].Bricks.size() * vdb::BrickWords(file->Grids[g].Type, file->Grids[g].Half));
                vdb::ReadValues(damaged, *file, g, values);
            }
        }
    };
};
