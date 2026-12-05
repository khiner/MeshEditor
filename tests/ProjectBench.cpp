#include "BenchTime.h"
#include "Paths.h"
#include "RunSuites.h"
#include "TestPaths.h"
#include "editor/Engine.h"
#include "graph/Graph.h"
#include "materialx/Library.h"
#include "mesh/MeshStore.h"
#include "project/ProjectActions.h"
#include "scene/Entity.h"

using boost::ut::expect;

namespace {
// An exception reports before engine teardown, since teardown waits for every GPU command and a command that never completes blocks later output.
bool RunBench(const char *name, auto &&bench) {
    const TestDir dir{name};
    Paths::SetProject(dir);
    mtl::Gpu gpu;
    Engine engine{gpu, true};
    try {
        auto &p = *engine.P;
        expect(p.New(dir, true));
        bench(engine.R, p);
        expect(p.Close());
        return true;
    } catch (const std::exception &e) {
        std::println(stderr, "{}", e.what());
        return false;
    }
}

constexpr uint64_t MiB = 1u << 20;
// Times hot navigations alternating between the last two nodes, then cold navigations from the last node to each earlier one after evicting from the root.
std::pair<std::vector<double>, std::vector<double>> Navigations(store::History &history, uint32_t root, std::span<const uint32_t> nodes, auto &&navigate) {
    std::vector<double> hot, cold;
    const auto last = nodes.size() - 1u;
    for (size_t i = 0; i < nodes.size(); ++i) hot.push_back(Milliseconds([&] { navigate(nodes[i % 2 ? last : last - 1u]); }));
    navigate(root);
    history.Evict(0);
    navigate(nodes[last]);
    for (size_t i = last; i-- > 0;) {
        expect(!history.Nodes[nodes[i]].Hot);
        cold.push_back(Milliseconds([&] { navigate(nodes[i]); }));
        expect(history.Present == nodes[i]);
    }
    return {std::move(hot), std::move(cold)};
}
// The history bytes a node append and a parameter change copy on a graph of the node count.
bool BenchGraphHistory(uint32_t node_count) {
    return RunBench("mesheditor-project-graph-bench", [&](state::Registry &r, project::Project &p) {
        p.Settle();
        project::Do(p, action::MakeAction(action::object::AddMeshPrimitive{primitive::Cube{}, std::make_unique<MeshObjectCreateInfo>()}));
        const auto mesh_entity = GetActiveMeshEntity(r);
        const auto add = [&] { project::Do(p, action::MakeAction(action::nodes::AddNode{mesh_entity, action::nodes::OpNode{"constant"}})); };
        for (uint32_t n = 1u; n < node_count; ++n) add();
        const auto owned = [&] { return p.History.Stats().OwnedBytes; };
        std::vector<double> appends, changes;
        for (int i = 0; i < 30; ++i) {
            const auto before = owned();
            add();
            appends.push_back(double(owned() - before));
        }
        const auto node = r.get<const graph::GraphNodes>(mesh_entity).Last;
        for (int i = 0; i < 30; ++i) {
            const auto before = owned();
            project::Do(p, action::MakeAction(action::nodes::SetOpInput{node, "value", std::make_unique<action::nodes::OpInputValue>(action::nodes::OpLiteral{mx::Type::Float, {std::bit_cast<uint32_t>(float(i + 1))}})}));
            changes.push_back(double(owned() - before));
        }
        std::println("{}-node graph: {:.0f} owned history bytes per node append, {:.0f} per parameter change (medians)", node_count, Median(appends), Median(changes));
    });
}
} // namespace

int main() {
    Paths::Init(MESHEDITOR_BUILD_DIR, MESHEDITOR_BUILD_DIR);
    mtl::Context ctx;
    mtl::BindlessSet slots{ctx};
    mtl::BufferContext buffers{ctx, slots};
    for (const uint64_t mib : {1, 16, 64}) {
        const TestDir dir{"mesheditor-project-bench"};
        mtl::Buffer buffer{buffers, 0, mtl::NoSlot{}};
        buffer.SetUsedSize(mib * MiB);
        const auto initial = buffer.GetMutableRange(0, buffer.UsedSize);
        std::ranges::fill(initial, std::byte{});
        // Distinct nonzero pages make the timing scale with live data size.
        for (uint64_t page = 0; page < buffer.UsedSize / 4096; ++page) {
            const auto value = page + 1;
            std::memcpy(initial.data() + page * 4096, &value, sizeof(value));
        }
        store::History history;
        buffer.Track(history, "buffer", mtl::HistoryPageBytes);
        expect(history.Begin(dir));
        expect(history.Save());
        const auto before = history.LogBytes();
        std::vector<double> commits;
        for (uint64_t i = 0; i < 30; ++i) {
            const uint64_t value = 1000000 + i;
            commits.push_back(Milliseconds([&] {
                buffer.Update(BytesOf(value));
                history.Commit("eight bytes", {});
            }));
        }
        expect(history.Save());
        const auto appended = history.LogBytes() - before;
        const auto nodes = std::views::iota(1u, 31u) | std::ranges::to<std::vector>();
        const auto [hot, cold] = Navigations(history, 0u, nodes, [&](uint32_t node) { history.Navigate(node); });
        std::string why;
        expect(history.Audit(why));
        expect(history.TakeIntegrityError().empty());
        std::println("{:2} MiB: eight-byte write + commit {:.4f} ms, hot {:.4f} ms, cold {:.4f} ms (medians), {:.0f} appended bytes/edit", mib, Median(commits), Median(hot), Median(cold), double(appended) / 30);
        history.Navigate(0);
        history.Evict(0);
        const auto stats = history.Stats();
        std::println("        after eviction: {} owned bytes, {:.3f} MiB shared nodes", stats.OwnedBytes, double(stats.SharedNodeBytes) / MiB);
        expect(history.Close());
    }
    for (const uint32_t node_count : {20u, 200u}) {
        if (!BenchGraphHistory(node_count)) return 1;
    }
    return RunSuites();
}
