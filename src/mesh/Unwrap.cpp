#include "mesh/Unwrap.h"
#include "gpu/UnwrapJob.h"
#include "mesh/MeshStore.h"
#include "mesh/ScratchPasses.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <ranges>

namespace {
constexpr uint32_t RoundsASubmit{5u};
// Charts under three cells have no concavities visible at four texels per cell.
constexpr uint32_t CellTexels{4u}, MostRasters{256u}, LeastCells{3u};
// Ratio between successive variant scales
constexpr float ScaleStep{1.015f};
constexpr float Side{UnwrapGridCells * CellTexels}, Infinite{std::numeric_limits<float>::infinity()};

// A chart's smallest box, rotated to be wider than tall
struct Box {
    float Angle;
    vec2 Least, Size;
};
bool Taller(const Box &l, const Box &r) { return l.Size.y != r.Size.y ? l.Size.y > r.Size.y : l.Size.x > r.Size.x; }
Box SmallestBox(std::span<const uint32_t> bounds) {
    Box smallest{};
    float area = Infinite;
    for (uint32_t k = 0u; k < UnwrapTurns; ++k) {
        const vec2 least{-OrderedFloat(bounds[4u * k]), -OrderedFloat(bounds[4u * k + 1u])}, greatest{OrderedFloat(bounds[4u * k + 2u]), OrderedFloat(bounds[4u * k + 3u])};
        const vec2 size{std::max(greatest.x - least.x, 0.f), std::max(greatest.y - least.y, 0.f)};
        if (!(size.x * size.y < area)) continue; // Including not-a-number sizes
        area = size.x * size.y;
        const float angle = float(k) * std::numbers::pi_v<float> * .5f / float(UnwrapTurns);
        // Another quarter turn maps (u, v) to (-v, u), which lays a tall box on its side.
        smallest = size.x >= size.y ? Box{angle, least, size} : Box{angle + std::numbers::pi_v<float> * .5f, {-greatest.y, least.x}, {size.y, size.x}};
    }
    return smallest;
}

struct Work {
    const MeshPipelines &Pipelines;
    mtl::ComputeChain &Chain;
    uint32_t Id, Faces, Halfedges;
    float Padding;
    UnwrapJob Job;
    std::function<void(std::vector<vec2>)> Then;
    Range ChartRuns{}; // Runs of Job sized by chart count
    // The layout: a corner in texels per box, and texels per plane unit
    std::vector<Box> Boxes{};
    std::vector<vec2> Corners{};
    float Scale{}, Texel{1.f};

    void Pass(MeshPass pass, uint32_t threads) const { mtl::GatherPass(Chain, Pipelines[pass], Job, threads); }
    void FacePass(MeshPass pass) const { Pass(pass, Job.Blocks.Count * MeshElementBlockSize); }
    void HalfedgePass(MeshPass pass) const { Pass(pass, Job.HalfedgeBlocks.Count * MeshElementBlockSize); }
    void Fill(std::initializer_list<ScratchFillRun> runs) const { FillScratch(Chain, Pipelines, runs); }
    void Finish() const { Then(ReadScratch<vec2>(Chain, Job.Uvs, Halfedges)); }
    std::vector<uint32_t> ChartsBy(auto before) const {
        auto charts = std::views::iota(0u, uint32_t(Boxes.size())) | std::ranges::to<std::vector>();
        std::ranges::stable_sort(charts, [&](uint32_t l, uint32_t r) { return before(Boxes[l], Boxes[r]); });
        return charts;
    }
    // Write the layout's texture coordinates.
    void Place() const {
        std::vector<vec4> placements;
        for (size_t c = 0u; c < Boxes.size(); ++c) {
            const auto &[angle, least, size] = Boxes[c];
            placements.emplace_back(Scale * std::cos(angle) / Side, Scale * std::sin(angle) / Side, (Corners[c].x - Scale * least.x) / Side, (Corners[c].y - Scale * least.y) / Side);
        }
        Chain.Scratch.Buffer.Update(std::as_bytes(std::span{placements}), uint64_t(Job.Placements) * sizeof(uint32_t));
        Chain.Lane(Id, [&] { HalfedgePass(MeshPass::UnwrapCorners); });
    }
};

// From Start to the next run's Start
struct Run {
    float Start, Height;
};
// Place each box lowest then leftmost on `outline`, its size rounded up to whole multiples of Texel. Return the height reached, or infinity when a box is wider than the strip.
float PlaceLowest(const Work &w, std::span<const uint32_t> charts, float scale, std::vector<vec2> &corners, std::vector<Run> outline = {{0.f, 0.f}}) {
    float reached = std::ranges::max(outline, {}, &Run::Height).Height;
    outline.push_back({Side, Infinite});
    for (const auto chart : charts) {
        const auto extent = [&](float size) { return std::ceil(size * scale / w.Texel) * w.Texel + w.Padding; };
        const float width = extent(w.Boxes[chart].Size.x), height = extent(w.Boxes[chart].Size.y);
        auto at = outline.begin();
        float lowest = Infinite;
        for (auto first = at; first->Start + width <= Side; ++first) {
            float top = first->Height;
            for (auto run = std::next(first); run->Start < first->Start + width; ++run) top = std::max(top, run->Height);
            if (top < lowest) lowest = top, at = first;
        }
        if (lowest == Infinite) return Infinite;
        const float left = at->Start, right = left + width;
        corners[chart] = {left + .5f * w.Padding, lowest + .5f * w.Padding};
        reached = std::max(reached, lowest + height);
        // Replace the covered runs, and keep the part of the last one past the box.
        const auto next = std::ranges::lower_bound(at, outline.end(), right, {}, &Run::Start);
        const Run after{right, std::prev(next)->Height};
        const bool goes_on = right < next->Start;
        *at = {left, lowest + height};
        at = std::prev(outline.erase(std::next(at), next));
        if (goes_on) at = std::prev(outline.insert(std::next(at), after));
        if (std::next(at)->Height == at->Height) at = std::prev(outline.erase(std::next(at)));
        if (at != outline.begin() && std::prev(at)->Height == at->Height) outline.erase(at);
    }
    return reached;
}

// Repack with the largest charts by raster at UnwrapVariants scales, and keep the box packing when none fits.
void Tighten(const std::shared_ptr<Work> &w) {
    const auto scale_of = [scale = w->Scale](uint32_t variant) { return scale * std::pow(ScaleStep, float(variant + 1u)); };
    // The others' boxes are placed on the outline above the rastered charts.
    std::vector<uint32_t> rastered, others, raster_of(w->Boxes.size(), InvalidOffset);
    const float least = float(LeastCells * CellTexels) / scale_of(UnwrapVariants / 2u);
    for (const auto c : w->ChartsBy([](const Box &l, const Box &r) { return l.Size.x * l.Size.y > r.Size.x * r.Size.y; })) {
        const bool rasters = rastered.size() < MostRasters && w->Boxes[c].Size.y >= least;
        if (rasters) raster_of[c] = uint32_t(rastered.size());
        (rasters ? rastered : others).push_back(c);
    }
    if (rastered.empty()) return w->Finish();
    std::ranges::stable_sort(others, [&](uint32_t l, uint32_t r) { return Taller(w->Boxes[l], w->Boxes[r]); });
    auto &chain = w->Chain;
    auto &job = w->Job;
    job.RasterCount = uint32_t(rastered.size());
    std::vector<UnwrapRaster> rasters;
    std::vector<uint32_t> tops(UnwrapVariants, 0u);
    uint32_t mask_words = 0u;
    for (uint32_t v = 0u; v < UnwrapVariants; ++v) {
        for (const auto c : rastered) {
            // One more cell for a corner on a cell edge, plus the border on each side
            const auto cells = [&](float size) { return uint32_t(std::ceil(size * scale_of(v) / float(CellTexels))) + 1u + 2u * job.Border; };
            const uint32_t width = cells(w->Boxes[c].Size.x), height = cells(w->Boxes[c].Size.y);
            if (std::max(width, height) > UnwrapGridCells) tops[v] = InvalidOffset;
            const auto &raster = rasters.emplace_back(mask_words, std::min(width, UnwrapGridCells), std::min(height, UnwrapGridCells), InvalidOffset, vec2{w->Corners[c].x / Side, w->Corners[c].y / Side}, float(UnwrapGridCells) * scale_of(v) / w->Scale);
            mask_words += raster.Height * ((raster.Width + 31u) / 32u);
        }
    }
    constexpr uint32_t StripWords{UnwrapGridCells * UnwrapStripWords};
    job.Masks = TakeScratch(chain, 2ull * mask_words + StripWords * UnwrapVariants).Offset;
    job.Grown = job.Masks + mask_words;
    job.Occupancy = job.Grown + mask_words;
    job.Rasters = chain.Upload(std::as_bytes(std::span{rasters})).Offset;
    job.RasterOf = chain.Upload(std::as_bytes(std::span{raster_of})).Offset;
    job.Tops = chain.Upload(std::as_bytes(std::span{tops})).Offset;
    chain.Lane(w->Id, [&] {
        w->Fill({{job.Masks, 2u * mask_words + StripWords * UnwrapVariants, 0u}});
        w->Pass(MeshPass::UnwrapRaster, job.Blocks.Count * MeshElementBlockSize * UnwrapVariants);
        for (job.Raster = 0u; job.Raster < job.RasterCount; ++job.Raster) {
            job.Rows = rasters[(UnwrapVariants - 1u) * job.RasterCount + job.Raster].Height;
            w->Pass(MeshPass::UnwrapBlock, UnwrapVariants * StripWords);
            w->Pass(MeshPass::UnwrapStamp, UnwrapVariants * job.Rows);
        }
    });
    chain.AfterSubmit([w, scale_of, rastered = std::move(rastered), others = std::move(others)] {
        const auto &job = w->Job;
        const auto tops = ReadScratch<uint32_t>(w->Chain, job.Tops, UnwrapVariants);
        const auto rasters = ReadScratch<UnwrapRaster>(w->Chain, job.Rasters, size_t(UnwrapVariants) * job.RasterCount);
        // Store the layout when it fits.
        const auto fits = [&](uint32_t v) {
            if (tops[v] == InvalidOffset) return false;
            std::vector<vec2> corners(w->Boxes.size());
            for (size_t k = 0u; k < rastered.size(); ++k) {
                const auto &raster = rasters[v * rastered.size() + k];
                corners[rastered[k]] = {float(((raster.Place & 0xFFFFu) + job.Border) * CellTexels), float(((raster.Place >> 16u) - raster.Height + job.Border) * CellTexels)};
            }
            const auto occupancy = w->Chain.Scratch.Get({job.Occupancy + v * StripWords, StripWords});
            std::vector<Run> outline;
            for (uint32_t column = 0u; column < UnwrapGridCells; ++column) {
                uint32_t top = tops[v];
                while (top > 0u && !(occupancy[size_t(top - 1u) * UnwrapStripWords + column / 32u] >> (column % 32u) & 1u)) --top;
                outline.push_back({float(column * CellTexels), float(top * CellTexels)});
            }
            if (PlaceLowest(*w, others, scale_of(v), corners, std::move(outline)) > Side) return false;
            w->Scale = scale_of(v);
            w->Corners = std::move(corners);
            return true;
        };
        // Assumes every scale below a fitting one also fits.
        const auto variants = std::views::iota(0u, UnwrapVariants);
        if (std::ranges::partition_point(variants, fits) == variants.begin()) return w->Finish();
        w->Place();
        w->Chain.AfterSubmit([w] { w->Finish(); });
    });
}

// Pack the charts' boxes at the greatest scale found to fit.
void Pack(Work &w) {
    double area = 0.;
    float widest = 0.f;
    for (const auto &box : w.Boxes) area += double(box.Size.x) * box.Size.y, widest = std::max(widest, box.Size.x);
    const auto tallest = w.ChartsBy(Taller);
    std::vector<vec2> corners(w.Boxes.size());
    w.Corners = corners;
    for (w.Scale = 0.f;;) {
        const float greatest = widest > 0.f ? .999f * (Side - w.Padding - w.Texel) / widest : 1.f;
        // Rescale each try by the height the last one reached.
        float scale = float(.8 * double(Side) / std::sqrt(area));
        // No scale fits when the padding alone covers the square.
        const uint32_t steps = double(corners.size()) * w.Padding * w.Padding < Side * Side ? 12u : 0u;
        for (uint32_t step = 0u; step < steps && (step < 5u || w.Scale == 0.f); ++step) {
            scale = std::min(scale, greatest);
            const float reached = PlaceLowest(w, tallest, scale, corners);
            if (reached <= Side && scale > w.Scale) w.Scale = scale, w.Corners = corners;
            if (reached <= Side && reached >= .98f * Side) break;
            scale *= std::sqrt(Side / std::max(reached, 1.f)) * (reached <= Side ? .995f : .98f);
        }
        if (w.Scale > 0.f) return;
        // Halve the padding down to zero, then the size boxes are rounded to, until the charts fit.
        if (w.Padding > 0.f) w.Padding = w.Padding > 1.f ? std::floor(.5f * w.Padding) : 0.f;
        else w.Texel *= .5f;
    }
}

constexpr uint32_t BoundWords{4u * UnwrapTurns};
// Lay out the charts, then cut self-overlapping charts and lay out again until none overlaps.
void Lay(const std::shared_ptr<Work> &w) {
    w->Chain.Lane(w->Id, [&] {
        w->Fill({{w->Job.Ordinals, w->Faces + 1u, 0u}});
        w->FacePass(MeshPass::UnwrapCharts);
        ScanScratch(w->Chain, w->Pipelines, std::array{Range{w->Job.Ordinals, w->Faces + 1u}});
    });
    w->Chain.AfterSubmit([w] {
        auto &chain = w->Chain;
        auto &job = w->Job;
        const uint32_t charts = chain.Scratch.Get({job.Ordinals + w->Faces, 1u})[0];
        chain.Scratch.Release(w->ChartRuns);
        w->ChartRuns = TakeScratch(chain, (BoundWords + 5ull) * charts);
        job.Bounds = w->ChartRuns.Offset;
        job.Crossed = job.Bounds + BoundWords * charts;
        job.Placements = job.Crossed + charts;
        chain.Lane(w->Id, [&] {
            w->Fill({{job.Bounds, (BoundWords + 1u) * charts, 0u}});
            w->FacePass(MeshPass::UnwrapBounds);
        });
        chain.AfterSubmit([w, charts] {
            auto &chain = w->Chain;
            auto &job = w->Job;
            const auto bounds = chain.Scratch.Get({job.Bounds, BoundWords * charts});
            w->Boxes.clear();
            for (uint32_t c = 0u; c < charts; ++c) w->Boxes.push_back(SmallestBox(bounds.subspan(size_t(BoundWords) * c, BoundWords)));
            Pack(*w);
            // Allow one texel of penetration at the first layout's scale, and keep that tolerance for later layouts.
            // Faces sharing an edge already share its texels at that scale, and a sliver thinner than a texel covers none of its own.
            if (job.Tolerance == 0.f) job.Tolerance = 1.f / w->Scale;
            w->Place();
            chain.Lane(w->Id, [&] {
                const uint32_t cells = (1u << (2u * job.CellBits)) + 1u;
                w->Fill({{job.Cells, cells, 0u}, {job.Boxes + 4u * job.Leaves, 4u * job.Leaves, std::bit_cast<uint32_t>(Infinite)}});
                w->FacePass(MeshPass::UnwrapSort);
                ScanScratch(chain, w->Pipelines, std::array{Range{job.Cells, cells}});
                w->FacePass(MeshPass::UnwrapSort);
                for (job.Level = uint32_t(std::countr_zero(job.Leaves)); job.Level > 0u; job.Level -= std::min(job.Level, 3u)) w->Pass(MeshPass::UnwrapRefit, 1u << job.Level);
                w->FacePass(MeshPass::UnwrapOver);
            });
            chain.AfterSubmit([w] {
                if (!w->Chain.Scratch.Get({w->Job.Changed, 1u})[0]) return Tighten(w);
                w->Chain.Lane(w->Id, [&] { w->FacePass(MeshPass::UnwrapSplit); });
                ++w->Job.Cuts;
                RecordUntilUnchanged(w->Chain, w->Id, w->Job.Changed, [w] { for (uint32_t k = 0u; k < RoundsASubmit; ++k) w->FacePass(MeshPass::UnwrapLink); }, [w] { Lay(w); });
            });
        });
    });
}
} // namespace

void RecordUnwrap(const MeshStore &meshes, const MeshPipelines &pipelines, mtl::ComputeChain &chain, uint32_t id, float angle, uint32_t padding, std::function<void(std::vector<vec2>)> then) {
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const uint32_t faces = a.FaceTriangles.HandleBound(record.FaceData), halfedges = a.FaceCorners.HandleBound(record.FaceCorners);
    if (!faces || !halfedges) return then({});
    constexpr uint32_t ChartWords{sizeof(UnwrapChart) / sizeof(uint32_t)};
    chain.Scratch.ReserveAdditional(3ull * halfedges + (38ull + ChartWords) * faces + 64u);
    // At least one cell per face, up to 1024 per side
    const uint32_t leaves = std::bit_ceil(faces), cell_bits = std::clamp((uint32_t(std::countr_zero(leaves)) + 1u) / 2u, 1u, 10u);
    // Layout runs reuse the words of Normals and Picks, which no pass reads after the rounds.
    const uint32_t normals = TakeScratch(chain, 3ull * faces).Offset, picks = TakeScratch(chain, 2ull * faces).Offset;
    const UnwrapJob pc{
        .Connectivity = meshes.GetConnectivityRef(id),
        .Blocks = BlocksOf(meshes, id, MeshStore::ElementDomain::Face),
        .HalfedgeBlocks = BlocksOf(meshes, id, MeshStore::ElementDomain::Halfedge),
        .VertexSlot = a.Vertices.Buffer.Slot,
        // Rounding tilts the normals of a flat surface by less than the least angle here.
        .Limit = std::cos(std::clamp(angle, .002f, 1.5f)),
        .Neighbors = TakeScratch(chain, halfedges).Offset,
        .Normals = normals,
        .Labels = TakeScratch(chain, faces).Offset,
        .Charts = TakeScratch(chain, uint64_t(ChartWords) * faces).Offset,
        .Picks = picks,
        // Keep the sum of every chart's shares, each rounded up plus one, within 32 bits.
        .Shares = uint32_t(std::clamp<uint64_t>((1ull << 32u) / (uint64_t(faces) + 1u), 3u, 65538u) - 2u),
        .Changed = TakeScratch(chain, 1u).Offset,
        .Ordinals = normals,
        .Uvs = TakeScratch(chain, 2ull * halfedges).Offset,
        .Border = (padding + CellTexels - 1u) / CellTexels,
        .Cells = TakeScratch(chain, (1ull << (2u * cell_bits)) + 1u).Offset,
        .Sorted = picks,
        .Boxes = TakeScratch(chain, 8ull * leaves).Offset,
        .Checked = picks + faces,
        .CellBits = cell_bits,
        .Leaves = leaves,
        .Parts = normals + faces + 1u,
    };
    const auto w = std::make_shared<Work>(pipelines, chain, id, faces, halfedges, float(padding), pc, std::move(then));
    chain.Lane(id, [&] {
        w->HalfedgePass(MeshPass::UnwrapNeighbors);
        w->FacePass(MeshPass::UnwrapFaces);
    });
    const auto rounds = [w] {
        for (uint32_t k = 0u; k < RoundsASubmit; ++k, ++w->Job.Round) {
            for (const auto step : {MeshPass::UnwrapTake, MeshPass::UnwrapFollow, MeshPass::UnwrapBest, MeshPass::UnwrapPick, MeshPass::UnwrapSend, MeshPass::UnwrapJoin}) w->FacePass(step);
        }
    };
    RecordUntilUnchanged(chain, id, pc.Changed, rounds, [w] {
        w->Chain.Lane(w->Id, [&] { w->Fill({{w->Job.Checked, w->Faces, 0u}}); });
        Lay(w);
    });
}
