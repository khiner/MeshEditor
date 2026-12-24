#include "ml/Compiled.h"
#include "ml/Models.h"

#include "File.h"

#include <Accelerate/Accelerate.h>

#include <format>
#include <numeric>
#include <ranges>

// The network has 512 outputs per key for the skin, and 512 for the tongue. An identity's file, which MeshEditorML's models/audio2face-3d/export.py describes,
// turns them into the linear term of a quadratic whose minimum is the weights of the shapes.
namespace ml {
namespace {
// A window is a second of samples, and the next starts half a second later. The sound layers take CallWindows of them per call.
constexpr int WindowSamples{16000}, WindowStep{8000}, WindowKeys{30}, CallWindows{4}, Features{512};
// The windows start with a second of silence. The first window's keys start a quarter of a second into it, and are half a second long.
constexpr size_t SilentKeys{45};

struct FacePart {
    size_t Shapes, Regions; // The skin's regions are the lower and the upper face.
    bool Lips{};
};
constexpr FacePart Parts[]{{39u, 2u, true}, {16u, 1u}};
// ARKit's mouthClose closes the lips of an open jaw. A weight beyond jawOpen's can push the lips through each other.
constexpr size_t Close{8u}, Open{7u};
static_assert(Parts[0].Shapes + Parts[1].Shapes == FaceShapes.size() && FaceShapes[Close] == "mouthClose" && FaceShapes[Open] == "jawOpen");

struct FaceSolve {
    std::span<const float> Rates, Kept, Multipliers, Offsets, Matrix, Products;
};
std::vector<FaceSolve> SolvesOf(std::span<const float> numbers) {
    std::vector<FaceSolve> solves;
    for (const auto [shapes, regions, _] : Parts) {
        auto &solve = solves.emplace_back();
        for (const auto [run, size] : {std::pair{&solve.Rates, regions}, {&solve.Kept, 1u}, {&solve.Multipliers, shapes}, {&solve.Offsets, shapes}, {&solve.Matrix, shapes * shapes}, {&solve.Products, regions * shapes * (Features + 2u)}}) {
            if (size > numbers.size()) return {};
            *run = numbers.first(size);
            numbers = numbers.subspan(size);
        }
    }
    return numbers.empty() ? solves : std::vector<FaceSolve>{};
}

// Minimize x A x / 2 - b x over x in [0, 1] from a start in that range.
// Sweeps of successive over-relaxation, clamped to the range, find the entries at its ends. Once a sweep leaves those in place, the others solve a linear system.
void Minimize(std::span<const double> a, std::span<const double> b, std::span<double> x) {
    constexpr double Relaxation{1.6}, Settled{1e-8};
    constexpr int MostSweeps{10'000};
    const size_t size = x.size();
    const auto end_of = [](double value) { return int(value >= 1.) - int(value <= 0.); };
    std::vector<double> slope(size), matrix, step;
    std::vector<int> ends(size), solved(size, 2);
    std::vector<size_t> inner;
    for (size_t i = 0u; i < size; ++i) slope[i] = std::inner_product(x.begin(), x.end(), &a[i * size], -b[i]), ends[i] = end_of(x[i]);
    double most = 1.;
    for (int sweep = 0; sweep < MostSweeps && most > Settled; ++sweep) {
        most = 0.;
        bool moved = false;
        for (size_t i = 0u; i < size; ++i) {
            const double before = std::exchange(x[i], std::clamp(x[i] - Relaxation * slope[i] / a[i * size + i], 0., 1.));
            const double move = x[i] - before;
            if (move == 0.) continue;
            for (size_t j = 0u; j < size; ++j) slope[j] += move * a[i * size + j];
            most = std::max(most, std::abs(move));
            moved |= std::exchange(ends[i], end_of(x[i])) != ends[i];
        }
        if (moved || most <= Settled || ends == solved) continue;
        // Each pass goes toward the minimum over the inner entries, as far as the range allows, and the entry that stops it joins those at the ends.
        for (bool stopped = true; stopped;) {
            solved = ends;
            inner.clear();
            for (size_t i = 0u; i < size; ++i) {
                if (ends[i] == 0) inner.push_back(i);
            }
            if (inner.empty()) break;
            int count = int(inner.size()), one = 1, failed = 0;
            matrix.resize(inner.size() * inner.size());
            step.resize(inner.size());
            for (size_t i = 0u; i < inner.size(); ++i) {
                step[i] = -slope[inner[i]];
                for (size_t j = 0u; j < inner.size(); ++j) matrix[i * inner.size() + j] = a[inner[i] * size + inner[j]];
            }
            dposv_("L", &count, &one, matrix.data(), &count, step.data(), &count, &failed);
            if (failed != 0) break;
            double part = 1.;
            size_t first = size;
            for (size_t i = 0u; i < inner.size(); ++i) {
                // The part of the step that brings the entry to the end it goes toward
                const double reach = ((step[i] < 0. ? 0. : 1.) - x[inner[i]]) / step[i];
                if (reach < part) part = reach, first = i;
            }
            stopped = first != size;
            for (size_t i = 0u; i < inner.size(); ++i) {
                const double before = std::exchange(x[inner[i]], i == first ? (step[i] < 0. ? 0. : 1.) : std::clamp(x[inner[i]] + part * step[i], 0., 1.));
                for (size_t j = 0u; j < size; ++j) slope[j] += (x[inner[i]] - before) * a[inner[i] * size + j];
                ends[inner[i]] = end_of(x[inner[i]]);
            }
        }
        // The next sweep moves an entry that the solution leaves at the wrong end.
        most = 1.;
    }
}

// The weights of a part's shapes, a key at a time, since a key starts from the weights of the one before.
struct WeightSolver {
    WeightSolver(FacePart part, const FaceSolve &solve, std::span<float> weights)
        : Part{part}, Solve{solve}, Weights{weights}, Matrix{solve.Matrix.begin(), solve.Matrix.end()}, Once(part.Regions * part.Shapes), Twice(Once.size()), Linear(part.Shapes), Solution(part.Shapes) {
        // Solve for how far jawOpen exceeds mouthClose in place of jawOpen, which leaves only bounds on each entry.
        if (!part.Lips) return;
        for (size_t i = 0u; i < part.Shapes; ++i) Matrix[Close * part.Shapes + i] += Matrix[Open * part.Shapes + i];
        for (size_t i = 0u; i < part.Shapes; ++i) Matrix[i * part.Shapes + Close] += Matrix[i * part.Shapes + Open];
    }

    // `sums` has a value per key, region and shape, for the keys that follow those of the calls before. The first SilentKeys are skipped, as are those past the last of Weights.
    void Add(std::span<const float> sums) {
        const size_t shapes = Part.Shapes;
        for (size_t first = 0u; first < sums.size(); first += Once.size(), ++Key) {
            if (Key < SilentKeys || (Key - SilentKeys) * FaceShapes.size() >= Weights.size()) continue;
            const size_t key = Key - SilentKeys;
            for (size_t i = 0u; i < shapes; ++i) Linear[i] = double(Solve.Kept[0]) * Solution[i];
            for (size_t i = 0u; i < Once.size(); ++i) {
                const double rate = key == 0u ? 1. : double(Solve.Rates[i / shapes]);
                Once[i] += rate * (double(sums[first + i]) - Once[i]);
                Twice[i] += rate * (Once[i] - Twice[i]);
                Linear[i % shapes] += Twice[i];
            }
            if (Part.Lips) Linear[Close] += Linear[Open], Solution[Open] -= Solution[Close];
            Minimize(Matrix, Linear, Solution);
            if (Part.Lips) Solution[Open] = std::min(Solution[Open] + Solution[Close], 1.);
            for (size_t i = 0u; i < shapes; ++i) Weights[key * FaceShapes.size() + i] = float(Solution[i]) * Solve.Multipliers[i] + Solve.Offsets[i];
        }
    }

    FacePart Part;
    const FaceSolve &Solve;
    std::span<float> Weights; // FaceShapes.size() per key, from the part's first shape
    std::vector<double> Matrix, Once, Twice, Linear, Solution;
    size_t Key{0u};
};
} // namespace

bool WriteFace(std::span<const float> samples, const FaceStyle &style, const std::filesystem::path &file) {
    static constexpr std::array Names{"claire", "james", "mark"};
    constexpr int Emotions{10};
    const auto bytes = File::Read(FileOf("speech2face", std::format(".{}.face", Names.at(size_t(style.Identity))))).value_or({});
    const auto solves = SolvesOf({reinterpret_cast<const float *>(bytes.data()), bytes.size() / sizeof(float)});
    if (samples.empty() || solves.empty()) return false;
    const size_t keys = size_t(std::ceil(double(samples.size()) * double(FaceRate) / HearingRate)),
                 windows = (SilentKeys + keys + WindowKeys - 1u) / WindowKeys;
    std::vector<float> heard(WindowSamples);
    heard.append_range(samples);
    heard.resize(((windows + CallWindows - 1u) / CallWindows * CallWindows + 1u) * WindowStep);

    std::vector<float> weights(keys * FaceShapes.size());
    std::vector<WeightSolver> solvers;
    for (size_t part = 0u, shape = 0u; part < std::size(Parts); shape += Parts[part++].Shapes) solvers.emplace_back(Parts[part], solves[part], std::span{weights}.subspan(shape));
    const bool ran = Run([&] {
        const auto identity = mx::astype(mx::equal(mx::arange(int(Names.size())), mx::array(int(style.Identity))), mx::float32);
        const auto emotion = mx::astype(mx::equal(mx::arange(1, Emotions + 1), mx::array(int(style.Emotion))), mx::float32) * mx::array(style.EmotionStrength);
        const auto who = mx::expand_dims(identity, 0), felt = mx::broadcast_to(emotion, {WindowKeys, Emotions});
        auto state = mx::zeros({2, 2, 256});
        std::vector<float> rows;
        std::array<std::vector<float>, std::size(Parts)> sums;
        const auto solve = [&] {
            for (size_t part = 0u; part < sums.size(); ++part) solvers[part].Add(sums[part]);
        };
        for (size_t first = 0u; first < windows; first += CallWindows) {
            rows.clear();
            for (size_t window = first; window < first + CallWindows; ++window) rows.append_range(std::span{heard}.subspan(window * WindowStep, WindowSamples));
            const auto sounds = FunctionOf("speech2face.sound.mlx")({mx::array{rows.data(), {CallWindows, WindowSamples}}}).at(0);
            std::array<std::vector<mx::array>, std::size(Parts)> moved;
            for (size_t window = first; window < std::min(first + CallWindows, windows); ++window) {
                const auto motion = FunctionOf("speech2face.motion.mlx")({mx::take(sounds, int(window - first), 0), who, felt, state});
                state = motion.back();
                for (size_t part = 0u; part < moved.size(); ++part) moved[part].push_back(motion.at(part));
            }
            std::vector<mx::array> results{state};
            for (size_t part = 0u; part < sums.size(); ++part) {
                const auto features = mx::concatenate(moved[part], 0);
                const int count = features.shape(0);
                const auto inputs = mx::concatenate({features * mx::array(style.Strength), mx::full({count, 1}, style.Strength), mx::ones({count, 1})}, 1);
                const auto products = View(solves[part].Products, {int(solves[part].Products.size()) / (Features + 2), Features + 2});
                results.push_back(mx::matmul(inputs, mx::transpose(products), mx::Device::cpu));
            }
            mx::async_eval(results);
            // The CPU solves the keys of the call before while the GPU computes this one's.
            solve();
            for (size_t part = 0u; part < sums.size(); ++part) sums[part] = Values(results[part + 1u]);
        }
        solve();
        return true;
    });
    if (!ran) return false;
    return std::ranges::all_of(weights, [](float weight) { return std::isfinite(weight); }) && WriteRuns(file, std::array{std::as_bytes(std::span{weights})});
}
} // namespace ml
