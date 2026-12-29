#include "ml/CameraTurns.h"

#include "Parallel.h"
#include "metal/Upscale.h"
#include "numeric/MatrixMath.h"

#include <array>
#include <cmath>
#include <random>
#include <ranges>

namespace ml {
using numeric::mat3, numeric::quat, numeric::vec2, numeric::vec3;
namespace {
constexpr int Levels{4}, WindowSide{15}, CornerCell{16};

// The products of a gradient's slopes across and down: across twice, both, and down twice
vec3 ProductsOf(float across, float down) { return {across * across, across * down, down * down}; }
// The least of the two eigenvalues of summed products
float Least(vec3 sum) { return .5f * (sum.x + sum.z - std::hypot(sum.x - sum.z, 2.f * sum.y)); }

// The strongest corner of each cell, as in Shi and Tomasi, "Good Features to Track"
std::vector<vec2> CornersOf(const GrayImage &image, const std::function<bool(vec2)> &hides) {
    const int width = int(image.Extent.Width), columns = width / CornerCell - 2, rows = int(image.Extent.Height) / CornerCell - 2;
    if (columns < 1 || rows < 1) return {};
    std::vector<vec3> found(size_t(columns) * size_t(rows)); // A position and its strength
    ParallelEach(found.size(), [&](size_t cell) {
        const int left = (int(cell) % columns + 1) * CornerCell, top = (int(cell) / columns + 1) * CornerCell;
        for (int y = top; y < top + CornerCell; ++y) {
            for (int x = left; x < left + CornerCell; ++x) {
                vec3 sum{};
                for (int j = y - 1; j <= y + 1; ++j) {
                    for (int i = x - 1; i <= x + 1; ++i) {
                        const auto *at = image.Values.data() + j * width + i;
                        sum += ProductsOf(at[1] - at[-1], at[width] - at[-width]);
                    }
                }
                if (const float strength = Least(sum); strength > found[cell].z) found[cell] = {x, y, strength};
            }
        }
    });
    // Above a picture's noise
    constexpr float Weakest{1e-3f};
    std::vector<vec2> corners;
    for (const auto &corner : found) {
        if (corner.z > Weakest && !hides(vec2{corner} * float(image.Scale))) corners.push_back(corner);
    }
    return corners;
}

// Where the image around `from` in the first pyramid is in the second, as in Lucas and Kanade's method, from the smallest level to the largest
std::optional<vec2> Followed(std::span<const GrayImage> first, std::span<const GrayImage> second, vec2 from) {
    const auto near = [](vec2 center, int texel) { return center + vec2{texel % WindowSide, texel / WindowSide} - float(WindowSide / 2); };
    const auto within = [](const GrayImage &image, vec2 center) {
        constexpr float Margin{WindowSide / 2 + 2};
        return center.x >= Margin && center.y >= Margin && center.x < float(image.Extent.Width) - Margin && center.y < float(image.Extent.Height) - Margin;
    };
    vec2 moved{};
    for (int level = Levels; level-- > 0;) {
        const auto &a = first[size_t(level)], &b = second[size_t(level)];
        // A level's texel covers the middle of four of the level below.
        const vec2 at = (from + .5f) / float(1 << level) - .5f;
        moved *= 2.f;
        // A corner near the edge starts at a larger level.
        if (!within(a, at)) {
            if (level == 0) return {};
            continue;
        }
        std::array<vec3, size_t(WindowSide * WindowSide)> window; // The value, and its slopes across and down
        vec3 sum{};
        for (size_t k = 0u; k < window.size(); ++k) {
            const auto [x, y] = near(at, int(k));
            const float across = (a.At(x + 1.f, y) - a.At(x - 1.f, y)) * .5f, down = (a.At(x, y + 1.f) - a.At(x, y - 1.f)) * .5f;
            window[k] = {a.At(x, y), across, down};
            sum += ProductsOf(across, down);
        }
        if (!(Least(sum) > 1e-4f)) return {};
        for (int step = 0; step < 20; ++step) {
            const vec2 to = at + moved;
            if (!within(b, to)) return {};
            vec2 slope{};
            for (size_t k = 0u; k < window.size(); ++k) {
                const auto [value, across, down] = window[k];
                const auto [x, y] = near(to, int(k));
                slope += vec2{across, down} * (value - b.At(x, y));
            }
            const vec2 more = vec2{sum.z * slope.x - sum.y * slope.y, sum.x * slope.y - sum.y * slope.x} / (sum.x * sum.z - sum.y * sum.y);
            moved += more;
            if (Dot(more, more) < 1e-4f) break;
        }
    }
    return from + moved;
}

// Directions from the camera, in a frame and in the next
struct Move {
    vec3 From, To;
};

// The least squares rotation of the moves. It is not finite for moves that leave it open.
quat RotationOf(std::span<const Move> moves) {
    quat turn{};
    for (int step = 0; step < 3; ++step) {
        mat3 squares;
        vec3 about{};
        for (const auto &[from, to] : moves) {
            const vec3 at = turn * from;
            squares = squares + (numeric::I3 - mat3{at * at.x, at * at.y, at * at.z});
            about += Cross(at, to);
        }
        turn = Normalize(quat{1.f, Inverse(squares) * about * .5f} * turn);
    }
    return turn;
}

// The rotation that the most moves fit within `limit`, fitted to all of those
std::optional<quat> CommonRotation(std::span<const Move> moves, float limit) {
    constexpr size_t Fewest{12};
    const auto fits = [&](quat turn) {
        return moves | std::views::filter([&](const Move &move) { return Distance(turn * move.From, move.To) < limit; }) | std::ranges::to<std::vector>();
    };
    std::minstd_rand random;
    std::vector<Move> best;
    // Stop once a pair without an outlier has been drawn with a probability of 0.999.
    double needed = moves.size() < Fewest ? 0. : 500.;
    for (double drawn = 0.; drawn < needed; ++drawn) {
        const std::array pair{moves[random() % moves.size()], moves[random() % moves.size()]};
        if (auto fitting = fits(RotationOf(pair)); fitting.size() > best.size()) {
            best = std::move(fitting);
            const double share = double(best.size()) / double(moves.size());
            needed = std::min(needed, std::log(1e-3) / std::log(1. - share * share));
        }
    }
    if (best.size() >= Fewest) best = fits(RotationOf(best));
    const quat turn = RotationOf(best);
    return best.size() >= Fewest && std::isfinite(turn.w) ? std::optional{turn} : std::nullopt;
}

// About 640 texels along the longer side
GrayImage GrayOf(const DecodedImage &picture) {
    const auto scale = std::max(1u, uint32_t(std::lround(double(std::max(picture.Width, picture.Height)) / 640.)));
    GrayImage image{{picture.Width / scale, picture.Height / scale}, {}, int(scale)};
    image.Values.resize(size_t(image.Extent.Width) * image.Extent.Height);
    const auto *pixels = reinterpret_cast<const uint8_t *>(picture.Pixels.data());
    ParallelEach(image.Values.size(), [&](size_t at) {
        const auto *first = pixels + (at / image.Extent.Width * picture.Width + at % image.Extent.Width) * scale * 4u;
        uint32_t sum = 0u;
        for (uint32_t i = 0u; i < scale * scale; ++i) {
            const auto *texel = first + (size_t(i / scale) * picture.Width + i % scale) * 4u;
            sum += 77u * texel[0] + 150u * texel[1] + 29u * texel[2];
        }
        image.Values[at] = float(sum) / float(65280u * scale * scale);
    });
    return image;
}
} // namespace

float GrayImage::At(float x, float y) const {
    return mtl::Bilinear(x, y, [&](int column, int row) { return Values[size_t(row) * Extent.Width + size_t(column)]; });
}

void CameraTurns::Add(const DecodedImage &picture, const std::function<bool(vec2)> &hides) {
    std::vector pyramid{GrayOf(picture)};
    while (pyramid.size() < size_t(Levels)) {
        const auto &[extent, values, _] = pyramid.back();
        const mtl::Extent2D half{extent.Width / 2u, extent.Height / 2u};
        pyramid.push_back({half, mtl::Resampled(values, extent, half)});
    }
    const auto &full = pyramid[0];
    if (!Pyramid.empty()) {
        std::vector<std::optional<vec2>> followed(Corners.size());
        ParallelEach(Corners.size(), [&](size_t i) { followed[i] = Followed(Pyramid, pyramid, Corners[i]); });
        const float focal = Focal / float(full.Scale);
        const auto placed = [&](vec2 at) { return Normalize(vec3{at + .5f - vec2{full.Extent.Width, full.Extent.Height} * .5f, focal}); };
        std::vector<Move> moves;
        for (size_t i = 0u; i < Corners.size(); ++i) {
            if (followed[i]) moves.push_back({placed(Corners[i]), placed(*followed[i])});
        }
        Measured.push_back(CommonRotation(moves, 1.f / focal));
    }
    Corners = CornersOf(full, hides);
    Pyramid = std::move(pyramid);
}

std::vector<quat> CameraTurns::Turns() const {
    auto measured = Measured;
    measured.emplace_back();
    return Filled(measured);
}
} // namespace ml
