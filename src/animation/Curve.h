#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

enum class ChannelDefault : uint8_t {
    Value,
    Missing,
    Blocked
};

namespace usd {
// Curves are immutable across history pages. Time and tangent widths are in seconds.
struct CurveData;
struct Curve {
    std::shared_ptr<const CurveData> Data;
    explicit operator bool() const { return bool(Data); }
    bool operator==(const Curve &) const;
};
struct Tangent {
    double Width{}, Slope{};
    int Algorithm{1};
};
struct Knot {
    double Time{}, Value{}, Left{};
    bool Jump{};
    int Interpolation{2};
    Tangent In, Out;
};
struct End {
    int Mode{1};
    double Slope{};
    std::optional<double> Boundary;
};
struct CurveSettings {
    int Type{};
    End Before, After;
    double Start{}, Stop{}, Offset{};
    int Pre{}, Post{};
};
bool EqualCurve(const Curve &, const Curve &);
inline bool Curve::operator==(const Curve &b) const { return Data == b.Data || (Data && b.Data && EqualCurve(*this, b)); }
bool SampleCurve(const Curve &, double seconds, double &value);
double CurveBound(const Curve &, double start, double end);
std::vector<double> CurveTimes(const Curve &, std::optional<double> loopEnd = {});
Knot GetKnot(const Curve &, double seconds);
CurveSettings Settings(const Curve &);
Curve ChangeSettings(const Curve &, const CurveSettings &);
Curve MakeCurve(const std::vector<Knot> &);
Curve ChangeKnot(const Curve &, std::optional<double> old_time, const Knot *);
Curve KeyCurve(const Curve &, double time, double value);
std::string EncodeCurve(const Curve &);
Curve DecodeCurve(const std::string &);
} // namespace usd
