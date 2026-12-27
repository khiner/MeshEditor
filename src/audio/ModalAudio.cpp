#include "ModalAudio.h"
#include "ModalModes.h"
#include "numeric/VectorMath.h"

#ifdef __APPLE__
#include <os/workgroup.h>
#endif

namespace {
// Skip and clear unforced objects below this gain-weighted energy.
constexpr float SilentEnergy{1e-12f};

void RemoveImpact(ModalBank &b, uint32_t i) {
    b.Impacts[i] = b.Impacts.back();
    b.Impacts.pop_back();
}

void ActivateImpact(const ModalAudio &m, ModalBank &b, const ModalEvent &e, bool recorded = false) {
    if (b.Impacts.size() >= m.MaxImpacts.load(std::memory_order_relaxed) || !b.HasShape(e.Object, e.ExPos)) return;
    const auto theta = 2 * std::numbers::pi_v<float> * e.PulseStep;
    b.Impacts.push_back({
        .Object = e.Object,
        .ExPos = e.ExPos,
        .SamplesLeft = uint32_t(std::ceil(1.f / e.PulseStep)),
        .Jx = e.Jx,
        .Jy = e.Jy,
        .Jz = e.Jz,
        .PhaseRe = 1.f,
        .RotRe = std::cos(theta),
        .RotIm = std::sin(theta),
        .Step = e.PulseStep,
        .AccelAmp = e.AccelAmp,
        .ClickB0 = e.ClickB0,
        .ClickA1 = e.ClickA1,
        .ClickA2 = e.ClickA2,
    });
    b.Ringing[e.Object] = 1;
    if (recorded) b.Recorded[e.Object] = 1;
}

void SilenceObject(ModalAudio &m, ModalBank &b, uint32_t o) {
    b.ClearBody(o);
    SurfaceSilenceObject(m, o);
}

void DrainEvents(ModalAudio &m, ModalBank &b) {
    auto read = m.EventRead.load(std::memory_order_relaxed);
    const auto write = m.EventWrite.load(std::memory_order_acquire);
    const auto discard = m.DiscardThrough.load(std::memory_order_acquire);
    if (discard - read <= write - read) read = discard;
    for (; read != write; ++read) {
        const auto &e = m.Events[read % ModalAudio::EventCapacity];
        if (e.Object >= b.Entities.size()) continue;
        switch (e.Kind) {
            case ModalEventKind::Impact:
                if (e.PulseStep > 0) ActivateImpact(m, b, e);
                break;
            case ModalEventKind::Silence:
                SilenceObject(m, b, e.Object);
                break;
        }
    }
    m.EventRead.store(read, std::memory_order_release);
}

// Vectorize across modes by keeping lane state local and computing excitation gains once outside the uncoupled sample loop.
void RenderObjectFast(ModalAudio &m, ModalRenderScratch &w, ModalBank &b, uint32_t o, std::span<const uint32_t> impacts, float *out, uint32_t frame_count, bool cull) {
    // Impacts restore the full tuned count without changing the shape stride.
    const auto k0 = b.ModeOffset[o], stride = b.ModeCount[o];
    const auto count = impacts.empty() ? b.LiveModeCount[o] : b.TunedModeCount[o];
    const auto shape0 = b.ShapeOffset[o];
    const auto out_gain = std::atomic_ref{b.OutGain[o]}.load(std::memory_order_relaxed);
    // Apply listener attenuation after one-meter audibility culling.
    const auto mix_gain = out_gain * std::atomic_ref{b.ListenerGain[o]}.load(std::memory_order_relaxed);
    w.Gains.resize(impacts.size() * Lanes);
    float energy = 0.f;
    uint32_t live = 0;
    for (uint32_t k = 0; k < count; k += Lanes) {
        const auto width = std::min(Lanes, count - k);
        float z_re[Lanes]{}, z_im[Lanes]{}, c_re[Lanes]{}, c_im[Lanes]{}, p_re[Lanes]{}, p_im[Lanes]{};
        for (uint32_t l = 0; l < width; ++l) {
            z_re[l] = b.StateRe[k0 + k + l];
            z_im[l] = b.StateIm[k0 + k + l];
            c_re[l] = b.CoeffRe[k0 + k + l];
            c_im[l] = b.CoeffIm[k0 + k + l];
            p_im[l] = b.OutPhaseIm[k0 + k + l];
            p_re[l] = b.OutPhaseRe[k0 + k + l];
        }
        for (size_t t = 0; t < impacts.size(); ++t) {
            auto *gain = &w.Gains[t * Lanes];
            ImpactGainRow(b, impacts[t], shape0, stride, k0, k, width, gain);
            std::ranges::fill(std::span{gain + width, gain + Lanes}, 0.f);
        }
        for (uint32_t s = 0; s < frame_count; ++s) {
            float excite[Lanes]{};
            for (size_t t = 0; t < impacts.size(); ++t) {
                const auto force = m.ForceScratch[size_t(impacts[t]) * frame_count + s];
                if (force == 0.f) continue;
                const auto *gain = &w.Gains[t * Lanes];
                for (uint32_t l = 0; l < Lanes; ++l) excite[l] += force * gain[l];
            }
            float acc = 0.f;
            for (uint32_t l = 0; l < Lanes; ++l) {
                const auto re = z_re[l] * c_re[l] - z_im[l] * c_im[l] + excite[l];
                z_im[l] = z_re[l] * c_im[l] + z_im[l] * c_re[l];
                z_re[l] = re;
                acc += p_im[l] * z_im[l] + p_re[l] * re;
            }
            out[s] += acc * mix_gain;
        }
        float chunk = 0.f;
        for (uint32_t l = 0; l < width; ++l) {
            b.StateRe[k0 + k + l] = z_re[l];
            b.StateIm[k0 + k + l] = z_im[l];
            chunk += z_re[l] * z_re[l] + z_im[l] * z_im[l];
        }
        energy += chunk;
        if (chunk * out_gain * out_gain >= SilentEnergy) live = k + width;
    }
    if (!cull || !impacts.empty()) {
        b.LiveModeCount[o] = count;
        return;
    }
    if (energy * out_gain * out_gain < SilentEnergy) {
        SilenceObject(m, b, o);
        return;
    }
    // A later strike reactivates the full prefix. Do not revive the state of a culled mode.
    if (live < count) {
        std::fill_n(b.StateRe.begin() + k0 + live, count - live, 0.f);
        std::fill_n(b.StateIm.begin() + k0 + live, count - live, 0.f);
    }
    b.LiveModeCount[o] = live;
}

void *RetainWorkgroup([[maybe_unused]] void *workgroup) {
#ifdef __APPLE__
    if (workgroup) return os_retain(static_cast<os_workgroup_t>(workgroup));
#endif
    return workgroup;
}

void ReleaseWorkgroup([[maybe_unused]] void *workgroup) {
#ifdef __APPLE__
    if (workgroup) os_release(static_cast<os_workgroup_t>(workgroup));
#endif
}

struct WorkgroupMembership {
    explicit WorkgroupMembership([[maybe_unused]] void *workgroup) {
#ifdef __APPLE__
        // Retain the scheduling-group reference beyond device lifetime.
        if (workgroup && os_workgroup_join(static_cast<os_workgroup_t>(workgroup), &Token) == 0) Workgroup = RetainWorkgroup(workgroup);
#endif
    }
    ~WorkgroupMembership() {
#ifdef __APPLE__
        if (Workgroup) {
            os_workgroup_leave(static_cast<os_workgroup_t>(Workgroup), &Token);
            ReleaseWorkgroup(Workgroup);
        }
#endif
    }
    WorkgroupMembership(const WorkgroupMembership &) = delete;
    WorkgroupMembership &operator=(const WorkgroupMembership &) = delete;

private:
    [[maybe_unused]] void *Workgroup{nullptr};
#ifdef __APPLE__
    os_workgroup_join_token_s Token{};
#endif
};
} // namespace

void ModalBank::ClearBody(uint32_t o) {
    const uint32_t k0 = ModeOffset[o], count = ModeCount[o];
    std::fill_n(StateRe.begin() + k0, count, 0.f);
    std::fill_n(StateIm.begin() + k0, count, 0.f);
    Ringing[o] = Recorded[o] = 0;
    LiveModeCount[o] = TunedModeCount[o];
    for (auto i = uint32_t(Impacts.size()); i-- > 0;) {
        if (Impacts[i].Object == o) RemoveImpact(*this, i);
    }
}

ModalRenderPool::~ModalRenderPool() {
    const std::scoped_lock lock{ResizeMutex};
    StopWorkers(0);
    ReleaseWorkgroup(Workgroup);
    Workgroup = nullptr;
}

void ModalRenderPool::StopWorkers(size_t keep) {
    if (Threads.size() <= keep) return;
    for (auto i = keep; i < Threads.size(); ++i) Threads[i].request_stop();
    // Advance the ticket to wake waiting workers with zero dispatch to prevent reuse of the previous context.
    Dispatch = 0;
    Ticket.fetch_add(1, std::memory_order_release);
    Ticket.notify_all();
    Threads.resize(keep);
}

void ModalRenderPool::ApplyLocked(uint32_t size, void *workgroup) {
    if (size == Active && workgroup == Workgroup) return;
    // Workers join a group only at startup.
    if (workgroup != Workgroup) {
        StopWorkers(0);
        // Retain the scheduling-group reference while workers may start.
        ReleaseWorkgroup(Workgroup);
        Workgroup = RetainWorkgroup(workgroup);
    } else if (size < Active) {
        StopWorkers(size - 1);
    }
    Active = size;

    // Initialize workers from the current ticket so pending work wakes newly scheduled threads.
    const auto start = Ticket.load(std::memory_order_acquire);
    for (auto i = uint32_t(Threads.size()) + 1; i < size; ++i) {
        Threads.emplace_back([this, i, start](const std::stop_token &stop) {
            const WorkgroupMembership membership{Workgroup};
            for (auto seen = start;;) {
                Ticket.wait(seen, std::memory_order_acquire);
                if (stop.stop_requested()) return;
                seen = Ticket.load(std::memory_order_acquire);
                if (i < Dispatch) {
                    Render(Context, i);
                    if (Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) Remaining.notify_all();
                }
            }
        });
    }
}

void ModalRenderPool::SetSize(uint32_t count) {
    const auto cores = std::max(1u, std::thread::hardware_concurrency());
    const std::scoped_lock lock{ResizeMutex};
    ApplyLocked(std::clamp(count, 1u, cores), Workgroup);
}

void ModalRenderPool::SetWorkgroup(void *workgroup) {
    const std::scoped_lock lock{ResizeMutex};
    ApplyLocked(Active, workgroup);
}

ModalRenderPool::Session::Session(ModalRenderPool &pool)
    : Pool(pool), Owns(pool.ResizeMutex.try_lock()), W(Owns ? pool.Active : 1) {}

ModalRenderPool::Session::~Session() {
    if (Owns) Pool.ResizeMutex.unlock();
}

void ModalRenderPool::Session::Run(void (*render)(void *, uint32_t), void *context) {
    if (W <= 1) {
        render(context, 0);
        return;
    }
    Pool.Render = render;
    Pool.Context = context;
    Pool.Dispatch = W;
    Pool.Remaining.store(W - 1, std::memory_order_relaxed);
    Pool.Ticket.fetch_add(1, std::memory_order_release);
    Pool.Ticket.notify_all();
    render(context, 0);
    // Spin briefly before yielding because workers finish within the block.
    for (uint32_t spin = 0; const auto left = Pool.Remaining.load(std::memory_order_acquire); ++spin) {
        if (spin >= 1024) Pool.Remaining.wait(left, std::memory_order_acquire);
    }
}

ModalAudio::ModalAudio() : Surface{MakeSurfaceAudioState()} {}

void InstallModalBank(ModalAudio &m, ModalBank &next) {
    next.Impacts.reserve(4096);
    m.DiscardThrough.store(m.EventWrite.load(std::memory_order_relaxed), std::memory_order_release);
    m.Install(std::make_unique<ModalBank>(std::move(next)));
    m.ActiveVoices.store(0, std::memory_order_relaxed);
    SurfaceInstallBank(m);
}

void Reset(ModalAudio &m, state::Registry &) {
    ModalBank empty;
    InstallModalBank(m, empty);
}

uint32_t ModalBank::AddBody(state::Entity e, uint32_t count, uint32_t tuned, float gain) {
    const auto slot = uint32_t(Entities.size());
    Entities.push_back(e);
    ModeOffset.push_back(uint32_t(CoeffRe.size()));
    ModeCount.push_back(count);
    TunedModeCount.push_back(tuned);
    LiveModeCount.push_back(tuned);
    ShapeOffset.push_back(uint32_t(ShapeX.size()));
    Ringing.push_back(0);
    Recorded.push_back(0);
    OutGain.push_back(gain);
    ListenerGain.push_back(1.f);
    StateRe.resize(StateRe.size() + count);
    StateIm.resize(StateIm.size() + count);
    return slot;
}

uint32_t AddModalObject(ModalBank &b, state::Entity e, const ModalModes &modes) {
    const auto count = uint32_t(modes.Freqs.size());
    const auto slot = b.AddBody(e, count, count, 0.f);
    b.RigidVel.emplace_back(0.f);
    b.EnclosedVolume.push_back(0.0);
    for (auto *col : {&b.RigidInvMass, &b.RadiatorB0, &b.AirB0, &b.AirB1, &b.AirB2, &b.RecoilA1, &b.RecoilA2, &b.RadiatorZ1, &b.RadiatorZ2, &b.AirZ1, &b.AirZ2}) col->push_back(0.f);
    b.DeflectionScale.push_back(1.f);
    b.RetunedWorldScale.push_back(1.f);
    for (auto *col : {&b.CoeffRe, &b.CoeffIm, &b.RadiationGain, &b.DeflectionGain, &b.QuadCompliance, &b.QuadDriveScale}) col->resize(col->size() + count, 0.f);
    b.OutPhaseIm.resize(b.OutPhaseIm.size() + count, 1.f);
    b.OutPhaseRe.resize(b.OutPhaseRe.size() + count, 0.f);
    for (const auto &row : modes.Shapes) {
        for (const auto &shape : row) {
            b.ShapeX.push_back(shape.x);
            b.ShapeY.push_back(shape.y);
            b.ShapeZ.push_back(shape.z);
        }
    }
    // Centroid quadrature of the squared normal mode shape gives winding-independent radiation strength.
    // Models without a sample surface remain silent.
    const auto area_offset = b.RadiationGain.size() - count;
    float total_area = 0.f;
    b.RadiationArea.resize(area_offset + count, 0.f);
    for (size_t t = 0; t + 2 < modes.Indices.size(); t += 3) {
        const auto i = modes.Indices[t], j = modes.Indices[t + 1], l = modes.Indices[t + 2];
        const vec3 cr = Cross(modes.Positions[j] - modes.Positions[i], modes.Positions[l] - modes.Positions[i]);
        const float doubled = Length(cr);
        if (doubled <= 0.f) continue;
        const vec3 n = cr / doubled;
        const float area = doubled / 2;
        total_area += area;
        for (uint32_t k = 0; k < count; ++k) {
            const vec3 shape = (modes.Shapes[i][k] + modes.Shapes[j][k] + modes.Shapes[l][k]) / 3.f;
            const float normal = Dot(shape, n);
            b.RadiationArea[area_offset + k] += area * normal * normal;
        }
    }
    b.RadiantRadius.push_back(std::sqrt(total_area / (4 * std::numbers::pi_v<float>)));
    return slot;
}

void TuneModalObject(ModalBank &b, uint32_t object, std::span<const float> freqs, std::span<const float> t60s, float radius_scale) {
    const auto k0 = b.ModeOffset[object];
    const auto count = std::min(b.ModeCount[object], uint32_t(std::min(freqs.size(), t60s.size())));
    const float sr = b.SampleRate;
    const float radius = b.RadiantRadius[object] * radius_scale;
    // Scale both deflection factors because bank shapes retain their baked size.
    b.DeflectionScale[object] = 1.f / (radius_scale * radius_scale * radius_scale);
    for (uint32_t k = 0; k < count; ++k) {
        const float freq = freqs[k], t60 = t60s[k];
        if (!std::isfinite(freq) || !std::isfinite(t60) || freq <= 0.f || freq >= sr / 2 - 1 || t60 <= 0.f) {
            b.CoeffRe[k0 + k] = 0.f;
            b.CoeffIm[k0 + k] = 0.f;
            b.RadiationGain[k0 + k] = 0.f;
            b.DeflectionGain[k0 + k] = 0.f;
            b.OutPhaseIm[k0 + k] = 1.f;
            b.OutPhaseRe[k0 + k] = 0.f;
            b.QuadCompliance[k0 + k] = 0.f;
            b.QuadDriveScale[k0 + k] = 0.f;
            continue;
        }
        const auto omega = 2 * std::numbers::pi_v<float> * freq / sr;
        const float omega_si = 2 * std::numbers::pi_v<float> * freq;
        const float ka = omega_si * radius / SpeedOfSound;
        const float sigma = ka * ka / (1 + ka * ka);
        const float area = b.RadiationArea[k0 + k] / radius_scale;
        const float radiation_rate = AirDensity * SpeedOfSound * sigma * area * 0.5f;
        const auto decay = std::exp(-(Ln1000 / t60 + radiation_rate) / sr);
        b.CoeffRe[k0 + k] = decay * std::cos(omega);
        b.CoeffIm[k0 + k] = decay * std::sin(omega);
        const float gain = AirDensity * SpeedOfSound * std::sqrt(sigma * b.RadiationArea[k0 + k] / (4 * std::numbers::pi_v<float>)) / ListenerDistance;
        b.RadiationGain[k0 + k] = gain;
        // The golden-ratio sequence spreads the phases evenly and deterministically over the circle.
        const float spread = sigma * std::numbers::pi_v<float> * (2.f * std::fmod(0.6180339887f * float(k + 1), 1.0f) - 1.f);
        b.OutPhaseIm[k0 + k] = std::cos(spread);
        b.OutPhaseRe[k0 + k] = std::sin(spread);
        b.DeflectionGain[k0 + k] = gain > 0.f ? 1.f / (gain * omega_si) : 0.f;
        const float dt = 1.f / sr;
        const float central = dt * (1 + decay * decay + 2 * decay * std::cos(omega)) / 4;
        b.QuadCompliance[k0 + k] = central;
        b.QuadDriveScale[k0 + k] = central * omega_si / (decay * std::sin(omega));
    }
    // Publish the length after coefficient initialization and trim only trailing muted modes.
    uint32_t live = b.ModeCount[object];
    while (live > 0 && b.CoeffRe[k0 + live - 1] == 0.f && b.CoeffIm[k0 + live - 1] == 0.f) --live;
    b.TunedModeCount[object] = live;
    // Retuning changes decay and invalidates the audible prefix.
    b.LiveModeCount[object] = live;
}

bool SetModalObjectShapes(ModalBank &b, uint32_t object, const ModalModes &modes) {
    const auto begin = b.ShapeOffset[object];
    const auto end = object + 1 < b.ShapeOffset.size() ? b.ShapeOffset[object + 1] : uint32_t(b.ShapeX.size());
    const auto count = uint32_t(modes.Freqs.size());
    if (b.ModeCount[object] != count || end - begin != count * modes.Shapes.size()) return false;
    auto i = begin;
    for (const auto &row : modes.Shapes) {
        for (const auto &shape : row) {
            b.ShapeX[i] = shape.x;
            b.ShapeY[i] = shape.y;
            b.ShapeZ[i] = shape.z;
            ++i;
        }
    }
    return true;
}

std::optional<uint32_t> FindModalObject(const ModalBank &b, state::Entity e) {
    const auto it = std::ranges::find(b.Entities, e);
    return it != b.Entities.end() ? std::optional{uint32_t(std::ranges::distance(b.Entities.begin(), it))} : std::nullopt;
}

void EnqueueModalEvent(ModalAudio &m, const ModalEvent &e) {
    const auto write = m.EventWrite.load(std::memory_order_relaxed);
    if (write - m.EventRead.load(std::memory_order_acquire) >= ModalAudio::EventCapacity) {
        ++m.EventsDropped;
        return;
    }
    m.Events[write % ModalAudio::EventCapacity] = e;
    m.EventWrite.store(write + 1, std::memory_order_release);
}

namespace {
// Assign the most expensive objects first to the least loaded renderer.
void DealObjects(ModalAudio &m, const ModalBank &b, uint32_t count) {
    m.Renderers.resize(count);
    for (auto &renderer : m.Renderers) renderer.Objects.clear();

    // Weight sustained-contact objects twice because their coupled kernel processes every mode per sample.
    auto &order = m.RenderOrderScratch;
    order.clear();
    for (uint32_t o = 0; o < uint32_t(b.Entities.size()); ++o) {
        if (!b.Ringing[o]) continue;
        const uint64_t voices = SurfaceVoiceCount(m, o);
        const bool excited = voices > 0 || std::ranges::contains(b.Impacts, o, &ModalBank::ActiveImpact::Object);
        order.emplace_back(uint64_t(excited ? b.TunedModeCount[o] : b.LiveModeCount[o]) * (1 + voices), o);
    }
    if (count == 1) {
        for (const auto &[cost, o] : order) m.Renderers.front().Objects.push_back(o);
        return;
    }
    // Break equal-cost ties by object index for deterministic assignment.
    std::ranges::sort(order, [](const auto &a, const auto &c) { return a.first != c.first ? a.first > c.first : a.second < c.second; });
    auto &load = m.RenderLoadScratch;
    load.assign(count, 0);
    for (const auto &[cost, o] : order) {
        const auto least = uint32_t(std::ranges::distance(load.begin(), std::ranges::min_element(load)));
        load[least] += cost;
        m.Renderers[least].Objects.push_back(o);
    }
    for (auto &renderer : m.Renderers) std::ranges::sort(renderer.Objects);
}

struct RenderJob {
    ModalAudio &Audio;
    ModalBank &Bank;
    uint32_t FrameCount;
    bool Cull;
};

void RenderObjects(ModalAudio &m, ModalRenderScratch &w, ModalBank &b, uint32_t frame_count, bool cull) {
    const auto impact_count = uint32_t(b.Impacts.size());
    for (const auto o : w.Objects) {
        w.Impacts.clear();
        for (uint32_t i = 0; i < impact_count; ++i) {
            if (b.Impacts[i].Object == o) w.Impacts.push_back(i);
        }
        if (!SurfaceRenderObject(m, w, b, o, w.Impacts, w.Out.data(), frame_count)) {
            RenderObjectFast(m, w, b, o, w.Impacts, w.Out.data(), frame_count, cull);
        }
    }
}
void RenderBlock(ModalAudio &m, float *out, uint32_t frame_count, std::span<const ScheduledImpact> attacks, bool cull, std::span<const uint32_t> slots = {}) {
    if (frame_count == 0) return;

    const auto render_start = std::chrono::steady_clock::now();
    // Mark the generation before loading the bank to defer reclamation through this callback.
    const SeqPublished<ModalBank>::Reader reading{m};
    ModalBank &b = *reading.Value;
    // A newly published bank invalidates queued events that targeted the old slot layout.
    DrainEvents(m, b);
    for (const auto &attack : attacks) {
        auto e = attack.Event;
        if (!slots.empty()) {
            if (e.Object >= slots.size()) continue;
            e.Object = slots[e.Object];
        }
        if (e.Object >= b.Entities.size() || b.Entities[e.Object] != attack.Entity || !(e.PulseStep > 0)) continue;
        ActivateImpact(m, b, e, true);
    }
    SurfaceAdoptVoices(m, b, frame_count);
    const auto click_gain = m.ClickGain.load(std::memory_order_relaxed);

    const auto impact_count = uint32_t(b.Impacts.size());
    m.ForceScratch.resize(size_t(impact_count) * frame_count);
    for (uint32_t i = 0; i < impact_count; ++i) {
        auto &im = b.Impacts[i];
        float phase_re = im.PhaseRe, phase_im = im.PhaseIm;
        const auto rot_re = im.RotRe, rot_im = im.RotIm;
        const auto step = im.Step;
        auto ramp = im.Ramp, delivered = im.Delivered;
        const auto amp = im.AccelAmp;
        const auto b0 = im.ClickB0, a1 = im.ClickA1, a2 = im.ClickA2;
        const auto impact_click_gain = click_gain * std::atomic_ref{b.ListenerGain[im.Object]}.load(std::memory_order_relaxed);
        auto z1 = im.ClickZ1, z2 = im.ClickZ2;
        auto left = im.SamplesLeft;
        auto *force = &m.ForceScratch[size_t(i) * frame_count];
        for (uint32_t s = 0; s < frame_count; ++s) {
            float cur{0.f};
            if (left > 0) {
                const float re = phase_re * rot_re - phase_im * rot_im;
                phase_im = phase_re * rot_im + phase_im * rot_re;
                phase_re = re;
                ramp += step;
                // The curve's running integral is the elapsed fraction less sin(phase) / 2 pi, and the last sample completes it.
                const float through = left == 1 ? 1.f : ramp - phase_im * (0.5f * std::numbers::inv_pi_v<float>);
                cur = through - delivered;
                delivered = through;
                --left;
            }
            force[s] = cur;
            const float u = amp * cur;
            const float y = b0 * u + z1;
            z1 = -a1 * y + z2;
            z2 = -b0 * u - a2 * y;
            out[s] += y * impact_click_gain;
        }
        im.PhaseRe = phase_re;
        im.PhaseIm = phase_im;
        im.SamplesLeft = left;
        im.Ramp = ramp;
        im.Delivered = delivered;
        im.ClickZ1 = z1;
        im.ClickZ2 = z2;
    }

    ModalRenderPool::Session session{m.RenderPool};
    DealObjects(m, b, session.Width());
    for (auto &renderer : m.Renderers) renderer.Out.assign(frame_count, 0.f);
    RenderJob job{m, b, frame_count, cull};
    session.Run(
        [](void *context, uint32_t i) {
            auto &j = *static_cast<RenderJob *>(context);
            RenderObjects(j.Audio, j.Audio.Renderers[i], j.Bank, j.FrameCount, j.Cull);
        },
        &job
    );
    // Sum in renderer order for deterministic mixing.
    for (const auto &renderer : m.Renderers) {
        for (uint32_t s = 0; s < frame_count; ++s) out[s] += renderer.Out[s];
    }

    if (cull)
        for (auto i = uint32_t(b.Impacts.size()); i-- > 0;) {
            // Preserve each impact through the click filter's decay to avoid a discontinuity.
            const auto &im = b.Impacts[i];
            if (im.SamplesLeft == 0 && std::abs(im.ClickZ1) + std::abs(im.ClickZ2) < 1e-12f) RemoveImpact(b, i);
        }
    // Recover mechanical energy from pressure via radiation gain to detect unintended excitation between strikes.
    double energy = 0;
    for (size_t o = 0; o < b.Entities.size(); ++o) {
        if (!b.Ringing[o]) continue;
        const auto k0 = b.ModeOffset[o], count = b.TunedModeCount[o];
        for (uint32_t k = 0; k < count; ++k) {
            const auto g = b.RadiationGain[k0 + k];
            if (g > 0) energy += 0.5 * (double(b.StateRe[k0 + k]) * b.StateRe[k0 + k] + double(b.StateIm[k0 + k]) * b.StateIm[k0 + k]) / (double(g) * g);
        }
    }
    m.ModalEnergy.store(energy, std::memory_order_relaxed);
    if (const double seen = m.PeakModalEnergy.load(std::memory_order_relaxed); energy > seen) {
        m.PeakModalEnergy.store(energy, std::memory_order_relaxed);
    }
    m.ActiveVoices.store(SurfaceActiveVoices(m), std::memory_order_relaxed);
    m.ActiveImpacts.store(uint32_t(b.Impacts.size()), std::memory_order_relaxed);

    const float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - render_start).count();
    const float share = b.SampleRate > 0 ? seconds * b.SampleRate / float(frame_count) : 0.f;
    m.RenderSeconds.store(seconds, std::memory_order_relaxed);
    m.RenderShare.store(share, std::memory_order_relaxed);
    if (const float seen = m.PeakRenderShare.load(std::memory_order_relaxed); share > seen) {
        m.PeakRenderShare.store(share, std::memory_order_relaxed);
    }
}
} // namespace

void RenderModal(ModalAudio &m, float *out, uint32_t count) {
    RenderBlock(m, out, count, {}, true);
}

void RenderPerformance(ModalAudio &m, float *out, uint32_t count, int64_t start, std::span<const ScheduledImpact> attacks, std::span<const uint32_t> slots) {
    // Cull at fixed scene samples so a seek, an impact or a shorter device buffer cannot change which modes ring.
    constexpr int64_t period = 512;
    const auto stop = start + count;
    auto it = std::ranges::lower_bound(attacks, start, {}, &ScheduledImpact::Frame);
    while (start < stop) {
        const auto first = it;
        while (it != attacks.end() && it->Frame == start) ++it;
        const auto boundary = start + period - (start & (period - 1));
        auto next = std::min(stop, boundary);
        if (it != attacks.end()) next = std::min(next, it->Frame);
        RenderBlock(m, out, uint32_t(next - start), {first, it}, next == boundary, slots);
        out += next - start;
        start = next;
    }
}
