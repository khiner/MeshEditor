#pragma once

#include "SurfaceContact.h"
#include "audio/AudioSchema.h"
#include "audio/SeqPublished.h"
#include "numeric/vec3.h"

#include <atomic>
#include <mutex>
#include <numbers>
#include <thread>
#include <vector>

using numeric::vec3;

struct ModalModes;

enum class ModalEventKind : uint32_t {
    Impact, // Start a raised-cosine contact-force pulse on an object.
    Silence, // Clear object state and active pulses.
};

struct ModalEvent {
    ModalEventKind Kind{ModalEventKind::Impact};
    uint32_t Object{0}; // Object slot in the bank
    uint32_t ExPos{0}; // Excitation position index
    float Jx{0}, Jy{0}, Jz{0}; // Node-local impulse vector
    float PulseStep{0}; // One over the contact time in samples
    float AccelAmp{0}; // Scales the unit-sum pulse to the click filter's input force, N
    float ClickB0{0}, ClickA1{0}, ClickA2{0}; // See ActiveImpact::ClickB0
};

// Calibrate each object's on-axis far-field pressure in Pa at ListenerDistance.
constexpr float AirDensity{1.204f}; // kg/m^3
constexpr float SpeedOfSound{343.f}; // m/s
constexpr float ListenerDistance{1.f}; // m

// Amplitude decay rate = ln(1000) / T60.
constexpr float Ln1000 = 3 * std::numbers::ln10_v<float>;

// Both filters use s² + B wc s + B wc² with B = 2 for air alone or 2 + md/m including body inertia.
struct RecoilPoles {
    double A0{0}; // Common bilinear normalization factor
    float A1{0}, A2{0};
};
inline RecoilPoles RecoilDenominator(double wc, double kk, double beta) {
    const double a0 = kk * kk + beta * wc * kk + beta * wc * wc;
    return {
        .A0 = a0,
        .A1 = float((2 * beta * wc * wc - 2 * kk * kk) / a0),
        .A2 = float((kk * kk - beta * wc * kk + beta * wc * wc) / a0),
    };
}

struct RecoilFilter {
    float RadB0{0}, AirB0{0}, AirB1{0}, AirB2{0}, A1{0}, A2{0};
};
inline RecoilFilter RecoilObjectFilter(double radius, double volume, double sample_rate) {
    if (radius <= 0 || volume <= 0) return {};
    const double wc = SpeedOfSound / radius;
    const double kk = 2 * sample_rate;
    const auto poles = RecoilDenominator(wc, kk, 2);
    const double gp = AirDensity * SpeedOfSound * radius / ListenerDistance;
    // The air load's numerator md*wc*(s^2 + wc*s): added mass md/2 below the corner, resistance rho0*c0*A/3 above.
    const double n2 = AirDensity * volume * wc, n1 = n2 * wc;
    return {
        .RadB0 = float(gp * kk * kk / poles.A0),
        .AirB0 = float((n2 * kk * kk + n1 * kk) / poles.A0),
        .AirB1 = float(-2 * n2 * kk * kk / poles.A0),
        .AirB2 = float((n2 * kk * kk - n1 * kk) / poles.A0),
        .A1 = poles.A1,
        .A2 = poles.A2,
    };
}
struct ClickFilter {
    float B0{0}, A1{0}, A2{0};
};
inline ClickFilter RecoilClickFilter(double radius, double volume, double mass, double sample_rate) {
    if (radius <= 0 || mass <= 0) return {};
    const double wc = SpeedOfSound / radius;
    const double kk = 2 * sample_rate;
    const auto poles = RecoilDenominator(wc, kk, 2 + AirDensity * volume / mass);
    const double g = AirDensity * SpeedOfSound * radius / (ListenerDistance * mass);
    return {.B0 = float(g * kk / poles.A0), .A1 = poles.A1, .A2 = poles.A2};
}

// A seek retains only the resonator state and unfinished pulses of the recorded bodies.
struct ModalState {
    // Object o uses modes [ModeOffset[o], ModeOffset[o] + ModeCount[o]).
    std::vector<uint32_t> ModeOffset, ModeCount;
    std::vector<float> StateRe, StateIm;
    std::vector<uint32_t> LiveModeCount; // Modes still audible, a prefix of the tuned set
    std::vector<uint8_t> Ringing; // Nonzero while the object's sound remains audible.

    // Integrate the raised cosine over each sample interval to preserve unit impulse even for sub-sample contacts.
    struct ActiveImpact {
        uint32_t Object, ExPos, SamplesLeft;
        float Jx, Jy, Jz;
        float PhaseRe, PhaseIm;
        float RotRe, RotIm;
        float Step; // One over the contact time in samples
        float Ramp, Delivered; // Elapsed fraction of the contact time and the share of the impulse delivered so far
        float AccelAmp;
        // RecoilClickFilter includes body inertia and uses b1 = 0 and b2 = -b0 for a pure s numerator.
        float ClickB0, ClickA1, ClickA2, ClickZ1, ClickZ2;
    };
    std::vector<ActiveImpact> Impacts;
};

// Each complex one-pole resonator updates z ← z*c + excitation and outputs Im(z).
struct ModalBank : ModalState {
    std::vector<float> CoeffRe, CoeffIm; // c = decay * exp(i*2*pi*freq/SR) or zero for muted modes.
    // Pressure in Pa at ListenerDistance per unit mass-normalized modal velocity, zero for muted modes.
    std::vector<float> RadiationGain;
    // Surface integral of squared normal shape in m²/kg at baked size, zero without a sample surface.
    std::vector<float> RadiationArea;
    // Divide by radiation gain and angular frequency to recover modal displacement.
    std::vector<float> DeflectionGain;
    std::vector<float> OutPhaseIm, OutPhaseRe;
    // Convert impulse-invariant drive to central differences for the quadratized solve (van Walstijn et al., 2024, Eqs 28–33).
    // Full-step displacement coefficient = dt*(1 + rho² + 2*rho*cos(theta))/4.
    std::vector<float> QuadCompliance, QuadDriveScale;
    // Mass-normalized shape index for object o, point p and mode k = ShapeOffset[o] + p*ModeCount[o] + k.
    std::vector<float> ShapeX, ShapeY, ShapeZ;

    std::vector<state::Entity> Entities;
    std::vector<uint32_t> ShapeOffset;
    // Muting trailing modes preserves the ModeCount stride.
    std::vector<uint32_t> TunedModeCount;
    std::vector<float> OutGain;
    // Attenuate all three outputs by ListenerDistance/max(camera distance, ListenerDistance).
    std::vector<float> ListenerGain;
    std::optional<vec3> GainListener; // Main-thread position used for ListenerGain.
    std::vector<float> RadiantRadius; // Equal-area disc radius in meters at baked size.
    std::vector<float> RetunedWorldScale; // Mean world scale at last tuning, main thread only.
    std::vector<double> EnclosedVolume; // World volume in m³ at last tuning or zero for an open surface, main thread only.
    std::vector<float> DeflectionScale;
    std::vector<uint8_t> Recorded; // This body has a tail from the current timeline traversal.
    // Resolve contact oscillation sqrt(K/m) above the physics update bandwidth.
    // Sum stiffnesses at shared velocity to keep the rate independent of load distribution.
    std::vector<float> RigidInvMass; // kg^-1, zero for an object the contact cannot move
    std::vector<vec3> RigidVel; // m/s, fluctuation only, in the object's own frame
    // Constant-volume recoil radiates as a compact dipole with zero coefficients for fixed bodies.
    std::vector<float> RadiatorB0; // For s² use b1 = -2*b0 and b2 = b0.
    std::vector<float> AirB0, AirB1, AirB2; // Air-load numerator, N per m/s of rigid velocity.
    std::vector<float> RecoilA1, RecoilA2; // Shared denominator of both recoil filters.
    std::vector<float> RadiatorZ1, RadiatorZ2, AirZ1, AirZ2; // Direct-form-II-transposed states.

    uint32_t AddBody(state::Entity, uint32_t count, uint32_t tuned, float gain);
    void ClearBody(uint32_t slot);
    bool HasShape(uint32_t slot, uint32_t point) const {
        const auto end = slot + 1 < ShapeOffset.size() ? ShapeOffset[slot + 1] : ShapeX.size();
        return ModeCount[slot] && point < (end - ShapeOffset[slot]) / ModeCount[slot];
    }

    float SampleRate{48'000};
};

constexpr uint32_t Lanes{8};

// Interpolate mode k using triangle weights w and each vertex's first shape index as its base.
inline vec3 BlendedShape(const ModalBank &b, uint32_t base0, uint32_t base1, uint32_t base2, vec3 w, uint32_t k) {
    return {
        w.x * b.ShapeX[base0 + k] + w.y * b.ShapeX[base1 + k] + w.z * b.ShapeX[base2 + k],
        w.x * b.ShapeY[base0 + k] + w.y * b.ShapeY[base1 + k] + w.z * b.ShapeY[base2 + k],
        w.x * b.ShapeZ[base0 + k] + w.y * b.ShapeZ[base1 + k] + w.z * b.ShapeZ[base2 + k],
    };
}

// The impulse of an impact projected onto `n` mode shapes starting at mode `first`.
inline void ImpactGainRow(const ModalBank &b, uint32_t impact, uint32_t shape0, uint32_t count, uint32_t k0, uint32_t first, uint32_t n, float *out) {
    const auto &im = b.Impacts[impact];
    const auto base = shape0 + im.ExPos * count + first;
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = b.RadiationGain[k0 + first + i] * (b.ShapeX[base + i] * im.Jx + b.ShapeY[base + i] * im.Jy + b.ShapeZ[base + i] * im.Jz);
    }
}

// The caller renders index zero and waits only for its own workers.
struct ModalRenderPool {
    ~ModalRenderPool();

    // Set on the main thread and include the caller in `count`.
    void SetSize(uint32_t count);
    // Restart workers on the main thread to join the new workgroup or leave it when null.
    void SetWorkgroup(void *workgroup);

    // Reserve one audio block against resize and use width one if already resizing.
    struct Session {
        explicit Session(ModalRenderPool &);
        ~Session();
        Session(const Session &) = delete;
        Session &operator=(const Session &) = delete;

        // Fixed for the session, including the caller.
        uint32_t Width() const { return W; }

        // Runs `render(context, i)` for every index below Width() and returns once they have all finished.
        void Run(void (*render)(void *, uint32_t), void *context);

    private:
        ModalRenderPool &Pool;
        bool Owns;
        uint32_t W;
    };

private:
    // Stop and join workers beyond `keep` under ResizeMutex.
    void StopWorkers(size_t keep);
    void ApplyLocked(uint32_t size, void *workgroup);

    std::vector<std::jthread> Threads;
    std::mutex ResizeMutex;
    uint32_t Active{1}; // Session renderer count, guarded by ResizeMutex.
    void *Workgroup{nullptr};
    void (*Render)(void *, uint32_t){nullptr};
    void *Context{nullptr};
    // Publish the exclusive worker limit before advancing the ticket and read it after waking.
    uint32_t Dispatch{0};
    std::atomic<uint64_t> Ticket{0};
    std::atomic<uint32_t> Remaining{0};
};

// Reuse per-renderer buffers across blocks to avoid steady-state allocation.
struct ModalRenderScratch {
    std::vector<uint32_t> Objects; // Ascending object indices
    std::vector<float> Out; // Sum in renderer order.
    std::vector<float> Gains; // Per-mode gain for each impact
    std::vector<uint32_t> Impacts; // Indices in the bank's impact list
    // Allocate on first sustained contact per renderer.
    SurfaceRenderScratchPtr Surface;
};

// After publication, the main thread frees the old bank only when ReaderSeq advances.
// A torn coefficient read in a contracting one-pole affects one buffer.
struct ModalAudio : SeqPublished<ModalBank> {
    ModalAudio();

    std::atomic<float> ClickGain{1}; // Level of the rigid-body acceleration-noise click
    std::atomic<uint32_t> MaxImpacts{1024};
    std::atomic<uint32_t> ActiveImpacts{0}; // Published by the audio thread for display
    std::atomic<uint32_t> ActiveVoices{0};
    // Passive mode energy (J) must decrease between impacts.
    std::atomic<double> ModalEnergy{0}, PeakModalEnergy{0};
    // Render time relative to block duration with peak since reset.
    std::atomic<float> RenderSeconds{0}, RenderShare{0}, PeakRenderShare{0};

    uint64_t EventsDropped{0}; // Main thread only.

    // Single-producer (main thread) single-consumer (audio thread) event queue.
    static constexpr uint32_t EventCapacity{256}; // Power of two
    std::array<ModalEvent, EventCapacity> Events;
    std::atomic<uint32_t> EventWrite{0}, EventRead{0};
    // Queue boundary captured before publishing a new bank. Preserve subsequent attacks.
    std::atomic<uint32_t> DiscardThrough{0};

    // Audio-thread scratch shared by every object, kept across blocks.
    std::vector<float> ForceScratch;

    std::vector<ModalRenderScratch> Renderers;
    ModalRenderPool RenderPool;
    // Audio-thread rendering cost and object index, sorted by descending cost.
    std::vector<std::pair<uint64_t, uint32_t>> RenderOrderScratch;
    std::vector<uint64_t> RenderLoadScratch;

    // Null for builds without surface audio.
    SurfaceAudioStatePtr Surface;
};

// Returns the published bank for main-thread access.
inline ModalBank &LiveBank(ModalAudio &m) { return *m.Live; }

// Append an object slot with zeroed state, coefficients, and gain and return its index.
uint32_t AddModalObject(ModalBank &, state::Entity, const ModalModes &);
void InstallModalBank(ModalAudio &, ModalBank &next);
// Publishes an empty bank.
void Reset(ModalAudio &, state::Registry &);
// Tune during rendering with frequencies in Hz and T60s in seconds, muting out-of-range and undamped modes.
// Use `radius_scale` to preserve the radiation corner under scaling.
void TuneModalObject(ModalBank &, uint32_t object, std::span<const float> freqs, std::span<const float> t60s, float radius_scale = 1.f);
// Replace shapes in place during rendering or return false on mode or shape layout mismatch.
bool SetModalObjectShapes(ModalBank &, uint32_t object, const ModalModes &);
std::optional<uint32_t> FindModalObject(const ModalBank &, state::Entity);

// Drop the main-thread event if the queue is full.
void EnqueueModalEvent(ModalAudio &, const ModalEvent &);

// Add mono pressure samples at the view camera on the audio thread without blocking.
struct ScheduledImpact {
    int64_t Frame;
    state::Entity Entity;
    ModalEvent Event;
};
void RenderModal(ModalAudio &, float *out, uint32_t frame_count);
void RenderPerformance(ModalAudio &, float *, uint32_t, int64_t start, std::span<const ScheduledImpact>, std::span<const uint32_t> slots = {});
