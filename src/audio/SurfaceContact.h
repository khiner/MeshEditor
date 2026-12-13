#pragma once

#include "state/Entity.h"

#include <span>

// SURFACE_AUDIO selects either the surface-contact model or inert entry points at link time.

struct ModalAudio;
struct ModalBank;
struct ModalRenderScratch;
struct AcousticMaterial;
struct ContactSurface;

// The selected implementation defines the deleter for this opaque state.
struct SurfaceAudioState;
struct SurfaceAudioStateDelete {
    void operator()(SurfaceAudioState *) const;
};
using SurfaceAudioStatePtr = std::unique_ptr<SurfaceAudioState, SurfaceAudioStateDelete>;

struct SurfaceRenderScratch;
struct SurfaceRenderScratchDelete {
    void operator()(SurfaceRenderScratch *) const;
};
using SurfaceRenderScratchPtr = std::unique_ptr<SurfaceRenderScratch, SurfaceRenderScratchDelete>;

SurfaceAudioStatePtr MakeSurfaceAudioState();

// Synchronizes bank voices with the latest contact set once per callback.
void SurfaceAdoptVoices(ModalAudio &, ModalBank &, uint32_t frame_count);
uint32_t SurfaceVoiceCount(const ModalAudio &, uint32_t object);
// Renders object `o` and returns false when modal-only rendering is sufficient.
bool SurfaceRenderObject(ModalAudio &, ModalRenderScratch &, ModalBank &, uint32_t object, std::span<const uint32_t> impacts, float *out, uint32_t frame_count);
void SurfaceSilenceObject(ModalAudio &, uint32_t object);
uint32_t SurfaceActiveVoices(const ModalAudio &);

// Releases state that references the replaced bank.
void SurfaceInstallBank(ModalAudio &);
void RegisterSurfaceContactHandlers(state::Registry &);
void SurfaceSetupDocument(state::Registry &);
void SurfaceUpdateContacts(state::Registry &);
// Returns combined RMS asperity height in meters, or zero without the model.
float SurfaceRoughnessOf(const state::Registry &, state::Entity node);
// Returns the collider or nearest ancestor with an acoustic surface, otherwise the body.
state::Entity ContactSurfaceNode(const state::Registry &, state::Entity collider, state::Entity body);
