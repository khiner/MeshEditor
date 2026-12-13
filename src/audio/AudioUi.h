#pragma once
#include "state/Entity.h"

void DrawGlobalSynthControls(state::Registry &);

void DrawAudioDebug(const state::Registry &);

// Requires SoundVerticesModel.
void DrawObjectAudioControls(state::Registry &, state::Entity sound_entity, state::Entity mesh_entity);

// Call inside the viewport panel for a lower-left progress overlay.
void DrawModalJobsOverlay(state::Registry &);
void DrawAudioDeviceControls(state::Registry &);

struct ContactSurface;
struct AcousticMaterial;

void DrawContactSurfaceControls(state::Registry &, state::Entity sound_entity, const ContactSurface &, const AcousticMaterial &);
void DrawSurfaceSynthControls(state::Registry &);
void DrawSurfaceContactDebug(const state::Registry &);
