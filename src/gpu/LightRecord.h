#pragma once

#include "gpu/LightType.h"
#include "gpu/SlotOffset.h"

struct LightBinding {
    uint32_t Transform DEFAULT();
    uint32_t Source DEFAULT(), Receivers DEFAULT(), Casters DEFAULT();
};

struct ShadowStyle {
    vec3 Color DEFAULT();
    float Distance DEFAULT(-1), Falloff DEFAULT(), Gamma DEFAULT(1);
};

struct LightSource {
    float Range DEFAULT();
    vec3 Color DEFAULT();
    float Intensity DEFAULT();
    float InnerConeCos DEFAULT();
    float OuterConeCos DEFAULT();
    LightType Type DEFAULT();
    vec2 Size DEFAULT();
    float ShadowSize DEFAULT();
    float Diffuse DEFAULT(1), Specular DEFAULT(1), Focus DEFAULT(), ConeAngle DEFAULT(), Softness DEFAULT();
    vec3 FocusTint DEFAULT();
    uint32_t Normalize DEFAULT(), Shadows DEFAULT(), Sampled DEFAULT(), Cone DEFAULT();
    ShadowStyle Shadow DEFAULT();
    uint32_t Texture DEFAULT(InvalidSlot), Profile DEFAULT(InvalidSlot);
    uint32_t Pole DEFAULT(), Distribution DEFAULT(InvalidSlot);
    float AngleScale DEFAULT(), ProfileGain DEFAULT(1);
};

#ifdef __METAL_VERSION__
struct LightRecord {
    LightBinding Instance;
    LightSource Source;
};
#endif

// Derived once per light and shutter pose, following EEVEE Light::sync preparation.
struct PreparedAreaLight {
    vec3 X DEFAULT(), Y DEFAULT(), Z DEFAULT();
    float Radiance DEFAULT();
    uint32_t Valid DEFAULT();
    vec2 NoiseRotation DEFAULT();
};
