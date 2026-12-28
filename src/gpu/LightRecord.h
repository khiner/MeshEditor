#pragma once

#include "gpu/LightType.h"

struct LightBinding {
    uint32_t Transform DEFAULT();
    uint32_t Source DEFAULT(), Receivers DEFAULT(), Casters DEFAULT();
};

GPU_CONSTANT uint32_t VolumeEmitterSamples = 4u;

// All offsets count 16-byte blocks. The world header precedes one geometry header per binding.
struct MeshLightWorld {
    uint32_t Root, Order, Links, LinkCount;
};
struct MeshLightTree {
    uint32_t Root DEFAULT(), Count DEFAULT();
    float Area DEFAULT();
    uint32_t Subdivision DEFAULT();
};
struct MeshLightNode {
    vec3 Center;
    float Radius, Weight, Area;
    uint32_t Receivers, UniformCount; // Zero unless every descendant has comparable positive weight.
};
static_assert(sizeof(MeshLightWorld) == 16 && sizeof(MeshLightTree) == 16 && sizeof(MeshLightNode) == 32 && sizeof(LightBinding) == 16);
struct MeshLightBuild {
    uint32_t First, Count, Children, Live, Binding;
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
    uint32_t Pole DEFAULT(), Distribution DEFAULT(InvalidSlot); // Mesh lights use the dome pole word for material sync.
    float AngleScale DEFAULT(), ProfileGain DEFAULT(1);
};

#ifdef __METAL_VERSION__
struct LightRecord {
    device const LightBinding &Instance;
    device const LightSource &Source;
};
#endif

// Derived once per light and shutter pose, following EEVEE Light::sync preparation.
struct PreparedAreaLight {
    vec3 X DEFAULT(), Y DEFAULT(), Z DEFAULT();
    float Radiance DEFAULT();
    uint32_t Valid DEFAULT();
    vec2 NoiseRotation DEFAULT();
};
