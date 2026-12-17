#pragma once

#include "gpu/ViewportTheme.h"
#include "gpu/WorkspaceLights.h"
#include "render/LightComponents.h"
#include "viewport/ViewCamera.h"

constexpr float Pi{std::numbers::pi_v<float>};

DerivedThemeColors DeriveThemeColors(const ViewportTheme &);

struct Defaults {
    static constexpr vec3 WorldUp{0, 1, 0};
    static ViewCamera ViewCamera;
    static WorkspaceLights WorkspaceLights;
    static ViewportTheme ViewportTheme;
    static CameraOptics Camera;

    static constexpr float SpotBlend{.15f}, LightIntensity{100};
    static void SetLightType(SceneLight &light, LightType type) {
        light.Type = type;
        if (type == LightType::Point || type == LightType::Spot) light.Cone = 0;
        if (type == LightType::Dome) light.VersionedDome = true;
        if (type == LightType::Spot && (light.OuterConeAngle == 0 || (light.OuterConeAngle == Pi / 2 && !light.InnerConeAngle))) {
            light.OuterConeAngle = Pi / 4;
            light.InnerConeAngle = light.OuterConeAngle * (1 - SpotBlend);
        }
        if (type == LightType::Cylinder && !light.Radius) light.Radius = .5f;
    }

    static SceneLight MakeLight(LightType type) {
        SceneLight light;
        SetLightType(light, type);
        if (type != LightType::Dome) light.Intensity = IsAreaLight(type) ? LightIntensity / Pi : LightIntensity;
        return light;
    }
};
