#pragma once

#include "AcousticMaterial.h"
#include "audio/AudioSchema.h"
#include "numeric/mat3.h"
#include "numeric/vec2.h"

using numeric::mat3, numeric::vec2, numeric::vec3;

using MassProperties = fastfem::MassProperties;

// Precomputed SI contact dynamics aligned with ModalModes::Vertices and Positions.
struct ContactDynamics {
    double Mass{0}; // kg
    mat3 InverseInertia{1}; // kg⁻¹·m⁻², about the center of mass
    std::vector<vec3> ContactArm; // per excitable vertex: contact point minus center of mass, meters
};

struct Striker {
    AcousticMaterial Material{materials::acoustic::Steel};
    float TipRadius{0.01f}; // Cap radius, also the cylinder cross-section, m
    float Length{0.19f}; // Cylinder length, m (~0.5 kg of steel at the default radius)
    // A manual strike's direction in the unit disk, along the surface normal at the center and tangent to the surface at the rim.
    vec2 Tilt{0, 0};
};
template<> inline constexpr field::SpecTable<Striker> Specs<Striker>{
    {&Striker::TipRadius, {.Min = 0.0005, .Max = 0.1, .Digits = 4, .Unit = FieldUnit::Meters, .Label = "Tip radius", .Help = "Radius of the capsule's hemispherical cap and cylinder cross-section. Sets contact curvature."}},
    {&Striker::Length, {.Min = 0.001, .Max = 1, .Unit = FieldUnit::Meters, .Label = "Length", .Help = "Length of the capsule's cylinder. Sets striker mass with tip radius and density."}},
};

struct Impactor {
    AcousticMaterialProperties Material{};
    double Curvature{0}; // Its contribution to the combined contact curvature 1/R*, 1/m
    double InvMass{0}; // kg⁻¹
};

// Return the capsule mass in kg at the material density.
double StrikerMass(const Striker &);

Impactor StrikerImpactor(const Striker &);

// Return inverse inertia in kg⁻¹ m⁻².
mat3 InverseInertiaTensor(const MassProperties &);

// Include off-center rotation in the reduced mass (kg).
double ReducedContactMass(const ContactDynamics &, uint32_t excitable_index, vec3 impact_direction, const Impactor &);

// Effective compliance 1/E* = (1 - v1^2)/E1 + (1 - v2^2)/E2, in Pa^-1.
double InvEffectiveModulus(const AcousticMaterialProperties &, const AcousticMaterialProperties &);

// Combined curvature k1 + k2 in m⁻¹ with R* = 1e6 m at zero curvature for finite point and edge contacts.
double CombinedCurvature(double curvature_a, double curvature_b);

// Hertz stiffness k = (4/3) E* sqrt(R*) in N/m^(3/2) for load N = k*delta^(3/2).
double ContactStiffness(double inv_effective_modulus, double combined_curvature);

// Contact filter radius a = (3 N R* / (4 E*))^(1/3) in meters.
double ContactPatchRadius(double normal_force, double inv_effective_modulus, double combined_curvature);

// Equilibrium penetration under load N: delta0 = (N/k)^(2/3), in meters.
double StaticPenetration(double normal_force, double stiffness);

// Return the penetration A0/(pi R*) in meters at full patch coverage, or infinity without a shared polygon.
double SaturationPenetration(double combined_curvature, double nominal_area);

// Flat-punch stiffness 2 a E* (N/m) equals incremental Hertz stiffness at the equal-area radius a.
double PunchStiffness(double inv_effective_modulus, double nominal_area);

double EstimateContactTime(const ContactDynamics &, uint32_t excitable_index, vec3 impact_direction, double contact_speed, const AcousticMaterialProperties &object_material, double object_curvature, double nominal_area, const Impactor &, double scale_ratio, double combined_roughness = 0);

// Bounds on the derived contact time (seconds), guarding degenerate curvature, speed, and scale.
inline constexpr double MinContactTime = 2e-5, MaxContactTime = 5e-2;
