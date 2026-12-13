#pragma once

#include "numeric/vec3.h"
#include "physics/PhysicsSchema.h"
#include "state/Entity.h"

#include <vector>

// Enables ContactImpact and SustainedContact reporting for a body.
using numeric::vec3;

struct ReportContacts {};

// World-space impulse excludes static support and uses the substep after impact.
struct ContactImpact {
    state::Entity Entity{state::Null};
    state::Entity ColliderEntity{state::Null};
    state::Entity Other{state::Null};
    state::Entity OtherColliderEntity{state::Null};
    vec3 Point{0};
    // Load-weighted manifold center that preserves resultant force and moment.
    vec3 ResultantPoint{0};
    vec3 Direction{0}; // Unit impulse direction into this body.
    float Impulse{0}; // Contact impulse magnitude, kg·m/s.
    float Speed{0}; // Approach speed from manifold impulse, m/s.
    float OtherInvMass{0}; // Other body's inverse mass in kg⁻¹ or zero for fixed bodies.
    // Manifold polygon area in square meters, or zero for point and edge contacts.
    float NominalArea{0};
};

// Physics appends impacts and audio drains them once per frame.
struct PhysicsContactImpacts {
    std::vector<ContactImpact> Events;
};

// Each KHR_audio_rigid_bodies surface has independent sweep velocity.
// A sliding box has zero sweep on the box and full sweep on the floor.
struct SustainedContactSide {
    state::Entity Entity{state::Null};
    state::Entity ColliderEntity{state::Null};
    // Contact-point velocity over this surface in meters per second.
    vec3 SweepVelocity{0};
};

// Group points with a shared normal into one manifold in world space.
struct SustainedContact {
    uint64_t Id{0}; // Stable while the contact lasts, and never reused by another.
    std::array<SustainedContactSide, 2> Sides;
    vec3 Point{0};
    vec3 Normal{0}; // Unit contact normal, directed into Sides[1].
    // Tangential velocity of Sides[0] relative to Sides[1] in meters per second.
    vec3 Slip{0};
    float NormalForce{0}; // N, non-negative.
    // World-space tangential force applied to Sides[1] in newtons.
    vec3 FrictionForce{0};
    // Manifold polygon area in square meters, or zero for point and edge contacts.
    float NominalArea{0};
    // Manifold extent along the slide in meters.
    float NominalExtent{0};
    float Restitution{0};
    float Friction{0};
};

// Contains the contacts from the latest simulation step.
struct PhysicsSustainedContacts {
    std::vector<SustainedContact> Active;
    uint64_t Step{0};
};
