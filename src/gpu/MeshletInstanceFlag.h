#pragma once

#include "gpu/Types.h"

// Instances derive Silhouette from selection and inherit the other flags from mesh records.
// Combine flags across visible viewports and filter by pass per viewport.
// ElementSelection and EditOverlay apply only to the mesh's primary edit instance.
enum class MeshletInstanceFlag : uint32_t {
    // A selected instance of a SilhouetteEligible mesh, apart from its mesh's primary edit instance.
    Silhouette = 1u,
    ElementSelection = 2u,
    // Restrict edited and deformed instances to original source geometry in every view.
    LodPinFinest = 4u,
    // Emit source edges and points from original meshlets for the primary edit instance.
    EditOverlay = 8u,
    // Provide canonical source edges from original meshlets for wire rasterization.
    Wire = 16u,
    // Route procedural and editor-only geometry outside material visibility.
    OverlayOnly = 32u,
    Bone = 64u,
    BoneWire = 128u,
    BoneJoint = 256u,
    BoneJointWire = 512u,
    FaceNormal = 1024u,
    EdgeOverlay = 2048u,
    // Outline selected face meshes with screen-space silhouettes.
    SilhouetteEligible = 4096u,
    // Draw faceless wire meshes in Solid shading.
    SolidWire = 8192u,
    // Draw faceless wire meshes without materials in material shading.
    MaterialWire = 16384u,
    // Draw vertex normals on selected meshes from original geometry.
    VertexNormal = 32768u,
    // Blend a Gaussian cloud in depth order.
    Splats = 65536u,
    Surface = 131072u,
    SurfacePreview = 262144u,
    Displaced = 524288u,
    // The object retaining the polygon mesh already draws the origin of its shaded placement.
    SharedSurface = 1048576u,
};
