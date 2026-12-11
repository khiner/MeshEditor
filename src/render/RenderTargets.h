#pragma once

#include "metal/Bindless.h"
#include "metal/Buffer.h"
#include "metal/Image.h"
#include "metal/Mipmaps.h"
#include "project/store/Hash.h"
#include "render/RenderSchema.h"

struct SampledTexture {
    MTL::Texture *Texture{nullptr};
    MTL::SamplerState *Sampler{nullptr};
    explicit operator bool() const { return Texture != nullptr; }
};

// Bindless sampler slots the render passes read the viewport targets through, fixed for the viewport's lifetime.
struct RenderSamplerSlots {
    explicit RenderSamplerSlots(mtl::BindlessSet &slots)
        : Owner(slots),
          Silhouette(Owner.Allocate(SlotType::Sampler)), SceneColor(Owner.Allocate(SlotType::Sampler)), OverlayColor(Owner.Allocate(SlotType::Sampler)),
          Transmission(Owner.Allocate(SlotType::Sampler)), MotionBlurOutput(Owner.Allocate(SlotType::Sampler)), Velocity(Owner.Allocate(SlotType::Sampler)),
          SceneDepth(Owner.Allocate(SlotType::Sampler)), DepthPyramid(Owner.Allocate(SlotType::Sampler)),
          OutlineOccluderPyramid(Owner.Allocate(SlotType::Sampler)) {}

    mtl::SlotOwner Owner;
    uint32_t Silhouette, SceneColor, OverlayColor, Transmission, MotionBlurOutput, Velocity, SceneDepth, DepthPyramid, OutlineOccluderPyramid;
};

// The screen-space targets and the lazily allocated transmission and motion-blur targets.
struct RenderTargets {
    struct ScreenT {
        ScreenT(const mtl::Context &, mtl::Extent2D, mtl::BindlessSet &, bool overlays);
        ~ScreenT();

        struct PyramidMip {
            mtl::Texture View;
            uint32_t Slot;
            mtl::Extent2D Extent;
        };
        struct Pyramid {
            mtl::Texture Image;
            std::vector<PyramidMip> Mips;
        };

        // Visibility IDs and their raster depth stay immutable until visibility consumers finish.
        // Scene-linear color and display-referred overlays stay separate until compositing.
        mtl::Texture VisibilityDepth, ScratchDepth, VisibilityImage, SilhouetteImage, SceneColorImage, OverlayColorImage, FinalColorImage;
        Pyramid DepthPyramid; // Farthest visibility depth, for the next frame's occlusion cull.
        Pyramid OutlineOccluderPyramid; // Nearest depth of unoutlined surfaces, for the silhouette cull.
        NS::SharedPtr<MTL::SamplerState> NearestSampler;
        mtl::BindlessSet &Slots;
        bool DepthPyramidValid{false};
        // The view-projection of the cull whose visibility depth built the depth pyramid.
        mat4 DepthPyramidViewProj{1};
    };

    // Lazily allocated, unexposed radiance sampled by real transmission.
    struct TransmissionResourcesT {
        TransmissionResourcesT(const mtl::Context &, mtl::Extent2D);

        mtl::Texture Image;
        mtl::Texture Mip0View;
        mtl::MipChain Mips;
        NS::SharedPtr<MTL::SamplerState> Sampler;
    };

    // Lazily allocated blur output and, for fast reconstruction, motion tiles.
    struct MotionBlurResourcesT {
        MotionBlurResourcesT(const mtl::Context &, mtl::Extent2D, bool fast);

        mtl::Texture OutputImage, VelocityImage, TileImage;
        mtl::ResidentBuffer TileIndirection;
    };

    struct RayTracingResourcesT {
        RayTracingResourcesT(const mtl::Context &, mtl::Extent2D, uint32_t step, uint32_t lobes, bool fast_gi, bool glass, bool coat, bool diffuse_transmission, bool sheen);
        // Hit and TransmissionHit hold the distance to each lobe's first hit, negative for a miss.
        mtl::Texture Radiance, Guide, Hit, Spatial, SpatialInfo, RayData, Incident;
        // Glass shape stores the octahedral normal, roughness and thickness in FP32.
        mtl::Texture ClosureNormal, GlassShape;
        struct FastGiT {
            FastGiT(const mtl::Context &, mtl::Extent2D, uint32_t);
            mtl::Texture Depth, Radiance, Normal, SH, FilteredSH;
            std::vector<mtl::Texture> DepthMips, RadianceMips, NormalMips;
        };
        std::unique_ptr<FastGiT> FastGI;
        struct VisibilityLayer {
            VisibilityLayer(const mtl::Context &, mtl::Extent2D);
            mtl::Texture Visibility, Depth;
        };
        struct OpaqueLayerT : VisibilityLayer {
            OpaqueLayerT(const mtl::Context &, mtl::Extent2D);
            mtl::Texture Radiance, Geometry, Normal, Identity;
        };
        std::unique_ptr<OpaqueLayerT> OpaqueLayer;
        std::unique_ptr<VisibilityLayer> FilmLayer;
        // The second closure stores transmission on glass and diffuse on opaque surfaces.
        // Its weight is present with a second lobe or Fast GI, which read it.
        mtl::Texture Transmission, TransmissionHit, SampleBase, Feedback;
        mtl::Texture ReflectionWeight, TransmissionWeight, TransmissionRayData, TransmissionIncident, GlassDirect;
        struct HistoryT {
            mtl::Texture Radiance, MaterialValidity, Moments, Transmission, TransmissionMoments, Geometry, Normal;
        };
        // With one lobe only the first history holds radiance: each frame's filtered radiance takes the traced radiance's texture, and the two then trade textures.
        std::array<HistoryT, 2> History;
        // The accumulated film, which each frame's accumulation writes over that frame's guide, and the two then trade textures.
        mtl::Texture Film;
        // The weights of the coat, diffuse transmission and sheen lobes the reflection and diffuse rays carry, and the coat's normal, present when the scene traces them.
        mtl::Texture CoatWeight, CoatNormal, DiffuseTransmissionWeight, SheenWeight;
        uint32_t Frames{}, SampleIndex{}, JitterIndex{}, HistoryIndex{};
        uint64_t SceneRevision{}, GeometryRevision{};
        mat4 PreviousViewProj{1}, PreviousCameraProj{1};
        float FilmWeight{};
        store::Hash128 ShadingHash{}, LightHash{};
        // The queue holds the samples of RayCapacity sampled pixels, which each completed frame's count sets.
        // Sampled is set while a submitted frame counts its sampled pixels.
        // Overflowed holds whether the last completed frame sampled more pixels than the queue held.
        mtl::ResidentBuffer Work, RayQueue;
        uint32_t Lobes, RayCapacity;
        bool Sampled{}, Overflowed{};
    };
    std::unique_ptr<RayTracingResourcesT> RayTracing;

    // While raster shading filters shadows: the mean of the refinement frames' shadowed light of sized and area lights and the frame's unshadowed light of them, and what the mean's frames shaded.
    struct ShadowResourcesT {
        ShadowResourcesT(const mtl::Context &, mtl::Extent2D);
        mtl::Texture Shadowed, Unshadowed;
        // The mean of the transparent layers' light over the refinement frames, present while transparent surfaces draw.
        std::optional<mtl::Texture> Transparent;
        // The frames recorded since the last restart, of which the means hold the first `RefinementFrames`.
        uint32_t Frames{};
        bool Refining{true}; // Whether the next stationary frame changes the image
        // The shading and light hashes, the ray scene's revision and geometry revision, and the camera of the means' frames.
        std::tuple<std::pair<store::Hash128, store::Hash128>, uint64_t, uint64_t, mat4> Shaded{};
    };
    std::unique_ptr<ShadowResourcesT> Shadows;
    // The scene lights of each screen tile, and the area lights prepared for shadow rays, present while the frame traces them.
    std::unique_ptr<mtl::Buffer> LightTiles, PreparedAreaLights;

    // Lazily allocated while a frame lists fragments: the fragment lists, laid out as `FragmentListHeader` describes.
    struct FragmentListsT {
        std::unique_ptr<mtl::Buffer> Words;
        uint32_t Entries{}; // The first word of the entries
        // The entries the lists hold, which a frame starts at one per pixel and each completed frame's listed count sets, up to Limit.
        // Limit is the most entries whose words, and whose pattern words in a frame with patterns, the largest buffers hold.
        // Listed is set while a submitted frame lists fragments.
        // Overflowed holds whether the last completed frame listed more fragments than the lists held.
        uint32_t Capacity{}, Limit{};
        bool Listed{}, Overflowed{};
    };
    std::unique_ptr<FragmentListsT> Fragments;

    // Lazily allocated while a material in view computes inputs: the pattern words, laid out as `PatternWordsHeader` describes, the list of the pixels the pattern pass covers, and for a ray-traced view the list of ray samples whose first surface computes inputs.
    struct PatternResourcesT {
        PatternResourcesT(const mtl::Context &, mtl::Extent2D, uint32_t ray_samples);
        std::unique_ptr<mtl::Buffer> Words;
        mtl::ResidentBuffer Work;
        std::optional<mtl::ResidentBuffer> Hits; // Laid out as `BufferIndex_PatternHits` describes
        mtl::Texture OpaqueVisibility; // The visibility of the surfaces behind the blended ones that rays draw into visibility
        uint32_t RaySamples;
        uint32_t Ring; // The first word of the listed ray samples' words
        uint32_t FragmentWords; // The first word of the listed fragments' words
    };
    std::unique_ptr<PatternResourcesT> Patterns;

    // Without overlays, the targets only overlays, outlines and wires draw into hold one texel.
    void SetExtent(const mtl::Context &, mtl::Extent2D, mtl::BindlessSet &, bool overlays);
    // Returns whether the allocation changed.
    bool EnsureTransmissionResources(const mtl::Context &, mtl::Extent2D, bool wanted);
    bool EnsureMotionBlurResources(const mtl::Context &, bool fast);
    // The fragment lists while `wanted`, and else none.
    FragmentListsT *EnsureFragmentLists(const mtl::Context &, mtl::BufferContext &, bool wanted);
    // The pattern resources with `stride` words per pixel, per listed ray sample of `ray_samples` and per entry the fragment lists hold, or none for a zero stride.
    // The lists' limit and capacity shrink to the entries whose words the largest buffer holds.
    PatternResourcesT *EnsurePatternResources(const mtl::Context &, mtl::BufferContext &, uint32_t stride, uint32_t ray_samples);
    enum class FragmentFit : uint8_t {
        Held, // The lists held every fragment the frame listed.
        Overflowed, // The lists dropped fragments, and now hold the frame's count.
        Exhausted, // The lists dropped fragments at their limit.
    };
    // Sizes the fragment lists to the completed frame's listed count, up to their limit.
    // The lists keep their size until the count exceeds it or falls below a quarter of it.
    // An overflow starts the ray accumulation again.
    FragmentFit FitFragmentLists();
    // Sizes the ray queue to the completed frame's sampled pixel count, and returns whether the frame sampled more pixels than it held.
    // The queue keeps its size until the count exceeds it or falls below a quarter of it.
    bool FitRayQueue();
    RayTracingResourcesT &EnsureRayTracingResources(const mtl::Context &, uint32_t step, uint32_t lobes, bool fast_gi, bool glass, bool coat, bool diffuse_transmission, bool sheen);
    ShadowResourcesT &EnsureShadowResources(const mtl::Context &);

    // Null lazy targets fall back to scene color to keep bindings valid.
    SampledTexture Nearest(const mtl::Texture *) const;
    SampledTexture SceneColorSampler() const;
    SampledTexture OverlayColorSampler() const;
    SampledTexture TransmissionSampler() const;
    SampledTexture MotionBlurOutputSampler() const;
    SampledTexture SceneDepthSampler() const;
    SampledTexture DepthPyramidSampler() const;
    SampledTexture OutlineOccluderPyramidSampler() const;

    mtl::Extent2D BuiltColorExtent() const { return Screen ? Screen->SceneColorImage.Extent : mtl::Extent2D{}; }

    std::unique_ptr<ScreenT> Screen;
    std::unique_ptr<TransmissionResourcesT> Transmission;
    std::unique_ptr<MotionBlurResourcesT> MotionBlur;
};
