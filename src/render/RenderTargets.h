#pragma once

#include "gpu/VolumeDraw.h"
#include "metal/Buffer.h"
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
        // Hit and TransmissionHit store first hit distances per lobe, negative for misses.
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
        // Allocate weights for a second lobe or Fast GI.
        mtl::Texture Transmission, TransmissionHit, SampleBase, Feedback;
        mtl::Texture ReflectionWeight, TransmissionWeight, TransmissionRayData, TransmissionIncident, GlassDirect;
        struct HistoryT {
            mtl::Texture Radiance, MaterialValidity, Moments, Transmission, TransmissionMoments, Geometry, Normal;
        };
        // With one lobe use only the first radiance history and swap it with filtered radiance in the traced texture.
        std::array<HistoryT, 2> History;
        // Accumulate film over the guide before swapping textures.
        mtl::Texture Film;
        // Allocate coat, diffuse transmission and sheen weights and the coat normal only for active lobes.
        mtl::Texture CoatWeight, CoatNormal, DiffuseTransmissionWeight, SheenWeight;
        uint32_t Frames{}, SampleIndex{}, JitterIndex{}, HistoryIndex{};
        uint64_t SceneRevision{}, GeometryRevision{};
        mat4 PreviousViewProj{1}, PreviousCameraProj{1};
        float FilmWeight{};
        store::Hash128 ShadingHash{}, LightHash{};
        // Set RayCapacity from the completed frame's sampled pixel count.
        // Sampled marks a pending count.
        // Overflowed records excess samples in the last completed frame.
        mtl::ResidentBuffer Work, RayQueue;
        uint32_t Lobes, RayCapacity;
        bool Sampled{}, Overflowed{};
    };
    std::unique_ptr<RayTracingResourcesT> RayTracing;

    // For raster shadow filtering, track mean shadowed light and current unshadowed light from sized and area lights.
    struct ShadowResourcesT {
        ShadowResourcesT(const mtl::Context &, mtl::Extent2D);
        mtl::Texture Shadowed, Unshadowed;
        // Average transparent layer lighting over refinement frames while drawing transparency.
        std::optional<mtl::Texture> Transparent;
    };
    std::unique_ptr<ShadowResourcesT> Shadows;
    // Mean light and transmittance of volumes over refinement frames.
    struct VolumeResourcesT {
        VolumeResourcesT(const mtl::Context &, mtl::BufferContext &, mtl::Extent2D);
        mtl::Texture Light, Transmittance;
        mtl::Buffer Draws, Terms, Views, Worlds, Tiles, Cells, Gather, Sources, Dots;
        std::unique_ptr<mtl::Buffer> Hits; // Allocated for ray tracing
        std::unique_ptr<mtl::Buffer> Shapes; // Allocated for volumes inside meshes
        std::unique_ptr<mtl::Buffer> Refractions; // Allocated for glass in raster views
        uint32_t GatherCells{}, StepsLeft{}; // The number of cells, and the solver steps until their light is final
        // What the current frame computes again, with its solver steps.
        struct FrameWork {
            bool Means{}, Coefficients{}, Direct{}, Cells{};
            uint32_t Steps{};
            bool Relit{}; // The light that surfaces get through and from volumes changes
        };
        FrameWork Work{};
        VolumeSlots Slots{};
        VolumePushConstants Constants{};
        bool Motion{}; // The volumes move during the frame's shutter
        uint32_t SplatLayers{}; // In front of and behind the nearest transparent surface
        store::Hash128 Values{}; // Of the volumes shown
        // Inputs of the mean extinctions, gather coefficients, light in gather cells and light cells.
        store::Hash128 Means{}, Coefficients{}, Direct{}, Lit{};
        store::Hash128 Gathered{}; // The draws with the gather cells that the solver filled
    };
    std::unique_ptr<VolumeResourcesT> Volumes;
    // Splats over the opaque scene, as premultiplied display colors.
    struct SplatResourcesT {
        mtl::Texture Front, Back; // On either side of the nearest transparent surface
        mtl::Texture Mean; // Of the front layer over jittered frames or shutter samples, which replaces it
        mtl::Texture Distance, Ids, Glass, Holdout, MeanHoldout;
        float MeanWeight{}; // Of the shutter samples so far
        bool Linear{}; // The layers hold linear colors until ResolveSplats.
        const mtl::Texture &Shown() const { return Mean ? Mean : Front; }
    };
    std::unique_ptr<SplatResourcesT> Splats;
    // The means of filtered shadows, volumes and splats average the same refinement frames.
    struct RefinementT {
        store::Hash128 Inputs{};
        uint32_t Frames{}; // Since the inputs changed
        bool Active{}; // A later frame of the same scene changes the image
    };
    RefinementT Refinement;
    // Allocate light tiles and prepared area lights for shadow ray tracing.
    std::unique_ptr<mtl::Buffer> LightTiles, PreparedAreaLights;
    std::vector<std::unique_ptr<mtl::Buffer>> MeshLightTrees;
    std::optional<store::Hash128> MeshLightInputs;

    // Allocate fragment lists on demand using FragmentListHeader layout.
    struct FragmentListsT {
        std::unique_ptr<mtl::Buffer> Words;
        uint32_t Entries{};
        // Start with one entry per pixel and resize from completed counts up to Limit.
        // Limit accounts for maximum buffer sizes including pattern words when active.
        // Listed marks a pending count.
        // Overflowed records excess fragments in the last completed frame.
        uint32_t Capacity{}, Limit{};
        bool Listed{}, Overflowed{};
    };
    std::unique_ptr<FragmentListsT> Fragments;

    // Allocate PatternWordsHeader storage and pixel lists for visible computed inputs plus first-surface sample lists in ray-traced views.
    struct PatternResourcesT {
        PatternResourcesT(const mtl::Context &, mtl::Extent2D, uint32_t ray_samples);
        std::unique_ptr<mtl::Buffer> Words;
        mtl::ResidentBuffer Work;
        std::optional<mtl::ResidentBuffer> Hits; // Laid out as `BufferIndex_PatternHits` describes
        mtl::Texture OpaqueVisibility; // The visibility of the surfaces behind the blended ones that rays draw into visibility
        uint32_t RaySamples;
        uint32_t Ring;
        uint32_t FragmentWords;
        uint32_t Base{}, Capacity{}, Limit{};
        bool Recorded{}, Overflowed{};
    };
    std::unique_ptr<PatternResourcesT> Patterns;

    // Allocate a single texel for unused overlay, outline and wire targets to keep bindings valid.
    void SetExtent(const mtl::Context &, mtl::Extent2D, mtl::BindlessSet &, bool overlays);
    // Returns whether the allocation changed.
    bool EnsureTransmissionResources(const mtl::Context &, mtl::Extent2D, bool wanted);
    bool EnsureMotionBlurResources(const mtl::Context &, bool fast);
    FragmentListsT *EnsureFragmentLists(const mtl::Context &, mtl::BufferContext &, bool wanted);
    // Reserve stride words per pixel, listed ray sample and fragment entry or release pattern resources for zero stride.
    // Reduce list capacity and limit to fit the largest buffer.
    PatternResourcesT *EnsurePatternResources(const mtl::Context &, mtl::BufferContext &, uint32_t stride, uint32_t ray_samples);
    enum class FragmentFit : uint8_t {
        Held,
        Overflowed,
        Exhausted,
    };
    // Start an independent image or retry an incomplete one, retaining the allocated surfaces.
    void RestartAccumulation();
    // Sizes the fragment lists to the completed frame's listed count, up to their limit.
    // The lists keep their size until the count exceeds it or falls below a quarter of it.
    // An overflow starts the ray accumulation again.
    FragmentFit FitFragmentLists();
    // Size the queue from the completed sample count and return whether it overflowed.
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
