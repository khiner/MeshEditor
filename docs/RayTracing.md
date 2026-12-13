# MeshEditor and Blender EEVEE

The benchmarks ran headlessly at 2560 × 1600 on an Apple M5 Max with a 32-core GPU and macOS 27.2.1.
MeshEditor used the standard optimized editor build (`-O2`) with action validation off.

Each motion trial measures the 95th percentile (p95) of frame times over 120 frames.
The table reports the **median p95** in milliseconds across three trials per entry, with one exception.
Both MeshEditor columns for the traced diffuse studio combine two batches of three trials.
The frame budget at 60 fps is 16.67 ms.
The first two timing columns and both images in each pair use no overlays.
The third timing column includes MeshEditor overlays.

| Scene | MeshEditor (ms) | EEVEE (ms) | MeshEditor + overlays (ms) | Frame 32 · MeshEditor left / EEVEE right |
|---|---:|---:|---:|---|
| Opaque studio · viewport defaults for indirect lighting | 5.05 · Environment | 9.58 · Screen-Trace + Fast GI | 5.67 | [![Opaque studio, MeshEditor left and EEVEE right](ray-tracing/opaque-preview.webp)](ray-tracing/opaque.webp) |
| Studio · Fast GI | 7.18 · Fast GI | 9.61 · Fast GI | 7.80 | [![Studio · Fast GI, MeshEditor left and EEVEE right](ray-tracing/fast-gi-preview.webp)](ray-tracing/fast-gi.webp) |
| Studio · traced diffuse lighting | 12.62 · hardware scene rays | 10.65 · Screen-Trace, Fast GI off | 13.43 | [![Studio · traced diffuse bounce, MeshEditor left and EEVEE right](ray-tracing/diffuse-gi-preview.webp)](ray-tracing/diffuse-gi.webp) |
| Flower vases · blend and transmission | 3.93 | 10.30 | 4.74 | [![Flower vases · blend and transmission, MeshEditor left and EEVEE right](ray-tracing/vase-preview.webp)](ray-tracing/vase.webp) |
| Glass spheres · four shadow rays | 12.48 | 17.36 | 13.07 | [![Glass spheres · four shadow rays, MeshEditor left and EEVEE right](ray-tracing/glass-preview.webp)](ray-tracing/glass.webp) |
| Blended and tinted glass · four shadow rays | 13.75 | 19.16 | 15.20 | [![Blended and tinted glass · four shadow rays, MeshEditor left and EEVEE right](ray-tracing/mixed-preview.webp)](ray-tracing/mixed.webp) |
| Camera inside single-sided glass | 14.23 | 31.00 | 14.96 | [![Camera inside single-sided glass, MeshEditor left and EEVEE right](ray-tracing/inside-preview.webp)](ray-tracing/inside.webp) |
| Moving object behind glass | 5.56 | 8.66 | 6.25 | [![Moving object behind glass, MeshEditor left and EEVEE right](ray-tracing/behind-glass-preview.webp)](ray-tracing/behind-glass.webp) |
| Overlapping textured alpha layers | 1.89 | 5.88 | 2.52 | [![Overlapping textured alpha layers, MeshEditor left and EEVEE right](ray-tracing/alpha-preview.webp)](ray-tracing/alpha.webp) |
| Diffuse transmission · foliage | 2.53 | 6.65 | 3.12 | [![Diffuse transmission · foliage, MeshEditor left and EEVEE right](ray-tracing/foliage-preview.webp)](ray-tracing/foliage.webp) |
| Moving blocker · one area light | 3.53 | 7.76 | 4.19 | [![Moving blocker · one area light, MeshEditor left and EEVEE right](ray-tracing/blocker-preview.webp)](ray-tracing/blocker.webp) |
| Moving emitter · one area light | 3.38 | 8.23 | 3.96 | [![Moving emitter · one area light, MeshEditor left and EEVEE right](ray-tracing/emitter-preview.webp)](ray-tracing/emitter.webp) |
| 64 overlapping area lights | 16.10 | 33.71 | 16.22 | [![64 overlapping area lights, MeshEditor left and EEVEE right](ray-tracing/lights-64-preview.webp)](ray-tracing/lights-64.webp) |
| Flight Helmet · face selection | 3.38 | 7.96 | 3.86 | [![Flight Helmet · face selection, MeshEditor left and EEVEE right](ray-tracing/flight-helmet-preview.webp)](ray-tracing/flight-helmet.webp) |
| Sponza exterior · face selection | 3.36 | 6.91 | 3.71 | [![Sponza exterior · face selection, MeshEditor left and EEVEE right](ray-tracing/sponza-preview.webp)](ray-tracing/sponza.webp) |
| Sponza atrium · camera dolly, Fast GI | 13.82 | 14.15 | 14.42 | [![Sponza atrium · camera dolly, Fast GI, MeshEditor left and EEVEE right](ray-tracing/atrium-preview.webp)](ray-tracing/atrium.webp) |
| 64 animated armatures | 7.80 | 91.16 | 8.73 | [![64 animated armatures, MeshEditor left and EEVEE right](ray-tracing/skins-64-preview.webp)](ray-tracing/skins-64.webp) |
| Same armatures · reflective floor | 12.98 | 93.54 | 13.83 | [![Same armatures · reflective floor, MeshEditor left and EEVEE right](ray-tracing/reflective-skins-64-preview.webp)](ray-tracing/reflective-skins-64.webp) |

## Glass refinement after the camera stops

Both viewports replay the first 32 frames of the blended and tinted glass orbit, then render 72 frames at the last camera pose.
Timing starts at the end of the last moving frame.
The comparison measures how quickly each renderer converges to its own final image.
The renderers differ in how they model absorption and refraction.

For each renderer, measure root-mean-square error against stationary frame 72 in 8-bit display RGB.
Include only the 427,414 pixels inside the three sphere silhouettes.
Report the first frame at which the error reaches or falls below the target and stays within it through frame 72.

| Target error (levels out of 255) | MeshEditor | EEVEE |
|---:|---:|---:|
| 4 | 13 ms · 1 frame | 79 ms · 4 frames |
| 2 | 79 ms · 6 frames | 192 ms · 10 frames |
| 1 | 212 ms · 16 frames | 395 ms · 21 frames |

Times are medians of three unpaced, GPU-synchronized headless trials without overlays.
Separate image runs used the same poses and viewport settings as the timed runs.
The EEVEE recovery runs used the same camera log as the original comparison.
The full image reached its final RGB values after 63 stationary frames in MeshEditor (851 ms) and 64 in EEVEE (1,176 ms).
All subsequent captures through frame 72 matched those values exactly.

The top row shows the last moving frame and the bottom row shows the final image, with MeshEditor on the left and EEVEE on the right.
Click the image for full-resolution crops.

[![Three glass spheres at camera stop and after refinement in both renderers](ray-tracing/recovery-preview.webp)](ray-tracing/recovery.webp)

Reproduce with `script/BenchmarkRayTracing OUTPUT --recovery --blender PATH_TO_BLENDER`.
See [per-frame errors and elapsed times](ray-tracing/recovery.json).

## Reading the comparison

With overlays, 55 of 57 MeshEditor trials stayed within 16.67 ms at p95.
The traced diffuse studio had the highest overlay p95 at 19.70 ms.
Its slowest individual frame with overlays took 23.45 ms.

### Render settings

Both renderers denoise and use 64 warm-up frames.
MeshEditor uses one indirect sample per pixel on its ray grid.
The grid runs at half resolution except for the glass interior and armature scenes, which use quarter resolution.
The glass sphere scenes use four area-shadow rays per light and the others use one.

Blender 5.4.0 Alpha uses EEVEE Screen-Trace, light probes and shadow maps.
EEVEE uses its default Fast GI above roughness 0.5 except in the traced diffuse studio.
In that scene, disabling Fast GI extends Screen-Trace to all roughness values, with light probes supplying misses.
MeshEditor traces diffuse rays against scene geometry, including offscreen surfaces.
Both renderers use a 10-unit Fast GI search radius in the Fast GI studio and Sponza atrium.
The 64-light scene splits fixed total power among coincident emitters.
EEVEE's 100-unit cutoff lets all 64 lights illuminate the receiver.

### Timing and image differences

Both engines replay the same camera matrices during camera or scene motion.
MeshEditor measures each headless frame through GPU completion.
EEVEE measures animation and viewport drawing through a synchronized one-pixel readback.
Both exclude presentation and image export.
The 64 characters share an animation, allowing MeshEditor to reuse deformation data.

Four scenes were remeasured after MeshEditor began sharing the raster transparency pass.
They cover overlapping alpha layers, vases, blended and tinted glass, and a moving object behind glass.
Paired trials alternated the previous and updated builds at identical camera poses with overlays off.
Median p95 fell from 8.15 to 1.89 ms for overlapping alpha and from 15.43 to 13.75 ms for blended and tinted glass.
The table uses the paired results for these two measurements.
For blended and tinted glass, the first three trials of the updated build had a median p95 of 24.96 ms.

The traced diffuse studio row uses separate denoising tile lists for reflections and diffuse lighting.
Only 0.6% of active 8 × 8 tiles needed both.
Across six paired trials, switching from shared to separate lists reduced median p95 from 12.99 to 12.62 ms without overlays.
With overlays, median p95 fell from 13.58 to 13.43 ms.
In the second batch, overlay p95 reached 19.70 ms with separate lists and 25.50 ms with shared lists.
Frame 32 matched the original pixel for pixel.
The remaining motion rows use the original timings.

MeshEditor shows stronger absorption in the tinted sphere and preserves selected-face tint in both Edit mode images.
The engines shade different exit surfaces inside single-sided glass.
Click any pair for full-resolution lossless images cropped to the same camera gate.

### Reproduction and credits

Apply the [offscreen viewport patch](../script/raytracing/blender-offscreen.patch) to Blender revision `222853b0d7e4` and build Blender.
Run the [benchmark](../script/BenchmarkRayTracing) from the MeshEditor repository root with that Blender executable.
The benchmark uses `MeshEditorProjectTest` to generate scene documents.

```sh
PROFILE=1 script/Build
cmake --build build --target MeshEditorMslCompileTest MeshEditorProjectTest
script/BenchmarkRayTracing OUTPUT --blender PATH_TO_BLENDER
```

The [timing data](ray-tracing/timings.json) includes individual trials, build hashes and camera hashes.

The vase, foliage, Flight Helmet, Sponza and BrainStem scenes use Khronos glTF Sample Assets with added cameras, lights or instances.
Eric Chadwick created the foliage materials for Darmstadt Graphics Group using Rico Cilliers' original asset.

[Asset credits and licenses][assets] · [Foliage license][plant]

[assets]: https://github.com/KhronosGroup/glTF-Sample-Assets/tree/9429648735279342b4c32b8745f7904196607379/Models
[plant]: https://github.com/KhronosGroup/glTF-Sample-Assets/blob/9429648735279342b4c32b8745f7904196607379/Models/DiffuseTransmissionPlant/LICENSE.md
