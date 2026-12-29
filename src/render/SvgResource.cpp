#include "render/SvgResource.h"

#include "Paths.h"
#include "lunasvg.h"

#include <algorithm>
#include <cmath>

SvgResource::SvgResource(std::string filename) : Filename(std::move(filename)) {}
SvgResource::~SvgResource() = default;

void SvgResource::DrawIcon(ImVec2 center, float size, ImU32 tint) const {
    const float scale = ImGui::GetWindowViewport()->FramebufferScale.x;
    const int pixels = std::lround(size * scale);
    if (pixels <= 0 || !(tint & IM_COL32_A_MASK)) return;
    const auto origin = [&](float c) { return std::round(c * scale - pixels * .5f) / scale; };
    const ImVec2 min{origin(center.x), origin(center.y)}, max{min.x + pixels / scale, min.y + pixels / scale};
    if (!ImGui::IsRectVisible(min, max)) return;

    auto &atlas = *ImGui::GetIO().Fonts;
    const int frame = ImGui::GetFrameCount();
    ImFontAtlasRect rect;
    // Atlas growth moves rectangles. Resolve the current UVs immediately before drawing.
    auto it = std::ranges::find(Rasters, pixels, &Raster::Pixels);
    if (it != Rasters.end() && atlas.GetCustomRect(it->Id, &rect)) {
        it->Frame = frame;
    } else {
        if (!Filename.empty()) {
            Document = lunasvg::Document::loadFromFile(Paths::Res() / "svg" / Filename);
            Filename.clear();
        }
        if (!Document) return;
        // Keep sizes already drawn this frame if an icon appears at more than one scale.
        std::erase_if(Rasters, [&](const Raster &raster) {
            if (raster.Frame == frame && raster.Pixels != pixels) return false;
            atlas.RemoveCustomRect(raster.Id);
            return true;
        });
        const auto id = atlas.AddCustomRect(pixels, pixels, &rect);
        if (id == ImFontAtlasRectId_Invalid) return;
        auto &texture = *atlas.TexData;
        IM_ASSERT(texture.Format == ImTextureFormat_RGBA32);
        lunasvg::Bitmap bitmap{static_cast<uint8_t *>(texture.GetPixelsAt(rect.x, rect.y)), pixels, pixels, texture.GetPitch()};
        bitmap.clear(0);
        Document->render(bitmap, {pixels / Document->width(), 0, 0, pixels / Document->height(), 0, 0});
        bitmap.convertToRGBA();
        Rasters.push_back({id, pixels, frame});
    }
    ImGui::GetWindowDrawList()->AddImage(atlas.TexRef, min, max, rect.uv0, rect.uv1, tint);
}
