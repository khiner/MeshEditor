#pragma once

#include <imgui.h>

#include <memory>
#include <string>
#include <vector>

namespace lunasvg {
class Document;
}

struct SvgResource {
    explicit SvgResource(std::string filename);
    ~SvgResource();

    void DrawIcon(ImVec2 center, float size, ImU32 tint = ImGui::GetColorU32(IM_COL32_WHITE)) const;

private:
    struct Raster {
        ImFontAtlasRectId Id;
        int Pixels, Frame;
    };
    mutable std::string Filename;
    mutable std::unique_ptr<lunasvg::Document> Document;
    mutable std::vector<Raster> Rasters;
};
