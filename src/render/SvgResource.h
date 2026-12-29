#pragma once

#include <imgui.h>

#include <filesystem>
#include <memory>
#include <vector>

namespace lunasvg {
class Document;
}

struct SvgResource {
    explicit SvgResource(std::filesystem::path);
    ~SvgResource();

    void DrawIcon(ImVec2 center, float size, ImU32 tint = ImGui::GetColorU32(IM_COL32_WHITE)) const;

private:
    struct Raster {
        ImFontAtlasRectId Id;
        int Pixels, Frame;
    };
    mutable std::filesystem::path Path;
    mutable std::unique_ptr<lunasvg::Document> Document;
    mutable std::vector<Raster> Rasters;
};
