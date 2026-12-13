#pragma once

#include "metal/Command.h"
#include "metal/Image.h"
#include "metal/Shader.h"

#include <imgui.h>

namespace mtl {
RenderPipeline ImGuiPipeline(LibraryCache &, MTL::PixelFormat target);

// Match the render pass color format to the renderer.
// Atlas textures remain renderer-owned and draw data uses MTL::Texture pointers.
struct ImGuiRenderer {
    static constexpr ImGuiBackendFlags BackendFlags{ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset};

    ImGuiRenderer(LibraryCache &, MTL::PixelFormat target);
    ~ImGuiRenderer();
    ImGuiRenderer(const ImGuiRenderer &) = delete;
    ImGuiRenderer &operator=(const ImGuiRenderer &) = delete;

    void Render(ImDrawData *, RenderEncoder);

private:
    void UpdateTexture(ImTextureData *);

    const Context &Ctx;
    RenderPipeline Pipeline;
    NS::SharedPtr<MTL::SamplerState> Sampler;
    std::vector<std::unique_ptr<Texture>> Textures;
};
} // namespace mtl
