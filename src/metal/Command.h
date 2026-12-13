#pragma once

#include "metal/MetalContext.h"

#include <Metal/MTL4ComputeCommandEncoder.hpp>
#include <Metal/MTL4RenderCommandEncoder.hpp>

#include <array>

namespace MTL {
class Texture;
class SamplerState;
class DepthStencilState;
} // namespace MTL
namespace MTL4 {
class RenderPassDescriptor;
} // namespace MTL4

namespace mtl {
// Draws and dispatches snapshot the command's argument table.
template<typename Native> struct Encoder {
    Command *Cmd{};
    Native *Pass{};

    Native *operator->() const { return Pass; }
    explicit operator bool() const { return Pass != nullptr; }
};
using ComputeEncoder = Encoder<MTL4::ComputeCommandEncoder>;
using RenderEncoder = Encoder<MTL4::RenderCommandEncoder>;

// Orders the encoder's later dispatches and copies after its earlier ones.
inline void ComputeBarrier(ComputeEncoder encoder) {
    encoder->barrierAfterEncoderStages(MTL::StageDispatch | MTL::StageBlit, MTL::StageDispatch | MTL::StageBlit, MTL4::VisibilityOptionDevice);
}
void SetCullMode(RenderEncoder, MTL::CullMode);
void SetThreadgroupMemoryLength(ComputeEncoder, uint32_t length, uint32_t index);

// Bindings apply to subsequent draws and dispatches across all encoders in the command.
// Compute, vertex, object and mesh share one table and fragments use a separate table for independent constants.
// Context commit returns the completion serial.
// Destruction discards uncommitted recordings.
struct Command {
    ~Command();
    Command(const Command &) = delete;
    Command &operator=(const Command &) = delete;
    Command(Command &&) noexcept;
    Command &operator=(Command &&) = delete;

    MTL4::CommandBuffer *operator*() const;
    MTL4::ArgumentTable *Arguments() const;
    MTL4::ArgumentTable *FragmentArguments() const;
    ComputeEncoder BeginCompute();
    RenderEncoder BeginRender(const MTL4::RenderPassDescriptor *);

    // Return the GPU address of a copy valid through command completion.
    uint64_t Upload(std::span<const std::byte>);
    void SetBytes(std::span<const std::byte> bytes, uint32_t index);
    void SetBytes(const auto &value, uint32_t index) { SetBytes(std::span{reinterpret_cast<const std::byte *>(&value), sizeof(value)}, index); }
    // Binds for the compute, vertex, object and mesh stages alone.
    void SetGeometryBytes(std::span<const std::byte> bytes, uint32_t index);
    void SetGeometryBytes(const auto &value, uint32_t index) { SetGeometryBytes(std::span{reinterpret_cast<const std::byte *>(&value), sizeof(value)}, index); }
    void SetFragmentBytes(std::span<const std::byte> bytes, uint32_t index);
    void SetFragmentBytes(const auto &value, uint32_t index) { SetFragmentBytes(std::span{reinterpret_cast<const std::byte *>(&value), sizeof(value)}, index); }
    void SetAddress(uint64_t address, uint32_t index);
    void SetBuffer(const MTL::Buffer *, uint64_t offset, uint32_t index);
    void SetTexture(const MTL::Texture *, uint32_t index);
    void SetSampler(const MTL::SamplerState *, uint32_t index);

    // Wait for the event before execution and signal it afterward.
    void WaitEvent(MTL::Event *, uint64_t value);
    void SignalEvent(MTL::Event *, uint64_t value);
    // Wait for drawable release before execution and present afterward.
    void Present(MTL::Drawable *);
    // Keeps an object the command uses until the command completes.
    void Keep(std::shared_ptr<const void>);

    // Record only changes to encoder state.
    struct EncoderState {
        const NS::Object *Pipeline{};
        const MTL::DepthStencilState *DepthStencil{};
        MTL::CullMode Cull{MTL::CullModeNone};
        std::array<uint32_t, 32> ThreadgroupLengths{};
    };
    EncoderState State;

    const Context &Ctx;

private:
    friend struct Context;
    Command(const Context &, uint32_t slot);
    Context::CommandSlot &Slot() const;
    uint32_t Index;
    bool Live{true};
};
} // namespace mtl
