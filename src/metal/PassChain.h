#pragma once

#include "metal/Command.h"
#include "metal/PassTimer.h"

namespace mtl {
// `Before` waits for matching `After` stages already encoded on the queue.
struct Barrier {
    MTL::Stages After, Before;
};

// Declare cross-pass dependencies explicitly under Metal 4.
// Wait for all earlier commands on the first pass and only the declared stages afterward.
// Opening a pass closes the previous encoder, and destruction closes the final encoder.
// Borrows the command and encoders inside the containing operation's AutoreleaseScope.
struct PassChain {
    PassChain(Command &, PassTimer * = nullptr);
    ~PassChain();

    PassChain(const PassChain &) = delete;
    PassChain &operator=(const PassChain &) = delete;

    RenderEncoder BeginRender(const MTL4::RenderPassDescriptor *, std::string_view name, std::initializer_list<Barrier> = {});
    // Insert ComputeBarrier between dependent dispatches.
    ComputeEncoder BeginCompute(std::string_view name, MTL::Stages after = {});
    // Copies and fills run in the blit stage outside compute dispatch timestamp coverage.
    ComputeEncoder BeginBlit(MTL::Stages after = {});

    ComputeEncoder BeginAccelerationStructure(MTL::Stages after);

    Command &Cmd;

private:
    void ClosePass();
    void OpenPass(MTL4::CommandEncoder *, MTL::Stages own, std::initializer_list<Barrier>);

    PassTimer *Timer;
    MTL4::CommandEncoder *Open{nullptr};
    MTL4::RenderCommandEncoder *OpenRender{nullptr};
    std::optional<uint32_t> OpenSlot;
    bool Encoded{false}, OpenAcceleration{false};
};
} // namespace mtl
