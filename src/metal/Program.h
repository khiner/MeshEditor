#pragma once

#include "metal/Shader.h"
#include "project/store/Hash.h"

#include <deque>
#include <functional>
#include <unordered_map>

namespace MTL {
class VisibleFunctionTable;
} // namespace MTL
namespace MTL4 {
class BinaryFunction;
} // namespace MTL4

namespace mtl {
struct ProgramRegistry;
// Table entry i identifies program i for compute or fragment calls.
template<typename P> struct Driver {
    // Use handles from the same pipeline state for every linked program.
    struct Linked {
        P Pipeline;
        Resident<MTL::VisibleFunctionTable> Table;
    };
    const ProgramRegistry &Registry;
    std::function<P(const NS::Array *)> Make;
    // Retain replaced pipelines through completion of commands that bind them.
    mutable std::shared_ptr<const Linked> Current{};
};
using ComputeDriver = Driver<ComputePipeline>;
using RenderDriver = Driver<RenderPipeline>;

// A program is Metal source defining one [[visible]] function named ProgramFunction.
// Guard repeated definitions because programs compiled together share a library.
// Compile identical source once and preserve program indices for the registry lifetime.
struct ProgramRegistry {
    explicit ProgramRegistry(const Context &, std::optional<MTL::MathMode> = {});
    ~ProgramRegistry();
    ProgramRegistry(const ProgramRegistry &) = delete;
    ProgramRegistry &operator=(const ProgramRegistry &) = delete;

    NS::Array *Binaries() const;
    Resident<MTL::VisibleFunctionTable> Table(MTL::ComputePipelineState *) const;
    Resident<MTL::VisibleFunctionTable> Table(MTL::RenderPipelineState *) const;
    const Context &Ctx;
    std::optional<MTL::MathMode> MathMode; // The math mode programs compile with, and Metal's default when empty
    NS::SharedPtr<MTL4::Compiler> Compiler;
    std::unordered_map<store::Hash128, uint32_t, store::Hash128Hasher> Indices;
    std::vector<NS::SharedPtr<MTL4::BinaryFunction>> Functions;
    // Driver addresses remain stable across registrations.
    std::deque<ComputeDriver> ComputeDrivers;
    std::deque<RenderDriver> RenderDrivers;
};

// Compile new programs together and invalidate linked drivers until their next use.
std::vector<uint32_t> AddPrograms(ProgramRegistry &, std::span<const std::string> sources);
// Link a pipeline and its table together with make.
// Enable BinaryLinking on the pipeline function reference.
ComputeDriver &AddDriver(ProgramRegistry &, std::function<ComputePipeline(const NS::Array *)> make);
RenderDriver &AddDriver(ProgramRegistry &, std::function<RenderPipeline(const NS::Array *)> make);
// Bind the function table at buffer index in the stage's argument table.
void Bind(ComputeEncoder, const ComputeDriver &, uint32_t index);
void Bind(RenderEncoder, const RenderDriver &, uint32_t index);
} // namespace mtl
