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
// A pipeline whose compute or fragment function calls programs through a visible function table, in which entry i is program i.
template<typename P> struct Driver {
    // The pipeline with every registered program linked, and its table, whose entries are handles from its pipeline state alone.
    struct Linked {
        P Pipeline;
        Resident<MTL::VisibleFunctionTable> Table;
    };
    // Creates the pipeline with the given binary functions linked as it compiles, or with none for null.
    std::function<P(const NS::Array *)> Make;
    // Replaced when programs link, and kept by each command that binds it until the command completes.
    std::shared_ptr<const Linked> Current{};
};
using ComputeDriver = Driver<ComputePipeline>;
using RenderDriver = Driver<RenderPipeline>;

// Programs compiled to binary functions, and the drivers that call them.
// A program is Metal source defining one [[visible]] function named ProgramFunction.
// Programs compiled together share a library, so a definition that several sources repeat sits under an include guard.
// Identical source compiles once, and each distinct program keeps its index for the life of the registry.
struct ProgramRegistry {
    explicit ProgramRegistry(const Context &, std::optional<MTL::MathMode> = {});
    ~ProgramRegistry();
    ProgramRegistry(const ProgramRegistry &) = delete;
    ProgramRegistry &operator=(const ProgramRegistry &) = delete;

    const Context &Ctx;
    std::optional<MTL::MathMode> MathMode; // The math mode programs compile with, and Metal's default when empty
    NS::SharedPtr<MTL4::Compiler> Compiler;
    std::unordered_map<store::Hash128, uint32_t, store::Hash128Hasher> Indices; // Program index by source hash
    std::vector<NS::SharedPtr<MTL4::BinaryFunction>> Functions; // Binary function by program index
    // Drivers keep their addresses as others register.
    std::deque<ComputeDriver> ComputeDrivers;
    std::deque<RenderDriver> RenderDrivers;
};

// Compiles the sources not yet registered, links them into every driver, and returns each source's program index.
// Returns once every program is linked.
std::vector<uint32_t> AddPrograms(ProgramRegistry &, std::span<const std::string> sources);
// Registers the pipeline `make` creates with every registered program linked, which `make` creates again with every program each time programs are added.
// The pipeline's function reference sets BinaryLinking.
ComputeDriver &AddDriver(ProgramRegistry &, std::function<ComputePipeline(const NS::Array *)> make);
RenderDriver &AddDriver(ProgramRegistry &, std::function<RenderPipeline(const NS::Array *)> make);
// Binds the driver's pipeline state, and its function table at buffer `index` of the stage's argument table.
void Bind(ComputeEncoder, const ComputeDriver &, uint32_t index);
void Bind(RenderEncoder, const RenderDriver &, uint32_t index);
} // namespace mtl
