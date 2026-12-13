#pragma once

// Use the original sampled eigenpairs and material to rescale modes after proportional FEM matrix changes.
struct ModalEigenSummary : fastfem::ModalEigenSummary {
    size_t OperatorHash{};
    size_t ModalConfigHash{};
    std::vector<uint32_t> SolvedVertices;

    bool operator==(const ModalEigenSummary &) const = default;
};

namespace zpp::bits {
template<std::size_t>
struct members;
} // namespace zpp::bits

auto serialize(const ModalEigenSummary &) -> zpp::bits::members<6>;

constexpr auto serialize(auto &archive, ModalEigenSummary &summary) {
    return archive(summary.Eigenvalues, summary.Shapes, summary.SolvedMaterial, summary.OperatorHash, summary.ModalConfigHash, summary.SolvedVertices);
}

constexpr auto serialize(auto &archive, const ModalEigenSummary &summary) {
    return archive(summary.Eigenvalues, summary.Shapes, summary.SolvedMaterial, summary.OperatorHash, summary.ModalConfigHash, summary.SolvedVertices);
}
