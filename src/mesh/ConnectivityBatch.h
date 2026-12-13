#pragma once

#include "gpu/MeshConnectivityJob.h"
#include "mesh/TiledJobBatch.h"

// Use compact scratch indices and canonical connectivity handles with readable face ranges and corners.
// Supply complete rebuilt edge incidence and all corners touching writable vertices to preserve external incidence.
// Allocate new edges from the first supplied handle and read the count at StateOffset.
using ConnectivityBatch = TiledJobBatch<MeshConnectivityJob, 6>;
inline constexpr std::array ConnectivityPasses{
    TiledPass{MeshPass::ConnectivityFaces, 4},
    TiledPass{MeshPass::ConnectivityInit, 0},
    TiledPass{MeshPass::ConnectivityInsert, 1},
    TiledPass{MeshPass::ConnectivityMatchEdges, 5},
    TiledPass{MeshPass::ConnectivityClassifyEdges, 5},
    TiledPass{MeshPass::ConnectivityResolve, 1},
    TiledPass{MeshPass::ConnectivityLink, 1},
    TiledPass{MeshPass::ConnectivityWordBlockSum, 2},
    TiledPass{MeshPass::ConnectivityWordBlockPrefix, PerJob},
    TiledPass{MeshPass::ConnectivityRanks, 2},
    TiledPass{MeshPass::ConnectivityCounts, PerJob},
    TiledPass{MeshPass::ConnectivityRetiredEdges, 5},
    TiledPass{MeshPass::ConnectivityEdgeTables, 1},
};

uint32_t LayoutConnectivityScratch(MeshConnectivityJob &, uint32_t first_word = 0u);
void AddConnectivityJob(ConnectivityBatch &, MeshConnectivityJob);
