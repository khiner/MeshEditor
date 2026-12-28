#!/bin/bash
# Run from the repository root.
exec ./build/MeshEditor tests/fixtures/usd/mesh_light.usda --camera PanelView --shading rendered --shadow-samples 16
