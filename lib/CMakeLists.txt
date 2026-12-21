cmake_diagnostic(SET CMD_DEPRECATED IGNORE)
set_property(DIRECTORY PROPERTY SYSTEM TRUE)

add_subdirectory(ut)
add_subdirectory(lunasvg)
add_subdirectory(meshoptimizer)
add_subdirectory(tinyobjloader)
add_subdirectory(tinyply)

set(FASTFEM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FASTFEM_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(FastFEM)

set(RBP_METAL_CPP_IMPL OFF CACHE BOOL "" FORCE)
set(RBP_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(RigidBodyPhysics)

add_subdirectory(simdjson)
target_compile_options(simdjson PRIVATE -w)

# Match fastgltf's base64-only simdutf dependency.
set(SIMDUTF_TESTS OFF CACHE BOOL "" FORCE)
set(SIMDUTF_TOOLS OFF CACHE BOOL "" FORCE)
set(SIMDUTF_ICONV OFF CACHE BOOL "" FORCE)
add_subdirectory(simdutf)
target_compile_options(simdutf PRIVATE -w)
target_compile_definitions(simdutf PUBLIC
    SIMDUTF_FEATURE_BASE64=1
    SIMDUTF_FEATURE_DETECT_ENCODING=0
    SIMDUTF_FEATURE_ASCII=0
    SIMDUTF_FEATURE_LATIN1=0
    SIMDUTF_FEATURE_UTF8=0
    SIMDUTF_FEATURE_UTF16=0
    SIMDUTF_FEATURE_UTF32=0)

set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
add_subdirectory(libwebp)

set(FASTGLTF_ENABLE_INSTALL OFF CACHE BOOL "" FORCE) # We provide our own simdjson target.
add_subdirectory(fastgltf)
target_compile_options(fastgltf PRIVATE -w)

# Only the MaterialX oracle test links the reference Metal shader generator for op nodes.
foreach(option PYTHON VIEWER GRAPH_EDITOR GEN_OSL GEN_MDL RENDER TESTS USE_CCACHE)
    set(MATERIALX_BUILD_${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(MATERIALX_TEST_RENDER OFF CACHE BOOL "" FORCE)
include(FetchContent)
FetchContent_Declare(MaterialX SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/materialx" EXCLUDE_FROM_ALL OVERRIDE_FIND_PACKAGE)
FetchContent_MakeAvailable(MaterialX)
foreach(target MaterialXCore MaterialXFormat MaterialXGenShader MaterialXGenGlsl MaterialXGenMsl)
    target_compile_options(${target} PRIVATE -w)
endforeach()

include(../cmake/OpenUSD.cmake)
