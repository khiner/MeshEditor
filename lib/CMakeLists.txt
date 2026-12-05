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

# fastgltf links this simdjson::simdjson target
add_subdirectory(simdjson)
target_compile_options(simdjson PRIVATE -w)

# fastgltf links this simdutf::simdutf target, built with only base64 like fastgltf's own download.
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

# libwebp: build only the codec libraries (no tools/extras).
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

set(FASTGLTF_ENABLE_KHR_PHYSICS_RIGID_BODIES ON CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_KHR_AUDIO_RIGID_BODIES ON CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_INSTALL OFF CACHE BOOL "" FORCE) # We provide our own simdjson target.
add_subdirectory(fastgltf)
target_compile_options(fastgltf PRIVATE -w)

# The test oracle for solid operations. Only the geometry test links it.
set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_DOWNLOADS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(manifold EXCLUDE_FROM_ALL)

# The test oracle for subdivision surfaces: OpenSubdiv's topology refiner and primvar refiner alone. Only the geometry test links it.
foreach(option EXAMPLES TUTORIALS REGRESSION PTEX DOC OMP TBB CUDA OPENCL CLEW OPENGL METAL DX TESTS GLTESTS GLFW MACOS_FRAMEWORK)
    set(NO_${option} ON CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(opensubdiv EXCLUDE_FROM_ALL)
add_library(opensubdiv_far STATIC EXCLUDE_FROM_ALL $<TARGET_OBJECTS:sdc_obj> $<TARGET_OBJECTS:vtr_obj> $<TARGET_OBJECTS:far_obj>)
target_include_directories(opensubdiv_far SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/opensubdiv)

# The test oracle for op nodes, MaterialX's own Metal shader generator.
# Only the MaterialX oracle test links it.
foreach(option PYTHON VIEWER GRAPH_EDITOR GEN_OSL GEN_MDL RENDER TESTS USE_CCACHE)
    set(MATERIALX_BUILD_${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(MATERIALX_TEST_RENDER OFF CACHE BOOL "" FORCE)
add_subdirectory(materialx EXCLUDE_FROM_ALL)
foreach(target MaterialXCore MaterialXFormat MaterialXGenShader MaterialXGenGlsl MaterialXGenMsl)
    target_compile_options(${target} PRIVATE -w)
endforeach()
