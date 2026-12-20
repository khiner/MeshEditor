cmake_minimum_required(VERSION 4.4)
set(lib "${CMAKE_CURRENT_SOURCE_DIR}/../../lib")
include("${lib}/FastFEM/cmake/Compiler.cmake")
project(GeometryOracles LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_compile_options(-O2)

foreach(option BUILD_SHARED_LIBS MANIFOLD_TEST MANIFOLD_CBIND MANIFOLD_DOWNLOADS)
    set(${option} OFF)
endforeach()
add_subdirectory("${lib}/manifold" manifold EXCLUDE_FROM_ALL)

# Only the topology and primvar refiners are needed.
foreach(option EXAMPLES TUTORIALS REGRESSION PTEX DOC OMP TBB CUDA OPENCL CLEW OPENGL METAL DX TESTS GLTESTS GLFW MACOS_FRAMEWORK)
    set(NO_${option} ON)
endforeach()
add_subdirectory("${lib}/opensubdiv" opensubdiv EXCLUDE_FROM_ALL)
add_library(opensubdiv_far STATIC $<TARGET_OBJECTS:sdc_obj> $<TARGET_OBJECTS:vtr_obj> $<TARGET_OBJECTS:far_obj>)
