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

file(GLOB FAR_SOURCES CONFIGURE_DEPENDS
    ${lib}/opensubdiv/opensubdiv/sdc/*.cpp
    ${lib}/opensubdiv/opensubdiv/vtr/*.cpp
    ${lib}/opensubdiv/opensubdiv/far/*.cpp)
add_library(opensubdiv_far STATIC ${FAR_SOURCES})
target_include_directories(opensubdiv_far SYSTEM PUBLIC ${lib}/opensubdiv)
