function(mesheditor_test target source)
    add_executable(${target} ${source})
    mesheditor_compile_policy(${target})
    target_link_libraries(${target} PRIVATE Boost::ut ${ARGN})
    target_compile_definitions(${target} PRIVATE MESHEDITOR_FULL_ACTION)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # Include the runner in every test source before it defines a test.
    target_compile_options(${target} PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/Shard.h)
endfunction()

mesheditor_test(MeshEditorTests RoundtripTest.cpp MeshEditorEditor
    fastgltf::fastgltf simdjson::simdjson basisu_transcoder meshoptimizer webp)
add_dependencies(MeshEditorTests MeshEditorShaderLibraries)
target_sources(MeshEditorTests PRIVATE SelectionTest.cpp ActionSerializeTest.cpp)
target_compile_definitions(MeshEditorTests PRIVATE
    MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}"
    MESHEDITOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

mesheditor_test(MeshEditorUsdTest UsdStageTest.cpp MeshEditorEditor mesheditor_support)
set(usd_oracle_dir "${CMAKE_BINARY_DIR}/usd-oracle")
target_compile_definitions(MeshEditorUsdTest PRIVATE
    MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}" MESHEDITOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}" MESHEDITOR_USD_ORACLE_DIR="${usd_oracle_dir}")

# Compare stage imports with OpenUSD dumps regenerated when scenes, MaterialX definitions, the script or OpenUSD change.
set(MESHEDITOR_USD_ORACLE "${CMAKE_SOURCE_DIR}/../blender/lib/macos_arm64" CACHE PATH "Blender library folder whose OpenUSD Python build dumps the stage test's references")
if(EXISTS "${MESHEDITOR_USD_ORACLE}/python/bin/python3.13")
    set(oracle_python "${MESHEDITOR_USD_ORACLE}/python/bin/python3.13")
    # Match the reader's clip evaluation and schemas. Blender supplies numpy and the MaterialX file format.
    set(usd_core "${usd_oracle_dir}/usd-core-26.11")
    add_custom_command(OUTPUT "${usd_core}/pxr/__init__.py"
        COMMAND "${oracle_python}" -I -m pip install --upgrade --only-binary=:all: --no-deps --target "${usd_core}" usd-core==26.11
        VERBATIM)
    file(GLOB usd_oracle_libraries LIST_DIRECTORIES true "${MESHEDITOR_USD_ORACLE}/*/lib")
    list(JOIN usd_oracle_libraries ":" usd_oracle_library_path)
    set(mtlx_dir "${CMAKE_SOURCE_DIR}/lib/materialx/libraries")
    file(GLOB_RECURSE mtlx_definitions CONFIGURE_DEPENDS "${mtlx_dir}/*.mtlx")
    set(usd_oracle_stamps "")
    foreach(corpus tests/fixtures/usd external/usd-assets external/usd-museum)
        if(corpus MATCHES "^external/")
            set(inputs "${CMAKE_SOURCE_DIR}/.git/modules/${corpus}/HEAD")
        else()
            file(GLOB_RECURSE inputs CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/${corpus}/*")
        endif()
        add_custom_command(OUTPUT "${usd_oracle_dir}/${corpus}.stamp"
            COMMAND ${CMAKE_COMMAND} -E env "DYLD_FALLBACK_LIBRARY_PATH=${usd_oracle_library_path}"
                "PXR_MTLX_STDLIB_SEARCH_PATHS=${mtlx_dir}"
                "${oracle_python}" -I "${CMAKE_SOURCE_DIR}/script/UsdOracle.py" "${CMAKE_SOURCE_DIR}" "${corpus}" "${usd_oracle_dir}" "${usd_core}"
            COMMAND ${CMAKE_COMMAND} -E touch "${usd_oracle_dir}/${corpus}.stamp"
            DEPENDS ${inputs} ${mtlx_definitions} "${CMAKE_SOURCE_DIR}/script/UsdOracle.py" "${MESHEDITOR_USD_ORACLE}/usd/lib/libusd_ms.dylib" "${usd_core}/pxr/__init__.py"
            COMMENT "Dumping ${corpus} through OpenUSD"
            VERBATIM)
        list(APPEND usd_oracle_stamps "${usd_oracle_dir}/${corpus}.stamp")
    endforeach()
    add_custom_target(UsdOracleDumps DEPENDS ${usd_oracle_stamps})
    add_dependencies(MeshEditorUsdTest UsdOracleDumps)
endif()

mesheditor_test(MeshEditorAudioTest SuiteMain.cpp MeshEditorAudio FastFEM::FastFEM)
target_sources(MeshEditorAudioTest PRIVATE AudioFileTest.cpp ContactModelTest.cpp ModalRenderTest.cpp ModalSolveIntegrationTest.cpp)
mesheditor_test(MeshEditorPhysicsTest SuiteMain.cpp MeshEditorPhysics rbp)
target_sources(MeshEditorPhysicsTest PRIVATE RbpBodyTest.cpp)
mesheditor_test(MeshEditorStoreTest SuiteMain.cpp MeshEditorProjectStore mesheditor_support)
target_sources(MeshEditorStoreTest PRIVATE CompressTest.cpp ProjectStoreTest.cpp StateTest.cpp)

if(MESHEDITOR_SURFACE_AUDIO)
    mesheditor_test(MeshEditorSurfaceModelTest surface/SurfaceModelTest.cpp MeshEditorAudio)
    mesheditor_test(MeshEditorSurfaceRenderTest surface/SurfaceRenderTest.cpp MeshEditorAudio)
    mesheditor_test(MeshEditorSurfaceTrackPoolTest surface/SurfaceTrackPoolTest.cpp MeshEditorAudio)
    mesheditor_test(MeshEditorContactSpringsScore surface/ContactSpringsScore.cpp MeshEditorAudio)
endif()

mesheditor_test(MeshEditorMaterialXTest MaterialXTest.cpp MeshEditorOps MaterialXGenMsl MaterialXFormat)
target_sources(MeshEditorMaterialXTest PRIVATE OpsTest.cpp MaterialXOracleTest.cpp)
target_compile_definitions(MeshEditorMaterialXTest PRIVATE
    MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}" MESHEDITOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

foreach(test MslCompile Transparency)
    set(target MeshEditor${test}Test)
    mesheditor_test(${target} ${test}Test.cpp MeshEditorMetal)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
add_dependencies(MeshEditorMslCompileTest MeshEditorShaderLibraries)

mesheditor_test(MeshEditorPipelineCacheTest PipelineCacheTest.cpp MeshEditorMetal)
set_target_properties(MeshEditorPipelineCacheTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

foreach(target IN ITEMS MeshEditorTests MeshEditorPhysicsTest)
    rbp_copy_shaders(${target})
endforeach()

mesheditor_test(MeshEditorProjectBench ProjectBench.cpp MeshEditorEditor)
add_dependencies(MeshEditorProjectBench MeshEditorShaderLibraries)
target_compile_definitions(MeshEditorProjectBench PRIVATE MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}")
rbp_copy_shaders(MeshEditorProjectBench)
mesheditor_test(MeshEditorEditBench EditBench.cpp MeshEditorEditor)
add_dependencies(MeshEditorEditBench MeshEditorPrecompilePipelines)
target_compile_definitions(MeshEditorEditBench PRIVATE MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}")
rbp_copy_shaders(MeshEditorEditBench)
mesheditor_test(MeshEditorProjectTest ProjectTest.cpp MeshEditorUi)
add_dependencies(MeshEditorProjectTest MeshEditorShaderLibraries)
target_sources(MeshEditorProjectTest PRIVATE GraphTest.cpp OperatorTest.cpp HistoryTest.cpp RayTracingTest.cpp MaterialGraphTest.cpp)
target_compile_definitions(MeshEditorProjectTest PRIVATE
    MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}" MESHEDITOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
rbp_copy_shaders(MeshEditorProjectTest)

# Configure the reference libraries on the first geometry test build. Ninja tracks subsequent changes.
set(geometry_dir "${CMAKE_CURRENT_BINARY_DIR}/geometry")
set(geometry_oracles "${geometry_dir}/libmanifold.a" "${geometry_dir}/libopensubdiv_far.a")
add_custom_command(OUTPUT "${geometry_dir}/CMakeCache.txt"
    COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" -S "${CMAKE_CURRENT_SOURCE_DIR}/geometry" -B "${geometry_dir}"
        "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}" "-DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}"
    VERBATIM)
add_custom_target(GeometryOracles
    COMMAND ${CMAKE_COMMAND} --build "${geometry_dir}" --target manifold opensubdiv_far
    DEPENDS "${geometry_dir}/CMakeCache.txt" BYPRODUCTS ${geometry_oracles})

mesheditor_test(MeshEditorGeometryTest GeometryOperationsTest.cpp MeshEditorEditor meshoptimizer ${geometry_oracles})
add_dependencies(MeshEditorGeometryTest GeometryOracles MeshEditorShaderLibraries)
target_include_directories(MeshEditorGeometryTest SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/lib/manifold/include" "${CMAKE_SOURCE_DIR}/lib/opensubdiv")
target_sources(MeshEditorGeometryTest PRIVATE ClusterLodTest.cpp ManifoldOracleTest.cpp MetalBufferTest.cpp ProgramTest.cpp SubdivisionOracleTest.cpp)
if(DEFINED oracle_python)
    target_sources(MeshEditorGeometryTest PRIVATE VolumeTest.cpp)
    target_compile_definitions(MeshEditorGeometryTest PRIVATE MESHEDITOR_VDB_PYTHON="${oracle_python}" MESHEDITOR_VDB_LIBRARIES="${usd_oracle_library_path}")
endif()
target_compile_definitions(MeshEditorGeometryTest PRIVATE MESHEDITOR_BUILD_DIR="${CMAKE_BINARY_DIR}" MESHEDITOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
rbp_copy_shaders(MeshEditorGeometryTest)
