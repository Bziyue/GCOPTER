cmake_minimum_required(VERSION 3.16)
project(SweepCorridor VERSION 0.3.0 LANGUAGES CXX)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
add_library(SweepCorridor INTERFACE)
add_library(SweepCorridor::SweepCorridor ALIAS SweepCorridor)
target_compile_features(SweepCorridor INTERFACE cxx_std_17)
target_include_directories(SweepCorridor INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(SweepCorridor INTERFACE Eigen3::Eigen)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
  option(SMOOTH_UNION_BUILD_TESTING "Build SmoothUnion tests" ${BUILD_TESTING})
endif()
add_subdirectory(smooth_union)
if(BUILD_TESTING AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    function(sweep_test name)
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE SweepCorridor)
        target_compile_options(${name} PRIVATE -UNDEBUG)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()
    sweep_test(sweep_tests tests/test.cpp tests/odr.cpp tests/queries.cpp)
    sweep_test(h3_kernel_tests tests/h3_kernel_tests.cpp)
    foreach(name IN ITEMS h3_tests h3_volume_tests h3_adaptive_tests h3_inflation_tests h3_boundary_tests)
        sweep_test(${name} tests/${name}.cpp)
    endforeach()
    sweep_test(sweep_basic examples/basic.cpp)

    set(consumer_prefix "${CMAKE_CURRENT_BINARY_DIR}/consumer-install")
    add_test(NAME consumer_install COMMAND ${CMAKE_COMMAND} --install
        "${CMAKE_CURRENT_BINARY_DIR}" --prefix "${consumer_prefix}")
    set_tests_properties(consumer_install PROPERTIES FIXTURES_SETUP package)
    add_test(NAME consumer COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer" "${CMAKE_CURRENT_BINARY_DIR}/consumer"
        --build-generator "${CMAKE_GENERATOR}" --build-config $<CONFIG>
        --build-options "-DSweepCorridor_DIR=${consumer_prefix}/lib/cmake/SweepCorridor"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DCMAKE_BUILD_TYPE=$<CONFIG>"
        --test-command consumer)
    set_tests_properties(consumer PROPERTIES FIXTURES_REQUIRED package)
endif()
include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/config.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/SweepCorridorConfig.cmake
  INSTALL_DESTINATION lib/cmake/SweepCorridor)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/SweepCorridorConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(TARGETS SweepCorridor EXPORT SweepCorridorTargets)
install(DIRECTORY include/ DESTINATION include)
install(EXPORT SweepCorridorTargets NAMESPACE SweepCorridor:: DESTINATION lib/cmake/SweepCorridor)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/SweepCorridorConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/SweepCorridorConfigVersion.cmake DESTINATION lib/cmake/SweepCorridor)
option(SWEEP_BUILD_BENCHMARKS "Build H3 regression and volume measurement tools" OFF)
if(SWEEP_BUILD_BENCHMARKS)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    add_executable(h3_benchmark benchmarks/h3_benchmark.cpp)
    target_link_libraries(h3_benchmark PRIVATE SweepCorridor OpenSSL::Crypto)
    add_executable(h3_measure benchmarks/measure.cpp)
    target_link_libraries(h3_measure PRIVATE SweepCorridor)
endif()
