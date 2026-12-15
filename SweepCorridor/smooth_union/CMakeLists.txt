cmake_minimum_required(VERSION 3.16)
project(SmoothUnion VERSION 1.0.0 LANGUAGES CXX)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
include(cmake/SplineDependency.cmake)
_smooth_union_find_spline()

add_library(SmoothUnion INTERFACE)
add_library(SmoothUnion::SmoothUnion ALIAS SmoothUnion)
target_compile_features(SmoothUnion INTERFACE cxx_std_20)
target_include_directories(SmoothUnion INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${SMOOTH_UNION_SPLINE_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include/SmoothUnion/vendor>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(SmoothUnion INTERFACE Eigen3::Eigen)

include(CMakePackageConfigHelpers)
set(package_dir lib/cmake/SmoothUnion)
configure_package_config_file(cmake/config.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/SmoothUnionConfig.cmake"
    INSTALL_DESTINATION "${package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/SmoothUnionConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(TARGETS SmoothUnion EXPORT SmoothUnionTargets)
install(DIRECTORY include/ DESTINATION include)
install(FILES "${SMOOTH_UNION_SPLINE_INCLUDE_DIR}/SplineTrajectory/SplineTrajectory.hpp"
    "${SMOOTH_UNION_SPLINE_INCLUDE_DIR}/SplineTrajectory/SplineConvexHull.hpp"
    DESTINATION include/SmoothUnion/vendor/SplineTrajectory)
install(FILES "${SMOOTH_UNION_SPLINE_NOTICES_FILE}"
    DESTINATION share/SmoothUnion RENAME THIRD_PARTY_NOTICES.md)
install(FILES LICENSE DESTINATION share/SmoothUnion)
install(EXPORT SmoothUnionTargets NAMESPACE SmoothUnion:: DESTINATION "${package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SmoothUnionConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/SmoothUnionConfigVersion.cmake" DESTINATION "${package_dir}")

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    option(SMOOTH_UNION_BUILD_TESTING "Build SmoothUnion tests" ${BUILD_TESTING})
else()
    option(SMOOTH_UNION_BUILD_TESTING "Build SmoothUnion tests" OFF)
endif()
if(BUILD_TESTING AND SMOOTH_UNION_BUILD_TESTING)
    function(smooth_union_test name)
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE SmoothUnion::SmoothUnion)
        target_compile_options(${name} PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()
    smooth_union_test(smooth_union_tests tests/smooth_union_tests.cpp tests/smooth_union_odr.cpp)
    smooth_union_test(smooth_union_map_tests tests/obstacle_map_tests.cpp)
    smooth_union_test(spline_init_tests tests/spline_init_tests.cpp)
    smooth_union_test(smooth_union_basic examples/basic.cpp)
    set(prefix "${CMAKE_CURRENT_BINARY_DIR}/consumer-install")
    add_test(NAME smooth_union_install COMMAND ${CMAKE_COMMAND} --install
        "${CMAKE_CURRENT_BINARY_DIR}" --prefix "${prefix}")
    set_tests_properties(smooth_union_install PROPERTIES FIXTURES_SETUP smooth_union_package)
    add_test(NAME smooth_union_dependencies COMMAND ${CMAKE_COMMAND}
        "-Dmodule=${CMAKE_CURRENT_SOURCE_DIR}" "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/dependency-test"
        "-Dnotices=${SMOOTH_UNION_SPLINE_NOTICES_FILE}" "-Dprefix=${prefix}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/dependencies.cmake")
    set_tests_properties(smooth_union_dependencies PROPERTIES FIXTURES_REQUIRED smooth_union_package)
    add_test(NAME smooth_union_consumer COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer" "${CMAKE_CURRENT_BINARY_DIR}/consumer"
        --build-generator "${CMAKE_GENERATOR}" --build-config $<CONFIG>
        --build-options "-DSmoothUnion_DIR=${prefix}/${package_dir}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DCMAKE_BUILD_TYPE=$<CONFIG>"
        "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
        --test-command smooth_consumer)
    set_tests_properties(smooth_union_consumer PROPERTIES FIXTURES_REQUIRED smooth_union_package)
endif()
