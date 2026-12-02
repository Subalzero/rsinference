cmake_minimum_required(VERSION 3.16)

project(rsinference VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Shared libraries need PIC; harmless for static builds on Windows.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
include(GenerateExportHeader)
include(CMakePackageConfigHelpers)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(INFERTENSORRT_BUILD_SHARED "Build infertensorrt as a shared library (DLL)" ON)
option(INFEROPENVINO_BUILD_SHARED "Build infertensorrt as a shared library (DLL)" ON)
option(BUILD_EXAMPLES "Build example applications" ON)

if(INFERTENSORRT_BUILD_SHARED)
    set(INFERTENSORRT_LIBRARY_TYPE SHARED)
else()
    set(INFERTENSORRT_LIBRARY_TYPE STATIC)
endif()

if(INFEROPENVINO_BUILD_SHARED)
    set(INFEROPENVINO_LIBRARY_TYPE SHARED)
else()
    set(INFEROPENVINO_LIBRARY_TYPE STATIC)
endif()

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
# Library sources live in src/ (recursively), public headers in include/.
# src/main.cpp is reserved for the optional standalone executable below.
file(GLOB_RECURSE INFERTENSORRT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tensorrt/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/helpers/*.cpp"
)

file(GLOB_RECURSE INFEROPENVINO_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/openvino/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/helpers/*.cpp"
)
list(REMOVE_ITEM INFERTENSORRT_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
# src/samples/ holds standalone executables, not library sources.
list(FILTER INFERTENSORRT_SOURCES EXCLUDE REGEX "/src/samples/")

file(GLOB_RECURSE INFERTENSORRT_PUBLIC_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
)
file(GLOB_RECURSE INFEROPENVINO_PUBLIC_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
)

# A DLL target needs at least one translation unit. Until the first real source
# is added, build a harmless placeholder so the template configures as-is.
if(NOT INFERTENSORRT_SOURCES)
    message(STATUS "infertensorrt: no sources in src/, using a placeholder TU")
    set(INFERTENSORRT_PLACEHOLDER "${CMAKE_CURRENT_BINARY_DIR}/infertensorrt_placeholder.cpp")
    if(NOT EXISTS "${INFERTENSORRT_PLACEHOLDER}")
        file(WRITE "${INFERTENSORRT_PLACEHOLDER}"
            "// Auto-generated placeholder so the DLL target has a source file\n"
            "// and produces an import library. Add real sources under src/ and\n"
            "// this file is no longer used.\n"
            "#include \"infertensorrt/export.h\"\n"
            "\n"
            "extern \"C\" INFERTENSORRT_EXPORT int infertensorrt_placeholder_anchor(void)\n"
            "{\n"
            "    return 0;\n"
            "}\n")
    endif()
    list(APPEND INFERTENSORRT_SOURCES "${INFERTENSORRT_PLACEHOLDER}")
endif()

# ---------------------------------------------------------------------------
# NVIDIA TensorRT sample helpers
# ---------------------------------------------------------------------------
set(TRT_SAMPLES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/tensorrt-samples")

set(TRT_SAMPLES_SOURCES
    "${TRT_SAMPLES_DIR}/common/logger.cpp"
    "${TRT_SAMPLES_DIR}/common/sampleUtils.cpp"
    "${TRT_SAMPLES_DIR}/utils/cacheUtils.cpp"
    "${TRT_SAMPLES_DIR}/utils/fileLock.cpp"
)

if(MSVC)
    # getopt implementation used by argsParser.h.
    list(APPEND TRT_SAMPLES_SOURCES "${TRT_SAMPLES_DIR}/common/getopt.c")
endif()

# ----------------------------------------------------------------------------
# Required dependencies
# ----------------------------------------------------------------------------
find_package(OpenCV CONFIG REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(GTest REQUIRED)
find_package(nlohmann_json)

# Prefer CUDAToolkit over the deprecated FindCUDA module.
if(DEFINED CUDA_TOOLKIT_ROOT_DIR AND NOT DEFINED CUDAToolkit_ROOT)
    set(CUDAToolkit_ROOT "${CUDA_TOOLKIT_ROOT_DIR}")
endif()
find_package(CUDAToolkit REQUIRED)

# TensorRT ships version-suffixed libraries (nvinfer_11.lib, libnvinfer.so.11),
# so resolve the major version from its headers.
if(NOT TENSORRT_DIR AND DEFINED ENV{TENSORRT_DIR})
    set(TENSORRT_DIR "$ENV{TENSORRT_DIR}")
endif()

if(TENSORRT_DIR)
    if(NOT EXISTS "${TENSORRT_DIR}/include/NvInferVersion.h")
        message(FATAL_ERROR
            "TENSORRT_DIR is set to '${TENSORRT_DIR}', but include/NvInferVersion.h was not found. "
            "Point TENSORRT_DIR at the TensorRT root directory.")
    endif()
    file(READ "${TENSORRT_DIR}/include/NvInferVersion.h" _trt_version_header)
    if(_trt_version_header MATCHES "TRT_MAJOR_ENTERPRISE[ \t]+([0-9]+)")
        set(_trt_major "${CMAKE_MATCH_1}")
    endif()
else()
    message(WARNING "TENSORRT_DIR is not set; TensorRT headers and libraries will not be available.")
endif()

# OpenVINO is optional, but if the user has it installed, prefer the CMake config over the deprecated FindOpenVINO module.
if(NOT OPENVINO_DIR AND DEFINED ENV{OPENVINO_DIR})
    set(OPENVINO_DIR "$ENV{OPENVINO_DIR}")
endif()
set(INFEROPENVINO_FOUND FALSE)
# Backslashes in a Windows path would be re-parsed as escapes by the vcpkg find_package wrapper.
if(OPENVINO_DIR)
    file(TO_CMAKE_PATH "${OPENVINO_DIR}" OPENVINO_DIR)
endif()
find_package(OpenVINO QUIET CONFIG HINTS "${OPENVINO_DIR}/cmake")
if(OpenVINO_FOUND)
    set(INFEROPENVINO_FOUND TRUE)
else()
    message(STATUS "OpenVINO was not found; inferopenvino will not be built.")
endif()

# ---------------------------------------------------------------------------
# Library (DLL on Windows, .so/.dylib elsewhere)
# ---------------------------------------------------------------------------
add_library(infertensorrt ${INFERTENSORRT_LIBRARY_TYPE})
add_library(infertensorrt::infertensorrt ALIAS infertensorrt)
if(INFERTENSORRT_BUILD_SHARED)
    target_compile_definitions(infertensorrt PRIVATE INFERTENSORRT_BUILD)
else()
    target_compile_definitions(infertensorrt PUBLIC INFERTENSORRT_STATIC)
endif()

target_sources(infertensorrt PRIVATE
    ${INFERTENSORRT_SOURCES}
    ${TRT_SAMPLES_SOURCES}
)

target_include_directories(infertensorrt
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/public>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/tensorrt"
        # NVIDIA TensorRT sample helpers (common.h, logger.h, ...).
        "${TRT_SAMPLES_DIR}/common"
        # Lets common.h resolve "utils/cacheUtils.h".
        "${TRT_SAMPLES_DIR}"
)

target_link_libraries(infertensorrt
    PRIVATE
        CUDA::cudart
        nlohmann_json::nlohmann_json
)

# Enable the ONNX parser parts of the TensorRT sample headers
# (parserOnnxConfig.h / sampleEntrypoints.h are guarded by this macro).
target_compile_definitions(infertensorrt PRIVATE TRT_BUILD_ONNX_PARSER=1)

if(TENSORRT_DIR)
    target_include_directories(infertensorrt PRIVATE "${TENSORRT_DIR}/include")

    # Kept in a variable so sample executables can link the same libraries.
    set(INFERTENSORRT_TRT_LIBRARIES)

    foreach(_trt_component nvinfer nvinfer_plugin nvonnxparser)
        if(_trt_major)
            set(_trt_names "${_trt_component}_${_trt_major}" "${_trt_component}")
        else()
            set(_trt_names "${_trt_component}")
        endif()
        find_library(_trt_${_trt_component}_library
            NAMES ${_trt_names}
            PATHS "${TENSORRT_DIR}/lib"
            NO_DEFAULT_PATH
        )
        if(_trt_${_trt_component}_library)
            list(APPEND INFERTENSORRT_TRT_LIBRARIES "${_trt_${_trt_component}_library}")
        else()
            message(WARNING "TensorRT component '${_trt_component}' not found under ${TENSORRT_DIR}/lib")
        endif()
    endforeach()

    target_link_libraries(infertensorrt PRIVATE ${INFERTENSORRT_TRT_LIBRARIES})
endif()

set_target_properties(infertensorrt PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    # Keep the DLL/import-library name stable for downstream consumers.
    OUTPUT_NAME "infertensorrt"
)

# Generates include/infertensorrt/export.h (build tree) with
# INFERTENSORRT_EXPORT / INFERTENSORRT_NO_EXPORT macros. Annotate every public
# function or class you want visible from the DLL with INFERTENSORRT_EXPORT.
generate_export_header(infertensorrt
    BASE_NAME INFERTENSORRT
    EXPORT_MACRO_NAME INFERTENSORRT_EXPORT
    EXPORT_FILE_NAME "${CMAKE_CURRENT_BINARY_DIR}/include/infertensorrt/export.h"
)
# ------------------------------------------------------------------------------
# OpenVINO library (DLL on Windows, .so/.dylib elsewhere)
# ------------------------------------------------------------------------------
if(INFEROPENVINO_FOUND)
    add_library(inferopenvino ${INFEROPENVINO_LIBRARY_TYPE})
    add_library(inferopenvino::inferopenvino ALIAS inferopenvino)
    if(INFEROPENVINO_BUILD_SHARED)
        target_compile_definitions(inferopenvino PRIVATE INFEROPENVINO_BUILD)
    else()
        target_compile_definitions(inferopenvino PUBLIC INFEROPENVINO_STATIC)
    endif()

target_sources(inferopenvino PRIVATE
    ${INFEROPENVINO_SOURCES}
)

target_include_directories(inferopenvino
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/public>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/openvino"
)

target_link_libraries(inferopenvino
    PRIVATE
        openvino::runtime
        nlohmann_json::nlohmann_json
)

set_target_properties(inferopenvino PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    # Keep the DLL/import-library name stable for downstream consumers.
    OUTPUT_NAME "inferopenvino"
)

# Generates include/infertensorrt/export.h (build tree) with
# INFERTENSORRT_EXPORT / INFERTENSORRT_NO_EXPORT macros. Annotate every public
# function or class you want visible from the DLL with INFERTENSORRT_EXPORT.
    generate_export_header(inferopenvino
        BASE_NAME INFEROPENVINO
        EXPORT_MACRO_NAME INFEROPENVINO_EXPORT
        EXPORT_FILE_NAME "${CMAKE_CURRENT_BINARY_DIR}/include/inferopenvino/export.h"
    )
endif()

# ---------------------------------------------------------------------------
# Optional executable for local development
# ---------------------------------------------------------------------------
# Copy the DLL next to a consumer executable so it can be run from the build tree.
function(infertensorrt_copy_runtime target)
    if(WIN32 AND INFERTENSORRT_BUILD_SHARED)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:infertensorrt>"
                "$<TARGET_FILE_DIR:${target}>"
            VERBATIM)
    endif()
endfunction()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(infertensorrt_app src/main.cpp)
    target_link_libraries(infertensorrt_app PRIVATE infertensorrt)
    infertensorrt_copy_runtime(infertensorrt_app)
endif()

# ---------------------------------------------------------------------------
# Optional example targets
# ---------------------------------------------------------------------------
if(BUILD_EXAMPLES)
    file(GLOB EXAMPLE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp")
    foreach(example_src IN LISTS EXAMPLE_SOURCES)
        get_filename_component(example_name "${example_src}" NAME_WE)
        add_executable(${example_name} "${example_src}")
        target_link_libraries(${example_name} PRIVATE infertensorrt)
        infertensorrt_copy_runtime(${example_name})
    endforeach()
endif()

# ---------------------------------------------------------------------------
# TensorRT face detection sample (webcam + OpenCV)
# ---------------------------------------------------------------------------
if(BUILD_EXAMPLES AND TENSORRT_DIR)
    add_executable(tensorrtfacedetecttest
        "${CMAKE_CURRENT_SOURCE_DIR}/src/samples/tensorrtfacedetecttest.cpp"
        # TensorRTRunner is a private implementation detail and is not exported
        # from the DLL, so compile it into the sample directly.
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tensorrt/tensorrtrunner.cpp"
        # Device buffer storage, used by TensorRTRunner.
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tensorrt/devicebuffer.cpp"
        ${TRT_SAMPLES_SOURCES}
    )

    target_include_directories(tensorrtfacedetecttest PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/public"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/tensorrt"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${TRT_SAMPLES_DIR}/common"
        "${TRT_SAMPLES_DIR}"
        "${TENSORRT_DIR}/include"
    )

    target_compile_definitions(tensorrtfacedetecttest PRIVATE
        # devicebuffer.cpp defines the C buffer functions in this executable, so
        # they must not be declared __declspec(dllimport) here (error C2491).
        INFERTENSORRT_STATIC
        TRT_BUILD_ONNX_PARSER=1
        "INFERTENSORRT_DEFAULT_MODEL_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/../models/version-RFB-640.onnx\""
    )

    target_link_libraries(tensorrtfacedetecttest PRIVATE
        CUDA::cudart
        ${INFERTENSORRT_TRT_LIBRARIES}
        ${OpenCV_LIBS}
    )
endif()

# ---------------------------------------------------------------------------
# Unit tests (CTest + GoogleTest)
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
    file(GLOB INFERTENSORRT_TEST_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
    )
    if(INFERTENSORRT_TEST_SOURCES)
        add_executable(infertensorrt_tests ${INFERTENSORRT_TEST_SOURCES})
        target_include_directories(infertensorrt_tests
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/public"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        target_link_libraries(infertensorrt_tests
            PRIVATE infertensorrt GTest::gtest GTest::gtest_main
        )
        infertensorrt_copy_runtime(infertensorrt_tests)
        add_test(NAME rsinference_ffi COMMAND infertensorrt_tests)
        # The DLL loads nvinfer_11.dll / nvonnxparser_11.dll at start-up; make
        # sure the TensorRT runtime directory is on PATH for the test process.
        if(TENSORRT_DIR)
            set_tests_properties(rsinference_ffi PROPERTIES
                ENVIRONMENT "PATH=${TENSORRT_DIR}\\bin\;$ENV{PATH}"
            )
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Install / export
# ---------------------------------------------------------------------------
install(TARGETS infertensorrt
    EXPORT infertensorrtTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

if(INFEROPENVINO_FOUND)
    install(TARGETS inferopenvino
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/inferopenvino/export.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/inferopenvino"
    )
endif()

set(INFEROPENVINO_HEADER_EXCLUDE)
if(NOT INFEROPENVINO_FOUND)
    set(INFEROPENVINO_HEADER_EXCLUDE PATTERN "openvino" EXCLUDE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
        # include/tensorrt is private implementation detail.
        PATTERN "tensorrt" EXCLUDE
        ${INFEROPENVINO_HEADER_EXCLUDE}
    )
endif()

# Export header is generated, so install it explicitly.
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/infertensorrt/export.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/infertensorrt"
)

set(INFERTENSORRT_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/infertensorrt")

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/infertensorrtConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(EXPORT infertensorrtTargets
    FILE infertensorrtConfig.cmake
    NAMESPACE infertensorrt::
    DESTINATION "${INFERTENSORRT_CMAKE_DIR}"
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/infertensorrtConfigVersion.cmake"
    DESTINATION "${INFERTENSORRT_CMAKE_DIR}"
)
