cmake_minimum_required(VERSION 3.22)
project(rmcs_auto_aim_v2)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_BUILD_TYPE "Release")
add_compile_options(-Wall -Wextra -Wpedantic -O3)

## 依赖查找
find_package(yaml-cpp REQUIRED)
find_package(OpenCV REQUIRED)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(_default_detector_backend QNN)
else()
    set(_default_detector_backend OPENVINO)
endif()
set(RMCS_AUTO_AIM_BACKEND "${_default_detector_backend}" CACHE STRING "Detector backend: OPENVINO or QNN")
set_property(CACHE RMCS_AUTO_AIM_BACKEND PROPERTY STRINGS OPENVINO QNN)
if(RMCS_AUTO_AIM_BACKEND STREQUAL "OPENVINO")
    find_package(OpenVINO REQUIRED)
    set(DETECTOR_RUNTIME openvino::runtime)
elseif(RMCS_AUTO_AIM_BACKEND STREQUAL "QNN")
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include" /opt/onnxruntime-qnn/include REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib" /opt/onnxruntime-qnn/lib REQUIRED)
    add_library(rmcs_onnxruntime SHARED IMPORTED)
    set_target_properties(rmcs_onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
    set(DETECTOR_RUNTIME rmcs_onnxruntime)
else()
    message(FATAL_ERROR "Unknown RMCS_AUTO_AIM_BACKEND: ${RMCS_AUTO_AIM_BACKEND}")
endif()

## mvs-usb3-core 是海康 MVS 的 usb3-only 版本，find.cmake 由 Dockerfile 生成
if(CMAKE_SYSROOT)
    set(HIK_MVS_SDK_ROOT "${CMAKE_SYSROOT}/opt/mvs-usb3-core")
else()
    set(HIK_MVS_SDK_ROOT "/opt/mvs-usb3-core")
endif()

find_package(MVSUSB3Core REQUIRED CONFIG
    PATHS "${HIK_MVS_SDK_ROOT}" NO_DEFAULT_PATH
)

## ROS2 相关依赖
find_package(type_description_interfaces REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pluginlib REQUIRED)

find_package(rmcs_msgs REQUIRED)
find_package(rmcs_executor REQUIRED)
find_package(rmcs_description REQUIRED)
find_package(fast_tf REQUIRED)
find_package(rmcs_utility REQUIRED)


set(AUTO_AIM_COMPONENT
    ${PROJECT_SOURCE_DIR}/src/component.cpp
    ${PROJECT_SOURCE_DIR}/src/io/capturer/capturer.cpp
    ${PROJECT_SOURCE_DIR}/src/io/recorder/recorder.cpp
    ${PROJECT_SOURCE_DIR}/src/io/recorder/player.cpp
    ${PROJECT_SOURCE_DIR}/src/io/recorder/video_player.cpp
)

## 代码资源搜索
file(GLOB_RECURSE AUTO_AIM_UTILITY
    CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/utility/*.cpp
    ${PROJECT_SOURCE_DIR}/src/utility/*.cc
)
file(GLOB_RECURSE AUTO_AIM_KERNEL
    CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/kernel/*.cpp
    ${PROJECT_SOURCE_DIR}/src/kernel/*.cc
)
file(GLOB_RECURSE AUTO_AIM_MODULE
    CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/module/*.cpp
    ${PROJECT_SOURCE_DIR}/src/module/*.cc
)
if(RMCS_AUTO_AIM_BACKEND STREQUAL "QNN")
    list(REMOVE_ITEM AUTO_AIM_MODULE "${PROJECT_SOURCE_DIR}/src/module/detector/armor_detection.cpp")
else()
    list(REMOVE_ITEM AUTO_AIM_MODULE "${PROJECT_SOURCE_DIR}/src/module/detector/armor_detection_qnn.cpp")
endif()

## 基础设施: utility
add_library(
    ${PROJECT_NAME}_utility SHARED
    ${AUTO_AIM_UTILITY}
)
target_include_directories(
    ${PROJECT_NAME}_utility
    PUBLIC
    ${PROJECT_SOURCE_DIR}/src/
    ${rmcs_msgs_INCLUDE_DIRS}
    PRIVATE
    ${visualization_msgs_INCLUDE_DIRS}
    ${geometry_msgs_INCLUDE_DIRS}
    ${std_msgs_INCLUDE_DIRS}
    ${tf2_ros_INCLUDE_DIRS}
)
target_link_libraries(
    ${PROJECT_NAME}_utility
    PUBLIC
    yaml-cpp::yaml-cpp
    ament_index_cpp::ament_index_cpp
    rclcpp::rclcpp
    ${OpenCV_LIBS}
    ${rmcs_msgs_LIBRARIES}
    PRIVATE
    ${visualization_msgs_LIBRARIES}
    ${geometry_msgs_LIBRARIES}
    ${std_msgs_LIBRARIES}
    ${tf2_ros_LIBRARIES}
)

## 核心构建: kernel and module
add_library(
    ${PROJECT_NAME}_kernel SHARED
    ${AUTO_AIM_KERNEL}
)
target_include_directories(
    ${PROJECT_NAME}_kernel
    PUBLIC
    ${PROJECT_SOURCE_DIR}/src/
)
target_link_libraries(
    ${PROJECT_NAME}_kernel
    PUBLIC
    ${PROJECT_NAME}_utility
)
if(RMCS_AUTO_AIM_BACKEND STREQUAL "QNN")
    target_compile_definitions(${PROJECT_NAME}_kernel PRIVATE RMCS_AUTO_AIM_QNN=1)
endif()

add_library(
    ${PROJECT_NAME}_module SHARED
    ${AUTO_AIM_MODULE}
)
target_include_directories(
    ${PROJECT_NAME}_module
    PUBLIC
    ${PROJECT_SOURCE_DIR}/src/
)
target_link_libraries(
    ${PROJECT_NAME}_module
    PUBLIC
    ${PROJECT_NAME}_utility
    ${DETECTOR_RUNTIME}
)

## 组件构建: component
set_source_files_properties(
    src/component.cpp
    PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations"
)
add_library(
    ${PROJECT_NAME}_component SHARED
    ${AUTO_AIM_COMPONENT}
)
target_include_directories(
    ${PROJECT_NAME}_component
    PRIVATE
    ${rmcs_utility_INCLUDE_DIRS}
    ${rmcs_description_INCLUDE_DIRS}
    ${rmcs_executor_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    ${PROJECT_NAME}_component
    ${PROJECT_NAME}_kernel
    ${PROJECT_NAME}_module
    MVSUSB3Core::MVSUSB3Core
    ${rmcs_executor_LIBRARIES}
)

## 安装配置
install(
    TARGETS
    ${PROJECT_NAME}_component
    ${PROJECT_NAME}_kernel
    ${PROJECT_NAME}_module
    ${PROJECT_NAME}_utility
    DESTINATION
    lib/
)
if(RMCS_AUTO_AIM_BACKEND STREQUAL "QNN")
    # Preserve the shared config; only the installed ARM64 profile selects QNN.
    add_executable(qnn_detector_smoke tool/cxx/qnn_detector_smoke.cpp)
    target_link_libraries(qnn_detector_smoke PRIVATE ${PROJECT_NAME}_module)
    install(TARGETS qnn_detector_smoke DESTINATION lib/${PROJECT_NAME})
    install(FILES config/detector-qnn.yaml DESTINATION share/${PROJECT_NAME})
    if(NOT RMCS_QNN_MODEL OR NOT EXISTS "${RMCS_QNN_MODEL}")
        message(FATAL_ERROR "QNN build requires -DRMCS_QNN_MODEL=/path/to/shenzhen-0526-htp.w8a16.onnx")
    endif()
    install(FILES "${RMCS_QNN_MODEL}" DESTINATION share/${PROJECT_NAME})
    get_filename_component(_ort_lib_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    install(DIRECTORY "${_ort_lib_dir}/" DESTINATION lib
        FILES_MATCHING PATTERN "libonnxruntime*.so*")
endif()
install(
    DIRECTORY
    config/
    models/
    DESTINATION
    share/${PROJECT_NAME}
)

## plugins for rmcs_executor
pluginlib_export_plugin_description_file(
    rmcs_executor plugins.xml
)

find_package(ament_cmake REQUIRED)
if(BUILD_TESTING AND RMCS_AUTO_AIM_BACKEND STREQUAL "OPENVINO")
    add_subdirectory(test)
endif()

ament_package()
