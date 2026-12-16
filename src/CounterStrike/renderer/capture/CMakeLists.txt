cmake_minimum_required(VERSION 3.16)
project(CS2Capture LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Vulkan REQUIRED)
add_library(VkLayer_rgb_capture SHARED layer.cpp frame_capture.cpp poses.cpp depth.cpp log.cpp)
target_link_libraries(VkLayer_rgb_capture PRIVATE Vulkan::Vulkan lz4 dl pthread)
target_compile_options(VkLayer_rgb_capture PRIVATE -fvisibility=hidden)
# Required Vulkan loader registration; generated alongside the shared library.
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/rgb_capture.json" CONTENT "{
  \"file_format_version\": \"1.0.0\",
  \"layer\": {
    \"name\": \"VK_LAYER_counterstrike_rgb_capture\", \"type\": \"GLOBAL\",
    \"library_path\": \"/usr/local/lib/libVkLayer_rgb_capture.so\",
    \"api_version\": \"1.3.0\", \"implementation_version\": \"1\",
    \"description\": \"CS2 RGB capture\",
    \"enable_environment\": {\"ENABLE_RGB_CAPTURE\": \"1\"},
    \"disable_environment\": {\"DISABLE_RGB_CAPTURE\": \"1\"},
    \"functions\": {
      \"vkGetInstanceProcAddr\": \"rgbCapture_GetInstanceProcAddr\",
      \"vkGetDeviceProcAddr\": \"rgbCapture_GetDeviceProcAddr\"
    }
  }
}")

target_include_directories(VkLayer_rgb_capture PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/headers /usr/local/cuda/include)
target_link_directories(VkLayer_rgb_capture PRIVATE /usr/local/cuda/lib64/stubs)
target_link_libraries(VkLayer_rgb_capture PRIVATE cuda)

# NVENC SDK declarations; retain the upstream license embedded in the header.
file(DOWNLOAD https://raw.githubusercontent.com/FFmpeg/nv-codec-headers/n12.2.72.0/include/ffnvcodec/nvEncodeAPI.h
     "${CMAKE_CURRENT_BINARY_DIR}/headers/nvEncodeAPI.h" EXPECTED_HASH SHA256=4677a397e3ec5300a6b38bf49cba42bb63a922ab26f24bc63a05ed08857cba16 TLS_VERIFY ON)
