// Capture the game's depth image alongside the corresponding RGB frame.
#pragma once
#include "common.hpp"
#include <string>

namespace rgbcap {
bool depth_enabled();
PFN_vkVoidFunction depth_hook(const char *name);
void initialise_depth(DeviceData &device);
void copy_depth(DeviceData &device, uint32_t width, uint32_t height);
void save_depth(DeviceData &device, uint64_t frame, const std::string &video_path);
void finish_depth(DeviceData &device);
void shutdown_depth(DeviceData &device);
}
