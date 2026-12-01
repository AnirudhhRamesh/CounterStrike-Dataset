// Save evaluated skeletons and camera matrices beside each captured video.
#pragma once
#include <cstdint>
#include <string>

namespace rgbcap {
void capture_poses(uint64_t frame, const std::string &video_path, bool wait_for_depth = false);
void finish_pose_frame();
void finish_poses();
}
