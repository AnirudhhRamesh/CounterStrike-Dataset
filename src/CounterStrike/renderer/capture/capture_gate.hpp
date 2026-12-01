#pragma once
#include <fstream>
#include <string>
#include <sys/stat.h>

// Read only new log text each frame to track when recording starts and stops.
struct CaptureGate {
  struct State {
    bool armed = false;
    bool open = false;
    std::string path;
  } committed, current;
  std::string pending;
  struct stat previous{};
  bool initialized = false;

  static void parse(const std::string &line, State &state) {
    const std::string command_prefix = "Executing: cs2vulkan_arm_capture ";
    auto position = line.find(command_prefix);
    if (position != std::string::npos) {
      state.armed = true;
      state.path = line.substr(position + command_prefix.size());
    }
    if (line.find("Executing: cs2vulkan_capture_gate_on") != std::string::npos)
      state.open = true;
    if (line.find("Executing: cs2vulkan_capture_gate_off") != std::string::npos)
      state.open = false;
  }

  bool poll(const char *path) {
    struct stat observed{};
    if (stat(path, &observed) != 0) {
      *this = CaptureGate{};
      return false;
    }

    if (initialized && observed.st_ino == previous.st_ino &&
        observed.st_dev == previous.st_dev && observed.st_size == previous.st_size &&
        observed.st_mtim.tv_sec == previous.st_mtim.tv_sec &&
        observed.st_mtim.tv_nsec == previous.st_mtim.tv_nsec)
      return current.armed && current.open;

    // Start from the beginning when CSDM replaces or clears its log.
    bool restart = !initialized || observed.st_ino != previous.st_ino ||
                   observed.st_dev != previous.st_dev || observed.st_size <= previous.st_size;
    std::ifstream log(path, std::ios::binary);
    if (!log) {
      *this = CaptureGate{};
      return false;
    }

    auto offset = restart ? 0 : previous.st_size;
    if (restart) {
      committed = State{};
      pending.clear();
    }

    log.seekg(offset);
    std::string added(static_cast<size_t>(observed.st_size - offset), '\0');
    log.read(added.data(), added.size());
    // Start over next frame if the file was shortened while we were reading it.
    if (log.gcount() != static_cast<std::streamsize>(added.size())) {
      *this = CaptureGate{};
      return false;
    }

    // Keep an unfinished line so its remaining text can arrive on the next frame.
    pending += added;
    size_t begin = 0, end;
    while ((end = pending.find('\n', begin)) != std::string::npos) {
      parse(pending.substr(begin, end - begin), committed);
      begin = end + 1;
    }
    pending.erase(0, begin);
    current = committed;
    // Read the last line too, even if the writer has not added its newline yet.
    if (!pending.empty()) parse(pending, current);
    previous = observed;
    initialized = true;
    return current.armed && current.open;
  }
};
