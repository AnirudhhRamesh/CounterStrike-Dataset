"""Compare incremental capture commands with reading the complete log."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("g++"), "g++ is required to check the native log reader")
class CaptureGateTests(unittest.TestCase):
    def test_appends_partial_lines_truncation_replacement_and_missing_file(self):
        capture = Path(__file__).resolve().parents[2] / "src/CounterStrike/renderer/capture"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "check.cpp"
            source.write_text(r'''
#include "capture_gate.hpp"
#include <cassert>
#include <cstdio>
#include <filesystem>

int main(int argc, char **argv) {
  std::filesystem::path path = argv[1];
  CaptureGate gate;
  auto check = [&]() {
    std::ifstream log(path);
    std::string line;
    CaptureGate::State expected;
    while (std::getline(log, line)) CaptureGate::parse(line, expected);
    assert(gate.poll(path.c_str()) == (expected.armed && expected.open));
    assert(gate.current.path == expected.path);
  };
  auto append = [&](const std::string &text) {
    std::ofstream(path, std::ios::app) << text;
    check();
    check();
  };

  check();
  append("[100] Executing: cs2vulkan_arm_capture /tmp/first.h264\n");
  append("[101] Executing: cs2vulkan_capture_gate_");
  append("on");
  append("\nordinary log line\n");
  append("[103] Executing: cs2vulkan_capture_gate_off\n");
  append("[104] Executing: cs2vulkan_arm_capture /tmp/second.h264\n");
  append("[105] Executing: cs2vulkan_capture_gate_on\n[106] Executing: cs2vulkan_capture_gate_off\n");
  append("[107] Executing: cs2vulkan_capture_gate_on\n");

  std::ofstream(path, std::ios::trunc).close();
  check();
  append("[200] Executing: cs2vulkan_capture_gate_on\n");
  append("[201] Executing: cs2vulkan_arm_capture /tmp/third.h264\n");
  auto replacement = path.string() + ".new";
  std::ofstream(replacement) << "[300] Executing: cs2vulkan_arm_capture /tmp/replaced.h264\n";
  std::filesystem::rename(replacement, path);
  check();
  append("[301] Executing: cs2vulkan_capture_gate_on\n");
  std::filesystem::remove(path);
  check();
  append("[400] Executing: cs2vulkan_arm_capture /tmp/recreated.h264\n");
  append("[401] Executing: cs2vulkan_capture_gate_on\n");
}
''')
            binary = root / "check"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-I", str(capture), str(source), "-o", str(binary)], check=True, capture_output=True)
            subprocess.run([str(binary), str(root / "csdm.log")], check=True, capture_output=True)
