#include "log.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace rgbcap {

namespace {
std::atomic<int> g_level{kLogInfo};
std::atomic<bool> g_initialised{false};
std::mutex g_log_mu;
std::FILE *g_log_file = nullptr;
} // namespace

void log_init() {
  bool expected = false;
  if (!g_initialised.compare_exchange_strong(expected, true))
    return;
  if (const char *env = std::getenv("RGB_CAPTURE_LOG_LEVEL")) {
    int v = std::atoi(env);
    if (v < 0)
      v = 0;
    if (v > kLogVerbose)
      v = kLogVerbose;
    g_level.store(v);
  }
  if (const char *path = std::getenv("RGB_CAPTURE_LOG_FILE")) {
    if (*path) {
      g_log_file = std::fopen(path, "a");
      if (g_log_file) {
        std::setvbuf(g_log_file, nullptr, _IOLBF, 0);
      }
    }
  }
}

LogLevel log_level() { return static_cast<LogLevel>(g_level.load()); }

void log_message(LogLevel level, const char *prefix, const char *fmt, ...) {
  if (log_level() < level)
    return;
  std::lock_guard<std::mutex> lk(g_log_mu);

  va_list ap;
  va_start(ap, fmt);
  va_list ap_file;
  va_copy(ap_file, ap);

  std::fputs(prefix, stderr);
  std::vfprintf(stderr, fmt, ap);
  std::fputc('\n', stderr);
  std::fflush(stderr);

  if (g_log_file) {
    std::fputs(prefix, g_log_file);
    std::vfprintf(g_log_file, fmt, ap_file);
    std::fputc('\n', g_log_file);
    std::fflush(g_log_file);
  }

  va_end(ap_file);
  va_end(ap);
}

} // namespace rgbcap
