// Minimal stderr logger for the rgb-capture layer.
//
// Logging is gated by RGB_CAPTURE_LOG_LEVEL: 0=silent, 1=errors, 2=info,
// 3=verbose (per-frame). Default 2.

#pragma once

#include <cstdarg>

namespace rgbcap {

enum LogLevel { kLogSilent = 0, kLogError = 1, kLogInfo = 2, kLogVerbose = 3 };

void log_init();
LogLevel log_level();
void log_message(LogLevel level, const char *prefix, const char *fmt, ...);

#define RGBCAP_LOG_ERROR(...)                                                  \
  do {                                                                         \
    if (::rgbcap::log_level() >= ::rgbcap::kLogError) {                        \
      ::rgbcap::log_message(::rgbcap::kLogError, "[rgb-cap E] ", __VA_ARGS__); \
    }                                                                          \
  } while (0)

#define RGBCAP_LOG_INFO(...)                                                   \
  do {                                                                         \
    if (::rgbcap::log_level() >= ::rgbcap::kLogInfo) {                         \
      ::rgbcap::log_message(::rgbcap::kLogInfo, "[rgb-cap I] ", __VA_ARGS__);  \
    }                                                                          \
  } while (0)

#define RGBCAP_LOG_VERBOSE(...)                                                \
  do {                                                                         \
    if (::rgbcap::log_level() >= ::rgbcap::kLogVerbose) {                      \
      ::rgbcap::log_message(::rgbcap::kLogVerbose, "[rgb-cap V] ",             \
                            __VA_ARGS__);                                      \
    }                                                                          \
  } while (0)

} // namespace rgbcap
