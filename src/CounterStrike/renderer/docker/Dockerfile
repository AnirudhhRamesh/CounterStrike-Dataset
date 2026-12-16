FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS capture-build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ libvulkan-dev liblz4-dev ca-certificates && rm -rf /var/lib/apt/lists/*
COPY src/CounterStrike/renderer/capture/ /build/capture/
RUN cmake -S /build/capture -B /build/output -DCMAKE_BUILD_TYPE=Release && cmake --build /build/output -j4

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    NVIDIA_DRIVER_CAPABILITIES=all

# Keep the runtime libraries from the existing working Steam/CS2 image.
RUN dpkg --add-architecture i386 && apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl procps psmisc \
    dbus dbus-x11 x11-utils x11-xserver-utils xauth xdotool openbox xvfb \
    pulseaudio pulseaudio-utils \
    libvulkan1 vulkan-tools mesa-vulkan-drivers liblz4-1 \
    libx11-6 libxext6 libxrandr2 libxcursor1 libxi6 libxtst6 libxss1 \
    libnss3 libasound2t64 libsdl2-2.0-0 libfreetype6 libfontconfig1 \
    libgl1 libglx0 libglu1-mesa libegl1 libgbm1 libdbus-1-3 \
    libc6:i386 libstdc++6:i386 libgcc-s1:i386 \
    libx11-6:i386 libxext6:i386 libxrandr2:i386 libxi6:i386 libxtst6:i386 \
    libgtk2.0-0t64:i386 libnss3:i386 libasound2t64:i386 libpulse0:i386 \
    libcurl4t64:i386 libgl1:i386 libglx0:i386 libgl1-mesa-dri:i386 \
    libpipewire-0.3-0t64:i386 libxcb-res0:i386 libopenal1:i386 \
    libsm6:i386 libice6:i386 libsdl2-2.0-0:i386 libva2:i386 \
    libvdpau1:i386 libnm0:i386 \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg python3 && rm -rf /var/lib/apt/lists/*

# Pinned upstream CSDM playback controller (no GUI/database dependency).
RUN mkdir -p /usr/local/lib/csdm && curl -fL https://raw.githubusercontent.com/akiver/cs-demo-manager/5e36e4a08da6529037abb76a96f98100864ca504/static/cs2/libserver.so -o /usr/local/lib/csdm/libserver.so \
    && echo "c6bab67a072f83d7ec8e57c1fe243179e267bd9631cb4ee2d9cbf192cea86780  /usr/local/lib/csdm/libserver.so" | sha256sum -c -
COPY src/CounterStrike/renderer/csdm/ /usr/local/lib/csdm/
RUN cd /usr/local/lib/csdm && sha256sum -c SHA256SUMS
COPY --from=capture-build /build/output/libVkLayer_rgb_capture.so /usr/local/lib/
COPY --from=capture-build /build/output/rgb_capture.json /usr/share/vulkan/implicit_layer.d/

# Install the Python project normally, using the same locked renderer dependencies.
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /opt/counterstrike/
COPY configs/ /opt/counterstrike/configs/
COPY src/CounterStrike/ /opt/counterstrike/src/CounterStrike/

RUN UV_PROJECT_ENVIRONMENT=/opt/renderer-venv uv sync --project /opt/counterstrike \
    --frozen --no-dev --extra renderer --python /usr/bin/python3
ENV PATH="/opt/renderer-venv/bin:${PATH}"
