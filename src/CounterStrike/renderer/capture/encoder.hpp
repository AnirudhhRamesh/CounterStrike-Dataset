#pragma once
#include "nvEncodeAPI.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
// Encode the shared GPU buffer directly into an H.264 file.
struct Encoder {
  CUcontext ctx{};
  CUexternalMemory memory{};
  CUdeviceptr pointer{};

  NV_ENCODE_API_FUNCTION_LIST api{NV_ENCODE_API_FUNCTION_LIST_VER};
  void *encoder{};
  NV_ENC_REGISTERED_PTR registered{};
  NV_ENC_OUTPUT_PTR output{};
  FILE *file{};

  unsigned count = 0, seen = 0;
  std::vector<size_t> offsets;
  double seconds = 0, copy_seconds = 0, capture_start = 0;
  unsigned width, height;

  static double now() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  static void cuda(CUresult r) {
    if (r)
      throw std::runtime_error("CUDA error " + std::to_string(r));
  }

  static void enc(NVENCSTATUS r) {
    if (r)
      throw std::runtime_error("NVENC error " + std::to_string(r));
  }

  // Share the input pixels with CUDA and prepare the video encoder.
  Encoder(int fd, size_t allocation, unsigned w, unsigned h, bool bgra)
      : width(w), height(h) {
    // Import the Vulkan buffer into CUDA without copying it through CPU memory.
    cuda(cuInit(0));
    CUdevice device;
    cuda(cuDeviceGet(&device, 0));
    cuda(cuCtxCreate(&ctx, 0, device));
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
    desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    desc.handle.fd = fd;
    desc.size = allocation;
    cuda(cuImportExternalMemory(&memory, &desc));
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer{};
    buffer.size = w * h * 4;
    cuda(cuExternalMemoryGetMappedBuffer(&pointer, memory, &buffer));

    void *driver = dlopen("libnvidia-encode.so.1", RTLD_NOW);
    if (!driver)
      throw std::runtime_error("NVENC driver unavailable");
    auto create =
        reinterpret_cast<NVENCSTATUS (*)(NV_ENCODE_API_FUNCTION_LIST *)>(
            dlsym(driver, "NvEncodeAPICreateInstance"));
    if (!create)
      throw std::runtime_error("NVENC API unavailable");
    enc(create(&api));
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER};
    open.device = ctx;
    open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open.apiVersion = NVENCAPI_VERSION;
    enc(api.nvEncOpenEncodeSessionEx(&open, &encoder));

    // Match the configured frame rate and keep offsets for every possible leading frame.
    const unsigned fps = std::stoul(getenv("CAPTURE_FPS"));
    const unsigned tick_stride = 64 / fps;
    offsets.resize((6 + tick_stride - 1) / tick_stride + 3);
    NV_ENC_PRESET_CONFIG preset{NV_ENC_PRESET_CONFIG_VER};
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    enc(api.nvEncGetEncodePresetConfigEx(
        encoder, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P5_GUID,
        NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset));
    auto &config = preset.presetCfg;
    config.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    config.gopLength = 250;
    config.frameIntervalP = 1;
    config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    config.rcParams.targetQuality = std::stoi(getenv("NVENC_CQ"));
    config.rcParams.averageBitRate = 0;
    config.rcParams.maxBitRate = 0;
    config.rcParams.enableLookahead = 0;
    config.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
    NV_ENC_INITIALIZE_PARAMS init{NV_ENC_INITIALIZE_PARAMS_VER};
    init.encodeGUID = NV_ENC_CODEC_H264_GUID;
    init.presetGUID = NV_ENC_PRESET_P5_GUID;
    init.encodeWidth = w;
    init.encodeHeight = h;
    init.darWidth = w;
    init.darHeight = h;
    init.frameRateNum = fps;
    init.frameRateDen = 1;
    init.enablePTD = 1;
    init.encodeConfig = &config;
    init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    enc(api.nvEncInitializeEncoder(encoder, &init));

    // Register the shared pixels as the encoder input and allocate its output buffer.
    NV_ENC_REGISTER_RESOURCE resource{NV_ENC_REGISTER_RESOURCE_VER};
    resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    resource.width = w;
    resource.height = h;
    resource.pitch = w * 4;
    resource.resourceToRegister = reinterpret_cast<void *>(pointer);
    resource.bufferFormat =
        bgra ? NV_ENC_BUFFER_FORMAT_ARGB : NV_ENC_BUFFER_FORMAT_ABGR;
    resource.bufferUsage = NV_ENC_INPUT_IMAGE;
    enc(api.nvEncRegisterResource(encoder, &resource));
    registered = resource.registeredResource;
    NV_ENC_CREATE_BITSTREAM_BUFFER bits{NV_ENC_CREATE_BITSTREAM_BUFFER_VER};
    enc(api.nvEncCreateBitstreamBuffer(encoder, &bits));
    output = bits.bitstreamBuffer;

    file = fopen(getenv("RGB_CAPTURE_RAW_PATH"), "wb");
    if (!file)
      throw std::runtime_error("output open failed");
    capture_start = now();
  }

  // Release the encoder and its shared GPU memory.
  ~Encoder() {
    if (ctx)
      cuCtxSetCurrent(ctx);
    if (file)
      fclose(file);
    if (output)
      api.nvEncDestroyBitstreamBuffer(encoder, output);
    if (registered)
      api.nvEncUnregisterResource(encoder, registered);
    if (encoder)
      api.nvEncDestroyEncoder(encoder);
    if (pointer)
      cuMemFree(pointer);
    if (memory)
      cuDestroyExternalMemory(memory);
    if (ctx)
      cuCtxDestroy(ctx);
  }

  // Encode one completed frame and write its video packet.
  void submit() {
    seen++;
    // Make each possible first output frame independently decodable after trimming.
    if (count < offsets.size())
      offsets[count] = ftell(file);
    auto start = std::chrono::steady_clock::now();
    cuda(cuCtxSetCurrent(ctx));
    NV_ENC_MAP_INPUT_RESOURCE input{NV_ENC_MAP_INPUT_RESOURCE_VER};
    input.registeredResource = registered;
    enc(api.nvEncMapInputResource(encoder, &input));
    NV_ENC_PIC_PARAMS pic{NV_ENC_PIC_PARAMS_VER};
    pic.inputBuffer = input.mappedResource;
    pic.bufferFmt = input.mappedBufferFmt;
    pic.inputWidth = width;
    pic.inputHeight = height;
    pic.outputBitstream = output;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.inputTimeStamp = count;
    if (count < offsets.size())
      pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR;
    // Wait for the encoded packet, then append it to the clip file.
    enc(api.nvEncEncodePicture(encoder, &pic));

    NV_ENC_LOCK_BITSTREAM lock{NV_ENC_LOCK_BITSTREAM_VER};
    lock.outputBitstream = output;
    enc(api.nvEncLockBitstream(encoder, &lock));
    if (fwrite(lock.bitstreamBufferPtr, 1, lock.bitstreamSizeInBytes, file) !=
        lock.bitstreamSizeInBytes)
      throw std::runtime_error("write failed");
    fflush(file);
    enc(api.nvEncUnlockBitstream(encoder, output));
    enc(api.nvEncUnmapInputResource(encoder, input.mappedResource));
    count++;
    seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }

  // Finish the video file and save its frame offsets and capture timing.
  void finish() {
    if (!file)
      return;
    const double capture_end = now();
    cuda(cuCtxSetCurrent(ctx));
    // Finish the stream and save the timing and leading-frame offsets.
    NV_ENC_PIC_PARAMS end{NV_ENC_PIC_PARAMS_VER};
    end.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    enc(api.nvEncEncodePicture(encoder, &end));
    fclose(file);
    file = nullptr;

    std::string name = std::string(getenv("RGB_CAPTURE_RAW_PATH")) + ".json";
    FILE *f = fopen(name.c_str(), "w");
    if (!f)
      throw std::runtime_error("profiling output open failed");
    fprintf(f,
            "{\"frames\":%u,\"gated_frames\":%u,\"encode_blocking_seconds\":%."
            "6f,\"copy_wait_seconds\":%.6f,\"gpu_capture_start_monotonic\":%."
            "9f,\"gpu_capture_end_monotonic\":%.9f}\n",
            count, seen, seconds, copy_seconds, capture_start, capture_end);
    fclose(f);
    f = fopen((name + ".offsets").c_str(), "w");
    if (!f)
      throw std::runtime_error("offset output open failed");
    for (auto offset : offsets)
      fprintf(f, "%zu\n", offset);
    fclose(f);
  }
};
