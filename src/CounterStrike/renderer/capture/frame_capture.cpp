// Copy each finished game frame into a shared GPU buffer before it is displayed.
// Wait for that copy before encoding or displaying the frame.
#include "common.hpp"
#include "encoder.hpp"
#include "capture_gate.hpp"
#include "poses.hpp"
#include "depth.hpp"
#include "log.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace rgbcap {
namespace {
const char *required_env(const char *name) {
  const char *value = std::getenv(name);
  return value && *value ? value : "";
}

std::string capture_path;
// Read whether CSDM has enabled recording for the current frame.
bool capture_gate_open() {
  static CaptureGate gate;
  bool open = gate.poll(required_env("CS2_CAPTURE_GATE_LOG_FILE"));
  capture_path = gate.current.path;
  return open;
}

// Free the shared frame buffer and clear its recorded size.
void release_buffer(DeviceData &dd) {
  if (dd.mapped)
    dd.disp.UnmapMemory(dd.device, dd.memory);
  if (dd.buffer)
    dd.disp.DestroyBuffer(dd.device, dd.buffer, nullptr);
  if (dd.memory)
    dd.disp.FreeMemory(dd.device, dd.memory, nullptr);

  dd.mapped = nullptr;
  dd.buffer = VK_NULL_HANDLE;
  dd.memory = VK_NULL_HANDLE;
  dd.size = 0;
  dd.buffer_external = false;
}

// Allocate a frame buffer that Vulkan and the video encoder can share.
bool allocate_buffer(DeviceData &dd, VkDeviceSize size) {
  if (dd.size == size && dd.buffer)
    return true;

  // Reuse a correctly sized buffer; otherwise allocate one that CUDA can also read.
  release_buffer(dd);
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  VkExternalMemoryBufferCreateInfo external{
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  bi.pNext = &external;
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (dd.disp.CreateBuffer(dd.device, &bi, nullptr, &dd.buffer) != VK_SUCCESS)
    return false;

  VkMemoryRequirements mr{};
  dd.disp.GetBufferMemoryRequirements(dd.device, dd.buffer, &mr);
  uint32_t type = UINT32_MAX;
  const auto flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  for (uint32_t i = 0; i < dd.mem_props.memoryTypeCount; ++i) {
    if ((mr.memoryTypeBits & (1u << i)) &&
        (dd.mem_props.memoryTypes[i].propertyFlags & flags) == flags) {
      type = i;
      break;
    }
  }
  if (type == UINT32_MAX)
    return false;

  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  VkExportMemoryAllocateInfo export_info{
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  ai.pNext = &export_info;
  ai.allocationSize = mr.size;
  dd.allocation = mr.size;
  ai.memoryTypeIndex = type;
  if (dd.disp.AllocateMemory(dd.device, &ai, nullptr, &dd.memory) !=
          VK_SUCCESS ||
      dd.disp.BindBufferMemory(dd.device, dd.buffer, dd.memory, 0) !=
          VK_SUCCESS)
    return false;
  dd.size = size;
  return true;
}

// Copy the finished game image into the shared buffer, then encode it.
VkResult copy_rgb(DeviceData &dd, VkQueue queue, VkImage image,
                  const Swapchain &swapchain, const VkPresentInfoKHR &present) {
  const bool bgra = swapchain.format == VK_FORMAT_B8G8R8A8_UNORM ||
                    swapchain.format == VK_FORMAT_B8G8R8A8_SRGB;
  const bool rgba = swapchain.format == VK_FORMAT_R8G8B8A8_UNORM ||
                    swapchain.format == VK_FORMAT_R8G8B8A8_SRGB;
  if (!bgra && !rgba)
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  const uint32_t w = swapchain.extent.width, h = swapchain.extent.height;
  if (!allocate_buffer(dd, VkDeviceSize(w) * h * 4))
    return VK_ERROR_OUT_OF_HOST_MEMORY;

  if (dd.encoder && !static_cast<Encoder *>(dd.encoder)->file) {
    delete static_cast<Encoder *>(dd.encoder);
    dd.encoder = nullptr;
    if (dd.indices) std::fclose(dd.indices);
    dd.indices = nullptr;
  }

  if (!dd.encoder) {
    setenv("RGB_CAPTURE_RAW_PATH", capture_path.c_str(), 1);
    setenv("RGB_CAPTURE_FRAME_INDEX", (capture_path + ".frames").c_str(), 1);
    auto getfd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
        dd.disp.GetDeviceProcAddr(dd.device, "vkGetMemoryFdKHR"));
    VkMemoryGetFdInfoKHR fdinfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fdinfo.memory = dd.memory;
    fdinfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    if (getfd(dd.device, &fdinfo, &fd) != VK_SUCCESS)
      return VK_ERROR_UNKNOWN;
    dd.encoder = new Encoder(fd, dd.allocation, w, h, bgra);
    dd.indices = std::fopen(required_env("RGB_CAPTURE_FRAME_INDEX"), "w");
    if (!dd.indices)
      throw std::runtime_error("frame index open failed");
  }

  auto copy_start = std::chrono::steady_clock::now();
  if (dd.disp.ResetFences(dd.device, 1, &dd.fence) != VK_SUCCESS ||
      dd.disp.ResetCommandBuffer(dd.cmd, 0) != VK_SUCCESS)
    return VK_ERROR_UNKNOWN;
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult result = dd.disp.BeginCommandBuffer(dd.cmd, &begin);
  if (result != VK_SUCCESS)
    return result;

  // Make the finished game image readable for the GPU copy.
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &barrier);

  // Hand the shared buffer from CUDA to Vulkan for the copy, then return it to CUDA.
  VkBufferMemoryBarrier buffer_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  buffer_barrier.buffer = dd.buffer;
  buffer_barrier.size = VK_WHOLE_SIZE;
  buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
  buffer_barrier.dstQueueFamilyIndex = dd.queue_family_index;
  buffer_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  if (dd.buffer_external)
    dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                               &buffer_barrier, 0, nullptr);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {w, h, 1};
  dd.disp.CmdCopyImageToBuffer(dd.cmd, image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dd.buffer,
                               1, &region);
  buffer_barrier.srcQueueFamilyIndex = dd.queue_family_index;
  buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
  buffer_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  buffer_barrier.dstAccessMask = 0;
  dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                             nullptr, 1, &buffer_barrier, 0, nullptr);
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barrier.dstAccessMask = 0;
  barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &barrier);
  copy_depth(dd, w, h);
  result = dd.disp.EndCommandBuffer(dd.cmd);
  if (result != VK_SUCCESS)
    return result;

  std::vector<VkPipelineStageFlags> stages(present.waitSemaphoreCount,
                                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.waitSemaphoreCount = present.waitSemaphoreCount;
  submit.pWaitSemaphores = present.pWaitSemaphores;
  submit.pWaitDstStageMask = stages.data();
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &dd.cmd;
  result = dd.disp.QueueSubmit(queue, 1, &submit, dd.fence);
  if (result != VK_SUCCESS)
    return result;
  result =
      dd.disp.WaitForFences(dd.device, 1, &dd.fence, VK_TRUE, 10000000000ULL);
  if (result != VK_SUCCESS)
    return result;

  // Encode only after the GPU has finished copying the image.
  if (dd.depth) finish_pose_frame();
  save_depth(dd, dd.frame, capture_path);
  static_cast<Encoder *>(dd.encoder)->copy_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    copy_start)
          .count();
  static_cast<Encoder *>(dd.encoder)->submit();
  dd.buffer_external = true;
  std::fprintf(dd.indices, "%llu\n", static_cast<unsigned long long>(dd.frame));
  std::fflush(dd.indices);
  return VK_SUCCESS;
}
} // namespace

// Prepare the GPU commands used to copy each frame.
void initialise_device_capture(DeviceData &dd) {
  initialise_depth(dd);
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = dd.queue_family_index;
  if (dd.disp.CreateCommandPool(dd.device, &pi, nullptr, &dd.pool) !=
      VK_SUCCESS)
    return;

  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = dd.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  if (dd.disp.AllocateCommandBuffers(dd.device, &ai, &dd.cmd) != VK_SUCCESS)
    return;

  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (dd.disp.CreateFence(dd.device, &fi, nullptr, &dd.fence) != VK_SUCCESS)
    return;
  dd.ready = true;
}

// Wait for pending GPU work, then release the capture resources.
void shutdown_device_capture(DeviceData &dd) {
  dd.disp.DeviceWaitIdle(dd.device);
  finish_poses();
  shutdown_depth(dd);
  delete static_cast<Encoder *>(dd.encoder);
  dd.encoder = nullptr;
  if (dd.indices)
    std::fclose(dd.indices);
  release_buffer(dd);
  if (dd.fence)
    dd.disp.DestroyFence(dd.device, dd.fence, nullptr);
  if (dd.pool)
    dd.disp.DestroyCommandPool(dd.device, dd.pool, nullptr);
}

VKAPI_ATTR VkResult VKAPI_CALL
rgbCapture_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info) {
  auto *dd = get_device_data_from_dispatch_key(handle_key(queue));
  if (!dd)
    return VK_ERROR_INITIALIZATION_FAILED;
  std::lock_guard<std::mutex> lock(dd->mu);
  ++dd->frame;
  VkPresentInfoKHR present = *info;
  // CSDM's commands decide which displayed frames belong to the clip.
  if (capture_gate_open()) {
    if (!dd->ready)
      return VK_ERROR_INITIALIZATION_FAILED;
    // This renderer owns one fixed-resolution CS2 window.
    if (info->swapchainCount != 1)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto it = dd->swapchains.find(info->pSwapchains[0]);
    if (it == dd->swapchains.end() ||
        info->pImageIndices[0] >= it->second.images.size())
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto &sc = it->second;
    if (sc.extent.width != std::stoul(getenv("CAPTURE_WIDTH")) ||
        sc.extent.height != std::stoul(getenv("CAPTURE_HEIGHT")))
      return VK_ERROR_INITIALIZATION_FAILED;
    // Use the same presentation ID for the skeleton sample and the RGB frame.
    capture_poses(dd->frame, capture_path, dd->depth != nullptr);
    VkResult result =
        copy_rgb(*dd, queue, sc.images[info->pImageIndices[0]], sc, *info);
    if (result != VK_SUCCESS) {
      RGBCAP_LOG_ERROR("RGB capture failed at frame=%llu result=%d",
                       static_cast<unsigned long long>(dd->frame), int(result));
      return result;
    }
    // The copy submission has consumed the application's binary semaphores
    // and its fence has completed; presentation must not wait on them again.
    present.waitSemaphoreCount = 0;
    present.pWaitSemaphores = nullptr;
  }

  if (dd->encoder && !capture_gate_open()) {
    static_cast<Encoder *>(dd->encoder)->finish();
    finish_poses();
    finish_depth(*dd);
  }
  return dd->disp.QueuePresentKHR(queue, &present);
}

VKAPI_ATTR VkResult VKAPI_CALL rgbCapture_CreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR *info,
    const VkAllocationCallbacks *allocator, VkSwapchainKHR *swapchain) {
  auto *dd = get_device_data(device);
  if (!dd)
    return VK_ERROR_INITIALIZATION_FAILED;
  VkSwapchainCreateInfoKHR copy = *info;
  copy.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VkResult result =
      dd->disp.CreateSwapchainKHR(device, &copy, allocator, swapchain);
  if (result != VK_SUCCESS)
    return result;
  Swapchain sc;
  sc.format = info->imageFormat;
  sc.extent = info->imageExtent;
  uint32_t count = 0;
  dd->disp.GetSwapchainImagesKHR(device, *swapchain, &count, nullptr);
  sc.images.resize(count);
  dd->disp.GetSwapchainImagesKHR(device, *swapchain, &count, sc.images.data());
  std::lock_guard<std::mutex> lock(dd->mu);
  dd->swapchains[*swapchain] = std::move(sc);
  return result;
}

VKAPI_ATTR void VKAPI_CALL
rgbCapture_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                               const VkAllocationCallbacks *allocator) {
  auto *dd = get_device_data(device);
  if (!dd)
    return;
  std::lock_guard<std::mutex> lock(dd->mu);
  dd->swapchains.erase(swapchain);
  dd->disp.DestroySwapchainKHR(device, swapchain, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
rgbCapture_GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                                 uint32_t *count, VkImage *images) {
  auto *dd = get_device_data(device);
  if (!dd)
    return VK_ERROR_INITIALIZATION_FAILED;
  return dd->disp.GetSwapchainImagesKHR(device, swapchain, count, images);
}
} // namespace rgbcap
