// Save the depth image CS2 draws into at the dataset's 16-bit precision.
#include "depth.hpp"
#include <lz4.h>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <stdexcept>

namespace rgbcap {
struct DepthCapture {
  struct Image {
    VkFormat format;
    VkSampleCountFlagBits samples;
    VkImageUsageFlags usage;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };
  std::mutex mutex;
  std::unordered_map<VkImage, Image> images;
  std::unordered_map<VkImageView, VkImage> views;
  VkImage current{};
  VkBuffer buffer{};
  VkDeviceMemory memory{};
  void *pixels = nullptr;
  uint32_t width = std::stoul(getenv("CAPTURE_WIDTH"));
  uint32_t height = std::stoul(getenv("CAPTURE_HEIGHT"));
  std::vector<uint16_t> quantized;
  std::vector<char> compressed;
  FILE *output = nullptr;
  std::string path;
};

namespace {
template <class T> T original(DeviceData &device, const char *name) {
  return reinterpret_cast<T>(device.disp.GetDeviceProcAddr(device.device, name));
}

// Keep the full-size depth images so we can find the one CS2 draws into.
VKAPI_ATTR VkResult VKAPI_CALL create_image(
    VkDevice device, const VkImageCreateInfo *info, const VkAllocationCallbacks *allocator, VkImage *image) {
  auto &dd = *get_device_data(device);
  auto result = original<PFN_vkCreateImage>(dd, "vkCreateImage")(device, info, allocator, image);
  auto &depth = *dd.depth;
  if (result == VK_SUCCESS && (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
      info->extent.width == depth.width && info->extent.height >= depth.height) {
    std::lock_guard<std::mutex> lock(depth.mutex);
    depth.images[*image] = {info->format, info->samples, info->usage};
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL destroy_image(VkDevice device, VkImage image, const VkAllocationCallbacks *allocator) {
  auto &dd = *get_device_data(device);
  {
    auto &depth = *dd.depth;
    std::lock_guard<std::mutex> lock(depth.mutex);
    depth.images.erase(image);
    if (depth.current == image) depth.current = VK_NULL_HANDLE;
  }
  original<PFN_vkDestroyImage>(dd, "vkDestroyImage")(device, image, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL create_view(
    VkDevice device, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *allocator, VkImageView *view) {
  auto &dd = *get_device_data(device);
  auto result = original<PFN_vkCreateImageView>(dd, "vkCreateImageView")(device, info, allocator, view);
  if (result == VK_SUCCESS) {
    auto &depth = *dd.depth;
    std::lock_guard<std::mutex> lock(depth.mutex);
    if (depth.images.count(info->image)) depth.views[*view] = info->image;
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL destroy_view(VkDevice device, VkImageView view, const VkAllocationCallbacks *allocator) {
  auto &dd = *get_device_data(device);
  {
    std::lock_guard<std::mutex> lock(dd.depth->mutex);
    dd.depth->views.erase(view);
  }
  original<PFN_vkDestroyImageView>(dd, "vkDestroyImageView")(device, view, allocator);
}

// Track which depth image CS2 uses and how the GPU may access it.
VKAPI_ATTR void VKAPI_CALL begin_rendering(VkCommandBuffer command, const VkRenderingInfo *info) {
  auto &dd = *get_device_data_from_dispatch_key(handle_key(command));
  {
    auto &depth = *dd.depth;
    std::lock_guard<std::mutex> lock(depth.mutex);
    auto attachment = info->pDepthAttachment;
    if (attachment && info->renderArea.extent.width == depth.width &&
        info->renderArea.extent.height == depth.height && depth.views.count(attachment->imageView)) {
      auto image = depth.views.at(attachment->imageView);
      depth.images.at(image).layout = attachment->imageLayout;
      // The scene pass clears depth with a color target. A separate depth-only
      // clear contains just first-person geometry and must not replace it.
      if (info->colorAttachmentCount > 0 && attachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          attachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
        depth.current = image;
      }
    }
  }
  auto next = original<PFN_vkCmdBeginRendering>(dd, "vkCmdBeginRendering");
  if (!next) next = original<PFN_vkCmdBeginRendering>(dd, "vkCmdBeginRenderingKHR");
  next(command, info);
}

VKAPI_ATTR void VKAPI_CALL barriers(
    VkCommandBuffer command, VkPipelineStageFlags source, VkPipelineStageFlags target, VkDependencyFlags flags,
    uint32_t memory_count, const VkMemoryBarrier *memory, uint32_t buffer_count, const VkBufferMemoryBarrier *buffers,
    uint32_t image_count, const VkImageMemoryBarrier *images) {
  auto &dd = *get_device_data_from_dispatch_key(handle_key(command));
  {
    auto &depth = *dd.depth;
    std::lock_guard<std::mutex> lock(depth.mutex);
    for (uint32_t i = 0; i < image_count; ++i) {
      auto image = depth.images.find(images[i].image);
      if (image != depth.images.end()) image->second.layout = images[i].newLayout;
    }
  }
  dd.disp.CmdPipelineBarrier(command, source, target, flags, memory_count, memory, buffer_count, buffers, image_count, images);
}

VKAPI_ATTR void VKAPI_CALL barriers2(VkCommandBuffer command, const VkDependencyInfo *info) {
  auto &dd = *get_device_data_from_dispatch_key(handle_key(command));
  {
    auto &depth = *dd.depth;
    std::lock_guard<std::mutex> lock(depth.mutex);
    for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const auto &barrier = info->pImageMemoryBarriers[i];
      auto image = depth.images.find(barrier.image);
      if (image != depth.images.end()) image->second.layout = barrier.newLayout;
    }
  }
  auto next = original<PFN_vkCmdPipelineBarrier2>(dd, "vkCmdPipelineBarrier2");
  if (!next) next = original<PFN_vkCmdPipelineBarrier2>(dd, "vkCmdPipelineBarrier2KHR");
  next(command, info);
}

void allocate_buffer(DeviceData &dd) {
  auto &depth = *dd.depth;
  VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  buffer.size = VkDeviceSize(depth.width) * depth.height * 4;
  buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (dd.disp.CreateBuffer(dd.device, &buffer, nullptr, &depth.buffer) != VK_SUCCESS)
    throw std::runtime_error("Cannot create depth readback buffer");

  VkMemoryRequirements requirements{};
  dd.disp.GetBufferMemoryRequirements(dd.device, depth.buffer, &requirements);
  uint32_t type = UINT32_MAX;
  // Use CPU-cached memory for reading each copied depth image.
  const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  for (uint32_t i = 0; i < dd.mem_props.memoryTypeCount; ++i) {
    if ((requirements.memoryTypeBits & (1u << i)) && (dd.mem_props.memoryTypes[i].propertyFlags & flags) == flags) {
      type = i;
      break;
    }
  }
  if (type == UINT32_MAX) throw std::runtime_error("No readable memory for depth capture");

  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize = requirements.size;
  allocation.memoryTypeIndex = type;
  if (dd.disp.AllocateMemory(dd.device, &allocation, nullptr, &depth.memory) != VK_SUCCESS ||
      dd.disp.BindBufferMemory(dd.device, depth.buffer, depth.memory, 0) != VK_SUCCESS ||
      dd.disp.MapMemory(dd.device, depth.memory, 0, requirements.size, 0, &depth.pixels) != VK_SUCCESS)
    throw std::runtime_error("Cannot map depth readback memory");
}
} // namespace

bool depth_enabled() {
  static const bool enabled = getenv("CAPTURE_DEPTH") && !strcmp(getenv("CAPTURE_DEPTH"), "1");
  return enabled;
}

PFN_vkVoidFunction depth_hook(const char *name) {
  if (!depth_enabled()) return nullptr;
#define DEPTH_HOOK(api, function) if (!strcmp(name, api)) return reinterpret_cast<PFN_vkVoidFunction>(&function)
  DEPTH_HOOK("vkCreateImage", create_image);
  DEPTH_HOOK("vkDestroyImage", destroy_image);
  DEPTH_HOOK("vkCreateImageView", create_view);
  DEPTH_HOOK("vkDestroyImageView", destroy_view);
  DEPTH_HOOK("vkCmdBeginRendering", begin_rendering);
  DEPTH_HOOK("vkCmdBeginRenderingKHR", begin_rendering);
  DEPTH_HOOK("vkCmdPipelineBarrier", barriers);
  DEPTH_HOOK("vkCmdPipelineBarrier2", barriers2);
  DEPTH_HOOK("vkCmdPipelineBarrier2KHR", barriers2);
#undef DEPTH_HOOK
  return nullptr;
}

void initialise_depth(DeviceData &dd) {
  if (depth_enabled()) dd.depth = new DepthCapture;
}

void copy_depth(DeviceData &dd, uint32_t width, uint32_t height) {
  if (!dd.depth) return;
  auto &depth = *dd.depth;
  std::lock_guard<std::mutex> lock(depth.mutex);
  if (!depth.current) throw std::runtime_error("No full-resolution depth attachment");
  const auto &image = depth.images.at(depth.current);
  if (image.format != VK_FORMAT_D24_UNORM_S8_UINT || image.samples != VK_SAMPLE_COUNT_1_BIT || !(image.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
    throw std::runtime_error("Depth capture requires a copyable, single-sample D24 depth image");
  if (width != depth.width || height != depth.height) throw std::runtime_error("Depth and RGB dimensions differ");
  if (!depth.buffer) allocate_buffer(dd);

  // Copy only the displayed area; CS2 may pad the underlying image's height.
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.image = depth.current;
  barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barrier.oldLayout = image.layout;
  barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
  dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
  region.imageExtent = {width, height, 1};
  dd.disp.CmdCopyImageToBuffer(dd.cmd, depth.current, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth.buffer, 1, &region);

  // Restore the game's layout and make the copied values readable by the CPU.
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barrier.newLayout = image.layout;
  VkBufferMemoryBarrier host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  host.buffer = depth.buffer;
  host.size = VK_WHOLE_SIZE;
  host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  host.srcQueueFamilyIndex = host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  dd.disp.CmdPipelineBarrier(dd.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &host, 1, &barrier);
}

void save_depth(DeviceData &dd, uint64_t frame, const std::string &video_path) {
  if (!dd.depth) return;
  auto &depth = *dd.depth;
  if (depth.path != video_path) finish_depth(dd);
  if (!depth.output) {
    depth.path = video_path;
    depth.output = fopen((video_path + ".depth").c_str(), "wb");
    if (!depth.output) throw std::runtime_error("Cannot open depth capture file");
    uint32_t dimensions[] = {depth.width, depth.height};
    if (fwrite(dimensions, sizeof dimensions, 1, depth.output) != 1) throw std::runtime_error("Cannot write depth dimensions");
  }

  // Write the release precision here so large depth writes do not stall game playback.
  size_t count = size_t(depth.width) * depth.height;
  depth.quantized.resize(count);
  auto pixels = static_cast<const uint32_t *>(depth.pixels);
  for (size_t i = 0; i < count; ++i)
    depth.quantized[i] = ((pixels[i] & 0xffffffu) * uint64_t{65535} + 8388607) / 16777215;

  int bytes = int(count * sizeof(uint16_t));
  depth.compressed.resize(LZ4_compressBound(bytes));
  uint32_t size = LZ4_compress_default(reinterpret_cast<const char *>(depth.quantized.data()),
                                       depth.compressed.data(), bytes, int(depth.compressed.size()));
  if (!size || fwrite(&frame, sizeof frame, 1, depth.output) != 1 || fwrite(&size, sizeof size, 1, depth.output) != 1 ||
      fwrite(depth.compressed.data(), 1, size, depth.output) != size)
    throw std::runtime_error("Cannot write captured depth");
}

void finish_depth(DeviceData &dd) {
  if (!dd.depth || !dd.depth->output) return;
  int result = fclose(dd.depth->output);
  dd.depth->output = nullptr;
  if (result) throw std::runtime_error("Cannot finish depth capture file");
}

void shutdown_depth(DeviceData &dd) {
  if (!dd.depth) return;
  finish_depth(dd);
  if (dd.depth->pixels) dd.disp.UnmapMemory(dd.device, dd.depth->memory);
  if (dd.depth->buffer) dd.disp.DestroyBuffer(dd.device, dd.depth->buffer, nullptr);
  if (dd.depth->memory) dd.disp.FreeMemory(dd.device, dd.depth->memory, nullptr);
  delete dd.depth;
  dd.depth = nullptr;
}
} // namespace rgbcap
