#pragma once
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

namespace rgbcap {
template <typename T> inline void *handle_key(T handle) {
  return handle ? *reinterpret_cast<void **>(handle) : nullptr;
}
// Keep the original Vulkan functions so capture can forward the game's calls.
struct InstanceDispatch {
  PFN_vkGetInstanceProcAddr GetInstanceProcAddr{};
  PFN_vkDestroyInstance DestroyInstance{};
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices{};
  PFN_vkGetPhysicalDeviceQueueFamilyProperties
      GetPhysicalDeviceQueueFamilyProperties{};
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties{};
};

struct DeviceDispatch {
  PFN_vkGetDeviceProcAddr GetDeviceProcAddr{};
  PFN_vkDestroyDevice DestroyDevice{};
  PFN_vkQueueSubmit QueueSubmit{};
  PFN_vkDeviceWaitIdle DeviceWaitIdle{};
  PFN_vkAllocateMemory AllocateMemory{};
  PFN_vkFreeMemory FreeMemory{};
  PFN_vkMapMemory MapMemory{};
  PFN_vkUnmapMemory UnmapMemory{};
  PFN_vkBindBufferMemory BindBufferMemory{};
  PFN_vkCreateBuffer CreateBuffer{};
  PFN_vkDestroyBuffer DestroyBuffer{};
  PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements{};
  PFN_vkCreateCommandPool CreateCommandPool{};
  PFN_vkDestroyCommandPool DestroyCommandPool{};
  PFN_vkAllocateCommandBuffers AllocateCommandBuffers{};
  PFN_vkBeginCommandBuffer BeginCommandBuffer{};
  PFN_vkEndCommandBuffer EndCommandBuffer{};
  PFN_vkResetCommandBuffer ResetCommandBuffer{};
  PFN_vkCmdPipelineBarrier CmdPipelineBarrier{};
  PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer{};
  PFN_vkCreateFence CreateFence{};
  PFN_vkDestroyFence DestroyFence{};
  PFN_vkResetFences ResetFences{};
  PFN_vkWaitForFences WaitForFences{};
  PFN_vkQueuePresentKHR QueuePresentKHR{};
  PFN_vkCreateSwapchainKHR CreateSwapchainKHR{};
  PFN_vkDestroySwapchainKHR DestroySwapchainKHR{};
  PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR{};
};

struct InstanceData {
  VkInstance instance{};
  InstanceDispatch disp{};
};

struct Swapchain {
  std::vector<VkImage> images;
  VkFormat format{};
  VkExtent2D extent{};
};

struct DepthCapture;
// One Vulkan device owns its swapchain images, shared capture buffer and encoder.
struct DeviceData {
  bool buffer_external = false;
  VkDevice device{};
  VkPhysicalDevice phys{};
  DeviceDispatch disp{};
  VkPhysicalDeviceMemoryProperties mem_props{};
  uint32_t queue_family_index = UINT32_MAX;
  bool ready = false;
  std::mutex mu;
  std::unordered_map<VkSwapchainKHR, Swapchain> swapchains;
  VkCommandPool pool{};
  VkCommandBuffer cmd{};
  VkFence fence{};
  VkBuffer buffer{};
  VkDeviceMemory memory{};
  void *mapped = nullptr;
  void *encoder = nullptr;
  DepthCapture *depth = nullptr;
  VkDeviceSize allocation = 0;
  VkDeviceSize size = 0;
  uint64_t frame = 0;
  FILE *raw = nullptr;
  FILE *indices = nullptr;
};

extern std::unordered_map<void *, InstanceData> g_instances;
extern std::unordered_map<void *, DeviceData> g_devices;
extern std::mutex g_registry_mu;
InstanceData *get_instance_data(VkInstance);
DeviceData *get_device_data(VkDevice);
InstanceData *get_instance_data_from_dispatch_key(void *);
DeviceData *get_device_data_from_dispatch_key(void *);
void initialise_device_capture(DeviceData &);
void shutdown_device_capture(DeviceData &);
VKAPI_ATTR VkResult VKAPI_CALL
rgbCapture_QueuePresentKHR(VkQueue, const VkPresentInfoKHR *);
VKAPI_ATTR VkResult VKAPI_CALL
rgbCapture_CreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR *,
                              const VkAllocationCallbacks *, VkSwapchainKHR *);
VKAPI_ATTR void VKAPI_CALL rgbCapture_DestroySwapchainKHR(
    VkDevice, VkSwapchainKHR, const VkAllocationCallbacks *);
VKAPI_ATTR VkResult VKAPI_CALL rgbCapture_GetSwapchainImagesKHR(VkDevice,
                                                                VkSwapchainKHR,
                                                                uint32_t *,
                                                                VkImage *);
} // namespace rgbcap
