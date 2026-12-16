// Vulkan loader dispatch for RGB swapchain capture.
#include "common.hpp"
#include "depth.hpp"
#include "log.hpp"
#include <cstring>

namespace rgbcap {
std::unordered_map<void *, InstanceData> g_instances;
std::unordered_map<void *, DeviceData> g_devices;
std::mutex g_registry_mu;
InstanceData *get_instance_data(VkInstance instance) {
  std::lock_guard<std::mutex> lk(g_registry_mu);
  auto it = g_instances.find(handle_key(instance));
  return it == g_instances.end() ? nullptr : &it->second;
}

DeviceData *get_device_data(VkDevice device) {
  std::lock_guard<std::mutex> lk(g_registry_mu);
  auto it = g_devices.find(handle_key(device));
  return it == g_devices.end() ? nullptr : &it->second;
}

DeviceData *get_device_data_from_dispatch_key(void *key) {
  std::lock_guard<std::mutex> lk(g_registry_mu);
  auto it = g_devices.find(key);
  return it == g_devices.end() ? nullptr : &it->second;
}

InstanceData *get_instance_data_from_dispatch_key(void *key) {
  std::lock_guard<std::mutex> lk(g_registry_mu);
  auto it = g_instances.find(key);
  return it == g_instances.end() ? nullptr : &it->second;
}

const VkLayerInstanceCreateInfo *
find_instance_chain(const VkInstanceCreateInfo *pCreateInfo,
                    VkLayerFunction func) {
  auto *p = static_cast<const VkLayerInstanceCreateInfo *>(pCreateInfo->pNext);
  while (p) {
    if (p->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
        p->function == func) {
      return p;
    }
    p = static_cast<const VkLayerInstanceCreateInfo *>(p->pNext);
  }
  return nullptr;
}

const VkLayerDeviceCreateInfo *
find_device_chain(const VkDeviceCreateInfo *pCreateInfo, VkLayerFunction func) {
  auto *p = static_cast<const VkLayerDeviceCreateInfo *>(pCreateInfo->pNext);
  while (p) {
    if (p->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
        p->function == func) {
      return p;
    }
    p = static_cast<const VkLayerDeviceCreateInfo *>(p->pNext);
  }
  return nullptr;
}

void populate_instance_dispatch(InstanceData &id,
                                PFN_vkGetInstanceProcAddr gipa) {
  id.disp.GetInstanceProcAddr = gipa;
  id.disp.DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
      gipa(id.instance, "vkDestroyInstance"));
  id.disp.EnumeratePhysicalDevices =
      reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
          gipa(id.instance, "vkEnumeratePhysicalDevices"));
  id.disp.GetPhysicalDeviceQueueFamilyProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          gipa(id.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  id.disp.GetPhysicalDeviceMemoryProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
          gipa(id.instance, "vkGetPhysicalDeviceMemoryProperties"));
}
void populate_device_dispatch(DeviceData &dd, PFN_vkGetDeviceProcAddr gdpa) {
  dd.disp.GetDeviceProcAddr = gdpa;
  dd.disp.DestroyDevice =
      reinterpret_cast<PFN_vkDestroyDevice>(gdpa(dd.device, "vkDestroyDevice"));
  dd.disp.QueueSubmit =
      reinterpret_cast<PFN_vkQueueSubmit>(gdpa(dd.device, "vkQueueSubmit"));
  dd.disp.DeviceWaitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(
      gdpa(dd.device, "vkDeviceWaitIdle"));
  dd.disp.AllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(
      gdpa(dd.device, "vkAllocateMemory"));
  dd.disp.FreeMemory =
      reinterpret_cast<PFN_vkFreeMemory>(gdpa(dd.device, "vkFreeMemory"));
  dd.disp.MapMemory =
      reinterpret_cast<PFN_vkMapMemory>(gdpa(dd.device, "vkMapMemory"));
  dd.disp.UnmapMemory =
      reinterpret_cast<PFN_vkUnmapMemory>(gdpa(dd.device, "vkUnmapMemory"));
  dd.disp.BindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(
      gdpa(dd.device, "vkBindBufferMemory"));
  dd.disp.CreateBuffer =
      reinterpret_cast<PFN_vkCreateBuffer>(gdpa(dd.device, "vkCreateBuffer"));
  dd.disp.DestroyBuffer =
      reinterpret_cast<PFN_vkDestroyBuffer>(gdpa(dd.device, "vkDestroyBuffer"));
  dd.disp.GetBufferMemoryRequirements =
      reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(
          gdpa(dd.device, "vkGetBufferMemoryRequirements"));
  dd.disp.CreateCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>(
      gdpa(dd.device, "vkCreateCommandPool"));
  dd.disp.DestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(
      gdpa(dd.device, "vkDestroyCommandPool"));
  dd.disp.AllocateCommandBuffers =
      reinterpret_cast<PFN_vkAllocateCommandBuffers>(
          gdpa(dd.device, "vkAllocateCommandBuffers"));
  dd.disp.BeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(
      gdpa(dd.device, "vkBeginCommandBuffer"));
  dd.disp.EndCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>(
      gdpa(dd.device, "vkEndCommandBuffer"));
  dd.disp.ResetCommandBuffer = reinterpret_cast<PFN_vkResetCommandBuffer>(
      gdpa(dd.device, "vkResetCommandBuffer"));
  dd.disp.CmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
      gdpa(dd.device, "vkCmdPipelineBarrier"));
  dd.disp.CmdCopyImageToBuffer = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(
      gdpa(dd.device, "vkCmdCopyImageToBuffer"));
  dd.disp.CreateFence =
      reinterpret_cast<PFN_vkCreateFence>(gdpa(dd.device, "vkCreateFence"));
  dd.disp.DestroyFence =
      reinterpret_cast<PFN_vkDestroyFence>(gdpa(dd.device, "vkDestroyFence"));
  dd.disp.ResetFences =
      reinterpret_cast<PFN_vkResetFences>(gdpa(dd.device, "vkResetFences"));
  dd.disp.WaitForFences =
      reinterpret_cast<PFN_vkWaitForFences>(gdpa(dd.device, "vkWaitForFences"));
  dd.disp.QueuePresentKHR = reinterpret_cast<PFN_vkQueuePresentKHR>(
      gdpa(dd.device, "vkQueuePresentKHR"));
  dd.disp.CreateSwapchainKHR = reinterpret_cast<PFN_vkCreateSwapchainKHR>(
      gdpa(dd.device, "vkCreateSwapchainKHR"));
  dd.disp.DestroySwapchainKHR = reinterpret_cast<PFN_vkDestroySwapchainKHR>(
      gdpa(dd.device, "vkDestroySwapchainKHR"));
  dd.disp.GetSwapchainImagesKHR = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(
      gdpa(dd.device, "vkGetSwapchainImagesKHR"));
}
VKAPI_ATTR VkResult VKAPI_CALL rgbCapture_CreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkInstance *pInstance) {
  log_init();
  RGBCAP_LOG_INFO("vkCreateInstance");

  const VkLayerInstanceCreateInfo *chain =
      find_instance_chain(pCreateInfo, VK_LAYER_LINK_INFO);
  if (!chain) {
    RGBCAP_LOG_ERROR("missing VK_LAYER_LINK_INFO chain");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  PFN_vkGetInstanceProcAddr next_gipa =
      chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  auto next_create = reinterpret_cast<PFN_vkCreateInstance>(
      next_gipa(nullptr, "vkCreateInstance"));

  // Advance the chain so the next layer down sees its own info.
  const_cast<VkLayerInstanceCreateInfo *>(chain)->u.pLayerInfo =
      chain->u.pLayerInfo->pNext;

  VkResult r = next_create(pCreateInfo, pAllocator, pInstance);
  if (r != VK_SUCCESS)
    return r;

  std::lock_guard<std::mutex> lk(g_registry_mu);
  auto &id = g_instances[handle_key(*pInstance)];
  id.instance = *pInstance;
  populate_instance_dispatch(id, next_gipa);
  RGBCAP_LOG_INFO("instance %p registered", static_cast<void *>(*pInstance));
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL rgbCapture_DestroyInstance(
    VkInstance instance, const VkAllocationCallbacks *pAllocator) {
  PFN_vkDestroyInstance next_destroy = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mu);
    auto it = g_instances.find(handle_key(instance));
    if (it != g_instances.end()) {
      next_destroy = it->second.disp.DestroyInstance;
      g_instances.erase(it);
    }
  }
  if (next_destroy)
    next_destroy(instance, pAllocator);
  RGBCAP_LOG_INFO("instance %p destroyed", static_cast<void *>(instance));
}

VKAPI_ATTR VkResult VKAPI_CALL rgbCapture_CreateDevice(
    VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkDevice *pDevice) {
  log_init();
  RGBCAP_LOG_INFO("vkCreateDevice");

  const VkLayerDeviceCreateInfo *chain =
      find_device_chain(pCreateInfo, VK_LAYER_LINK_INFO);
  if (!chain) {
    RGBCAP_LOG_ERROR("missing VK_LAYER_LINK_INFO chain (device)");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  PFN_vkGetInstanceProcAddr next_gipa =
      chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr next_gdpa =
      chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  auto next_create = reinterpret_cast<PFN_vkCreateDevice>(
      next_gipa(nullptr, "vkCreateDevice"));

  const_cast<VkLayerDeviceCreateInfo *>(chain)->u.pLayerInfo =
      chain->u.pLayerInfo->pNext;

  VkDeviceCreateInfo info = *pCreateInfo;
  std::vector<const char *> extensions(info.ppEnabledExtensionNames,
                                       info.ppEnabledExtensionNames +
                                           info.enabledExtensionCount);
  extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  info.enabledExtensionCount = extensions.size();
  info.ppEnabledExtensionNames = extensions.data();
  VkResult r = next_create(physicalDevice, &info, pAllocator, pDevice);
  if (r != VK_SUCCESS)
    return r;

  // Find an instance whose dispatch key matches the physicalDevice's.
  void *phys_key = handle_key(physicalDevice);
  InstanceData *id = get_instance_data_from_dispatch_key(phys_key);
  if (!id) {
    RGBCAP_LOG_ERROR("no instance for physicalDevice %p; degraded passthrough",
                     static_cast<void *>(physicalDevice));
  }

  DeviceData *new_dd = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mu);
    auto &dd = g_devices[handle_key(*pDevice)];
    dd.device = *pDevice;
    dd.phys = physicalDevice;
    populate_device_dispatch(dd, next_gdpa);
    if (id) {
      id->disp.GetPhysicalDeviceMemoryProperties(physicalDevice, &dd.mem_props);
    }
    // Pick the first queue family with graphics (it always has transfer).
    if (id) {
      uint32_t qf_count = 0;
      id->disp.GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qf_count,
                                                      nullptr);
      std::vector<VkQueueFamilyProperties> props(qf_count);
      id->disp.GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qf_count,
                                                      props.data());
      for (uint32_t i = 0; i < qf_count; ++i) {
        if (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
          dd.queue_family_index = i;
          break;
        }
      }
    }
    new_dd = &dd;
  }

  // Allocate the command pool, command buffer, and readback fence.
  // If it fails, mark degraded and return SUCCESS so the app still runs.
  if (new_dd) {
    initialise_device_capture(*new_dd);
  }
  RGBCAP_LOG_INFO("device %p registered (qf=%u, ready=%d)",
                  static_cast<void *>(*pDevice),
                  new_dd ? new_dd->queue_family_index : UINT32_MAX,
                  new_dd ? int(new_dd->ready) : 0);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL rgbCapture_DestroyDevice(
    VkDevice device, const VkAllocationCallbacks *pAllocator) {
  PFN_vkDestroyDevice next_destroy = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mu);
    auto it = g_devices.find(handle_key(device));
    if (it != g_devices.end()) {
      shutdown_device_capture(it->second);
      next_destroy = it->second.disp.DestroyDevice;
      g_devices.erase(it);
    }
  }
  if (next_destroy)
    next_destroy(device, pAllocator);
  RGBCAP_LOG_INFO("device %p destroyed", static_cast<void *>(device));
}

} // namespace rgbcap
extern "C" {
__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
rgbCapture_GetInstanceProcAddr(VkInstance instance, const char *name);
__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
rgbCapture_GetDeviceProcAddr(VkDevice device, const char *name);
}
namespace {
PFN_vkVoidFunction hook(const char *name) {
  if (!name)
    return nullptr;
#define HOOK(name)                                                             \
  if (!std::strcmp(pName, "vk" #name))                                         \
  return reinterpret_cast<PFN_vkVoidFunction>(rgbcap::rgbCapture_##name)
  const char *pName = name;
  HOOK(CreateInstance);
  HOOK(DestroyInstance);
  HOOK(CreateDevice);
  HOOK(DestroyDevice);
  HOOK(QueuePresentKHR);
  HOOK(CreateSwapchainKHR);
  HOOK(DestroySwapchainKHR);
  HOOK(GetSwapchainImagesKHR);
#undef HOOK
  if (!std::strcmp(name, "vkGetInstanceProcAddr"))
    return reinterpret_cast<PFN_vkVoidFunction>(rgbCapture_GetInstanceProcAddr);
  if (!std::strcmp(name, "vkGetDeviceProcAddr"))
    return reinterpret_cast<PFN_vkVoidFunction>(rgbCapture_GetDeviceProcAddr);
  return nullptr;
}
} // namespace
extern "C" {
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
rgbCapture_GetInstanceProcAddr(VkInstance instance, const char *name) {
  if (auto fn = hook(name))
    return fn;
  auto *data = rgbcap::get_instance_data(instance);
  auto next = data ? data->disp.GetInstanceProcAddr(instance, name) : nullptr;
  if (next) if (auto fn = rgbcap::depth_hook(name)) return fn;
  return next;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
rgbCapture_GetDeviceProcAddr(VkDevice device, const char *name) {
  if (auto fn = hook(name))
    return fn;
  auto *data = rgbcap::get_device_data(device);
  auto next = data ? data->disp.GetDeviceProcAddr(device, name) : nullptr;
  if (next) if (auto fn = rgbcap::depth_hook(name)) return fn;
  return next;
}
}
