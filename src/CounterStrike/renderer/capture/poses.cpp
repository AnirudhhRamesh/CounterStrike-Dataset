// Read the client's evaluated player and attachment skeletons at presentation.
#include "poses.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unordered_set>
#include <unistd.h>
#include <vector>

namespace rgbcap {
namespace {
// These locations were checked against these exact Linux client binaries.
struct ClientLayout {
  const char *build_id;
  uintptr_t entities, view, projection, combined, view_vtable, setup, client_vtable;
  unsigned field_count, fields, viewmodel_near;
};
const ClientLayout layouts[] = {
  {"866bdc006498e2bd6c29f467f991d14ec969833a", 0x4910af0, 0x493bc00, 0x493bbc0, 0x493bb80, 0x44f8d18, 0x19cb3e0, 0x44ecdc0, 36, 48, 0x4dc},
  {"f9994e0769ade6c0075ccda26714ffdfaa1de00c", 0x480dc10, 0x4835900, 0x48358c0, 0x4835880, 0x43fcf58, 0x19a5d50, 0x43f0ee0, 36, 48, 0x4dc},
  {"0a21c4362e348d1bd69631556347a7fc1ee62258", 0x458f450, 0x45aef00, 0x45aeec0, 0x45aee80, 0x41cb6e8, 0x1823420, 0x41c00a0, 28, 40, 0x4e0},
};
uintptr_t client_base = 0;
const ClientLayout *layout = nullptr;
std::mutex camera_lock;
std::condition_variable frame_captured;
std::atomic<bool> capture_active{false};
float camera_matrices[48]{};
float viewmodel_parameters[3]{};
int camera_demo_tick = -1;
void *tick_engine = nullptr;
int find_tick_engine(dl_phdr_info *info, size_t, void *) {
  if (!info->dlpi_name || !strstr(info->dlpi_name, "/libengine2.so")) return 0;
  auto handle = dlopen(info->dlpi_name, RTLD_NOW | RTLD_NOLOAD);
  if (!handle) return 0;
  auto factory = reinterpret_cast<void *(*)(const char *, int *)>(dlsym(handle, "CreateInterface"));
  if (factory) tick_engine = factory("Source2EngineToClient001", nullptr);
  return tick_engine ? 1 : 0;
}
int read_demo_tick() {
  const char *configured_slot = std::getenv("CS2_DEMO_PLAYER_SLOT");
  if (!configured_slot) return -1;
  if (!tick_engine) dl_iterate_phdr(find_tick_engine, nullptr);
  if (!tick_engine) return -1;
  auto table = *reinterpret_cast<void ***>(tick_engine);
  // The archived controller uses slot 67; the newer client uses slot 69.
  const int slot = std::atoi(configured_slot);
  if (slot != 67 && slot != 69) return -1;
  auto demo = reinterpret_cast<void *(*)(void *)>(table[slot])(tick_engine);
  if (!demo) return -1;
  auto demo_table = *reinterpret_cast<void ***>(demo);
  const int tick = reinterpret_cast<int (*)(void *)>(demo_table[4])(demo);
  static bool reported = false;
  if (!reported && tick >= 0) {
    std::fprintf(stderr, "Demo tick probe: slot=%d tick=%d\n", slot, tick);
    reported = true;
  }
  return tick;
}
uint64_t camera_sequence = 0;
uint64_t captured_sequence = 0;
uint64_t copied_camera_sequence = 0;
void (*original_setup)(void *) = nullptr;
void (*original_stage)(void *, int) = nullptr;
FILE *output = nullptr;
std::string current_path;

bool read_memory(uintptr_t address, void *data, size_t size) {
  iovec local{data, size}, remote{reinterpret_cast<void *>(address), size};
  return address && process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size);
}
template <class T> T read(uintptr_t address) {
  T value{};
  read_memory(address, &value, sizeof value);
  return value;
}

int find_client(dl_phdr_info *info, size_t, void *) {
  if (!info->dlpi_name || !strstr(info->dlpi_name, "/libclient.so")) return 0;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const auto &header = info->dlpi_phdr[i];
    if (header.p_type != PT_NOTE) continue;
    auto at = reinterpret_cast<const unsigned char *>(info->dlpi_addr + header.p_vaddr);
    auto end = at + header.p_memsz;
    while (size_t(end - at) >= sizeof(ElfW(Nhdr))) {
      ElfW(Nhdr) note;
      memcpy(&note, at, sizeof note);
      at += sizeof note;
      size_t names = (size_t(note.n_namesz) + 3) & ~size_t(3);
      size_t bytes = (size_t(note.n_descsz) + 3) & ~size_t(3);
      if (names > size_t(end - at) || bytes > size_t(end - at) - names) break;
      if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 && !memcmp(at, "GNU", 4) && note.n_descsz == 20) {
        char id[41]{};
        for (unsigned j = 0; j < 20; ++j) snprintf(id + j * 2, 3, "%02x", at[names + j]);
        for (const auto &candidate : layouts) if (!strcmp(id, candidate.build_id)) {
          layout = &candidate;
          client_base = info->dlpi_addr;
        }
      }
      at += names + bytes;
    }
  }
  return 1;
}

void setup_camera(void *self) {
  // Keep the next client update from starting while this camera is still being computed.
  std::lock_guard<std::mutex> lock(camera_lock);
  original_setup(self);
  camera_demo_tick = read_demo_tick();

  // Save this frame's camera now; the globals can advance before its image is presented.
  if (!read_memory(client_base + layout->view, camera_matrices, 64) ||
      !read_memory(client_base + layout->projection, camera_matrices + 16, 64) ||
      !read_memory(client_base + layout->combined, camera_matrices + 32, 64)) throw std::runtime_error("Cannot read capture camera");

  // CViewSetup stores the first-person model's FOV and clipping planes here.
  auto pointer = reinterpret_cast<uintptr_t>(self);
  viewmodel_parameters[0] = read<float>(pointer + 0x4ac);
  viewmodel_parameters[1] = read<float>(pointer + layout->viewmodel_near);
  viewmodel_parameters[2] = read<float>(pointer + layout->viewmodel_near + 4);
  ++camera_sequence;
}

void frame_stage(void *self, int stage) {
  // Before the next client frame, wait until this image's joints have been copied.
  if (stage == 0 && capture_active.load()) {
    std::unique_lock<std::mutex> lock(camera_lock);
    if (!frame_captured.wait_for(lock, std::chrono::seconds(5), [] { return !capture_active.load() || camera_sequence <= captured_sequence; }))
      throw std::runtime_error("CS2 did not present the frame before updating player joints");
  }
  original_stage(self, stage);
}

void replace_callback(void **entry, void *callback) {
  auto page = reinterpret_cast<uintptr_t>(entry) & ~(uintptr_t(getpagesize()) - 1);
  if (mprotect(reinterpret_cast<void *>(page), getpagesize(), PROT_READ | PROT_WRITE))
    throw std::runtime_error("Cannot install pose capture callback");
  __atomic_store_n(entry, callback, __ATOMIC_RELEASE);
  if (mprotect(reinterpret_cast<void *>(page), getpagesize(), PROT_READ)) abort();
}

void *install_camera(void *) {
  // Steam and the client can take several minutes to finish their first load.
  for (unsigned attempt = 0; attempt < 6000; ++attempt) {
    if (!dl_iterate_phdr(find_client, nullptr)) { usleep(100000); continue; }
    if (!layout) { fprintf(stderr, "POSES unsupported client build\n"); return nullptr; }
    auto slot = reinterpret_cast<void **>(client_base + layout->view_vtable + 4 * sizeof(void *));
    if (*slot != reinterpret_cast<void *>(client_base + layout->setup)) { usleep(100000); continue; }
    original_setup = reinterpret_cast<void (*)(void *)>(*slot);
    replace_callback(slot, reinterpret_cast<void *>(&setup_camera));

    fprintf(stderr, "POSES installed camera observer for %s\n", layout->build_id);
    return nullptr;
  }
  return nullptr;
}

// Read named fields through the game's schema rather than guessing entity layouts.
int field(void *scope, const char *class_name, const char *field_name) {
  auto table = *reinterpret_cast<void ***>(scope);
  auto description = reinterpret_cast<void *(*)(void *, const char *)>(table[2])(scope, class_name);
  if (!description) throw std::runtime_error("Pose capture class is unavailable");
  auto pointer = reinterpret_cast<uintptr_t>(description);
  auto count = read<uint16_t>(pointer + layout->field_count);
  auto fields = read<uintptr_t>(pointer + layout->fields);
  if (count > 2000) throw std::runtime_error("Pose capture schema layout differs");
  for (unsigned index = 0; index < count; ++index) {
    auto entry = fields + index * 32;
    char name[256]{};
    read_memory(read<uintptr_t>(entry), name, sizeof(name) - 1);
    if (!strcmp(name, field_name)) return read<int>(entry + 16);
  }
  throw std::runtime_error(std::string("Pose capture field is unavailable: ") + field_name);
}

struct Fields {
  int scene, health, model, model_name, mesh_mask, effects, dormant, child, sibling, owner, pawn, steam, hud, simulation, weapon_services, active_weapon, viewmodel_attachment, parent;
  int render_component, render_enabled, with_viewmodels;
};
Fields fields{};
bool schema_ready = false;
void resolve_fields() {
  auto library = dlopen("libschemasystem.so", RTLD_NOW | RTLD_NOLOAD);
  if (!library) throw std::runtime_error("Pose capture schema library is unavailable");
  auto factory = reinterpret_cast<void *(*)(const char *, int *)>(dlsym(library, "CreateInterface"));
  auto system = factory ? factory("SchemaSystem_001", nullptr) : nullptr;
  if (!system) throw std::runtime_error("Pose capture schema interface is unavailable");
  auto table = *reinterpret_cast<void ***>(system);
  auto scope = reinterpret_cast<void *(*)(void *, const char *, void *)>(table[13])(system, "libclient.so", nullptr);
  if (!scope) throw std::runtime_error("Pose capture client schema is unavailable");
  fields = {
    field(scope, "C_BaseEntity", "m_pGameSceneNode"), field(scope, "C_BaseEntity", "m_iHealth"),
    field(scope, "CSkeletonInstance", "m_modelState"), field(scope, "CModelState", "m_ModelName"),
    field(scope, "CModelState", "m_MeshGroupMask"), field(scope, "C_BaseEntity", "m_fEffects"),
    field(scope, "CGameSceneNode", "m_bDormant"), field(scope, "CGameSceneNode", "m_pChild"),
    field(scope, "CGameSceneNode", "m_pNextSibling"), field(scope, "CGameSceneNode", "m_pOwner"),
    field(scope, "CCSPlayerController", "m_hPlayerPawn"), field(scope, "CBasePlayerController", "m_steamID"),
    field(scope, "C_CSPlayerPawn", "m_hHudModelArms"), field(scope, "C_BaseEntity", "m_flSimulationTime"),
    field(scope, "C_BasePlayerPawn", "m_pWeaponServices"), field(scope, "CPlayer_WeaponServices", "m_hActiveWeapon"),
    field(scope, "C_EconEntity", "m_hViewmodelAttachment"), field(scope, "CGameSceneNode", "m_pParent"),
    field(scope, "C_BaseEntity", "m_pRenderComponent"), field(scope, "CRenderComponent", "m_bEnableRendering"),
    field(scope, "CRenderComponent", "m_bIsRenderingWithViewModels")
  };
  schema_ready = true;
}

uintptr_t entity(uintptr_t system, unsigned index) {
  auto chunk = read<uintptr_t>(system + 16 + 8 * (index / 512));
  return chunk ? read<uintptr_t>(chunk + 112 * (index % 512)) : 0;
}

// Temporary records retain controller slots, never Steam IDs or player names.
struct Bone { float position[4], rotation[4]; };
struct ObjectHeader {
  uint32_t instance, parent, player_slot, count;
  uint64_t mesh_mask;
  uint32_t effects, dormant, viewmodel;
  float simulation_time;
  char model[256];
  uint32_t render_enabled;
};
static_assert(sizeof(ObjectHeader) == 304);
struct Object { ObjectHeader header{}; std::vector<Bone> bones; };
std::unordered_set<uintptr_t> visited;
void collect_node(uintptr_t node, unsigned slot, unsigned parent, std::vector<Object> &objects, unsigned depth = 0) {
  if (!node || depth > 12 || !visited.insert(node).second) return;
  if (visited.size() > 256) throw std::runtime_error("Pose capture scene hierarchy is too large");
  auto object = read<uintptr_t>(node + fields.owner);
  Object value;
  value.header.instance = objects.size() + 1;
  value.header.parent = parent;
  value.header.player_slot = slot;
  read_memory(read<uintptr_t>(node + fields.model + fields.model_name), value.header.model, 255);
  auto pointer = read<uintptr_t>(node + fields.model + 0x80);
  auto count = read<uint16_t>(node + fields.model + 0x94);
  unsigned current = parent;
  if (strstr(value.header.model, ".vmdl") && pointer && count > 0 && count <= 256) {
    value.header.count = count;
    value.header.mesh_mask = read<uint64_t>(node + fields.model + fields.mesh_mask);
    value.header.effects = read<uint32_t>(object + fields.effects);
    value.header.dormant = read<uint8_t>(node + fields.dormant);
    value.header.simulation_time = read<float>(object + fields.simulation);
    // Holstered weapons keep their last pose, but CS2 disables their rendering.
    auto render = read<uintptr_t>(object + fields.render_component);
    value.header.render_enabled = render && read<uint8_t>(render + fields.render_enabled);
    // First-person weapons can remain attached to hidden world models during a switch.
    value.header.viewmodel = render && read<uint8_t>(render + fields.with_viewmodels);
    value.bones.resize(count);
    if (!read_memory(pointer, value.bones.data(), count * sizeof(Bone))) throw std::runtime_error("Cannot read evaluated bones");
    current = value.header.instance;
    objects.push_back(std::move(value));
  }
  unsigned children = 0;
  for (auto child = read<uintptr_t>(node + fields.child); child; child = read<uintptr_t>(child + fields.sibling)) {
    if (++children > 256) throw std::runtime_error("Pose capture child chain is cyclic");
    collect_node(child, slot, current, objects, depth + 1);
  }
}

// Capture weapon models that are no longer attached to a living player.
void collect_world_weapons(uintptr_t system, std::vector<Object> &objects) {
  // The first 32 groups hold objects sent by the server, including dropped weapons.
  // Each group has 512 slots of 112 bytes; the first pointer identifies the object.
  std::array<std::array<uintptr_t, 14>, 512> entries;
  for (unsigned chunk_index = 0; chunk_index < 32; ++chunk_index) {
    auto chunk = read<uintptr_t>(system + 16 + 8 * chunk_index);
    if (!chunk || !read_memory(chunk, entries.data(), sizeof entries)) continue;
    for (const auto &entry : entries) {
      auto object = entry[0];
      if (!object) continue;
      auto node = read<uintptr_t>(object + fields.scene);
      if (!node || visited.count(node)) continue;

      char model[256]{};
      if (!read_memory(read<uintptr_t>(node + fields.model + fields.model_name), model, 255)) continue;
      if (strncmp(model, "weapons/", 8) || (read<uint32_t>(object + fields.effects) & 32)) continue;
      collect_node(node, 0, 0, objects);
    }
  }
}

struct FrameHeader {
  uint64_t frame, camera_sequence;
  uint32_t objects, reserved;
  float camera[48], viewmodel[3];
  uint32_t padding;
};
static_assert(sizeof(FrameHeader) == 232);
void write(const void *data, size_t bytes) {
  if (fwrite(data, 1, bytes, output) != bytes) throw std::runtime_error("Cannot save captured bones");
}

__attribute__((constructor)) void initialize_poses() {
  const char *enabled = getenv("CAPTURE_POSES");
  if (!enabled || strcmp(enabled, "1")) return;
  char name[4096]{};
  auto size = readlink("/proc/self/exe", name, sizeof(name) - 1);
  if (size < 4 || strcmp(name + size - 4, "/cs2")) return;
  pthread_t thread;
  if (pthread_create(&thread, nullptr, install_camera, nullptr)) abort();
  pthread_detach(thread);
}
} // namespace

void capture_poses(uint64_t frame, const std::string &video_path, bool wait_for_depth) {
  const char *enabled = getenv("CAPTURE_POSES");
  if (!enabled || strcmp(enabled, "1")) return;
  if (current_path != video_path) finish_poses();
  std::lock_guard<std::mutex> lock(camera_lock);
  if (!layout || !camera_sequence) throw std::runtime_error(std::string("Pose camera is not ready: client=") + (layout ? layout->build_id : "not found") + ", sequence=" + std::to_string(camera_sequence));

  // CSDM is running now. Keep its commands when observing the start of each client frame.
  if (!original_stage) {
    auto stage_slot = reinterpret_cast<void **>(client_base + layout->client_vtable + 36 * sizeof(void *));
    original_stage = reinterpret_cast<void (*)(void *, int)>(*stage_slot);
    replace_callback(stage_slot, reinterpret_cast<void *>(&frame_stage));
  }

  if (!schema_ready) resolve_fields();

  if (!output) {
    current_path = video_path;
    output = fopen((video_path + ".poses").c_str(), "wb");
    if (!output) throw std::runtime_error("Cannot open pose capture file");
  }

  capture_active = true;
  if (std::getenv("CS2_DEMO_PLAYER_SLOT")) {
    auto trace = fopen((video_path + ".ticks").c_str(), "a");
    if (!trace) throw std::runtime_error("Cannot write frame tick probe");
    fprintf(trace, "%llu %llu %d\n", (unsigned long long)frame, (unsigned long long)camera_sequence, camera_demo_tick);
    fclose(trace);
  }
  FrameHeader header{};
  header.frame = frame;
  header.camera_sequence = camera_sequence;
  copied_camera_sequence = camera_sequence;
  memcpy(header.camera, camera_matrices, sizeof header.camera);
  memcpy(header.viewmodel, viewmodel_parameters, sizeof header.viewmodel);
  auto system = read<uintptr_t>(client_base + layout->entities);
  if (!system) throw std::runtime_error("Cannot read capture players");
  visited.clear();
  std::vector<Object> objects;
  for (unsigned slot = 1; slot <= 64; ++slot) {
    auto controller = entity(system, slot);
    if (!controller) continue;
    auto steam = read<uint64_t>(controller + fields.steam);
    if (steam < 76500000000000000ULL || steam > 76600000000000000ULL) continue;
    auto handle = read<uint32_t>(controller + fields.pawn);
    if (handle == 0xffffffffu) continue;
    auto pawn = entity(system, handle & 0x7fffu);
    if (!pawn || read<int>(pawn + fields.health) <= 0) continue;
    // Read the first-person models, then the player's world models.
    auto services = read<uintptr_t>(pawn + fields.weapon_services);
    auto weapon_handle = services ? read<uint32_t>(services + fields.active_weapon) : 0xffffffffu;
    auto weapon = weapon_handle != 0xffffffffu ? entity(system, weapon_handle & 0x7fffu) : 0;
    auto attachment = weapon ? read<uint32_t>(weapon + fields.viewmodel_attachment) : 0xffffffffu;
    auto model = attachment != 0xffffffffu ? entity(system, attachment & 0x7fffu) : 0;
    if (model) {
      auto node = read<uintptr_t>(model + fields.scene);
      for (unsigned depth = 0; node && depth < 12; ++depth) {
        auto parent = read<uintptr_t>(node + fields.parent);
        if (!parent) break;
        node = parent;
      }
      collect_node(node, slot, 0, objects);
    }
    auto hud = read<uint32_t>(pawn + fields.hud);
    auto arms = hud != 0xffffffffu ? entity(system, hud & 0x7fffu) : 0;
    if (arms) collect_node(read<uintptr_t>(arms + fields.scene), slot, 0, objects);
    collect_node(read<uintptr_t>(pawn + fields.scene), slot, 0, objects);
  }
  collect_world_weapons(system, objects);
  header.objects = objects.size();
  write(&header, sizeof header);
  for (const auto &object : objects) {
    write(&object.header, sizeof object.header);
    write(object.bones.data(), object.bones.size() * sizeof(Bone));
  }
  if (fflush(output)) throw std::runtime_error("Cannot flush captured bones");
  if (!wait_for_depth) {
    captured_sequence = camera_sequence;
    frame_captured.notify_all();
  }
}

void finish_pose_frame() {
  // Use the camera number saved with these joints when allowing CS2 to continue.
  std::lock_guard<std::mutex> lock(camera_lock);
  captured_sequence = copied_camera_sequence;
  frame_captured.notify_all();
}

void finish_poses() {
  std::lock_guard<std::mutex> lock(camera_lock);
  capture_active = false;
  frame_captured.notify_all();
  if (output) {
    const int result = fclose(output);
    output = nullptr;
    if (result) throw std::runtime_error("Cannot finish pose capture file");
  }
}
} // namespace rgbcap
