// Author: UnusMundusWave
//
// Halo — vk: minimal Vulkan layer: buffers addressed by pointer, one pipeline layout, linear recording, one submission per step.
module;
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstring>
#include <deque>
#include <fstream>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include <format>
export module halo.vk;
import halo.spirv;
import halo.util;

#define HALO_INSTANCE_FN(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceMemoryProperties2) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define HALO_DEVICE_FN(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkCreateFence) X(vkDestroyFence) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateQueryPool) X(vkDestroyQueryPool) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkGetBufferDeviceAddress) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetQueryPool) X(vkCmdWriteTimestamp2) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdPipelineBarrier2) X(vkResetFences) X(vkQueueSubmit) X(vkWaitForFences) X(vkGetQueryPoolResults) X(vkDeviceWaitIdle)

export namespace halo {

struct Buf {
    u64 addr = 0; usize size = 0; u8* map = nullptr; VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    void write(usize off, std::span<const u8> b) const { ensure(off + b.size() <= size, "write outside the buffer"); std::memcpy(map + off, b.data(), b.size()); }
    std::span<const float> floats(usize n) const { ensure(n * 4 <= size, "read outside the buffer"); return {reinterpret_cast<const float*>(map), n}; }
    std::span<const u32> uints(usize n) const { ensure(n * 4 <= size, "read outside the buffer"); return {reinterpret_cast<const u32*>(map), n}; }
};
enum class Kind { Vram, Host };

/// Push constants in the order of the shader; remembers which words are addresses, for the trace.
struct Pc {
    u8 b[256]; u16 n = 0; u64 addresses = 0;
    Pc() {}
    Pc&& p(u64 a) && { addresses |= 1ull << (n / 4); return std::move(*this).raw(&a, 8); }
    Pc&& u(u32 a) && { return std::move(*this).raw(&a, 4); }
    Pc&& f(std::span<const float> a) && { return std::move(*this).raw(a.data(), a.size_bytes()); }
private:
    Pc&& raw(const void* a, usize k) && { if (n + k > sizeof b) fail("push constants too long"); std::memcpy(b + n, a, k); n += static_cast<u16>(k); return std::move(*this); }
};
struct Cmd { VkPipeline pipe; Pc pc; u32 x = 0, y = 0; VkBuffer indirect = VK_NULL_HANDLE; u64 offset = 0; };
using Phase = std::vector<Cmd>;
using Phases = std::vector<Phase>;

class Gpu {
public:
    std::string name; usize used = 0; u64 submissions = 0;

    Gpu() {
#ifdef _WIN32
        lib_ = LoadLibraryW(L"vulkan-1.dll"); ensure(lib_ != nullptr, "vulkan-1.dll not found");
        getInstance_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib_, "vkGetInstanceProcAddr"));
#else
        lib_ = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL); ensure(lib_ != nullptr, "libvulkan.so.1 not found");
        getInstance_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib_, "vkGetInstanceProcAddr"));
#endif
        const auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstance_(nullptr, "vkCreateInstance"));
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3; const char* layer = "VK_LAYER_KHRONOS_validation";
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo = &app; if (hasEnv("HALO_VALIDATION")) { ii.enabledLayerCount = 1; ii.ppEnabledLayerNames = &layer; }
        check(createInstance(&ii, nullptr, &inst_), "vkCreateInstance");
#define X(f) f = reinterpret_cast<PFN_##f>(getInstance_(inst_, #f));
        HALO_INSTANCE_FN(X)
#undef X
        u32 n = 0; vkEnumeratePhysicalDevices(inst_, &n, nullptr); std::vector<VkPhysicalDevice> ds(n); vkEnumeratePhysicalDevices(inst_, &n, ds.data()); VkPhysicalDeviceProperties pr{};
        for (const auto d : ds) { vkGetPhysicalDeviceProperties(d, &pr); if (pr.vendorID == 0x1002) { phys_ = d; break; } } ensure(phys_ != nullptr, "no AMD GPU"); name = pr.deviceName; period_ = pr.limits.timestampPeriod;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, nullptr); std::vector<VkQueueFamilyProperties> qs(n); vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, qs.data());
        // a dedicated compute queue when there is one: the display is not held up
        const auto compute = [](const auto& q) { return (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0; }; auto qi = std::ranges::find_if(qs, [&](const auto& q) { return compute(q) && !(q.queueFlags & VK_QUEUE_GRAPHICS_BIT); }); if (qi == qs.end()) qi = std::ranges::find_if(qs, compute);
        ensure(qi != qs.end(), "no compute queue"); const auto qf = static_cast<u32>(qi - qs.begin()); const float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueFamilyIndex = qf; q.queueCount = 1; q.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = f13.computeFullSubgroups = f13.synchronization2 = f13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.bufferDeviceAddress = f12.scalarBlockLayout = f12.hostQueryReset = f12.subgroupBroadcastDynamicId = f12.shaderFloat16 = f12.shaderInt8 = f12.storageBuffer8BitAccess = f12.vulkanMemoryModel = f12.vulkanMemoryModelDeviceScope = VK_TRUE;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f11}; fc.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceFeatures f{}; f.shaderInt64 = VK_TRUE; const char* ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &fc}; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &q; di.enabledExtensionCount = 1; di.ppEnabledExtensionNames = &ext; di.pEnabledFeatures = &f;
        check(vkCreateDevice(phys_, &di, nullptr, &dev_), "vkCreateDevice");
#define X(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(dev_, #f));
        HALO_DEVICE_FN(X)
#undef X
        vkGetDeviceQueue(dev_, qf, 0, &queue_);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.queueFamilyIndex = qf; pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; check(vkCreateCommandPool(dev_, &pi, nullptr, &pool_), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = pool_; ai.commandBufferCount = 1; check(vkAllocateCommandBuffers(dev_, &ai, &cb_), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; check(vkCreateFence(dev_, &fi, nullptr, &fence_), "vkCreateFence");
        const VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256}; VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; li.pushConstantRangeCount = 1; li.pPushConstantRanges = &r; check(vkCreatePipelineLayout(dev_, &li, nullptr, &layout_), "vkCreatePipelineLayout");
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = NQ; check(vkCreateQueryPool(dev_, &qpi, nullptr, &queries_), "vkCreateQueryPool");
        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_); hostOnly_ = hasEnv("HALO_RAM"); if (const auto t = env("HALO_COMMANDS"); !t.empty()) trace_.open(t, std::ios::binary);
    }
    Gpu(const Gpu&) = delete; Gpu& operator=(const Gpu&) = delete;
    ~Gpu() {
        if (!dev_) return;
        vkDeviceWaitIdle(dev_); for (const auto p : pipes_) vkDestroyPipeline(dev_, p, nullptr); for (const auto& [b, m] : live_) { vkDestroyBuffer(dev_, b, nullptr); vkFreeMemory(dev_, m, nullptr); }
        vkDestroyQueryPool(dev_, queries_, nullptr); vkDestroyPipelineLayout(dev_, layout_, nullptr); vkDestroyFence(dev_, fence_, nullptr); vkDestroyCommandPool(dev_, pool_, nullptr); vkDestroyDevice(dev_, nullptr); vkDestroyInstance(inst_, nullptr);
    }

    /// Free VRAM announced by the driver (largest local heap), in bytes.
    u64 freeVram() const {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT}; VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b}; vkGetPhysicalDeviceMemoryProperties2(phys_, &p); u64 m = 0;
        for (u32 i = 0; i < p.memoryProperties.memoryHeapCount; ++i) if (p.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) m = std::max<u64>(m, b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0);
        return m;
    }
    Buf alloc(usize size, Kind kind) {
        size = roundUp(std::max<usize>(size, 256), 256); ensure(size >> 32 == 0, "a buffer of 4 GiB or more cannot be read with 32-bit offsets");
        // HALO_RAM=1: everything in system memory, to try a few layers while another engine holds the VRAM
        if (hostOnly_) kind = Kind::Host;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        Buf b; b.size = size; check(vkCreateBuffer(dev_, &bi, nullptr, &b.buf), "vkCreateBuffer"); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(dev_, b.buf, &rq);
        constexpr VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT; const VkMemoryPropertyFlags want = kind == Kind::Vram ? hv | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        u32 ty = 0; for (; ty < mem_.memoryTypeCount; ++ty) { const auto fl = mem_.memoryTypes[ty].propertyFlags; if ((rq.memoryTypeBits >> ty & 1) && (fl & want) == want && (kind == Kind::Vram || !(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) break; } ensure(ty < mem_.memoryTypeCount, "no such memory type");
        VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl}; ai.allocationSize = rq.size; ai.memoryTypeIndex = ty;
        if (const auto r = vkAllocateMemory(dev_, &ai, nullptr, &b.mem); r != VK_SUCCESS) { vkDestroyBuffer(dev_, b.buf, nullptr); fail("allocation of {} MiB refused ({}) after {} MiB", size >> 20, static_cast<int>(r), used >> 20); }
        check(vkBindBufferMemory(dev_, b.buf, b.mem, 0), "vkBindBufferMemory"); void* m = nullptr; check(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &m), "vkMapMemory"); b.map = static_cast<u8*>(m);
        VkBufferDeviceAddressInfo ad{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; ad.buffer = b.buf; b.addr = vkGetBufferDeviceAddress(dev_, &ad); used += size; live_.emplace(b.buf, b.mem); if (trace_.is_open()) traced_.push_back({b.addr, size, true}); return b;
    }
    void release(Buf& b) {
        if (!b.buf) return;
        vkDestroyBuffer(dev_, b.buf, nullptr); vkFreeMemory(dev_, b.mem, nullptr); live_.erase(b.buf); used -= b.size; for (auto i = traced_.rbegin(); i != traced_.rend(); ++i) if (i->addr == b.addr && i->live) { i->live = false; break; } b = {};
    }
    bool flat = false;
    VkPipeline pipe(std::span<const u32> spv, std::initializer_list<u32> spec, u32 sg = 64) {
        const std::span<const u32> written = spv; std::vector<u32> moved; if (flat) { moved = flatAddresses(spv); spv = moved; }
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; mi.codeSize = spv.size_bytes(); mi.pCode = spv.data(); VkShaderModule m; check(vkCreateShaderModule(dev_, &mi, nullptr, &m), "vkCreateShaderModule");
        std::vector<VkSpecializationMapEntry> ents; for (u32 i = 0; i < spec.size(); ++i) ents.push_back({i, i * 4, 4}); const VkSpecializationInfo si{static_cast<u32>(ents.size()), ents.data(), spec.size() * 4, spec.begin()};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sz{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; sz.requiredSubgroupSize = sg;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout = layout_; ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sz, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", &si};
        VkPipeline p; const auto r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p); vkDestroyShaderModule(dev_, m, nullptr); check(r, "pipeline"); pipes_.push_back(p);
        std::string s; for (const u32 x : spec) s += (s.empty() ? "" : ", ") + std::to_string(x); names_[p] = std::format("P{}:{:016x}:[{}]:{}", pipes_.size() - 1, hash64(bytesOf(written)), s, sg); return p;
    }

    /// Runs the phases; the commands of one phase overlap. Gives the GPU time of each phase (µs) when `prof`.
    std::vector<double> run(std::span<const Phase> phases, bool prof) {
        if (trace_.is_open()) trace(phases);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer");
        prof = prof && phases.size() < NQ; if (prof) { vkResetQueryPool(dev_, queries_, 0, NQ); vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, 0); }
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; bar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT; bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        bar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT; VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        VkPipeline last = VK_NULL_HANDLE; u32 i = 0;
        for (const auto& ph : phases) {
            for (const auto& c : ph) {
                if (c.pipe != last) { vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe); last = c.pipe; }
                vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, c.pc.n, c.pc.b);
                if (c.indirect) vkCmdDispatchIndirect(cb_, c.indirect, c.offset); else vkCmdDispatch(cb_, c.x, c.y, 1);
            }
            vkCmdPipelineBarrier2(cb_, &dep); if (prof) vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, queries_, ++i); // right after the wait of the barrier: at the compute stage the next phase, already started, is often counted in this one
        }
        VkMemoryBarrier2 hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; hb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; hb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT; hb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT; hb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        dep.pMemoryBarriers = &hb; vkCmdPipelineBarrier2(cb_, &dep); check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); check(vkResetFences(dev_, 1, &fence_), "vkResetFences");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb_; check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit"); ++submissions; check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 20'000'000'000ull), "vkWaitForFences");
        if (!prof) return {};
        std::vector<u64> q(phases.size() + 1); check(vkGetQueryPoolResults(dev_, queries_, 0, static_cast<u32>(q.size()), q.size() * 8, q.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
        std::vector<double> us; for (usize k = 0; k + 1 < q.size(); ++k) us.push_back(static_cast<double>(q[k + 1] - q[k]) * static_cast<double>(period_) / 1000.); return us;
    }

private:
    static constexpr u32 NQ = 2048;
#ifdef _WIN32
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    PFN_vkGetInstanceProcAddr getInstance_ = nullptr;
#define X(f) PFN_##f f = nullptr;
    HALO_INSTANCE_FN(X) HALO_DEVICE_FN(X)
#undef X
    VkInstance inst_ = nullptr; VkPhysicalDevice phys_ = nullptr; VkDevice dev_ = nullptr; VkQueue queue_ = nullptr; VkCommandPool pool_ = VK_NULL_HANDLE; VkCommandBuffer cb_ = nullptr; VkFence fence_ = VK_NULL_HANDLE; VkPipelineLayout layout_ = VK_NULL_HANDLE; VkQueryPool queries_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{}; float period_ = 1; bool hostOnly_ = false; std::vector<VkPipeline> pipes_; std::unordered_map<VkBuffer, VkDeviceMemory> live_; std::unordered_map<VkPipeline, std::string> names_;
    struct Traced { u64 addr, size; bool live; }; std::vector<Traced> traced_; std::ofstream trace_; usize runs_ = 0;

    static void check(VkResult r, const char* what) { if (r != VK_SUCCESS) [[unlikely]] fail("{} : {}", what, static_cast<int>(r)); }
    /// HALO_COMMANDS=file: what is about to run, addresses replaced by (buffer number, offset); the oracle writes the same text.
    void trace(std::span<const Phase> phases) {
        auto s = std::format("run {} phases {}\n", runs_++, phases.size()); usize i = 0;
        const auto where = [&](u64 a) { for (usize k = traced_.size(); k-- > 0;) if (traced_[k].live && a >= traced_[k].addr && a < traced_[k].addr + traced_[k].size) return std::format("b{}+{}", k, a - traced_[k].addr); return std::format("?{}", a); };
        for (const auto& ph : phases) {
            s += std::format("phase {}\n", i++);
            for (const auto& c : ph) {
                s += "  " + names_[c.pipe] + (c.indirect ? std::format(" ind+{}", c.offset) : std::format(" {}x{}", c.x, c.y));
                for (usize o = 0; o < c.pc.n;) if (c.pc.addresses >> (o / 4) & 1) { u64 a; std::memcpy(&a, c.pc.b + o, 8); s += " " + (a ? where(a) : "0"); o += 8; } else { u32 a; std::memcpy(&a, c.pc.b + o, 4); s += std::format(" {:x}", a); o += 4; }
                s += "\n";
            }
        }
        trace_ << s; trace_.flush();
    }
};

} // namespace halo
