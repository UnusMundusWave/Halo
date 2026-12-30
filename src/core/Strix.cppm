// Author: UnusMundusWave
//
// Halo — strix: the Vulkan layer, for Strix Halo (Radeon 8060S).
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
#include <bit>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
export module halo.vk;
import halo.spirv;
import halo.util;

#define HALO_INSTANCE_FN(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties2) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define HALO_DEVICE_FN(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkCreateFence) X(vkDestroyFence) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateQueryPool) X(vkDestroyQueryPool) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkGetBufferDeviceAddress) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetQueryPool) X(vkCmdWriteTimestamp2) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdPipelineBarrier2) X(vkResetFences) X(vkQueueSubmit) X(vkWaitForFences) X(vkGetQueryPoolResults) X(vkDeviceWaitIdle)

namespace halo {
constexpr usize VRAM_SLAB = 256ull << 20, HOST_SLAB = 64ull << 20;
constexpr u32 STRIX_VENDOR = 0x1002, STRIX_DEVICE = 0x1586;
} // namespace halo

export namespace halo {

struct Buf {
    u64 addr = 0; usize size = 0; u8* map = nullptr; VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    void write(usize off, std::span<const u8> b) const { ensure(off + b.size() <= size, "write outside the buffer"); std::memcpy(map + off, b.data(), b.size()); }
    std::span<const float> floats(usize n) const { ensure(n * 4 <= size, "read outside the buffer"); return {reinterpret_cast<const float*>(map), n}; }
    std::span<const u32> uints(usize n) const { ensure(n * 4 <= size, "read outside the buffer"); return {reinterpret_cast<const u32*>(map), n}; }
};
enum class Kind { Vram, Host };

/// Push constants in the order of the shader.
struct Pc {
    u8 b[256]; u16 n = 0;
    Pc() {}
    Pc&& p(u64 a) && { return std::move(*this).raw(&a, 8); }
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
    std::string name; usize used = 0;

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
        u32 n = 0; vkEnumeratePhysicalDevices(inst_, &n, nullptr); std::vector<VkPhysicalDevice> ds(n); vkEnumeratePhysicalDevices(inst_, &n, ds.data());
        VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
        VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, &m4};
        VkPhysicalDeviceProperties2 pr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m3};
        for (const auto d : ds) { vkGetPhysicalDeviceProperties2(d, &pr); if (pr.properties.vendorID == STRIX_VENDOR && pr.properties.deviceID == STRIX_DEVICE) { phys_ = d; break; } }
        ensure(phys_ != nullptr, "Strix Halo (0x1002:0x1586) not found: this version runs on it only, use the branch vulkan-generic for other AMD GPUs");
        name = pr.properties.deviceName; period_ = pr.properties.limits.timestampPeriod; maxAlloc_ = m3.maxMemoryAllocationSize; maxBuf_ = m4.maxBufferSize;
        ensure(maxAlloc_ > 0 && maxBuf_ > 0, "invalid driver allocation limits");
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, nullptr); std::vector<VkQueueFamilyProperties> qs(n); vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, qs.data());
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
        VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2}; vkGetPhysicalDeviceMemoryProperties2(phys_, &mp); mem_ = mp.memoryProperties;
        hostOnly_ = hasEnv("HALO_RAM");
    }
    Gpu(const Gpu&) = delete; Gpu& operator=(const Gpu&) = delete;
    ~Gpu() {
        if (!dev_) return;
        vkDeviceWaitIdle(dev_);
        for (const auto p : pipes_) vkDestroyPipeline(dev_, p, nullptr);
        for (const auto& s : slabs_) { vkDestroyBuffer(dev_, s.buf, nullptr); vkFreeMemory(dev_, s.mem, nullptr); }
        vkDestroyQueryPool(dev_, queries_, nullptr); vkDestroyPipelineLayout(dev_, layout_, nullptr); vkDestroyFence(dev_, fence_, nullptr); vkDestroyCommandPool(dev_, pool_, nullptr); vkDestroyDevice(dev_, nullptr); vkDestroyInstance(inst_, nullptr);
    }

    /// Free VRAM announced by the driver (largest local heap), in bytes.
    u64 freeVram() const {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT}; VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b}; vkGetPhysicalDeviceMemoryProperties2(phys_, &p); u64 m = 0;
        for (u32 i = 0; i < p.memoryProperties.memoryHeapCount; ++i) if (p.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) m = std::max<u64>(m, b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0);
        return m;
    }
    Buf alloc(usize size, Kind kind) {
        size = roundUp(std::max<usize>(size, 256), 256);
        ensure(size >> 32 == 0, "a buffer of 4 GiB or more cannot be read with 32-bit offsets");
        const usize total = size;
        const u64 limit = std::min<u64>(maxAlloc_, maxBuf_);
        ensure(total <= limit, "allocation of {} MiB exceeds driver limit ({} MiB)", total >> 20, limit >> 20);
        // HALO_RAM=1: everything in system memory, to try a few layers while another engine holds the VRAM
        if (hostOnly_) kind = Kind::Host;
        const usize slabCap = kind == Kind::Vram ? VRAM_SLAB : HOST_SLAB;
        const bool dedicated = total >= slabCap;
        Slab* slab = nullptr; usize fi = 0;
        if (!dedicated) {
            usize best = ~usize{0};
            for (auto& s : slabs_) if (s.kind == kind && !s.dedicated)
                for (usize i = 0; i < s.free.size(); ++i)
                    if (s.free[i].size >= total && s.free[i].size < best) { best = s.free[i].size; slab = &s; fi = i; }
        }
        if (!slab) {
            const usize want = dedicated ? total : std::min<usize>(slabCap, static_cast<usize>(limit));
            VkResult r = makeSlab(kind, want, dedicated);
            if (r != VK_SUCCESS && !dedicated && want > total) r = makeSlab(kind, total, true);
            if (r != VK_SUCCESS) fail("allocation of {} MiB refused ({}) after {} MiB", size >> 20, static_cast<int>(r), used >> 20);
            slab = &slabs_.back(); fi = 0;
        }
        const auto range = slab->free[fi]; const usize off = range.off;
        if (range.size == total) slab->free.erase(slab->free.begin() + static_cast<std::ptrdiff_t>(fi));
        else { slab->free[fi].off += total; slab->free[fi].size -= total; }
        if (range.dirty) std::memset(slab->map + off, 0, size);
        Buf b; b.addr = slab->addr + off; b.size = size; b.map = slab->map + off; b.buf = toHandle(b.addr); b.mem = slab->mem;
        used += size; live_.emplace(b.addr, Slice{slab->id, off, total});
        return b;
    }
    void release(Buf& b) {
        if (!b.buf) return;
        const u64 a = fromHandle(b.buf); const auto it = live_.find(a); ensure(it != live_.end(), "unknown buffer address {:x}", a);
        const Slice sl = it->second; live_.erase(it); used -= b.size;
        auto sb = std::ranges::find(slabs_, sl.slab, &Slab::id); ensure(sb != slabs_.end(), "missing slab for buffer {:x}", a);
        auto& f = sb->free; auto pos = std::ranges::lower_bound(f, sl.off, {}, &Range::off);
        pos = f.insert(pos, Range{sl.off, sl.size, true});
        if (pos + 1 != f.end() && pos->off + pos->size == (pos + 1)->off) { pos->size += (pos + 1)->size; pos->dirty = true; f.erase(pos + 1); }
        if (pos != f.begin() && (pos - 1)->off + (pos - 1)->size == pos->off) { (pos - 1)->size += pos->size; (pos - 1)->dirty = true; f.erase(pos); }
        if (f.size() == 1 && f[0].off == 0 && f[0].size == sb->size) { vkDestroyBuffer(dev_, sb->buf, nullptr); vkFreeMemory(dev_, sb->mem, nullptr); slabs_.erase(sb); }
        b = {};
    }
    bool flat = false;
    VkPipeline pipe(std::span<const u32> spv, std::initializer_list<u32> spec, u32 sg = 64) {
        std::vector<u32> moved; if (flat) { moved = flatAddresses(spv); spv = moved; }
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; mi.codeSize = spv.size_bytes(); mi.pCode = spv.data(); VkShaderModule m; check(vkCreateShaderModule(dev_, &mi, nullptr, &m), "vkCreateShaderModule");
        std::vector<VkSpecializationMapEntry> ents; for (u32 i = 0; i < spec.size(); ++i) ents.push_back({i, i * 4, 4}); const VkSpecializationInfo si{static_cast<u32>(ents.size()), ents.data(), spec.size() * 4, spec.begin()};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sz{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; sz.requiredSubgroupSize = sg;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout = layout_; ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sz, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", &si};
        VkPipeline p; const auto r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p); vkDestroyShaderModule(dev_, m, nullptr); check(r, "pipeline"); pipes_.push_back(p);
        return p;
    }

    /// Runs the phases, in order.
    std::vector<double> run(std::span<const Phase> phases, bool prof, const std::function<void()>& ready = {}) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer");
        prof = prof && phases.size() < NQ; if (prof) { vkResetQueryPool(dev_, queries_, 0, NQ); vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, 0); }
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; bar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        VkMemoryBarrier2 barInd = bar;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; bar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        barInd.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT; barInd.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; dep.memoryBarrierCount = 1;
        VkPipeline last = VK_NULL_HANDLE; u32 i = 0;
        for (usize k = 0; k < phases.size(); ++k) {
            for (const auto& c : phases[k]) {
                if (c.pipe != last) { vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe); last = c.pipe; }
                vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, c.pc.n, c.pc.b);
                if (c.indirect) {
                    const u64 a = fromHandle(c.indirect); const auto it = live_.find(a); ensure(it != live_.end(), "unknown indirect buffer address {:x}", a);
                    const auto sb = std::ranges::find(slabs_, it->second.slab, &Slab::id); ensure(sb != slabs_.end(), "missing slab for indirect buffer {:x}", a);
                    ensure(c.offset + 12 <= it->second.size, "indirect offset outside the buffer");
                    vkCmdDispatchIndirect(cb_, sb->buf, it->second.off + c.offset);
                } else vkCmdDispatch(cb_, c.x, c.y, 1);
            }
            const bool nextIndirect = k + 1 >= phases.size() || std::ranges::any_of(phases[k + 1], [](const Cmd& c) { return c.indirect != VK_NULL_HANDLE; });
            dep.pMemoryBarriers = nextIndirect ? &barInd : &bar;
            vkCmdPipelineBarrier2(cb_, &dep); if (prof) vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, queries_, ++i);
        }
        VkMemoryBarrier2 hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; hb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; hb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT; hb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT; hb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        dep.pMemoryBarriers = &hb; vkCmdPipelineBarrier2(cb_, &dep); check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); check(vkResetFences(dev_, 1, &fence_), "vkResetFences");
        if (ready) ready();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb_; check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
        check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 20'000'000'000ull), "vkWaitForFences");
        if (!prof) return {};
        std::vector<u64> q(phases.size() + 1); check(vkGetQueryPoolResults(dev_, queries_, 0, static_cast<u32>(q.size()), q.size() * 8, q.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
        std::vector<double> us; for (usize k = 0; k + 1 < q.size(); ++k) us.push_back(static_cast<double>(q[k + 1] - q[k]) * static_cast<double>(period_) / 1000.); return us;
    }

private:
    static constexpr u32 NQ = 2048;
    struct Range { usize off, size; bool dirty; };
    struct Slab { u64 id; Kind kind; bool dedicated; VkBuffer buf; VkDeviceMemory mem; u8* map; u64 addr; usize size; std::vector<Range> free; };
    struct Slice { u64 slab; usize off, size; };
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
    VkPhysicalDeviceMemoryProperties mem_{}; float period_ = 1; u64 maxAlloc_ = 0, maxBuf_ = 0, nextSlab_ = 1; bool hostOnly_ = false;
    std::vector<VkPipeline> pipes_; std::vector<Slab> slabs_; std::unordered_map<u64, Slice> live_;
    static VkBuffer toHandle(u64 a) { return std::bit_cast<VkBuffer>(a); }
    static u64 fromHandle(VkBuffer b) { return std::bit_cast<u64>(b); }
    static void check(VkResult r, const char* what) { if (r != VK_SUCCESS) [[unlikely]] fail("{} : {}", what, static_cast<int>(r)); }
    /// Allocates one slab buffer and its backing memory; leaves no orphan on failure.
    VkResult makeSlab(Kind kind, usize slabSize, bool dedicated) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = slabSize; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        VkBuffer buf = VK_NULL_HANDLE; check(vkCreateBuffer(dev_, &bi, nullptr, &buf), "vkCreateBuffer");
        VkMemoryRequirements rq; vkGetBufferMemoryRequirements(dev_, buf, &rq);
        if (rq.size > maxAlloc_) { vkDestroyBuffer(dev_, buf, nullptr); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
        constexpr VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags want = kind == Kind::Vram ? hv | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        u32 ty = 0; for (; ty < mem_.memoryTypeCount; ++ty) { const auto fl = mem_.memoryTypes[ty].propertyFlags; if ((rq.memoryTypeBits >> ty & 1) && (fl & want) == want && (kind == Kind::Vram || !(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) break; }
        if (ty >= mem_.memoryTypeCount) { vkDestroyBuffer(dev_, buf, nullptr); fail("no such memory type"); }
        VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl}; ai.allocationSize = rq.size; ai.memoryTypeIndex = ty;
        VkDeviceMemory mem = VK_NULL_HANDLE; if (const VkResult r = vkAllocateMemory(dev_, &ai, nullptr, &mem); r != VK_SUCCESS) { vkDestroyBuffer(dev_, buf, nullptr); return r; }
        if (const VkResult r = vkBindBufferMemory(dev_, buf, mem, 0); r != VK_SUCCESS) { vkDestroyBuffer(dev_, buf, nullptr); vkFreeMemory(dev_, mem, nullptr); check(r, "vkBindBufferMemory"); }
        void* m = nullptr; if (const VkResult r = vkMapMemory(dev_, mem, 0, VK_WHOLE_SIZE, 0, &m); r != VK_SUCCESS) { vkDestroyBuffer(dev_, buf, nullptr); vkFreeMemory(dev_, mem, nullptr); check(r, "vkMapMemory"); }
        VkBufferDeviceAddressInfo ad{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; ad.buffer = buf; const u64 addr = vkGetBufferDeviceAddress(dev_, &ad);
        if (!addr) { vkDestroyBuffer(dev_, buf, nullptr); vkFreeMemory(dev_, mem, nullptr); fail("null buffer device address"); }
        slabs_.push_back(Slab{nextSlab_++, kind, dedicated, buf, mem, static_cast<u8*>(m), addr, slabSize, {{0, slabSize, false}}});
        return VK_SUCCESS;
    }
};

} // namespace halo
