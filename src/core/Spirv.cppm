// Author: UnusMundusWave
//
// Halo — spirv: prepares the shaders when they are loaded.
module;
#include <algorithm>
#include <map>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
export module halo.spirv;
import halo.util;

export namespace halo {

std::vector<u32> flatAddresses(std::span<const u32> spv) {
    struct Ins { u32 op; std::vector<u32> a; }; std::vector<Ins> ins; for (usize i = 5; i < spv.size();) { const u32 n = spv[i] >> 16; if (!n || i + n > spv.size()) return {spv.begin(), spv.end()}; ins.push_back({spv[i] & 0xffff, {spv.begin() + static_cast<std::ptrdiff_t>(i) + 1, spv.begin() + static_cast<std::ptrdiff_t>(i + n)}}); i += n; }
    enum : u32 { Name = 5, Capability = 17, TypeInt = 21, TypeFloat = 22, TypeVector = 23, TypeArray = 28, TypeRuntimeArray = 29, TypeStruct = 30, TypePointer = 32, Constant = 43, Function = 54, AccessChain = 65, InBoundsAccessChain = 66, Decorate = 71, MemberDecorate = 72, UConvert = 113, PtrToU = 117, UToPtr = 120, IAdd = 128, IMul = 132, PhysicalStorage = 5349 };
    std::unordered_map<u32, const Ins*> type; std::unordered_map<u32, u32> value, stride, typeOf; std::map<std::pair<u32, u32>, u32> offset; std::unordered_map<u32, std::pair<u32, u32>> sum; u32 u32t = 0, u64t = 0;
    for (const auto& x : ins) {
        const auto& a = x.a;
        if (x.op >= TypeInt && x.op <= TypePointer && !a.empty()) { type[a[0]] = &x; if (x.op == TypeInt && a[2] == 0) (a[1] == 64 ? u64t : a[1] == 32 ? u32t : typeOf[0]) = a[0]; }
        else if (x.op == Constant) { typeOf[a[1]] = a[0]; if (a.size() == 3) value[a[1]] = a[2]; }
        else if (x.op == Decorate && a[1] == 6) stride[a[0]] = a[2]; else if (x.op == MemberDecorate && a[2] == 35) offset[{a[0], a[1]}] = a[3];
        else if (x.op > Function || (x.op >= 48 && x.op <= 52)) { if (a.size() >= 2 && type.contains(a[0])) typeOf[a[1]] = a[0]; if (x.op == IAdd) sum[a[1]] = {a[2], a[3]}; }
    }
    if (!u32t) return {spv.begin(), spv.end()};
    u32 next = spv[3]; std::vector<Ins> extra, out; out.reserve(ins.size() * 2); std::map<std::pair<u32, u32>, u32> made; if (!u64t) { u64t = next++; extra.push_back({TypeInt, {u64t, 64, 0}}); }
    const auto constant = [&](u32 bits, u32 v) { auto& id = made[{bits, v}]; if (!id) { id = next++; extra.push_back({Constant, bits == 64 ? std::vector<u32>{u64t, id, v, 0} : std::vector<u32>{u32t, id, v}}); } return id; };
    const auto kind = [&](u32 t) { const auto i = type.find(t); return i == type.end() ? 0u : i->second->op; };
    const auto rewrite = [&](const Ins& x) -> bool {
        const auto& a = x.a; if ((x.op != AccessChain && x.op != InBoundsAccessChain) || a.size() < 5 || kind(a[0]) != TypePointer || type[a[0]]->a[1] != PhysicalStorage) return false;
        const auto pt = typeOf.find(a[2]); if (pt == typeOf.end() || kind(pt->second) != TypePointer) return false; const u32 st = type[pt->second]->a[2]; if (kind(st) != TypeStruct || !value.contains(a[3])) return false;
        const u32 m = value[a[3]], arr = type[st]->a[m + 1]; if ((kind(arr) != TypeRuntimeArray && kind(arr) != TypeArray) || !stride.contains(arr)) return false; const auto it = typeOf.find(a[4]); if (it == typeOf.end() || it->second != u32t) return false;
        u64 add = offset[{st, m}]; u32 i = a[4], el = type[arr]->a[1]; const u32 size = stride[arr]; const auto small = [&](u32 id) { const auto v = value.find(id); return v != value.end() && v->second < 1u << 20; };
        for (;;) { const auto s = sum.find(i); if (s == sum.end()) break; const auto [l, r] = s->second; if (small(r)) { add += u64{value[r]} * size; i = l; } else if (small(l)) { add += u64{value[l]} * size; i = r; } else break; }
        const bool fixed = small(i); if (fixed) add += u64{value[i]} * size;
        for (usize k = 5; k < a.size(); ++k) { if (kind(el) != TypeVector || !value.contains(a[k])) return false; el = type[el]->a[1]; add += u64{value[a[k]]} * (type[el]->a[1] / 8); }
        if (add >> 31) return false; u32 at = next++; out.push_back({PtrToU, {u64t, at, a[2]}});
        if (!fixed) { const u32 o = next++, z = next++, s = next++; out.push_back({IMul, {u32t, o, i, constant(32, size)}}); out.push_back({UConvert, {u64t, z, o}}); out.push_back({IAdd, {u64t, s, at, z}}); at = s; }
        if (add) { const u32 s = next++; out.push_back({IAdd, {u64t, s, at, constant(64, static_cast<u32>(add))}}); at = s; }
        out.push_back({UToPtr, {a[0], a[1], at}}); return true;
    };
    for (const auto& x : ins) if (!rewrite(x)) out.push_back(x);
    if (!std::ranges::any_of(ins, [](const Ins& x) { return x.op == Capability && x.a[0] == 11; })) out.insert(out.begin(), {Capability, {11}});
    const auto f = std::ranges::find_if(out, [](const Ins& x) { return x.op == Function; }); out.insert(f, extra.begin(), extra.end());
    std::vector<u32> r(spv.begin(), spv.begin() + 5); r[3] = next; for (const auto& x : out) { r.push_back(static_cast<u32>(x.a.size() + 1) << 16 | x.op); r.insert(r.end(), x.a.begin(), x.a.end()); } return r;
}
}
