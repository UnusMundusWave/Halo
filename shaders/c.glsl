#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#ifndef LX
#define LX 64 // one group = one wave64 subgroup
#endif
layout(local_size_x = LX) in;
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer V4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer W4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer VW { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer W2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer W4O { uvec4 v[]; };
vec4 i8(uint w) { return vec4(w & 255u, w >> 16 & 255u, w >> 8 & 255u, w >> 24) - 128; }
#define LANE gl_SubgroupInvocationID
