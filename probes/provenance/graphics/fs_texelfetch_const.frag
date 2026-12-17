#version 460
// SPDX-License-Identifier: Apache-2.0
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    ivec2 coord = ivec2(clamp(v_uv * 1.5, 0.0, 1.0));
    o_col = texelFetch(u_tex, coord, 1);
}
