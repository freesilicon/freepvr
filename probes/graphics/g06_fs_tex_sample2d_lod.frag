#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = textureLod(u_tex, v_uv, 1.0);
}
