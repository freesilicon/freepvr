#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;
layout(input_attachment_index = 0, set = 0, binding = 1) uniform subpassInput u_subpass;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = subpassLoad(u_subpass) + v_color * 0.25;
}
