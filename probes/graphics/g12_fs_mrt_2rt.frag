#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 out_color0;
layout(location = 1) out vec4 out_color1;
void main() {
    out_color0 = v_color;
    out_color1 = vec4(1.0 - v_color.rgb, 1.0);
}
