#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = abs(dFdx(v_color)) + abs(dFdy(v_color)) + vec4(0.0, 0.0, 0.0, 1.0);
}
