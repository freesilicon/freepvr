#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec4 in_col;
layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.5, 1.0);
    v_color = in_col + vec4(float(gl_VertexIndex & 3), float(gl_InstanceIndex & 3), 0.0, 0.0) * 0.05;
    v_uv = in_pos * 0.5 + 0.5;
}
