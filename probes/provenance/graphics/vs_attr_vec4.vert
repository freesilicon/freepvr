#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 a_attr;
layout(location = 0) out vec4 v_val;
void main() {
    const vec2 POS[3] = vec2[3](vec2(-0.9, -0.9), vec2(0.9, -0.9), vec2(0.0, 0.9));
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
    v_val = a_attr;
}
