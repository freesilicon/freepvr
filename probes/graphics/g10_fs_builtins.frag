#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = vec4(gl_FragCoord.x / 64.0, gl_FragCoord.y / 64.0, gl_FrontFacing ? 1.0 : 0.0, 1.0);
}
