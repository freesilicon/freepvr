#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) noperspective in vec4 v_color;
layout(location = 1) noperspective in vec2 v_uv;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = v_color;
}
