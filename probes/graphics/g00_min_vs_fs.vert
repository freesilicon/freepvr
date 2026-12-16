#version 460
// SPDX-License-Identifier: Apache-2.0
void main() {
    const vec2 POS[3] = vec2[3](
        vec2(-0.9, -0.9),
        vec2( 0.9, -0.9),
        vec2( 0.0,  0.9)
    );
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
}
