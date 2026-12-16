#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) noperspective out vec4 v_color;
layout(location = 1) noperspective out vec2 v_uv;
void main() {
    const vec2 POS[4] = vec2[4](
        vec2(-0.85, -0.85),
        vec2( 0.85, -0.85),
        vec2(-0.85,  0.85),
        vec2( 0.85,  0.85)
    );
    const vec4 COL[4] = vec4[4](
        vec4(0.90, 0.20, 0.15, 1.0),
        vec4(0.15, 0.85, 0.25, 1.0),
        vec4(0.20, 0.30, 0.90, 1.0),
        vec4(0.85, 0.80, 0.20, 1.0)
    );
    const vec2 UV[4] = vec2[4](
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(0.0, 1.0),
        vec2(1.0, 1.0)
    );
    uint i = uint(gl_VertexIndex) & 3u;
    gl_Position = vec4(POS[i], 0.4 + 0.1 * float(i & 1u), 1.0);
    v_color = COL[i];
    v_uv = UV[i];
}
