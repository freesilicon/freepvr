#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) out vec2 v_uv;
void main() {
    const vec2 POS[4] = vec2[4](
        vec2(-1.0, -1.0), vec2(1.0, -1.0),
        vec2(-1.0,  1.0), vec2(1.0,  1.0)
    );
    const vec2 UV[4] = vec2[4](
        vec2(0.0, 0.0), vec2(1.0, 0.0),
        vec2(0.0, 1.0), vec2(1.0, 1.0)
    );
    uint i = uint(gl_VertexIndex) & 3u;
    gl_Position = vec4(POS[i], 0.0, 1.0);
    v_uv = UV[i];
}
