#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec2 p;
layout(location = 0) flat out uvec2 bits;
invariant gl_Position;
invariant bits;
void main() {
    vec2 pixel = vec2(gl_VertexIndex & 63, gl_VertexIndex >> 6);
    gl_Position = vec4((pixel + 0.5) / 32.0 - 1.0, 0.0, 1.0);
    gl_PointSize = 1.0;
    float x = p.x;
    bits = floatBitsToUint(vec2(x, inversesqrt(x)));
}
