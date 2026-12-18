#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in uvec2 bits;
layout(location = 0) out uvec2 result;
void main() {
    result = uvec2(bits.x, floatBitsToUint(sqrt(uintBitsToFloat(bits.x))));
}
