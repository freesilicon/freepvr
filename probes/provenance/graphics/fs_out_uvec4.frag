#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in uvec4 v_uval;
layout(location = 0) out uvec4 o_ucol;
void main() {
    o_ucol = v_uval;
}
