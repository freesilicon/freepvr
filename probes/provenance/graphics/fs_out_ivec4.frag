#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in ivec4 v_ival;
layout(location = 0) out ivec4 o_icol;
void main() {
    o_icol = v_ival;
}
