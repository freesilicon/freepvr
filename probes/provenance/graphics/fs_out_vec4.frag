#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_val;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = v_val;
}
