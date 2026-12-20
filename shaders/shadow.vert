#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(push_constant) uniform ShadowPushConstants {
    mat4 light_space_matrix;
    mat4 model;
} push_consts;

void main() {
    gl_Position = push_consts.light_space_matrix * push_consts.model * vec4(inPosition, 1.0);
}
