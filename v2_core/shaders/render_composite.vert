#version 430 core
// Direct fullscreen quad vertex shader

out vec2 v_uv;

void main() {
    const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
    v_uv = POS[gl_VertexID] * 0.5 + 0.5;
}
