#version 430 core
// Direct Composite Fragment Shader: samples cell_state (with smooth liquid fill height), gas_conc, light_dose.
// Eliminates v1's extra full-resolution display conversion compute passes.

in vec2 v_uv;
out vec4 frag_color;

// #include "_common.comp"

uniform usampler2D u_cells;
uniform sampler2D  u_gas_c0;
uniform sampler2D  u_gas_c1;
uniform sampler2D  u_light_dose;
uniform ivec2      u_grid_size;

layout(std430, binding = 0) readonly buffer MaterialTableBuf {
    MaterialEntry materials[1024];
};

void main() {
    ivec2 gp = clamp(ivec2(v_uv * vec2(u_grid_size)), ivec2(0), u_grid_size - ivec2(1));
    uvec2 cell = texelFetch(u_cells, gp, 0).xy;
    uint mid = cell_mat_id(cell);

    vec3 bg = vec3(0.06, 0.07, 0.10);
    vec3 col = bg;

    if (mid != 0u && mid < 1023u) {
        vec3 base_c = materials[mid].color_ignite.rgb;
        float grain = (float(cell_seed(cell)) / 255.0 - 0.5) * 0.10;
        col = clamp(base_c + vec3(grain), 0.0, 1.0);

        if (cell_phase(cell) == PHASE_LIQUID) {
            float fill = clamp(float(cell_core(cell)) / float(LIQUID_MASS_FULL), 0.0, 1.0);
            col = mix(bg, col, fill);
        }
    }

    // Composite 4-channel typed light (visible, holy, chaos, magic)
    vec4 ld = texture(u_light_dose, v_uv);
    vec3 light_tint = vec3(1.0, 0.96, 0.88) * ld.r
                    + vec3(1.0, 0.94, 0.55) * ld.g
                    + vec3(0.92, 0.25, 0.88) * ld.b
                    + vec3(0.28, 0.85, 1.00) * ld.a;
    col = col * (0.45 + 0.55 * clamp(light_tint, 0.0, 1.8)) + light_tint * 0.18;

    // Composite translucent gases
    vec4 g0 = texture(u_gas_c0, v_uv);
    vec4 g1 = texture(u_gas_c1, v_uv);
    vec3 gas_col = vec3(0.65, 0.80, 0.95) * g0.y
                 + vec3(0.45, 0.92, 0.20) * g0.z
                 + vec3(0.32, 0.24, 0.14) * g0.w
                 + vec3(0.95, 0.55, 0.22) * g1.x
                 + vec3(0.70, 0.18, 0.82) * g1.y;
    float gas_alpha = clamp(g0.y + g0.z + g0.w + g1.x + g1.y, 0.0, 0.65);
    col = mix(col, gas_col / max(0.001, gas_alpha), gas_alpha * 0.6);

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
