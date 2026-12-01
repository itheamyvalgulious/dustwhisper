#version 430 core
// Direct Composite Fragment Shader: smooth floating-point camera viewport over toroidal simulation window.

in vec2 v_uv;
out vec4 frag_color;

// #include "_common.comp"

uniform usampler2D u_cells;
uniform sampler2D  u_gas_c0;
uniform sampler2D  u_gas_c1;
uniform sampler2D  u_light_dose;
uniform ivec2      u_grid_size;
uniform ivec2      u_ring_origin;
uniform vec2       u_cam_origin; // camera top-left in logical simulation coordinates
uniform vec2       u_cam_size;   // camera viewport span in cells

layout(std430, binding = 0) readonly buffer MaterialTableBuf {
    MaterialEntry materials[1024];
};

void main() {
    vec2 screen_uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 sim_pos = clamp(u_cam_origin + screen_uv * u_cam_size, vec2(0.0), vec2(u_grid_size) - vec2(0.001));
    ivec2 gp = clamp(ivec2(sim_pos), ivec2(0), u_grid_size - ivec2(1));
    ivec2 rgp = ring_coord(gp, u_ring_origin, u_grid_size);

    uvec2 cell = texelFetch(u_cells, rgp, 0).xy;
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

    // Toroidal wrapped UV for bilinearly filtered light & gas textures (GL_REPEAT enabled)
    vec2 ring_uv = fract((sim_pos + vec2(u_ring_origin)) / vec2(u_grid_size));

    vec4 ld = texture(u_light_dose, ring_uv);
    vec3 light_raw = vec3(1.0, 0.95, 0.85) * ld.r
                   + vec3(1.0, 0.92, 0.50) * ld.g
                   + vec3(0.92, 0.25, 0.88) * ld.b
                   + vec3(0.28, 0.85, 1.00) * ld.a;
    vec3 light_tm = light_raw / (vec3(1.0) + light_raw * 0.85);
    col = col * (0.45 + 0.85 * light_tm) + light_tm * 0.16;

    vec4 g0 = texture(u_gas_c0, ring_uv);
    vec4 g1 = texture(u_gas_c1, ring_uv);
    vec3 gas_col = vec3(0.65, 0.80, 0.95) * g0.y
                 + vec3(0.45, 0.92, 0.20) * g0.z
                 + vec3(0.32, 0.24, 0.14) * g0.w
                 + vec3(0.95, 0.55, 0.22) * g1.x
                 + vec3(0.70, 0.18, 0.82) * g1.y;
    float gas_total = g0.y + g0.z + g0.w + g1.x + g1.y;
    if (gas_total > 0.001) {
        vec3 gas_rgb = gas_col / gas_total;
        float gas_alpha = clamp(gas_total * 0.28, 0.0, 0.50);
        col = mix(col, gas_rgb, gas_alpha);
    }

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
