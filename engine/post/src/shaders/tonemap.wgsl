struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos_high: vec4<f32>,
    camera_pos_low: vec4<f32>,
    planet_center_rel: vec3<f32>,
    planet_radius_m: f32,
    sun_dir: vec4<f32>,
    sun_illuminance: f32,
    _sun_illuminance_pad0: f32,
    _sun_illuminance_pad1: f32,
    _sun_illuminance_pad2: f32,
    sun_color: vec4<f32>,
    exposure_ev100: f32,
    time_s: f32,
    frame_index: u32,
    _frame_pad: u32,
    resolution: vec2<u32>,
    jitter: vec2<f32>,
    debug_view: u32,
    _debug_pad0: u32,
    _debug_pad1: u32,
    _debug_pad2: u32,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

// ---------------------------------------------------------------------------------------------------------------
// Ci-dessus : copie verbatim de engine/render/src/shaders/frame.wgsl (vérifiée par un test de tess-post), pour que
// ce fichier se valide seul avec naga (`--validate-shaders`).
//
// Tone mapping AgX (T1.4). Référence CPU : engine/post/src/agx.rs.
// AgX de Troy Sobotka, forme minimale de Benjamin Wrensch (iolite, 2023) : inset, log2 [-12,47 ; +4,03] EV,
// sigmoïde polynomiale de degré 6, look, outset. Sortie encodée affichage (puissance 2,2).

struct PostParams {
    size: vec2<u32>,
    min_log2: f32,
    log2_range: f32,
    low_fraction: f32,
    high_fraction: f32,
    dt: f32,
    speed_up: f32,
    speed_down: f32,
    mode: u32,
    manual_ev100: f32,
    compensation_ev: f32,
    look: u32,
    target_is_srgb: u32,
    centre_sigma: f32,
    centre_edge_weight: f32,
    sky_weight: f32,
    space_floor_log2: f32,
    highlight_fraction: f32,
    highlight_max_ev: f32,
    meter_bias_ev: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ExposureState {
    ev100: f32,
    target_ev100: f32,
    average_log2_luminance: f32,
    exposure: f32,
    valid: u32,
    pixel_count: u32,
    meter_ev100: f32,
    highlight_ev100: f32,
};

@group(1) @binding(0) var<uniform> params: PostParams;
@group(1) @binding(1) var<storage, read> state: ExposureState;
@group(1) @binding(2) var scene_color: texture_2d<f32>;

const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const LOOK_PUNCHY: u32 = 1u;
const LUMA_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const DISPLAY_GAMMA: f32 = 2.2;

fn agx_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
        - 0.00232;
}

fn agx_look(value: vec3<f32>, look: u32) -> vec3<f32> {
    if look != LOOK_PUNCHY {
        return value;
    }
    let luma = dot(value, LUMA_WEIGHTS);
    let powered = pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.35));
    return vec3<f32>(luma) + 1.4 * (powered - vec3<f32>(luma));
}

fn agx(color: vec3<f32>, look: u32) -> vec3<f32> {
    let inset = mat3x3<f32>(
        0.84247906, 0.04232824, 0.042375655,
        0.0784336, 0.8784686, 0.0784336,
        0.079223745, 0.07916613, 0.87914297,
    );
    let outset = mat3x3<f32>(
        1.196879, -0.05289685, -0.052971635,
        -0.09802088, 1.1519031, -0.09804345,
        -0.09902974, -0.09896118, 1.1510737,
    );
    let encoded = inset * max(color, vec3<f32>(1e-10));
    let log_value = clamp(log2(encoded), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    let normalized = (log_value - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    let looked = agx_look(agx_contrast_approx(normalized), look);
    return clamp(outset * looked, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(scene_color, vec2<i32>(position.xy), 0).rgb;
    var display: vec3<f32>;
    if frame.debug_view != 0u {
        // Vue de debug : valeur brute bornée, sans exposition ni tone mapping.
        display = pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / DISPLAY_GAMMA));
    } else {
        display = agx(color * state.exposure, params.look);
    }
    if params.target_is_srgb != 0u {
        // La cible applique l'OETF sRGB : on lui donne du linéaire.
        return vec4<f32>(pow(display, vec3<f32>(DISPLAY_GAMMA)), 1.0);
    }
    return vec4<f32>(display, 1.0);
}
