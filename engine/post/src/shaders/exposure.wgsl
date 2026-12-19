// Exposition automatique (T1.4, mesure pondérée T1.7c) : deux histogrammes de luminance log2 (posemètre pondéré
// centre/classe de pixel, comptage brut pour les hautes lumières), moyenne filtrée, protection des hautes
// lumières et adaptation temporelle. Miroir CPU : engine/post/src/exposure.rs (mêmes formules, testées).
// histogram[0..256) : posemètre (poids entiers, 64 = 1) ; histogram[256..512) : comptage brut.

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

const BIN_COUNT: u32 = 256u;
const WEIGHT_SCALE: f32 = 64.0;
const MIDDLE_GREY: f32 = 0.18;
const NO_EV: f32 = -1.0e4;
const USEFUL_BINS: f32 = 254.0;
const METER_LOG2_OFFSET: f32 = 3.0;
const MODE_MANUAL: u32 = 1u;
const LUMA_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 512>;
@group(0) @binding(2) var<storage, read_write> state: ExposureState;
@group(0) @binding(3) var scene_color: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_depth_2d;

var<workgroup> local_bins: array<atomic<u32>, 512>;
var<workgroup> loaded_bins: array<u32, 512>;

fn luminance_bin(luminance: f32) -> u32 {
    // Écrit pour que NaN tombe dans la classe 0.
    if !(luminance >= exp2(params.min_log2)) {
        return 0u;
    }
    // +inf (débordement f16) borné : log2(inf) n'est pas fiable d'un pilote à l'autre.
    let t = clamp((log2(min(luminance, 1.0e30)) - params.min_log2) / params.log2_range, 0.0, 1.0);
    return min(1u + u32(t * USEFUL_BINS), BIN_COUNT - 1u);
}

fn bin_center_log2(bin: u32) -> f32 {
    return params.min_log2 + ((f32(bin) - 1.0) + 0.5) / USEFUL_BINS * params.log2_range;
}

fn centre_weight(pixel: vec2<f32>) -> f32 {
    let size = vec2<f32>(params.size);
    let offset = (pixel + 0.5 - size * 0.5) / max(0.5 * size.y, 1.0);
    let sigma = max(params.centre_sigma, 1e-3);
    let edge = clamp(params.centre_edge_weight, 0.0, 1.0);
    return edge + (1.0 - edge) * exp(-dot(offset, offset) / (2.0 * sigma * sigma));
}

fn meter_weight(luminance: f32, is_sky: bool, centre: f32) -> f32 {
    if !is_sky {
        return centre;
    }
    // Écrit pour que NaN soit exclu.
    if !(luminance >= exp2(params.space_floor_log2)) {
        return 0.0;
    }
    return centre * clamp(params.sky_weight, 0.0, 1.0);
}

// Moyenne des log2 entre les fractions cumulées basse et haute des classes [offset + 1, offset + 256).
fn trimmed_average(offset: u32, fallback: f32) -> f32 {
    var total = 0.0;
    for (var bin = 1u; bin < BIN_COUNT; bin++) {
        total += f32(loaded_bins[offset + bin]);
    }
    if total <= 0.0 {
        return fallback;
    }
    let low = total * params.low_fraction;
    let high = total * params.high_fraction;
    var cumulative = 0.0;
    var weighted = 0.0;
    var weight_sum = 0.0;
    for (var bin = 1u; bin < BIN_COUNT; bin++) {
        let count = f32(loaded_bins[offset + bin]);
        let weight = max(min(cumulative + count, high) - max(cumulative, low), 0.0);
        weighted += weight * bin_center_log2(bin);
        weight_sum += weight;
        cumulative += count;
    }
    if weight_sum > 0.0 {
        return weighted / weight_sum;
    }
    return fallback;
}

@compute @workgroup_size(16, 16, 1)
fn histogram_main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    atomicStore(&local_bins[local_index], 0u);
    atomicStore(&local_bins[local_index + BIN_COUNT], 0u);
    workgroupBarrier();
    if global_id.x < params.size.x && global_id.y < params.size.y {
        let p = vec2<i32>(global_id.xy);
        let color = textureLoad(scene_color, p, 0).rgb;
        let luminance = dot(color, LUMA_WEIGHTS);
        let bin = luminance_bin(luminance);
        // Reverse-Z : profondeur 0 = plan lointain = ciel ou espace.
        let is_sky = textureLoad(scene_depth, p, 0) <= 0.0;
        let weight = meter_weight(luminance, is_sky, centre_weight(vec2<f32>(global_id.xy)));
        let units = u32(clamp(weight, 0.0, 1.0) * WEIGHT_SCALE + 0.5);
        if units > 0u {
            atomicAdd(&local_bins[bin], units);
        }
        atomicAdd(&local_bins[BIN_COUNT + bin], 1u);
    }
    workgroupBarrier();
    for (var i = local_index; i < 2u * BIN_COUNT; i += BIN_COUNT) {
        let count = atomicLoad(&local_bins[i]);
        if count > 0u {
            atomicAdd(&histogram[i], count);
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn exposure_main(@builtin(local_invocation_index) local_index: u32) {
    // Lecture puis remise à zéro : les histogrammes sont prêts pour l'image suivante.
    for (var i = local_index; i < 2u * BIN_COUNT; i += BIN_COUNT) {
        loaded_bins[i] = atomicLoad(&histogram[i]);
        atomicStore(&histogram[i], 0u);
    }
    workgroupBarrier();
    if local_index != 0u {
        return;
    }

    var total = 0u;
    for (var bin = 1u; bin < BIN_COUNT; bin++) {
        total += loaded_bins[BIN_COUNT + bin];
    }
    // Posemètre pondéré ; sans pixel pondéré (aucune surface ni ciel), moyenne brute ; sinon mesure précédente.
    let raw_average = trimmed_average(BIN_COUNT, state.average_log2_luminance);
    let average_log2 = trimmed_average(0u, raw_average);
    let meter_ev100 = average_log2 + METER_LOG2_OFFSET - params.meter_bias_ev;

    // Hautes lumières : la fraction `highlight_fraction` de l'image la plus lumineuse.
    var highlight_ev100 = NO_EV;
    if params.highlight_fraction > 0.0 {
        let budget = f32(params.size.x * params.size.y) * params.highlight_fraction;
        var cumulative = 0.0;
        for (var bin = BIN_COUNT - 1u; bin >= 1u; bin--) {
            cumulative += f32(loaded_bins[BIN_COUNT + bin]);
            if cumulative > budget {
                highlight_ev100 = bin_center_log2(bin) - log2(1.2 * MIDDLE_GREY) - params.highlight_max_ev;
                break;
            }
        }
    }

    var ev100: f32;
    var target_ev100: f32;
    if params.mode == MODE_MANUAL {
        target_ev100 = params.manual_ev100;
        ev100 = target_ev100;
    } else {
        target_ev100 = max(meter_ev100, highlight_ev100) - params.compensation_ev;
        if state.valid == 0u {
            ev100 = target_ev100;
        } else {
            let current = state.ev100;
            let rate = select(params.speed_down, params.speed_up, target_ev100 > current);
            let factor = 1.0 - exp(-clamp(params.dt, 0.0, 0.5) * rate);
            ev100 = current + (target_ev100 - current) * factor;
        }
    }

    state.ev100 = ev100;
    state.target_ev100 = target_ev100;
    state.average_log2_luminance = average_log2;
    state.exposure = exp2(-ev100) / 1.2;
    state.valid = 1u;
    state.pixel_count = total;
    state.meter_ev100 = meter_ev100;
    state.highlight_ev100 = highlight_ev100;
}
