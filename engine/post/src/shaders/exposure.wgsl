// Exposition automatique (T1.4) : histogramme de luminance log2 puis moyenne filtrée et adaptation temporelle.
// Miroir CPU : engine/post/src/exposure.rs (mêmes formules, testées).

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
    _pad0: u32,
    _pad1: u32,
};

struct ExposureState {
    ev100: f32,
    target_ev100: f32,
    average_log2_luminance: f32,
    exposure: f32,
    valid: u32,
    pixel_count: u32,
    _pad0: u32,
    _pad1: u32,
};

const BIN_COUNT: u32 = 256u;
const USEFUL_BINS: f32 = 254.0;
const METER_LOG2_OFFSET: f32 = 3.0;
const MODE_MANUAL: u32 = 1u;
const LUMA_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(2) var<storage, read_write> state: ExposureState;
@group(0) @binding(3) var scene_color: texture_2d<f32>;

var<workgroup> local_bins: array<atomic<u32>, 256>;
var<workgroup> loaded_bins: array<u32, 256>;

fn luminance_bin(luminance: f32) -> u32 {
    // Écrit pour que NaN tombe dans la classe 0.
    if !(luminance >= exp2(params.min_log2)) {
        return 0u;
    }
    let t = clamp((log2(luminance) - params.min_log2) / params.log2_range, 0.0, 1.0);
    return 1u + u32(t * USEFUL_BINS);
}

fn bin_center_log2(bin: u32) -> f32 {
    return params.min_log2 + ((f32(bin) - 1.0) + 0.5) / USEFUL_BINS * params.log2_range;
}

@compute @workgroup_size(16, 16, 1)
fn histogram_main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    atomicStore(&local_bins[local_index], 0u);
    workgroupBarrier();
    if global_id.x < params.size.x && global_id.y < params.size.y {
        let color = textureLoad(scene_color, vec2<i32>(global_id.xy), 0).rgb;
        let bin = luminance_bin(dot(color, LUMA_WEIGHTS));
        atomicAdd(&local_bins[bin], 1u);
    }
    workgroupBarrier();
    let count = atomicLoad(&local_bins[local_index]);
    if count > 0u {
        atomicAdd(&histogram[local_index], count);
    }
}

@compute @workgroup_size(256, 1, 1)
fn exposure_main(@builtin(local_invocation_index) local_index: u32) {
    // Lecture puis remise à zéro : l'histogramme est prêt pour l'image suivante.
    loaded_bins[local_index] = atomicLoad(&histogram[local_index]);
    atomicStore(&histogram[local_index], 0u);
    workgroupBarrier();
    if local_index != 0u {
        return;
    }

    var total = 0u;
    for (var bin = 1u; bin < BIN_COUNT; bin++) {
        total += loaded_bins[bin];
    }
    var average_log2 = state.average_log2_luminance;
    if total > 0u {
        let low = f32(total) * params.low_fraction;
        let high = f32(total) * params.high_fraction;
        var cumulative = 0.0;
        var weighted = 0.0;
        var weight_sum = 0.0;
        for (var bin = 1u; bin < BIN_COUNT; bin++) {
            let count = f32(loaded_bins[bin]);
            let weight = max(min(cumulative + count, high) - max(cumulative, low), 0.0);
            weighted += weight * bin_center_log2(bin);
            weight_sum += weight;
            cumulative += count;
        }
        if weight_sum > 0.0 {
            average_log2 = weighted / weight_sum;
        }
    }

    var ev100: f32;
    var target_ev100: f32;
    if params.mode == MODE_MANUAL {
        target_ev100 = params.manual_ev100;
        ev100 = target_ev100;
    } else {
        target_ev100 = average_log2 + METER_LOG2_OFFSET - params.compensation_ev;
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
}
