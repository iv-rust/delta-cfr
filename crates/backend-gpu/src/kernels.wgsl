struct Params {
    samples: u32,
    rows: u32,
    cols: u32,
    matrix: u32,
    input: u32,
    output: u32,
    skip: u32,
    kind: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
}

const NONE = 0xffffffffu;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> grads: array<f32>;
@group(0) @binding(3) var<storage, read_write> acts: array<f32>;
@group(0) @binding(4) var<storage, read> index: array<u32>;
@group(0) @binding(5) var<storage, read_write> moments: array<f32>;

//
//
//
//
// Activation

const GELU_SCALE = 0.7978845608;
const GELU_CUBIC = 0.044715;

fn bend(x: f32) -> f32 {
    return tanh(clamp(GELU_SCALE * (x + GELU_CUBIC * x * x * x), -20.0, 20.0));
}

fn activate(kind: u32, x: f32) -> f32 {
    switch kind {
        case 0u: { return max(x, 0.0); }
        case 1u: { return tanh(clamp(x, -20.0, 20.0)); }
        case 2u: { return 1.0 / (1.0 + exp(-x)); }
        default: { return 0.5 * x * (1.0 + bend(x)); }
    }
}

fn slope(kind: u32, x: f32) -> f32 {
    let y = activate(kind, x);
    switch kind {
        case 0u: { return select(0.0, 1.0, x > 0.0); }
        case 1u: { return 1.0 - y * y; }
        case 2u: { return y * (1.0 - y); }
        default: {
            let t = bend(x);
            let inner = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * x * x);
            return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * inner;
        }
    }
}

fn factor(sample: u32, col: u32) -> f32 {
    if p.a == NONE {
        return 1.0;
    }
    return weights[p.a + index[p.b + sample] * p.cols + col];
}

//
//
//
//
// Forward

@compute @workgroup_size(8, 8)
fn embed(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.samples {
        return;
    }
    var sum = 0.0;
    for (var k = index[p.a + id.y]; k < index[p.a + id.y + 1u]; k++) {
        sum += weights[p.matrix + index[p.b + k] * p.cols + id.x];
    }
    for (var d = 0u; d < p.d; d++) {
        sum += acts[p.input + id.y * p.d + d] * weights[p.c + d * p.cols + id.x];
    }
    acts[p.output + id.y * p.cols + id.x] = sum;
}

@compute @workgroup_size(8, 8)
fn dense(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.samples {
        return;
    }
    let inputs = p.rows - 1u;
    var sum = weights[p.matrix + inputs * p.cols + id.x];
    for (var i = 0u; i < inputs; i++) {
        sum += acts[p.input + id.y * inputs + i] * weights[p.matrix + i * p.cols + id.x];
    }
    let cell = id.y * p.cols + id.x;
    if p.skip != NONE {
        sum += acts[p.skip + cell];
    }
    acts[p.output + cell] = sum;
}

@compute @workgroup_size(8, 8)
fn activation(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.samples {
        return;
    }
    let cell = id.y * p.cols + id.x;
    acts[p.output + cell] = activate(p.kind, acts[p.input + cell]) * factor(id.y, id.x);
}

//
//
//
//
// Backward

@compute @workgroup_size(64)
fn score_gradient(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.samples {
        return;
    }
    let start = id.x * p.cols;
    let softmax = p.kind != 0u;
    let first = select(0u, 1u, p.kind == 2u);
    var highest = -3.4e38;
    var total = 0.0;
    for (var a = first; a < p.cols; a++) {
        if index[p.b + start + a] == 1u {
            highest = max(highest, acts[p.input + start + a]);
        }
    }
    for (var a = first; a < p.cols; a++) {
        if index[p.b + start + a] == 1u {
            total += exp(acts[p.input + start + a] - highest);
        }
    }
    for (var a = first; a < p.cols; a++) {
        var error = 0.0;
        if index[p.b + start + a] == 1u {
            var predicted = acts[p.input + start + a];
            if softmax {
                predicted = exp(predicted - highest) / total;
            }
            error = acts[p.d + id.x] * (predicted - acts[p.c + start + a]);
        }
        acts[p.output + start + a] = error;
    }
    if p.kind == 2u {
        let value = tanh(clamp(acts[p.input + start], -20.0, 20.0));
        let error = (value - acts[p.c + start]) * (1.0 - value * value);
        acts[p.output + start] = acts[p.d + id.x] * bitcast<f32>(p.e) * error;
    }
}

@compute @workgroup_size(8, 8)
fn dense_back(@builtin(global_invocation_id) id: vec3<u32>) {
    let inputs = p.rows - 1u;
    if id.x >= inputs || id.y >= p.samples {
        return;
    }
    var sum = 0.0;
    for (var j = 0u; j < p.cols; j++) {
        sum += acts[p.input + id.y * p.cols + j] * weights[p.matrix + id.x * p.cols + j];
    }
    let cell = id.y * inputs + id.x;
    if p.skip != NONE {
        sum += acts[p.skip + cell];
    }
    acts[p.output + cell] = sum;
}

@compute @workgroup_size(8, 8)
fn activation_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.samples {
        return;
    }
    let cell = id.y * p.cols + id.x;
    let change = acts[p.input + cell] * factor(id.y, id.x);
    acts[p.output + cell] = change * slope(p.kind, acts[p.c + cell]);
}

@compute @workgroup_size(8, 8)
fn dense_gradient(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.rows {
        return;
    }
    let biased = p.a == 1u;
    let inputs = select(p.rows, p.rows - 1u, biased);
    var sum = 0.0;
    for (var s = 0u; s < p.samples; s++) {
        let change = acts[p.output + s * p.cols + id.x];
        if id.y < inputs {
            sum += acts[p.input + s * inputs + id.y] * change;
        } else {
            sum += change;
        }
    }
    grads[p.matrix + id.y * p.cols + id.x] = sum;
}

@compute @workgroup_size(8, 8)
fn table_gradient(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.cols || id.y >= p.rows {
        return;
    }
    var sum = 0.0;
    for (var k = index[p.a + id.y]; k < index[p.a + id.y + 1u]; k++) {
        let cell = index[p.b + k] * p.cols + id.x;
        var change = acts[p.input + cell];
        if p.c != NONE {
            change *= activate(p.kind, acts[p.c + cell]);
        }
        sum += change;
    }
    grads[p.matrix + id.y * p.cols + id.x] = sum;
}

//
//
//
//
// Update

const CHUNK = 256u;

@compute @workgroup_size(64)
fn norm_chunks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x * CHUNK >= p.rows {
        return;
    }
    var sum = 0.0;
    for (var i = id.x * CHUNK; i < min(p.rows, (id.x + 1u) * CHUNK); i++) {
        sum += grads[i] * grads[i];
    }
    grads[p.rows + 1u + id.x] = sum;
}

@compute @workgroup_size(1)
fn clip_scale() {
    var sum = 0.0;
    for (var i = 0u; i * CHUNK < p.rows; i++) {
        sum += grads[p.rows + 1u + i];
    }
    let clip = bitcast<f32>(p.a);
    grads[p.rows] = clip / max(sqrt(sum), clip);
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.rows {
        return;
    }
    var g = grads[i];
    if p.b == 1u {
        g *= grads[p.rows];
    }
    let rate = bitcast<f32>(p.a);
    let beta1 = bitcast<f32>(p.c);
    switch p.kind {
        case 0u: { weights[i] -= rate * g; }
        case 1u: {
            moments[i] = beta1 * moments[i] + g;
            weights[i] -= rate * moments[i];
        }
        default: {
            let beta2 = bitcast<f32>(p.d);
            let v = p.rows + i;
            moments[i] = beta1 * moments[i] + (1.0 - beta1) * g;
            moments[v] = beta2 * moments[v] + (1.0 - beta2) * g * g;
            let first = moments[i] * bitcast<f32>(p.g);
            let second = moments[v] * bitcast<f32>(p.h);
            let change = first / (sqrt(second) + bitcast<f32>(p.e));
            weights[i] -= rate * (change + bitcast<f32>(p.f) * weights[i]);
        }
    }
}
