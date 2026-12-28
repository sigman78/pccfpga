// The same picture as path.pcc, computed on the PC with full precision, to find the errors of the board.
//
// Lamps, materials and choices are those of path.pcc. But the triangles are the original ones, all numbers are `float` or
// `double`, the random numbers are independent, no path is cut off at a brightness, and paths may be longer.
// compare.py writes the input, starts this, and reads the output.
//
//   reference IN OUT WIDTH HEIGHT PATHS THREADS SEED [SURFACES]

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

struct V {
    float x, y, z;
};
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V normalize(V a) { return a * (1 / std::sqrt(dot(a, a))); }
static float most(V a) { return std::max({a.x, a.y, a.z}); }

struct Triangle {
    V corners[3], normals[3];
    int32_t material;
};
struct Lamp {
    V at, u, v, normal;
};
struct Header {
    int32_t triangles, lamps;
    V eye, middle, right, down;  // the direction through the middle, and what half a pixel adds
    float lift, radiance;
};
struct Node {
    V low, high;
    int32_t first, count;  // triangles, or count 0 and the first of two nodes
};
struct Hit {
    float t, u, v;
    int number = -1;
};

enum { ORANGE, BLACK, GLASS, METAL, FLOOR, LAMP };
static int longest = 40;  // surfaces of a path
static Header head;
static std::vector<Triangle> triangles;
static std::vector<Lamp> lamps;
static std::vector<Node> nodes;
static std::vector<int> order;

static float axis_of(V a, int n) { return n == 0 ? a.x : n == 1 ? a.y : a.z; }

static void build(int number) {
    int first = nodes[number].first, count = nodes[number].count;
    V low{1e30f, 1e30f, 1e30f}, high{-1e30f, -1e30f, -1e30f}, from = low, to = high;
    auto grow = [](V &low, V &high, V p) {
        low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
        high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
    };
    auto middle = [](int n) { return (triangles[n].corners[0] + triangles[n].corners[1] + triangles[n].corners[2]) * (1 / 3.f); };
    for (int n = first; n < first + count; n++) {
        for (V p : triangles[order[n]].corners) grow(low, high, p);
        grow(from, to, middle(order[n]));
    }
    nodes[number].low = low;
    nodes[number].high = high;
    if (count <= 4) return;
    float best = 1e30f, at = 0;
    int axis = -1;
    const int BINS = 24;
    for (int a = 0; a < 3; a++) {
        float start = axis_of(from, a), size = axis_of(to, a) - start;
        if (size <= 0) continue;
        V lows[BINS], highs[BINS];
        int counts[BINS] = {};
        for (int b = 0; b < BINS; b++) lows[b] = {1e30f, 1e30f, 1e30f}, highs[b] = {-1e30f, -1e30f, -1e30f};
        for (int n = first; n < first + count; n++) {
            int b = std::min(BINS - 1, int((axis_of(middle(order[n]), a) - start) / size * BINS));
            counts[b]++;
            for (V p : triangles[order[n]].corners) grow(lows[b], highs[b], p);
        }
        auto cost = [](V low, V high, int n) {
            V d = high - low;
            return n ? n * (d.x * d.y + d.y * d.z + d.z * d.x) : 0.f;
        };
        for (int split = 1; split < BINS; split++) {
            V l[2] = {lows[0], lows[BINS - 1]}, h[2] = {highs[0], highs[BINS - 1]};
            int c[2] = {};
            for (int b = 0; b < BINS; b++) {
                int side = b >= split;
                c[side] += counts[b];
                if (counts[b]) grow(l[side], h[side], lows[b]), grow(l[side], h[side], highs[b]);
            }
            float all = cost(l[0], h[0], c[0]) + cost(l[1], h[1], c[1]);
            if (c[0] && c[1] && all < best) best = all, axis = a, at = start + size * split / BINS;
        }
    }
    int half = first + count / 2;
    if (axis >= 0) {
        auto end = std::partition(order.begin() + first, order.begin() + first + count,
                                  [&](int n) { return axis_of(middle(n), axis) < at; });
        int found = int(end - order.begin());
        if (found > first && found < first + count) half = found;
    }
    int next = int(nodes.size());
    nodes.push_back({{}, {}, first, half - first});
    nodes.push_back({{}, {}, half, first + count - half});
    nodes[number].first = next;
    nodes[number].count = 0;
    build(next);
    build(next + 1);
}

static Hit trace(V from, V way, float reach, bool any) {
    V inverse{1 / way.x, 1 / way.y, 1 / way.z};
    Hit hit;
    hit.t = reach;
    int stack[96], top = 0, now = 0;
    auto enter = [&](const Node &node) {
        float ax = (node.low.x - from.x) * inverse.x, bx = (node.high.x - from.x) * inverse.x;
        float ay = (node.low.y - from.y) * inverse.y, by = (node.high.y - from.y) * inverse.y;
        float az = (node.low.z - from.z) * inverse.z, bz = (node.high.z - from.z) * inverse.z;
        float first = std::max({std::min(ax, bx), std::min(ay, by), std::min(az, bz), 0.f});
        float last = std::min({std::max(ax, bx), std::max(ay, by), std::max(az, bz), hit.t}) * 1.00001f;
        return first <= last ? first : 1e30f;
    };
    while (true) {
        const Node &node = nodes[now];
        if (node.count) {
            for (int n = node.first; n < node.first + node.count; n++) {
                const Triangle &t = triangles[order[n]];
                V a = t.corners[1] - t.corners[0], b = t.corners[2] - t.corners[0], p = cross(way, b);
                float whole = dot(a, p);
                if (whole == 0) continue;
                V s = from - t.corners[0], q = cross(s, a);
                float u = dot(s, p) / whole, v = dot(way, q) / whole, far = dot(b, q) / whole;
                if (u >= 0 && v >= 0 && u + v <= 1 && far > 0 && far < hit.t) {
                    hit = {far, u, v, order[n]};
                    if (any) return hit;
                }
            }
        } else {
            float a = enter(nodes[node.first]), b = enter(nodes[node.first + 1]);
            int near = node.first, other = node.first + 1;
            if (b < a) std::swap(a, b), std::swap(near, other);
            if (b < 1e30f) stack[top++] = other;
            if (a < 1e30f) {
                now = near;
                continue;
            }
        }
        if (!top) return hit;
        now = stack[--top];
    }
}

struct Random {
    uint64_t state;
    float operator()() {  // splitmix64
        uint64_t z = state += 0x9E3779B97F4A7C15ull;
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ z >> 27) * 0x94D049BB133111EBull;
        return float((z ^ z >> 31) >> 40) * 0x1p-24f;
    }
};

static float fresnel(float cosine, float eta) {
    float rest = 1 - (1 - cosine * cosine) / (eta * eta);
    if (rest <= 0) return 1;
    float inner = std::sqrt(rest);
    float across = (cosine - eta * inner) / (cosine + eta * inner), along = (eta * cosine - inner) / (eta * cosine + inner);
    return (across * across + along * along) / 2;
}

static V paint(int material) {
    V color = material == ORANGE ? V{1, 0.378676f, 0.0134734f} : material == FLOOR ? V{0.578596f, 0.578596f, 0.578596f}
                                                                                  : V{0.00631f, 0.00631f, 0.00631f};
    const float INSIDE = 0.5963f;  // of the light below the surface that is reflected there, for an index of 1.5
    auto out = [&](float c) { return c / (1 - c * INSIDE) / 2.25f; };
    return {out(color.x), out(color.y), out(color.z)};
}

static V path(V from, V way, Random &random) {
    const float PI = 3.14159265f;
    V got{0, 0, 0}, light{1, 1, 1};
    bool counts = true;
    for (int length = 1; length <= longest; length++) {
        Hit hit = trace(from, way, 1e30f, false);
        if (hit.number < 0) break;
        const Triangle &t = triangles[hit.number];
        V smooth = normalize(t.normals[0] * (1 - hit.u - hit.v) + t.normals[1] * hit.u + t.normals[2] * hit.v);
        V flat = normalize(cross(t.corners[1] - t.corners[0], t.corners[2] - t.corners[0]));
        if (dot(flat, smooth) < 0) flat = flat * -1;
        bool inside = dot(way, flat) > 0;
        if (inside) flat = flat * -1, smooth = smooth * -1;
        if (t.material == LAMP) {
            if (counts && !inside) got = got + light * head.radiance;
            break;
        }
        float facing = std::max(-dot(way, smooth), 0.01f), eta = inside ? 1 / 1.5f : 1.5f, side = 1;
        float mirrored = fresnel(facing, t.material == GLASS ? eta : 1.5f);
        V at = from + way * hit.t, half = smooth;
        counts = true;
        if (t.material == BLACK) {
            float one = random(), turn = 2 * PI * random(), up = std::sqrt((1 - one) / (1 - one * 0.99f));
            float out = std::sqrt(std::max(0.f, 1 - up * up));
            V u = normalize(std::fabs(smooth.y) < 0.7f ? V{smooth.z, 0, -smooth.x} : V{0, smooth.z, -smooth.y});
            half = normalize(smooth * up + u * (std::cos(turn) * out) + cross(smooth, u) * (std::sin(turn) * out));
        }
        float away = dot(way, half);
        V next = way - half * (2 * away);
        if (t.material == GLASS) {
            float often = std::max(mirrored, 0.3f);
            if (random() < often) {
                light = light * (mirrored / often);
            } else {
                light = light * ((1 - mirrored) / (1 - often));
                float bend = 1 / eta, inner = std::sqrt(std::max(0.f, 1 - bend * bend * (1 - facing * facing)));
                next = way * bend + smooth * (bend * facing - inner);
                side = -1;
            }
        } else if (t.material != METAL) {
            V color = paint(t.material) * (1 - mirrored), under = color * light;
            for (const Lamp &lamp : lamps) {  // all of them, where the kernel chooses one
                V start = at + flat * head.lift;
                V far = lamp.at + lamp.u * (2 * random() - 1) + lamp.v * (2 * random() - 1) - start;
                float square = dot(far, far), distance = std::sqrt(square);
                V toward = far * (1 / distance);
                float seen = dot(toward, smooth), leaves = -dot(toward, lamp.normal);
                if (seen <= 0 || leaves <= 0 || dot(toward, flat) <= 0) continue;
                if (trace(start, toward, distance * 0.9999f, true).number >= 0) continue;
                float area = 4 * std::sqrt(dot(lamp.u, lamp.u) * dot(lamp.v, lamp.v));
                got = got + under * (seen * leaves / square * area * (1 - fresnel(std::max(seen, 0.01f), 1.5f)) * head.radiance / PI);
            }
            float gloss = std::clamp(mirrored / (mirrored + most(color) * 0.12f), 0.1f, 0.95f);
            if (random() < gloss) {
                light = light * (mirrored / gloss);
                if (t.material == BLACK) {
                    float leaving = dot(next, smooth);
                    if (away >= 0 || leaving <= 0) break;
                    float a = std::sqrt(0.01f + 0.99f * facing * facing), b = std::sqrt(0.01f + 0.99f * leaving * leaving);
                    light = light * (4 * leaving * -away / ((facing + a) * (leaving + b) * dot(half, smooth))
                                     * fresnel(-away, 1.5f) / mirrored);
                }
            } else {
                float up = 2 * random() - 1, turn = 2 * PI * random(), out = std::sqrt(std::max(0.f, 1 - up * up));
                next = normalize(smooth * 1.0001f + V{std::cos(turn) * out, std::sin(turn) * out, up});
                light = under * ((1 - fresnel(std::max(dot(next, smooth), 0.01f), 1.5f)) / (1 - gloss));
                counts = false;
            }
        }
        if (dot(next, flat) * side <= 0) break;
        if (length > 6) {
            float keep = std::min(most(light), 0.95f);
            if (random() >= keep) break;
            light = light * (1 / keep);
        }
        from = at + flat * (head.lift * side);
        way = normalize(next);
    }
    return got;
}

int main(int count, char **args) {
    if (count != 8 && count != 9) return 2;
    int width = atoi(args[3]), height = atoi(args[4]), paths = atoi(args[5]), workers = atoi(args[6]);
    uint64_t seed = strtoull(args[7], nullptr, 10);
    if (count == 9) longest = atoi(args[8]);  // to see which part of the light is wrong
    FILE *file = fopen(args[1], "rb");
    if (!file || fread(&head, sizeof head, 1, file) != 1) return 1;
    triangles.resize(head.triangles);
    lamps.resize(head.lamps);
    if (fread(triangles.data(), sizeof(Triangle), triangles.size(), file) != triangles.size()) return 1;
    if (fread(lamps.data(), sizeof(Lamp), lamps.size(), file) != lamps.size()) return 1;
    fclose(file);
    order.resize(triangles.size());
    for (size_t n = 0; n < order.size(); n++) order[n] = int(n);
    nodes.reserve(2 * triangles.size());
    nodes.push_back({{}, {}, 0, head.triangles});
    build(0);
    // Two halves of all paths, so that their difference shows the noise that is left. And each path cut off at 8, as on the
    // board, to see what that takes away
    std::vector<double> sums(size_t(width) * height * 9);
    std::atomic<int> rows{0};
    auto work = [&] {
        for (int y; (y = rows++) < height;) {
            for (int x = 0; x < width; x++) {
                Random random{(seed * height + y) * width + x + 0x123456789ull};
                random.state = uint64_t(random() * 0x1p24) << 40 ^ random.state * 0xD1342543DE82EF95ull;
                double *sum = &sums[(size_t(y) * width + x) * 9];
                if (longest == 0) {  // only the material in the middle of the pixel, or -1, and the direction
                    float right = 2 * x + 1 - width, down = 2 * y + 1 - height;
                    Hit hit = trace(head.eye, normalize(head.middle + head.right * right + head.down * down), 1e30f, false);
                    sum[0] = -1;
                    if (hit.number < 0) continue;
                    const Triangle &t = triangles[hit.number];
                    V smooth = t.normals[0] * (1 - hit.u - hit.v) + t.normals[1] * hit.u + t.normals[2] * hit.v;
                    smooth = normalize(smooth);
                    sum[0] = t.material, sum[1] = smooth.x, sum[2] = smooth.y, sum[3] = smooth.z;
                    continue;
                }
                for (int n = 0; n < paths; n++) {
                    auto tent = [&] {
                        float a = 2 * random() - 1, near = 1 - std::sqrt(1 - std::fabs(a));
                        return a < 0 ? -near : near;
                    };
                    float right = 2 * x + 1 - width + 2 * tent(), down = 2 * y + 1 - height + 2 * tent();
                    V got = path(head.eye, normalize(head.middle + head.right * right + head.down * down), random);
                    float parts[3] = {got.x, got.y, got.z};
                    for (int c = 0; c < 3; c++) {
                        sum[c + 3 * (n & 1)] += parts[c];
                        sum[c + 6] += std::min(parts[c], 8.f);
                    }
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int n = 0; n < workers; n++) threads.emplace_back(work);
    for (auto &thread : threads) thread.join();
    file = fopen(args[2], "wb");
    if (!file || fwrite(sums.data(), sizeof(double), sums.size(), file) != sums.size()) return 1;
    return fclose(file);
}
