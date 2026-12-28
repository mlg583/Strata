#include "ncx_steer.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
namespace ncx {
namespace {
__global__ void k_steer(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, const float* __restrict__ v, float c, int H) {
    __shared__ float part[8];
    const size_t row = (size_t)blockIdx.x * H;
    float d = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float x = __bfloat162float(a[row + i]);
        if (b) x += __bfloat162float(b[row + i]);
        d = fmaf(x, v[i], d);
    }
    for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(~0u, d, o);
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = d;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < 8; ++w) s += part[w];
    s *= -c;
    for (int i = threadIdx.x; i < H; i += 256) a[row + i] = __float2bfloat16(fmaf(s, v[i], __bfloat162float(a[row + i])));
}
struct Reader {
    const std::vector<char>& b;
    size_t o = 0;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (o + sizeof(T) > b.size()) { ok = false; return v; }
        std::memcpy(&v, b.data() + o, sizeof(T));
        o += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > b.size() - o) { ok = false; return {}; }
        std::string s(b.data() + o, (size_t)n);
        o += (size_t)n;
        return s;
    }
    std::string value(uint32_t t) {  // as text; arrays are skipped
        switch (t) {
            case 0: return std::to_string(get<uint8_t>());
            case 1: return std::to_string(get<int8_t>());
            case 2: return std::to_string(get<uint16_t>());
            case 3: return std::to_string(get<int16_t>());
            case 4: return std::to_string(get<uint32_t>());
            case 5: return std::to_string(get<int32_t>());
            case 6: return std::to_string(get<float>());
            case 7: return std::to_string(get<uint8_t>());
            case 8: return str();
            case 9: {
                const uint32_t e = get<uint32_t>();
                const uint64_t n = get<uint64_t>();
                if (e == 9) ok = false;
                for (uint64_t i = 0; i < n && ok; ++i) value(e);
                return {};
            }
            case 10: return std::to_string(get<uint64_t>());
            case 11: return std::to_string(get<int64_t>());
            case 12: return std::to_string(get<double>());
            default: ok = false; return {};
        }
    }
};
}  // namespace

bool steer_arg(const std::string& arg, std::string& path, float& scale) {
    path = arg;
    scale = 1.f;
    const size_t c = arg.rfind(':');
    if (c != std::string::npos && c > 1) {
        char* end = nullptr;
        const std::string s = arg.substr(c + 1);
        const float f = std::strtof(s.c_str(), &end);
        if (s.empty() || *end) return false;
        path = arg.substr(0, c);
        scale = f;
    }
    return !path.empty() && std::isfinite(scale);
}

bool steer_read(const std::string& path, int blocks, int H, std::vector<float>& rows, std::vector<char>& has, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    const std::streamoff size = f.tellg();
    if (size < 24 || size > (64 << 20)) { err = "not a control vector (size)"; return false; }
    std::vector<char> b((size_t)size);
    f.seekg(0);
    f.read(b.data(), size);
    Reader r{b};
    if (!f || std::memcmp(b.data(), "GGUF", 4)) { err = "not a GGUF file"; return false; }
    r.o = 8;
    const uint64_t nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
    std::map<std::string, std::string> kv;
    for (uint64_t i = 0; i < nk && r.ok; ++i) {
        const std::string k = r.str();
        kv[k] = r.value(r.get<uint32_t>());
    }
    if (!r.ok) { err = "damaged header"; return false; }
    if (kv["general.architecture"] != "controlvector") { err = "general.architecture is not controlvector"; return false; }
    if (kv.count("controlvector.model_hint") && kv["controlvector.model_hint"] != "nemochonk") { err = "made for " + kv["controlvector.model_hint"]; return false; }
    if (kv["controlvector.mode_hint"] != "project") { err = "only vectors of the project mode are supported"; return false; }
    if (kv.count("decensor.modes")) { err = "its directions are per phase of the reply (decensor.modes), and the file does not say how they combine"; return false; }
    struct T { int block; uint64_t off; };
    std::vector<T> ts;
    for (uint64_t i = 0; i < nt && r.ok; ++i) {
        const std::string n = r.str();
        const uint32_t nd = r.get<uint32_t>();
        uint64_t cnt = 1;
        for (uint32_t d = 0; d < nd && d < 8; ++d) cnt *= r.get<uint64_t>();
        const uint32_t type = r.get<uint32_t>();
        const uint64_t off = r.get<uint64_t>();
        char* end = nullptr;
        const long bl = n.rfind("direction.", 0) == 0 ? std::strtol(n.c_str() + 10, &end, 10) : -1;
        if (bl < 0 || !end || end == n.c_str() + 10 || *end || bl >= blocks) { err = "unexpected tensor " + n + " (the model has " + std::to_string(blocks) + " blocks)"; return false; }
        if (type != 0 || cnt != (uint64_t)H) { err = n + ": expected one F32 direction of " + std::to_string(H); return false; }
        ts.push_back({(int)bl, off});
    }
    const uint64_t al = kv.count("general.alignment") ? std::strtoull(kv["general.alignment"].c_str(), nullptr, 10) : 32;
    if (!r.ok || !al || ts.empty()) { err = "damaged header"; return false; }
    const uint64_t base = (r.o + al - 1) / al * al;
    rows.assign((size_t)blocks * H, 0.f);
    has.assign((size_t)blocks, 0);
    for (const T& t : ts) {
        if (t.off > b.size() || base + t.off + (uint64_t)H * 4 > b.size()) { err = "truncated file"; return false; }
        float* v = rows.data() + (size_t)t.block * H;
        std::memcpy(v, b.data() + base + t.off, (size_t)H * 4);
        double n2 = 0;
        for (int i = 0; i < H; ++i) n2 += (double)v[i] * v[i];
        if (!std::isfinite(n2)) { err = "values that are not finite"; return false; }
        if (n2 == 0) continue;
        const float q = (float)std::pow(n2, -0.25);  // v / |v| * sqrt(|v|)
        for (int i = 0; i < H; ++i) v[i] *= q;
        has[(size_t)t.block] = 1;
    }
    return true;
}

void launch_steer(__nv_bfloat16* a, const __nv_bfloat16* b, const float* v, float c, int T, int H, cudaStream_t st) {
    if (T > 0) k_steer<<<(unsigned)T, 256, 0, st>>>(a, b, v, c, H);
}

// the kernel against the formula in double precision; 0 = good
int steer_test() {
    const int H = 3072, T = 9;
    std::mt19937 g(5);
    std::normal_distribution<float> d;
    std::vector<__nv_bfloat16> a((size_t)T * H), b(a.size()), out(a.size());
    for (auto& x : a) x = __float2bfloat16(d(g));
    for (auto& x : b) x = __float2bfloat16(d(g));
    std::vector<float> v(H);
    double n2 = 0;
    for (auto& x : v) { x = d(g); n2 += (double)x * x; }
    for (auto& x : v) x = (float)(x / std::sqrt(n2) * std::sqrt(1.5));
    __nv_bfloat16 *da, *db;
    float* dv;
    cudaMalloc(&da, a.size() * 2); cudaMalloc(&db, a.size() * 2); cudaMalloc(&dv, H * 4);
    cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), H * 4, cudaMemcpyHostToDevice);
    int bad = 0;
    for (int two = 0; two < 2; ++two) {
        cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
        launch_steer(da, two ? db : nullptr, dv, 1.f, T, H, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(out.data(), da, a.size() * 2, cudaMemcpyDeviceToHost);
        double worst = 0, before = 0, after = 0;
        for (int t = 0; t < T; ++t) {
            double s = 0, s2 = 0;
            auto at = [&](const std::vector<__nv_bfloat16>& x, int i) { return (double)__bfloat162float(x[(size_t)t * H + i]); };
            for (int i = 0; i < H; ++i) s += (at(a, i) + (two ? at(b, i) : 0)) * v[i];
            for (int i = 0; i < H; ++i) {
                const double want = at(a, i) - s * v[i], e = std::fabs(at(out, i) - want) / (std::fabs(want) + 1e-2);
                if (e > worst) worst = e;
                s2 += (at(out, i) + (two ? at(b, i) : 0)) * v[i];
            }
            before += s * s; after += s2 * s2;
        }
        const double ratio = std::sqrt(after / before);  // strength 1.5 leaves -0.5 of the component
        std::printf("steer %s: worst relative error %.5f, component left %.4f (expected 0.5000)\n", two ? "a+b" : "a", worst, ratio);
        if (worst > 0.006 || std::fabs(ratio - 0.5) > 0.02 || cudaGetLastError() != cudaSuccess) ++bad;
    }
    cudaFree(da); cudaFree(db); cudaFree(dv);
    std::printf(bad ? "STEER FAIL\n" : "STEER OK\n");
    return bad;
}
}  // namespace ncx
