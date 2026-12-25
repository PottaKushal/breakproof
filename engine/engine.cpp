// BreakProof inference engine: Qwen3-style decoder on CPU, no dependencies.
// KV cache with prefix reuse, optional int8 weights, greedy decoding.
// --int8 quantizes the weights; --int8-acts also quantizes each layer input (faster, less accurate).
// --json-tools limits the output to one tool call; it needs --vocab, the bytes of every token.
// --speculate N drafts up to N tokens by copying from earlier in the context and checks them in
// one pass. The output is the same tokens as without it. --draft-match M (1 to 3, default 2) drafts only
// after the latest M tokens were seen before: a wrong guess still costs compute, so guessing less can be faster.
//
//   engine model.bin [--int8 | --int8-acts] [--threads N] [--max N] [--eos ID]... [--logits]
//                    [--speculate N [--draft-match M]] [--vocab tokens.bin --json-tools name,name]
//
// Reads one prompt per line (space-separated token ids), writes one line of output:
// the generated ids, or with --logits the logits for the last prompt position.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "constrain.h"

#ifdef __AVX2__
#include <immintrin.h>
#endif

static void die(const std::string& why) {
    std::fprintf(stderr, "engine: %s\n", why.c_str());
    std::exit(1);
}

// Fixed pool: each call splits [0, n) into one contiguous slice per thread.
class Pool {
public:
    explicit Pool(int n) : size_(n) {
        for (int i = 1; i < n; i++) workers_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(m_); stop_ = true; }
        start_.notify_all();
        for (auto& t : workers_) t.join();
    }
    void run(int n, const std::function<void(int, int)>& fn) {
        if (size_ == 1 || n < size_) { fn(0, n); return; }
        {
            std::lock_guard<std::mutex> l(m_);
            fn_ = &fn; n_ = n; pending_ = size_ - 1; generation_++;
        }
        start_.notify_all();
        slice(0);
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [this] { return pending_ == 0; });
    }

private:
    void slice(int i) {
        int a = (int)((int64_t)n_ * i / size_), b = (int)((int64_t)n_ * (i + 1) / size_);
        (*fn_)(a, b);
    }
    void loop(int i) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> l(m_);
                start_.wait(l, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            slice(i);
            std::lock_guard<std::mutex> l(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }
    int size_, n_ = 0, pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    const std::function<void(int, int)>* fn_ = nullptr;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable start_, done_;
};

struct Config {
    int32_t vocab, hidden, inter, layers, heads, kv_heads, head_dim, tied, dtype;  // dtype: 0 f32, 1 bf16
    float rope_theta, rms_eps;
};

static float bf16(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Eight floats at a time: AVX2 on x86, two NEON registers on ARM.
typedef float v8 __attribute__((vector_size(32)));
#define INLINE inline __attribute__((always_inline))

static INLINE void load8(const float* p, v8& out) { std::memcpy(&out, p, 32); }
static INLINE void load8(const int8_t* p, v8& out) {
#ifdef __AVX2__
    out = (v8)_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)p)));
#else
    typedef signed char b8 __attribute__((vector_size(8)));
    b8 b;
    std::memcpy(&b, p, 8);
    out = __builtin_convertvector(b, v8);
#endif
}

// out[n][r] = dot(row r of w, input n) for R rows and N inputs at once. Each weight is read from
// memory once and used N times, which is what makes a batched prompt fast.
template <int R, int N, class W>
static INLINE void block(const W* w, const float* x, int cols, int stride, float* out, int out_stride) {
    v8 acc[R][N] = {};
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        v8 in[N];
        for (int n = 0; n < N; n++) load8(x + (size_t)n * stride + c, in[n]);
        for (int r = 0; r < R; r++) {
            v8 wv;
            load8(w + (size_t)r * cols + c, wv);
            for (int n = 0; n < N; n++) acc[r][n] += wv * in[n];
        }
    }
    for (int r = 0; r < R; r++)
        for (int n = 0; n < N; n++) {
            const v8 a = acc[r][n];
            float sum = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
            for (int t = c; t < cols; t++) sum += (float)w[(size_t)r * cols + t] * x[(size_t)n * stride + t];
            out[(size_t)n * out_stride + r] = sum;
        }
}

// Rows [first, last) of weights times n inputs, in blocks of 4 rows x 2 inputs.
template <class W>
static void multiply(const W* w, const float* x, int cols, int n, float* out, int rows, int first, int last) {
    const int batch = 32;  // inputs kept in cache while the weights stream past
    for (int n0 = 0; n0 < n; n0 += batch) {
        const int n1 = std::min(n, n0 + batch);
        int r = first;
        for (; r + 4 <= last; r += 4) {
            const W* wr = w + (size_t)r * cols;
            int i = n0;
            for (; i + 2 <= n1; i += 2) block<4, 2>(wr, x + (size_t)i * cols, cols, cols, out + (size_t)i * rows + r, rows);
            if (i < n1) block<4, 1>(wr, x + (size_t)i * cols, cols, cols, out + (size_t)i * rows + r, rows);
        }
        for (; r < last; r++)
            for (int i = n0; i < n1; i++)
                block<1, 1>(w + (size_t)r * cols, x + (size_t)i * cols, cols, cols, out + (size_t)i * rows + r, rows);
    }
}

// int8 weights keep one scale per block of 32 values in a row, so a single large weight only
// coarsens its own block and not the whole row.
const int BLOCK = 32;
static inline int blocks_in(int cols) { return (cols + BLOCK - 1) / BLOCK; }

// Like block(), for int8 weights: each block's partial sums are scaled before they are added up.
template <int R, int N>
static INLINE void block8(const int8_t* w, const float* scale, const float* x, int cols, int stride, float* out,
                          int out_stride) {
    const int nb = blocks_in(cols);
    v8 acc[R][N] = {};
    float tail[R][N] = {};
    for (int b = 0; b < nb; b++) {
        v8 part[R][N] = {};
        int c = b * BLOCK;
        const int end = std::min(cols, c + BLOCK);
        for (; c + 8 <= end; c += 8) {
            v8 in[N];
            for (int n = 0; n < N; n++) load8(x + (size_t)n * stride + c, in[n]);
            for (int r = 0; r < R; r++) {
                v8 wv;
                load8(w + (size_t)r * cols + c, wv);
                for (int n = 0; n < N; n++) part[r][n] += wv * in[n];
            }
        }
        for (int r = 0; r < R; r++) {
            const float k = scale[(size_t)r * nb + b];
            for (int n = 0; n < N; n++) {
                acc[r][n] += part[r][n] * k;
                for (int t = c; t < end; t++)
                    tail[r][n] += (float)w[(size_t)r * cols + t] * x[(size_t)n * stride + t] * k;
            }
        }
    }
    for (int r = 0; r < R; r++)
        for (int n = 0; n < N; n++) {
            const v8 a = acc[r][n];
            out[(size_t)n * out_stride + r] = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7] + tail[r][n];
        }
}

// multiply() for int8 weights.
static void multiply8(const int8_t* w, const float* scale, const float* x, int cols, int n, float* out, int rows,
                      int first, int last) {
    const int batch = 32, nb = blocks_in(cols);
    for (int n0 = 0; n0 < n; n0 += batch) {
        const int n1 = std::min(n, n0 + batch);
        int r = first;
        for (; r + 4 <= last; r += 4) {
            const int8_t* wr = w + (size_t)r * cols;
            const float* sr = scale + (size_t)r * nb;
            int i = n0;
            for (; i + 2 <= n1; i += 2)
                block8<4, 2>(wr, sr, x + (size_t)i * cols, cols, cols, out + (size_t)i * rows + r, rows);
            if (i < n1) block8<4, 1>(wr, sr, x + (size_t)i * cols, cols, cols, out + (size_t)i * rows + r, rows);
        }
        for (; r < last; r++)
            for (int i = n0; i < n1; i++)
                block8<1, 1>(w + (size_t)r * cols, scale + (size_t)r * nb, x + (size_t)i * cols, cols, cols,
                             out + (size_t)i * rows + r, rows);
    }
}

// Scales one vector (a weight row or a layer input) to int8, block by block.
static void to_int8(const float* v, int cols, int8_t* q, float* scale) {
    for (int b = 0; b < blocks_in(cols); b++) {
        const int from = b * BLOCK, end = std::min(cols, from + BLOCK);
        float top = 0;
        for (int c = from; c < end; c++) top = std::max(top, std::fabs(v[c]));
        scale[b] = top / 127.0f;
        const float inv = top > 0 ? 127.0f / top : 0;
        for (int c = from; c < end; c++) q[c] = (int8_t)std::lrintf(v[c] * inv);
    }
}

// Row-major weights, either float or int8.
struct Matrix {
    int rows = 0, cols = 0;
    std::vector<float> f, scale;
    std::vector<int8_t> q;
    bool int_inputs = false;

    void quantize() {
        const int nb = blocks_in(cols);
        q.resize(f.size());
        scale.resize((size_t)rows * nb);
        for (int r = 0; r < rows; r++)
            to_int8(&f[(size_t)r * cols], cols, &q[(size_t)r * cols], &scale[(size_t)r * nb]);
        std::vector<float>().swap(f);
    }
    void row(int r, float* out) const {
        for (int c = 0; c < cols; c++)
            out[c] = q.empty() ? f[(size_t)r * cols + c]
                               : q[(size_t)r * cols + c] * scale[(size_t)r * blocks_in(cols) + c / BLOCK];
    }
    // out[i] = this * in[i] for n inputs stored one after another.
    void mul(const float* in, float* out, int n, Pool& pool) const {
        if (q.empty()) {
            pool.run(rows, [&](int a, int b) { multiply(f.data(), in, cols, n, out, rows, a, b); });
            return;
        }
        if (!int_inputs) {  // int8 weights, float activations
            pool.run(rows, [&](int a, int b) { multiply8(q.data(), scale.data(), in, cols, n, out, rows, a, b); });
            return;
        }
        // Dynamic quantization of each input, then integer dot products.
        const int nb = blocks_in(cols);
        std::vector<int8_t> x((size_t)n * cols);
        std::vector<float> in_scale((size_t)n * nb);
        for (int i = 0; i < n; i++)
            to_int8(in + (size_t)i * cols, cols, &x[(size_t)i * cols], &in_scale[(size_t)i * nb]);
        pool.run(rows, [&](int a, int b) {
            for (int r = a; r < b; r++) {
                const int8_t* w = &q[(size_t)r * cols];
                for (int i = 0; i < n; i++) {
                    const int8_t* v = &x[(size_t)i * cols];
                    float total = 0;
                    for (int k = 0; k < nb; k++) {
                        int32_t sum = 0;
                        for (int c = k * BLOCK, end = std::min(cols, c + BLOCK); c < end; c++)
                            sum += (int32_t)w[c] * (int32_t)v[c];
                        total += sum * scale[(size_t)r * nb + k] * in_scale[(size_t)i * nb + k];
                    }
                    out[(size_t)i * rows + r] = total;
                }
            }
        });
    }
};

struct Layer {
    Matrix q, k, v, o, gate, up, down;
    std::vector<float> norm_in, norm_q, norm_k, norm_ff;
};

struct Model {
    Config cfg{};
    Matrix embed, head;
    std::vector<Layer> layers;
    std::vector<float> norm_out;

    void load(const char* path, bool int8, bool int_inputs) {
        int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0) die(std::string("cannot open ") + path);
        const char* base = (const char*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) die("mmap failed");
        size_t at = 0;
        auto take = [&](size_t n) {
            if (at + n > (size_t)st.st_size) die("model file is truncated");
            const char* p = base + at;
            at += n;
            return p;
        };
        if (std::memcmp(take(4), "BPRF", 4) != 0) die("not a BreakProof model file");
        std::memcpy(&cfg, take(sizeof(Config)), sizeof(Config));
        if (cfg.head_dim % 2 || cfg.kv_heads <= 0 || cfg.heads % cfg.kv_heads) die("unsupported shape");

        auto values = [&](size_t n) {
            std::vector<float> out(n);
            if (cfg.dtype == 0) {
                std::memcpy(out.data(), take(n * 4), n * 4);
            } else {
                const char* p = take(n * 2);
                for (size_t i = 0; i < n; i++) {
                    uint16_t h;
                    std::memcpy(&h, p + 2 * i, 2);
                    out[i] = bf16(h);
                }
            }
            return out;
        };
        auto matrix = [&](int rows, int cols) {
            Matrix m;
            m.rows = rows;
            m.cols = cols;
            m.f = values((size_t)rows * cols);
            if (int8) m.quantize();
            m.int_inputs = int_inputs;
            return m;
        };
        const int h = cfg.hidden, qd = cfg.heads * cfg.head_dim, kd = cfg.kv_heads * cfg.head_dim;
        embed = matrix(cfg.vocab, h);
        layers.resize(cfg.layers);
        for (auto& l : layers) {
            l.norm_in = values(h);
            l.q = matrix(qd, h);
            l.k = matrix(kd, h);
            l.v = matrix(kd, h);
            l.o = matrix(h, qd);
            l.norm_q = values(cfg.head_dim);
            l.norm_k = values(cfg.head_dim);
            l.norm_ff = values(h);
            l.gate = matrix(cfg.inter, h);
            l.up = matrix(cfg.inter, h);
            l.down = matrix(h, cfg.inter);
        }
        norm_out = values(h);
        if (!cfg.tied) head = matrix(cfg.vocab, h);
        if (at != (size_t)st.st_size) die("model file has unexpected extra bytes");
        munmap((void*)base, st.st_size);
        close(fd);
    }
};

static void rms_norm(const float* x, const std::vector<float>& weight, float eps, float* out) {
    int n = (int)weight.size();
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float k = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * k * weight[i];
}

class Session {
public:
    Session(const Model& m, Pool& pool) : m_(m), pool_(pool), keys_(m.cfg.layers), values_(m.cfg.layers) {}

    // Logits after the last token of the prompt. Reuses cached keys/values for a shared prefix:
    // an agent sends the same system prompt and history again on every turn.
    std::vector<float> prompt(const std::vector<int>& ids) {
        size_t keep = 0;
        while (keep < seen_.size() && keep + 1 < ids.size() && seen_[keep] == ids[keep]) keep++;
        truncate(keep);
        reused_ = keep;
        std::vector<float> x;
        const size_t chunk = 256;  // bounds the scratch memory of a long prompt
        for (size_t i = keep; i < ids.size(); i += chunk)
            x = forward(ids.data() + i, (int)std::min(chunk, ids.size() - i));
        return logits(last(x));
    }
    std::vector<float> next(int id) { return logits(last(forward(&id, 1))); }
    // Logits after each of the tokens, one vocabulary-sized row per token.
    std::vector<float> extend(const std::vector<int>& ids) {
        std::vector<float> x = forward(ids.data(), (int)ids.size());
        std::vector<float> normed(x.size()), out(ids.size() * m_.cfg.vocab);
        const size_t h = m_.cfg.hidden;
        for (size_t t = 0; t < ids.size(); t++) rms_norm(&x[t * h], m_.norm_out, m_.cfg.rms_eps, &normed[t * h]);
        (m_.cfg.tied ? m_.embed : m_.head).mul(normed.data(), out.data(), (int)ids.size(), pool_);
        return out;
    }
    // Forgets everything after the first n tokens, for drafts that turned out wrong.
    void rewind(size_t n) { truncate(n); }
    size_t length() const { return seen_.size(); }
    size_t reused() const { return reused_; }

private:
    void truncate(size_t n) {
        seen_.resize(n);
        size_t width = (size_t)m_.cfg.kv_heads * m_.cfg.head_dim;
        for (auto& k : keys_) k.resize(n * width);
        for (auto& v : values_) v.resize(n * width);
    }
    void rope(float* x, size_t pos) const {
        int d = m_.cfg.head_dim, half = d / 2;
        for (int i = 0; i < half; i++) {
            double angle = pos * std::pow((double)m_.cfg.rope_theta, -2.0 * i / d);
            float c = (float)std::cos(angle), s = (float)std::sin(angle);
            float a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
    std::vector<float> last(const std::vector<float>& x) const {
        return std::vector<float>(x.end() - m_.cfg.hidden, x.end());
    }
    // Runs n tokens through every layer and returns their hidden states.
    std::vector<float> forward(const int* ids, int count) {
        const Config& c = m_.cfg;
        const size_t start = seen_.size(), n = count;
        const int h = c.hidden, d = c.head_dim, qd = c.heads * d, kd = c.kv_heads * d;
        std::vector<float> x(n * h), normed(n * h), q(n * qd), k(n * kd), v(n * kd), mixed(n * qd), out(n * h),
            gate(n * c.inter), up(n * c.inter);
        for (size_t t = 0; t < n; t++) {
            if (ids[t] < 0 || ids[t] >= c.vocab) die("token id out of range");
            m_.embed.row(ids[t], &x[t * h]);
        }
        for (int li = 0; li < c.layers; li++) {
            const Layer& l = m_.layers[li];
            for (size_t t = 0; t < n; t++) rms_norm(&x[t * h], l.norm_in, c.rms_eps, &normed[t * h]);
            l.q.mul(normed.data(), q.data(), count, pool_);
            l.k.mul(normed.data(), k.data(), count, pool_);
            l.v.mul(normed.data(), v.data(), count, pool_);
            pool_.run(count, [&](int a, int b) {
                std::vector<float> tmp(d);
                auto prepare = [&](float* head, const std::vector<float>& weight, size_t pos) {
                    rms_norm(head, weight, c.rms_eps, tmp.data());
                    rope(tmp.data(), pos);
                    std::copy(tmp.begin(), tmp.end(), head);
                };
                for (int t = a; t < b; t++) {
                    for (int i = 0; i < c.heads; i++) prepare(&q[(size_t)t * qd + i * d], l.norm_q, start + t);
                    for (int i = 0; i < c.kv_heads; i++) prepare(&k[(size_t)t * kd + i * d], l.norm_k, start + t);
                }
            });
            keys_[li].insert(keys_[li].end(), k.begin(), k.end());
            values_[li].insert(values_[li].end(), v.begin(), v.end());

            const int group = c.heads / c.kv_heads;
            const float scale = 1.0f / std::sqrt((float)d);
            pool_.run(count * c.heads, [&](int first, int last) {
                std::vector<float> w(start + n);
                for (int job = first; job < last; job++) {
                    const int t = job / c.heads, head = job % c.heads, kv = head / group;
                    const size_t visible = start + t + 1;  // causal: nothing later than this token
                    const float* qh = &q[(size_t)t * qd + head * d];
                    float top = -INFINITY;
                    for (size_t s = 0; s < visible; s++) {
                        float dot;
                        block<1, 1>(&keys_[li][s * kd + kv * d], qh, d, d, &dot, 1);
                        w[s] = dot * scale;
                        top = std::max(top, w[s]);
                    }
                    float total = 0;
                    for (size_t s = 0; s < visible; s++) total += (w[s] = std::exp(w[s] - top));
                    float* m = &mixed[(size_t)t * qd + head * d];
                    std::fill(m, m + d, 0.0f);
                    for (size_t s = 0; s < visible; s++) {
                        const float* vs = &values_[li][s * kd + kv * d];
                        const float a = w[s] / total;
                        for (int j = 0; j < d; j++) m[j] += a * vs[j];
                    }
                }
            });
            l.o.mul(mixed.data(), out.data(), count, pool_);
            for (size_t i = 0; i < n * h; i++) x[i] += out[i];

            for (size_t t = 0; t < n; t++) rms_norm(&x[t * h], l.norm_ff, c.rms_eps, &normed[t * h]);
            l.gate.mul(normed.data(), gate.data(), count, pool_);
            l.up.mul(normed.data(), up.data(), count, pool_);
            for (size_t i = 0; i < n * c.inter; i++) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));  // SiLU
            l.down.mul(up.data(), out.data(), count, pool_);
            for (size_t i = 0; i < n * h; i++) x[i] += out[i];
        }
        seen_.insert(seen_.end(), ids, ids + n);
        return x;
    }
    std::vector<float> logits(const std::vector<float>& x) {
        std::vector<float> n(m_.cfg.hidden), out(m_.cfg.vocab);
        rms_norm(x.data(), m_.norm_out, m_.cfg.rms_eps, n.data());
        (m_.cfg.tied ? m_.embed : m_.head).mul(n.data(), out.data(), 1, pool_);
        return out;
    }

    const Model& m_;
    Pool& pool_;
    std::vector<std::vector<float>> keys_, values_;
    std::vector<int> seen_;
    size_t reused_ = 0;
};

// The bytes of each token id: "BPTK", a count, then a length and the bytes for every token.
static std::vector<std::string> load_vocab(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    uint32_t count = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "BPTK", 4) != 0 || !f.read((char*)&count, 4) || count > (1u << 22))
        die("not a BreakProof vocabulary file: " + path);
    std::vector<std::string> out(count);
    for (auto& token : out) {
        uint16_t size = 0;
        if (!f.read((char*)&size, 2)) die("vocabulary file is truncated");
        token.resize(size);
        if (size && !f.read(&token[0], size)) die("vocabulary file is truncated");
    }
    return out;
}

// Greedy choice, limited by the grammar when there is one.
struct Chooser {
    const std::vector<std::string>* vocab = nullptr;
    const std::vector<int>* eos = nullptr;

    bool is_eos(int id) const { return std::find(eos->begin(), eos->end(), id) != eos->end(); }
    bool allowed(const ToolCallGrammar& state, int id) const {
        if (id >= (int)vocab->size() || (*vocab)[id].empty() || is_eos(id)) return false;
        ToolCallGrammar trial = state;
        return trial.feed((*vocab)[id]);
    }
    // -1 ends the output. `state` is null when the output is not constrained.
    int pick(const float* logits, int n, const ToolCallGrammar* state) const {
        if (state && state->done()) return -1;
        int best = (int)(std::max_element(logits, logits + n) - logits);
        if (!state) return is_eos(best) ? -1 : best;
        if (allowed(*state, best)) return best;
        std::vector<int> order(n);
        for (int i = 0; i < n; i++) order[i] = i;
        auto better = [&](int a, int b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; };
        for (int from = 0, step = 64; from < n; from += step, step *= 4) {
            int to = std::min(n, from + step);
            std::partial_sort(order.begin() + from, order.begin() + to, order.end(), better);
            for (int i = from; i < to; i++)
                if (allowed(*state, order[i])) return order[i];
        }
        return -1;  // no token can continue the call
    }
};

// Guess the next tokens by finding where the latest few appeared before (prompt lookup).
// A tool call mostly copies ids, dates and amounts from the tool results, so this often hits.
static std::vector<int> draft_tokens(const std::vector<int>& history, int most, int least) {
    for (int width = 3; width >= least; width--) {
        if ((int)history.size() <= width) continue;
        for (int at = (int)history.size() - width - 1; at >= 0; at--) {
            if (!std::equal(history.end() - width, history.end(), history.begin() + at)) continue;
            auto from = history.begin() + at + width;
            return std::vector<int>(from, from + std::min<size_t>(most, history.end() - from));
        }
    }
    return {};
}

int main(int argc, char** argv) {
    if (argc < 2)
        die("usage: engine model.bin [--int8 | --int8-acts] [--threads N] [--max N] [--eos ID]... [--logits] "
            "[--speculate N [--draft-match M]] [--vocab FILE --json-tools a,b]");
    bool int8 = false, int_inputs = false, dump = false;
    int threads = std::max(1u, std::thread::hardware_concurrency()), limit = 220;
    std::vector<int> eos;
    std::vector<std::string> tools;
    std::string vocab_path;
    int speculate = 0, draft_match = 2;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto number = [&] {
            if (i + 1 >= argc) die(a + " needs a value");
            return std::atoi(argv[++i]);
        };
        if (a == "--int8") int8 = true;
        else if (a == "--int8-acts") int8 = int_inputs = true;
        else if (a == "--logits") dump = true;
        else if (a == "--threads") threads = std::max(1, number());
        else if (a == "--max") limit = number();
        else if (a == "--eos") eos.push_back(number());
        else if (a == "--speculate") speculate = std::max(0, std::min(64, number()));
        else if (a == "--draft-match") draft_match = std::max(1, std::min(3, number()));
        else if (a == "--vocab" || a == "--json-tools") {
            if (i + 1 >= argc) die(a + " needs a value");
            if (a == "--vocab") vocab_path = argv[++i];
            else {
                std::istringstream names(argv[++i]);
                for (std::string name; std::getline(names, name, ',');)
                    if (!name.empty()) tools.push_back(name);
            }
        }
        else die("unknown option " + a);
    }
    Model model;
    model.load(argv[1], int8, int_inputs);
    Pool pool(threads);
    Session session(model, pool);
    std::vector<std::string> vocab;
    if (!tools.empty()) {
        if (vocab_path.empty()) die("--json-tools needs --vocab");
        vocab = load_vocab(vocab_path);
    }
    const Chooser choose{&vocab, &eos};
    const int width = model.cfg.vocab;
    using clock = std::chrono::steady_clock;
    auto seconds = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<int> ids;
        for (int id; in >> id;) ids.push_back(id);
        if (ids.empty()) continue;
        auto t0 = clock::now();
        std::vector<float> logits = session.prompt(ids);
        auto t1 = clock::now();
        if (dump) {
            for (size_t i = 0; i < logits.size(); i++) std::printf("%s%.7g", i ? " " : "", logits[i]);
        } else {
            ToolCallGrammar grammar(&tools);
            const ToolCallGrammar* state = tools.empty() ? nullptr : &grammar;
            std::vector<int> history = ids, made;
            size_t drafted = 0, accepted = 0, passes = 0;
            int token = choose.pick(logits.data(), width, state);
            while (token >= 0 && (int)made.size() < limit) {
                std::printf("%s%d", made.empty() ? "" : " ", token);
                made.push_back(token);
                history.push_back(token);
                if (state) grammar.feed(vocab[token]);
                if ((int)made.size() == limit || (state && grammar.done())) break;

                // Feed the last token, plus a draft of what may follow it.
                std::vector<int> guess = speculate ? draft_tokens(history, speculate, draft_match) : std::vector<int>();
                if (guess.empty()) {
                    logits = session.next(token);
                    passes++;
                    token = choose.pick(logits.data(), width, state);
                    continue;
                }
                std::vector<int> batch{token};
                batch.insert(batch.end(), guess.begin(), guess.end());
                const size_t before = session.length();
                std::vector<float> rows = session.extend(batch);
                passes++;
                drafted += guess.size();
                size_t used = 0;  // drafted tokens the model agrees with
                token = choose.pick(rows.data(), width, state);
                while (used < guess.size() && token == guess[used]) {
                    std::printf(" %d", token);
                    made.push_back(token);
                    history.push_back(token);
                    if (state) grammar.feed(vocab[token]);
                    used++;
                    accepted++;
                    if ((int)made.size() >= limit) break;
                    token = choose.pick(rows.data() + used * width, width, state);
                }
                session.rewind(before + 1 + used);  // drop what was computed for wrong guesses
                // Everything emitted is cached now; `token` is the next one to feed.
            }
            auto t2 = clock::now();
            std::fprintf(stderr, "prompt %zu tokens (%zu cached) %.2fs, output %zu tokens %.2fs, %zu passes",
                         ids.size(), session.reused(), seconds(t0, t1), made.size(), seconds(t1, t2), passes);
            if (speculate) std::fprintf(stderr, ", %zu of %zu drafted tokens kept", accepted, drafted);
            std::fprintf(stderr, "\n");
        }
        std::printf("\n");
        std::fflush(stdout);
    }
}
