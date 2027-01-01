#pragma once
#include <memory>
#include <algorithm>
#include <vector>
// Small Wasm modules benefit from keeping repeated math, parsing and
// buffering routines out of line. Native optimizers keep their own policy.
#if defined(__wasm__)
#define SB_WASM_NOINLINE __attribute__((noinline))
#else
#define SB_WASM_NOINLINE
#endif

namespace sb {
#if defined(__wasm__)
// A restricted buffer for reusable POD arrays. Only tail erase and append
// are needed. Standard new[] supplies object lifetime and alignment.
template <class T> class Buffer {
    T *p = nullptr;
    size_t n = 0, room = 0;

  public:
    Buffer() = default;
    explicit Buffer(size_t num) { resize(num); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { delete[] p; }
    SB_WASM_NOINLINE void reserve(size_t len) {
        if (len <= room)
            return;
        if (len > (1u << 29) / sizeof(T))
            __builtin_trap();
        auto a = new T[len];
        if (n)
            std::copy_n(p, n, a);
        delete[] p;
        p = a;
        room = len;
    }
    SB_WASM_NOINLINE void resize(size_t len) {
        reserve(len);
        if (len > n)
            std::fill_n(p + n, len - n, T{});
        n = len;
    }
    T *data() { return p; }
    const T *data() const { return p; }
    size_t size() const { return n; }
    bool empty() const { return !n; }
    void clear() { n = 0; }
    T *begin() { return p; }
    T *end() { return n ? p + n : p; }
    const T *begin() const { return p; }
    const T *end() const { return n ? p + n : p; }
    const T &operator[](size_t i) const { return p[i]; }
    T &operator[](size_t i) { return p[i]; }
    T &back() { return p[n - 1]; }
    SB_WASM_NOINLINE void push_back(T v) {
        if (n == room)
            reserve(n ? 2 * n : 8);
        p[n++] = v;
    }
    template <class... Args> void emplace_back(Args... args) { push_back(T{args...}); }
    void erase(T *first, T *) { n = first - p; }
    void assign(size_t len, T v) {
        reserve(len);
        n = len;
        std::fill_n(p, n, v);
    }
    void assign(const T *a, const T *b) {
        size_t s = b - a;
        reserve(s);
        n = s;
        std::copy_n(a, s, p);
    }
};
#else
template <class T> using Buffer = std::vector<T>;
#endif
} // namespace sb
