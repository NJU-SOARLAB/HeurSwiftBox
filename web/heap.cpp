#include <cstdint>
#include <cstdlib>
#include <new>
// One worker and one Wasm instance per detector. Address-ordered list of
// reusable spans. All addresses and sizes in this file are wasm32 offsets.
extern "C" unsigned char __heap_base;
namespace {
struct alignas(16) Span {
    unsigned bytes;
    Span *next;
};
Span *head;
uintptr_t limit = (uintptr_t)&__heap_base;
Span *address(uintptr_t p) {
    return reinterpret_cast<Span *>(p);
}
uintptr_t offset(Span *p) {
    return reinterpret_cast<uintptr_t>(p);
}
void join(Span *p) {
    Span *n = p->next;
    if (n && offset(p) + p->bytes == offset(n)) {
        p->bytes += n->bytes;
        p->next = n->next;
    }
}
} // namespace
void *operator new(std::size_t bytes) {
    if (bytes > 0x40000000u)
        __builtin_trap();
    // Round the payload and its 16-byte header to a 64-byte span.
    unsigned n = (bytes + sizeof(Span) + 63u) & ~63u;
    Span **pos = &head, *s;
    for (; (s = *pos); pos = &s->next) {
        if (s->bytes < n)
            continue;
        if (s->bytes != n) {
            // Leave the unused prefix linked in address order.
            s->bytes -= n;
            s = ::new (address(offset(s) + s->bytes)) Span{n, nullptr};
        } else
            *pos = s->next;
        return s + 1;
    }
    if (limit > 0x70000000u - n)
        __builtin_trap();
    uintptr_t end = limit + n;
    unsigned need = (end + 65535) >> 16, have = __builtin_wasm_memory_size(0);
    if (need > have && __builtin_wasm_memory_grow(0, need - have) == (size_t)-1)
        __builtin_trap();
    s = ::new (address(limit)) Span{n, nullptr};
    limit = end;
    return s + 1;
}
void operator delete(void *p) noexcept {
    if (!p)
        return;
    auto *s = address(reinterpret_cast<uintptr_t>(p) - sizeof(Span));
    Span **pos = &head, *prev = nullptr;
    while (*pos && offset(*pos) < offset(s)) {
        prev = *pos;
        pos = &prev->next;
    }
    s->next = *pos;
    *pos = s;
    join(s);
    if (prev)
        join(prev);
}
void operator delete(void *p, std::size_t) noexcept {
    ::operator delete(p);
}
_LIBCPP_BEGIN_NAMESPACE_STD
void __libcpp_verbose_abort(const char *, ...) {
    __builtin_trap();
}
_LIBCPP_END_NAMESPACE_STD
void *operator new[](std::size_t n) {
    return ::operator new(n);
}
void operator delete[](void *p) noexcept {
    ::operator delete(p);
}
void operator delete[](void *p, std::size_t) noexcept {
    ::operator delete(p);
}
