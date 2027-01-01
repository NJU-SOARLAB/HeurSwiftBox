#pragma once
#include <algorithm>
namespace sb {
// Keep only the leading k, then drain the worst-first heap into ranked order.
// k==n is a sort. Small Wasm binaries can share this code across all ranks.
#if defined(__wasm__)
template <class It, class Less>
__attribute__((noinline)) inline void top(It begin, It middle, It end, Less less) {
    int k = int(middle - begin);
    if (k < 1)
        return;
    auto sift = [&](int i, int n) {
        while (2 * i + 1 < n) {
            int j = 2 * i + 1;
            if (j + 1 < n && less(begin[j], begin[j + 1]))
                j++;
            if (!less(begin[i], begin[j]))
                break;
            std::swap(begin[i], begin[j]);
            i = j;
        }
    };
    for (int i = k / 2; i--;)
        sift(i, k);
    while (middle != end) {
        if (less(*middle, *begin)) {
            std::swap(*middle, *begin);
            sift(0, k);
        }
        ++middle;
    }
    while (--k) {
        std::swap(begin[0], begin[k]);
        sift(0, k);
    }
}
template <class It, class Less> inline void order(It a, It b, Less less) {
    top(a, b, b, less);
}
template <class It, class Less> inline void trim(It a, It b, It end, Less less) {
    top(a, b, end, less);
}
#else
template <class It, class Less> inline void top(It a, It b, It end, Less less) {
    std::partial_sort(a, b, end, less);
}
template <class It, class Less> inline void order(It a, It b, Less less) {
    std::sort(a, b, less);
}
template <class It, class Less> inline void trim(It a, It b, It end, Less less) {
    std::nth_element(a, b, end, less);
}
#endif
template <class It> inline void order(It a, It b) {
    order(a, b, [](auto u, auto v) { return u < v; });
}
} // namespace sb
