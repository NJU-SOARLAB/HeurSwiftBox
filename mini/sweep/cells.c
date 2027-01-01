typedef float F;
F A(F x) {
    return x < 0 ? -x : x;
}
void cells(unsigned char *i, F *z) {
    int j = 184320, p, q, u, v, m;
    while (j--) {
        unsigned char *a = i + 4 * j + 1;
        p = j % 576;
        u = p < 3 || p >= 573 ? 0 : a[12] - a[-12];
        v = j < 1728 || j >= 182592 ? 0 : a[6912] - a[-6912];
        p = A(u);
        q = A(v);
        m = p < q ? p : q;
        F *x = z + (j / 5760 * 32 + j % 576 / 18) * 10;
        *x += p - m;
        x[1] += q - m;
        x[2] += m;
        x[3] += u * v < 0 ? -m : m;
        x[4] += u;
        x[5] += v;
        x[6] += a[-1] - *a;
        x[7] += a[1] - *a;
        x[8] += *a - 128;
        x[9] += p + q;
    }
    for (j = 0; j < 10240; j++) {
        p = j % 10;
        z[j] /= p < 6 || p == 9 ? 5760 + z[j - p + 9] : 23760;
    }
}
