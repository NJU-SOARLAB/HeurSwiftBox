// SwiftMask. The input is full, tightly packed RGBA. All offsets are in pixels.
// (left, top, width, height) must describe a positive in-bounds rectangle.
// Caller-provided seeds and scratch are disjoint from one another and the input.
typedef float F;
typedef unsigned char U;

static F clip(F x) {
    return x < -1 ? -1 : x > 1 ? 1 : x;
}

// Five differently shifted grids avoid locking all decisions to one quantizer.
// There are 33 bins per color channel and two counts in each bin.
static int bucket(U *pixels, int offset) {
    int result = 0;
    for (int i = 3; i--;)
        result = result * 33 + (pixels[i] + offset) / 8;
    return result * 2;
}

void m(U *pixels, int cols, int rows, int left, int top, int width, int height, U label,
       signed char *seeds, F *prior) {
    int count = width * height, i, j, l, inside, iteration = 5;
    F *state = prior + count, *hist = state + count;
    pixels += 4 * (top * cols + left);
    for (i = 0; i < count; i++) {
        F u = (i % width * 2 + 1.f) / width - 1, v = (i / width * 2 + 1.f) / height - 1;
        // One byte per VOC category, followed by the generic hand-drawn box.
        prior[i] = ">LHPZ\\XNPPXJLPNNPVV\\O"[label < 20 ? label : 20] / 64.f - u * u - v * v;
        state[i] = clip(3 * prior[i]);
    }
    while (iteration--) {
        for (i = 71874; i--;)
            hist[i] = 0;
        int shift = iteration * 5 % 8;
        F front = 1, back = 1;
        // The outer ring extends by 20% of the prompt on each side. Pixels
        // outside the rectangle supply background samples only. A painted
        // pixel supplies a stronger foreground (+1) or background (-1) vote.
        for (l = top < height / 5 ? -top : -height / 5; l < height + height / 5 && l + top < rows; l++)
            for (j = left < width / 5 ? -left : -width / 5; j < width + width / 5 && j + left < cols;
                 j++) {
                F *bin = hist + bucket(pixels + 4 * (l * cols + j), shift);
                i = l * width + j;
                inside = j >= 0 && j < width && l >= 0 && l < height;
                F vote = inside ? seeds[i] ? seeds[i] : state[i] : -1,
                  weight = inside && seeds[i] ? 16 : 1;
                front += weight * (1 + vote);
                back += weight * (1 - vote);
                *bin += weight * (1 + vote);
                bin[1] += weight * (1 - vote);
            }
        // Temper the foreground/background imbalance without letting small
        // changes in the number of border pixels dominate the next pass.
        // Full-frame prompts have no outside ring. Reduce their foreground weight.
        front = (count == cols * rows ? .3f : .72f) * __builtin_sqrtf(__builtin_sqrtf(back / front));
        for (i = 0; i < count; i++) {
            F *bin = hist + bucket(pixels + 4 * (i / width * cols + i % width), shift);
            back = *bin * front;
            state[i] =
                seeds[i]
                    ? 8 * seeds[i]
                    : clip((back - bin[1]) / (back + bin[1] + 1) + .6f * prior[i] - .1f * state[i]);
        }
        // Forward and reverse smoothing in each direction. Do not connect
        // the last pixel of one row to the first pixel of the next row.
        for (inside = 2; inside--;) {
            j = inside ? 1 : width;
            for (i = j; i < count; i++)
                if (!inside || i % width)
                    state[i] += .66f * (state[i - j] - state[i]);
            for (i = count - j; i--;)
                if (!inside || (i + 1) % width)
                    state[i] += .66f * (state[i + j] - state[i]);
        }
        for (i = 0; i < count; i++)
            state[i] = clip(state[i] * 3 - .1f);
    }
    // Preserve explicit strokes even if a small painted feature is isolated.
    for (i = 0; i < count; i++)
        seeds[i] = seeds[i] ? seeds[i] > 0 : state[i] > 0;
}
