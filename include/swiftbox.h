#ifndef SWIFTBOX_H
#define SWIFTBOX_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#define SB_API __attribute__((visibility("default")))
#else
#define SB_API
#endif

typedef struct sb_detector sb_detector;
typedef struct {
    float x0, y0, x1, y1; /* Half-open coordinates in the original image */
    float score;          /* Ranking score in [0, 1] */
    int label;            /* Zero-based category in the loaded label set */
} sb_box;
typedef struct {
    int size;        /* Descriptor grid span in 1/4-cell units */
    int candidates;  /* Number of regions to describe */
    int density;     /* 0 coarse, 1 standard, 2 dense */
    float threshold; /* Score threshold, inclusive */
    float nms;       /* Suppress same-class overlaps above this IoU */
    int passes;      /* 1 to SB_MAX_PASSES views with shared parameters */
} sb_options;
enum sb_format { SB_BGR = 0, SB_RGB = 1, SB_BGRA = 2, SB_RGBA = 3 };
enum sb_preset { SB_FAST = 0, SB_BALANCED = 1, SB_DETAIL = 2, SB_QUALITY = 3 };
enum { SB_MAX_PASSES = 18 };

/* Pixel dimensions at this grid setting. Both axes use at least 320 pixels.
   size controls feature spacing. Returns 0 on success and -1 on invalid input. */
SB_API int sb_resolution(int width, int height, int size, int *sample_width, int *sample_height);

/* Return the actual pixel raster of a pass from the most recent detection.
   The first pass is 0. A negative return means that pass is unavailable. */
SB_API int sb_last_resolution(const sb_detector *detector, int pass, int *width, int *height);

/* Copies the parameters. NULL signals a damaged/unsupported file or no memory.
   A handle owns reusable scratch memory. Use separate handles for parallel calls. */
SB_API sb_detector *sb_create(const void *model, size_t bytes);
SB_API void sb_destroy(sb_detector *detector);
/* Name of the selected CPU implementation; string belongs to the library. */
SB_API const char *sb_backend(const sb_detector *detector);
SB_API const char *sb_label(int category);
SB_API sb_options sb_defaults(int preset);
/* Returns settings appropriate for the loaded model. */
SB_API sb_options sb_settings(const sb_detector *detector, int preset);
/* Returns the count written, or -1 for invalid input and -2 for allocation failure.
   stride is in bytes, and the image must remain valid throughout this call. */
SB_API int sb_detect(sb_detector *detector, const unsigned char *image, int width, int height,
                     int stride, int format, const sb_options *options, sb_box *out, int capacity);
#ifdef __cplusplus
}
#endif
#endif
