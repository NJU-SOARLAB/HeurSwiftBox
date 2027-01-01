#ifndef SWIFTMASK_H
#define SWIFTMASK_H
#ifdef __cplusplus
extern "C" {
#endif

/* All allocations are caller owned, writable and disjoint. The input is packed RGBA.
   The positive crop [left,left+width) x [top,top+height) must fit inside the image.
   Keep cols*rows <= 16777216. Use VOC labels 0..19, or 20 for any other rectangle.
   seeds: width*height signed bytes in crop order. Set +1 for foreground, -1 for
   background, 0 for unknown. On return each byte is 1 for foreground or 0 otherwise.
   scratch: at least 2*width*height + 71874 floats. No initialization is needed. */
void m(unsigned char *rgba, int cols, int rows, int left, int top, int width, int height,
       unsigned char label, signed char *seeds, float *scratch);

#ifdef __cplusplus
}
#endif
#endif
