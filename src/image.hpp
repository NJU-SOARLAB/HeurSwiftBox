#pragma once
#include "swiftbox.h"
#include <cstdint>
#include <string>
#include <vector>

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    bool read(const std::string &file, std::string &reason);
    bool write(const std::string &file, std::string &reason);
    void draw(const sb_box *out, int n);
};
