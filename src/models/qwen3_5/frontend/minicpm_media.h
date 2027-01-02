#pragma once

#include "ninfer/request.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace ninfer::models::qwen3_5::frontend {

// MiniCPM-o 5.5's pictures (the release's MiniCPMVImageProcessor, preprocessor_config.json):
// patches of `patch` pixels, `cell` x `cell` of them a prompt position (two 2 x 2 merges). A
// picture becomes a thumbnail of about scale x scale pixels, aspect kept, and, where it is larger
// than that, a grid of at most max_slices slices of about the same size, each side a whole number
// of cells; PIL bicubic, values (x / 255 - 0.5) / 0.5. A low-detail picture and a video frame keep
// the thumbnail alone. Where the tiles would take more than max_tokens prompt positions, the
// picture takes fewer slices, then a smaller thumbnail.
//
// A video gives one frame a second, at most `frames` (then spread over the clip).
struct MiniCpmMediaOptions {
    int patch                  = 14;
    int cell                   = 4;
    int scale                  = 448;
    int max_slices             = 9;
    std::uint32_t max_tokens   = 1024; // an image's positions, thumbnail and slices
    std::uint32_t frame_tokens = 128;  // a video frame's
    int frames                 = 64;
    bool image_ids             = true;
    // The values of a patch row: 3 x patch x patch, then zeros (the tower's padded projection).
    int patch_features = 640;
};

// Slices after a thumbnail: rows x columns tiles of h x w patches.
struct SliceGrid {
    int rows = 0, columns = 0;
    int h = 0, w = 0;

    [[nodiscard]] int count() const noexcept { return rows * columns; }
};

// A picture's tiles: the thumbnail's patches and its slices.
struct MiniCpmPlan {
    int h = 0, w = 0;
    SliceGrid slices;

    [[nodiscard]] std::uint64_t patches() const noexcept {
        return std::uint64_t(h) * w + std::uint64_t(slices.count()) * slices.h * slices.w;
    }
};

// The plan of a picture of width x height pixels within max_slices slices and `budget` positions.
// `planned` is the size its slices are chosen for where that is not its own (--vision-min-merged).
struct PictureSize {
    int width = 0, height = 0;
};
[[nodiscard]] MiniCpmPlan minicpm_plan(PictureSize picture, PictureSize planned,
                                       const MiniCpmMediaOptions& options, int max_slices,
                                       std::uint32_t budget);

// The patches of RGB bytes [height][width][3] under `plan`, the thumbnail's and then each slice's:
// cell by cell, a cell's patches as 2 x 2 squares of 2 x 2, a patch's channel, row and column
// values and zeros up to patch_features. `checkpoint` runs between rows of cells.
void write_minicpm_patches(std::span<const std::uint8_t> rgb, PictureSize picture,
                           const MiniCpmPlan& plan, const MiniCpmMediaOptions& options,
                           std::span<std::uint16_t> out, const std::function<void()>& checkpoint);

} // namespace ninfer::models::qwen3_5::frontend
