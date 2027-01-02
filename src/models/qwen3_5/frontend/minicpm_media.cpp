#include "models/qwen3_5/frontend/minicpm_media.h"

#include "models/qwen3_5/frontend/pixel_values.h"
#include "models/qwen3_5/frontend/processor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {
namespace {

// Python's round(): halves to even.
int whole(double value) { return static_cast<int>(std::nearbyint(value)); }

// ensure_divide: `length` rounded to a multiple of `divisor`, at least one of them.
int divisible(double length, int divisor) {
    return std::max(whole(length / divisor) * divisor, divisor);
}

// find_best_resize with allow_upscale: the sides, aspect kept, of a tile of scale x scale pixels.
PictureSize tile_size(double width, double height, int scale, int divisor) {
    const double ratio = width / height;
    const int h        = static_cast<int>(scale / std::sqrt(ratio));
    const int w        = static_cast<int>(h * ratio);
    return {divisible(w, divisor), divisible(h, divisor)};
}

// get_sliced_grid: the columns and rows, of at most max_slices slices, nearest the aspect of
// width x height; none where one tile holds the picture.
std::optional<PictureSize> slice_grid(PictureSize size, int scale, int max_slices) {
    const double log_ratio = std::log(static_cast<double>(size.width) / size.height);
    const double ratio =
        static_cast<double>(size.width) * size.height / (static_cast<double>(scale) * scale);
    const int multiple = static_cast<int>(std::min(std::ceil(ratio), double(max_slices)));
    if (multiple <= 1) { return std::nullopt; }
    PictureSize best{1, 1};
    double least = std::numeric_limits<double>::infinity();
    for (const int count : {multiple - 1, multiple, multiple + 1}) {
        if (count == 1 || count > max_slices) { continue; }
        for (int columns = 1; columns <= count; ++columns) {
            if (count % columns != 0) { continue; }
            const int rows = count / columns;
            const double error =
                std::abs(log_ratio - std::log(static_cast<double>(columns) / rows));
            if (error < least) {
                best  = {columns, rows};
                least = error;
            }
        }
    }
    return best;
}

MiniCpmPlan plan_tiles(PictureSize picture, PictureSize planned, const MiniCpmMediaOptions& k,
                       int scale, int max_slices) {
    const int divisor       = k.patch * k.cell;
    const PictureSize whole_picture = tile_size(picture.width, picture.height, scale, divisor);
    MiniCpmPlan plan{whole_picture.height / k.patch, whole_picture.width / k.patch, {}};
    if (const auto grid = slice_grid(planned, scale, max_slices)) {
        const int columns = grid->width, rows = grid->height;
        const PictureSize tile =
            tile_size(static_cast<double>(divisible(picture.width, columns)) / columns,
                      static_cast<double>(divisible(picture.height, rows)) / rows, scale, divisor);
        plan.slices = {rows, columns, tile.height / k.patch, tile.width / k.patch};
    }
    return plan;
}

// One tile's patches from the picture's pixel (left, top) on.
std::uint16_t* write_tile(std::span<const std::uint8_t> rgb, int width, int left, int top, int h,
                          int w, const MiniCpmMediaOptions& k, std::uint16_t* out,
                          const std::function<void()>& checkpoint) {
    const auto& values = half_normalized_values();
    const int values_a_patch = 3 * k.patch * k.patch;
    const int half           = k.cell / 2;
    for (int cell_y = 0; cell_y < h; cell_y += k.cell) {
        if (checkpoint) { checkpoint(); }
        for (int cell_x = 0; cell_x < w; cell_x += k.cell) {
            for (int i = 0; i < k.cell * k.cell; ++i) {
                const int square = i / (half * half), inside = i % (half * half);
                const int y = top + (cell_y + square / half * half + inside / half) * k.patch;
                const int x = left + (cell_x + square % half * half + inside % half) * k.patch;
                for (int channel = 0; channel < 3; ++channel) {
                    for (int row = 0; row < k.patch; ++row) {
                        const std::uint8_t* source =
                            rgb.data() +
                            (static_cast<std::size_t>(y + row) * width + x) * 3 + channel;
                        for (int column = 0; column < k.patch; ++column) {
                            *out++ = values[source[column * 3]];
                        }
                    }
                }
                out = std::fill_n(out, k.patch_features - values_a_patch, std::uint16_t{0});
            }
        }
    }
    return out;
}

} // namespace

MiniCpmPlan minicpm_plan(PictureSize picture, PictureSize planned,
                         const MiniCpmMediaOptions& options, int max_slices,
                         std::uint32_t budget) {
    if (picture.width <= 0 || picture.height <= 0 || planned.width <= 0 || planned.height <= 0 ||
        max_slices <= 0 || budget == 0) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "MiniCPM-o picture plan");
    }
    const std::uint64_t most = std::uint64_t(budget) * options.cell * options.cell;
    for (int slices = max_slices; slices > 0; --slices) {
        const MiniCpmPlan plan = plan_tiles(picture, planned, options, options.scale, slices);
        if (plan.patches() <= most) { return plan; }
    }
    for (int scale = options.scale - options.patch; scale > 0; scale -= options.patch) {
        const MiniCpmPlan plan = plan_tiles(picture, planned, options, scale, 1);
        if (plan.patches() <= most) { return plan; }
    }
    throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                         "the image's aspect ratio leaves no size within its Vision budget");
}

void write_minicpm_patches(std::span<const std::uint8_t> rgb, PictureSize picture,
                           const MiniCpmPlan& plan, const MiniCpmMediaOptions& options,
                           std::span<std::uint16_t> out, const std::function<void()>& checkpoint) {
    const int p = options.patch;
    if (rgb.size() != static_cast<std::size_t>(picture.width) * picture.height * 3 ||
        out.size() != plan.patches() * static_cast<std::size_t>(options.patch_features) ||
        options.patch_features < 3 * p * p || options.cell % 2 != 0) {
        throw std::invalid_argument("MiniCPM-o patches: invalid sizes");
    }
    std::uint16_t* to = out.data();
    {
        const std::vector<std::uint8_t> resized =
            pil_bicubic_resize(rgb, picture.width, picture.height, plan.w * p, plan.h * p);
        to = write_tile(resized, plan.w * p, 0, 0, plan.h, plan.w, options, to, checkpoint);
    }
    const SliceGrid& s = plan.slices;
    if (s.count() == 0) { return; }
    const int width = s.columns * s.w * p, height = s.rows * s.h * p;
    const std::vector<std::uint8_t> resized =
        pil_bicubic_resize(rgb, picture.width, picture.height, width, height);
    for (int row = 0; row < s.rows; ++row) {
        for (int column = 0; column < s.columns; ++column) {
            to = write_tile(resized, width, column * s.w * p, row * s.h * p, s.h, s.w, options, to,
                            checkpoint);
        }
    }
}

} // namespace ninfer::models::qwen3_5::frontend
