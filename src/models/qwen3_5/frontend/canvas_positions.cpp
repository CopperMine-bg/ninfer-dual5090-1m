#include "models/qwen3_5/frontend/canvas_positions.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::qwen3_5::frontend {
namespace {

// torch.linspace(0, last, steps).round() in FP32: the first half counted from the start, the rest
// back from the end, halves to even.
std::vector<std::int32_t> spread(int steps, int last) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(steps), 0);
    if (steps < 2) { return out; }
    const float end  = static_cast<float>(last);
    const float step = end / static_cast<float>(steps - 1);
    for (int i = 0; i < steps; ++i) {
        const float value = i < steps / 2 ? step * static_cast<float>(i)
                                          : end - step * static_cast<float>(steps - i - 1);
        out[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(std::nearbyint(value));
    }
    return out;
}

} // namespace

std::vector<std::int32_t> canvas_positions(std::span<const int> ids,
                                           std::span<const CanvasTile> tiles,
                                           const CanvasTokens& tokens, std::int32_t& next) {
    const std::size_t length = ids.size();
    std::vector<std::int32_t> out(3 * length, 0);
    const auto set = [&](std::size_t token, std::int32_t h, std::int32_t w) {
        out[length + token]     = h;
        out[2 * length + token] = w;
    };
    const auto text = [&](std::size_t begin, std::size_t end) {
        for (std::size_t token = begin; token < end; ++token, ++next) {
            out[token] = next;
            set(token, next, next);
        }
    };
    const auto tile_end = [](const CanvasTile& tile) {
        return tile.begin + static_cast<std::size_t>(tile.rows) * tile.columns;
    };
    std::size_t cursor = 0;
    for (const CanvasTile& tile : tiles) {
        if (tile.rows <= 0 || tile.columns <= 0 || tile.begin <= cursor ||
            tile_end(tile) >= length ||
            ids[tile.begin - 1] != (tile.slice ? tokens.slice_begin : tokens.image_begin) ||
            ids[tile_end(tile)] != (tile.slice ? tokens.slice_end : tokens.image_end)) {
            throw std::logic_error("canvas positions: a tile lies outside its opening and closing "
                                   "tokens");
        }
        cursor = tile_end(tile);
    }
    if (!tiles.empty() && tiles.front().slice) {
        throw std::logic_error("canvas positions: a slice comes before its picture");
    }

    cursor = 0;
    for (std::size_t first = 0; first < tiles.size();) {
        const CanvasTile& picture = tiles[first];
        std::size_t last          = first + 1;
        while (last < tiles.size() && tiles[last].slice) { ++last; }
        const std::span<const CanvasTile> slices = tiles.subspan(first + 1, last - first - 1);
        const std::size_t open                   = picture.begin - 1;
        const bool next_frame =
            first != 0 && open > cursor &&
            std::all_of(ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                        ids.begin() + static_cast<std::ptrdiff_t>(open),
                        [&](int id) { return id == tokens.newline; });
        text(cursor, open);
        if (next_frame) { ++next; }

        // Slices of one row touch: only the two tokens between them lie apart.
        std::size_t columns = slices.size();
        for (std::size_t k = 0; k + 1 < slices.size(); ++k) {
            if (slices[k + 1].begin - tile_end(slices[k]) > 2) {
                columns = k + 1;
                break;
            }
        }
        if (!slices.empty() && slices.size() % columns != 0) {
            throw std::logic_error("canvas positions: a picture's rows of slices differ in length");
        }
        const int slice_rows = slices.empty() ? 0 : slices.front().rows;
        const int slice_cols = slices.empty() ? 0 : slices.front().columns;
        const int canvas_h =
            slices.empty() ? picture.rows : static_cast<int>(slices.size() / columns) * slice_rows;
        const int canvas_w =
            slices.empty() ? picture.columns : static_cast<int>(columns) * slice_cols;

        const std::int32_t base = next;
        cursor                  = tile_end(tiles[last - 1]) + 1;
        std::fill(out.begin() + static_cast<std::ptrdiff_t>(open),
                  out.begin() + static_cast<std::ptrdiff_t>(cursor), base);
        set(open, std::max(base - 1, 0), std::max(base - 1, 0));
        const std::vector<std::int32_t> h = spread(picture.rows, canvas_h - 1);
        const std::vector<std::int32_t> w = spread(picture.columns, canvas_w - 1);
        std::size_t token                 = picture.begin;
        for (const std::int32_t y : h) {
            for (const std::int32_t x : w) { set(token++, base + y, base + x); }
        }
        set(token, base + canvas_h, base + canvas_w);
        for (std::size_t k = 0; k < slices.size(); ++k) {
            const CanvasTile& slice = slices[k];
            const std::int32_t top  = base + static_cast<std::int32_t>(k / columns) * slice_rows;
            const std::int32_t left = base + static_cast<std::int32_t>(k % columns) * slice_cols;
            // The line break after the row before.
            for (token = k == 0 ? slice.begin : tile_end(slices[k - 1]) + 1;
                 token + 1 < slice.begin; ++token) {
                set(token, top - 1, base + canvas_w);
            }
            set(slice.begin - 1, top, left);
            token = slice.begin;
            for (int y = 0; y < slice.rows; ++y) {
                for (int x = 0; x < slice.columns; ++x) { set(token++, top + y, left + x); }
            }
            set(token, top + slice.rows - 1, left + slice.columns - 1);
        }
        next  = base + std::max(canvas_h, canvas_w) + 1;
        first = last;
    }
    text(cursor, length);
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
