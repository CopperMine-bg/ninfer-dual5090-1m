#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// The token run of one picture tile: rows x columns prompt positions from token `begin` on, right
// after the token that opens the tile. A slice belongs to the last tile before it that is none.
struct CanvasTile {
    std::size_t begin = 0;
    int rows          = 0;
    int columns       = 0;
    bool slice        = false;
};

// The tokens around the tiles, and the line break alone.
struct CanvasTokens {
    int image_begin = -1, image_end = -1;
    int slice_begin = -1, slice_end = -1;
    int newline = -1;
};

// MiniCPM-o 5.5's canvas positions (the release's mrope_canvas.py) of `ids`, whose tiles `tiles`
// lists in order: axis-major [3, ids.size()] in temporal, height, width order.
//
// A text token takes the next position on every axis. A picture is a canvas: all its tokens share
// one temporal position, its slices lie side by side as the picture does, and its thumbnail is
// spread over them, or takes a position a token where there are no slices. The opening token sits
// before the canvas' first corner, the closing one past its last, a slice's two tokens at the
// slice's own corners, and the line break after a row of slices past the row's end. The text goes
// on after the longer side. Pictures with nothing but line breaks between them are the frames of
// one video, and the next frame then starts one position later.
//
// `next` holds the first position to use and receives the one after the last.
[[nodiscard]] std::vector<std::int32_t> canvas_positions(std::span<const int> ids,
                                                         std::span<const CanvasTile> tiles,
                                                         const CanvasTokens& tokens,
                                                         std::int32_t& next);

} // namespace ninfer::models::qwen3_5::frontend
