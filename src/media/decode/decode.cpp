#include "media/decode/decode.h"
#include "media/decode/png_decode.h"
#include "media/decode/stream_decoder.h"

extern "C" {
#include <libavutil/display.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::media::decode {
namespace {

// The orientation (1 to 8) of the TIFF block an Exif payload holds, 1 without one.
int tiff_orientation(std::span<const std::uint8_t> tiff) {
    if (tiff.size() < 8) { return 1; }
    const bool little = tiff[0] == 'I' && tiff[1] == 'I';
    const bool big    = tiff[0] == 'M' && tiff[1] == 'M';
    if (!little && !big) { return 1; }
    const auto u16 = [&](std::size_t offset) -> std::uint16_t {
        if (offset + 2 > tiff.size()) { return 0; }
        return little ? static_cast<std::uint16_t>(tiff[offset] | tiff[offset + 1] << 8U)
                      : static_cast<std::uint16_t>(tiff[offset] << 8U | tiff[offset + 1]);
    };
    const auto u32 = [&](std::size_t offset) -> std::uint32_t {
        return little ? static_cast<std::uint32_t>(u16(offset)) |
                            static_cast<std::uint32_t>(u16(offset + 2)) << 16U
                      : static_cast<std::uint32_t>(u16(offset)) << 16U |
                            static_cast<std::uint32_t>(u16(offset + 2));
    };
    if (u16(2) != 42) { return 1; }
    const std::size_t ifd = u32(4);
    if (ifd + 2 > tiff.size()) { return 1; }
    const std::uint16_t count = u16(ifd);
    for (std::uint16_t i = 0; i < count; ++i) {
        const std::size_t entry = ifd + 2 + static_cast<std::size_t>(i) * 12;
        if (entry + 12 > tiff.size()) { return 1; }
        if (u16(entry) == 0x0112 && u16(entry + 2) == 3 && u32(entry + 4) == 1) {
            const int orientation = u16(entry + 8);
            return orientation >= 1 && orientation <= 8 ? orientation : 1;
        }
    }
    return 1;
}

constexpr std::string_view kExifHeader{"Exif\0\0", 6};

bool starts_with(std::span<const std::uint8_t> bytes, std::string_view text) {
    return bytes.size() >= text.size() && std::memcmp(bytes.data(), text.data(), text.size()) == 0;
}

// The APP1 segment before the first scan, within the file's first MiB.
int jpeg_orientation(std::span<const std::uint8_t> bytes) {
    constexpr std::size_t limit = 1ULL << 20;
    bytes                       = bytes.first(std::min(limit, bytes.size()));
    std::size_t marker          = 2;
    while (marker + 4 <= bytes.size()) {
        if (bytes[marker] != 0xff) { break; }
        const std::uint8_t kind = bytes[marker + 1];
        if (kind == 0xda || kind == 0xd9) { break; }
        const std::size_t length = static_cast<std::size_t>(bytes[marker + 2]) << 8U |
                                   static_cast<std::size_t>(bytes[marker + 3]);
        if (length < 2 || marker + 2 + length > bytes.size()) { break; }
        const auto payload = bytes.subspan(marker + 4, length - 2);
        if (kind == 0xe1 && starts_with(payload, kExifHeader)) {
            return tiff_orientation(payload.subspan(kExifHeader.size()));
        }
        marker += 2 + length;
    }
    return 1;
}

// The eXIf chunk, which may follow the image data.
int png_orientation(std::span<const std::uint8_t> bytes) {
    std::size_t chunk = 8;
    while (chunk + 12 <= bytes.size()) {
        const std::size_t length = static_cast<std::size_t>(bytes[chunk]) << 24U |
                                   static_cast<std::size_t>(bytes[chunk + 1]) << 16U |
                                   static_cast<std::size_t>(bytes[chunk + 2]) << 8U |
                                   static_cast<std::size_t>(bytes[chunk + 3]);
        if (length > bytes.size() - chunk - 12) { break; }
        const auto kind = bytes.subspan(chunk + 4, 4);
        if (starts_with(kind, "IEND")) { break; }
        if (starts_with(kind, "eXIf")) {
            return tiff_orientation(bytes.subspan(chunk + 8, length));
        }
        chunk += 12 + length;
    }
    return 1;
}

// The EXIF chunk of an extended WebP file, whose payload some writers start as a JPEG's.
int webp_orientation(std::span<const std::uint8_t> bytes) {
    std::size_t chunk = 12;
    while (chunk + 8 <= bytes.size()) {
        const std::size_t length = static_cast<std::size_t>(bytes[chunk + 4]) |
                                   static_cast<std::size_t>(bytes[chunk + 5]) << 8U |
                                   static_cast<std::size_t>(bytes[chunk + 6]) << 16U |
                                   static_cast<std::size_t>(bytes[chunk + 7]) << 24U;
        if (length > bytes.size() - chunk - 8) { break; }
        if (starts_with(bytes.subspan(chunk, 4), "EXIF")) {
            const auto payload = bytes.subspan(chunk + 8, length);
            return tiff_orientation(
                starts_with(payload, kExifHeader) ? payload.subspan(kExifHeader.size()) : payload);
        }
        chunk += 8 + length + (length & 1U);
    }
    return 1;
}

// The Exif orientation of a JPEG, PNG or WebP file, 1 without one.
int exif_orientation(std::span<const std::uint8_t> bytes) {
    if (starts_with(bytes, "\xff\xd8")) { return jpeg_orientation(bytes); }
    if (starts_with(bytes, "\x89PNG\r\n\x1a\n")) { return png_orientation(bytes); }
    if (starts_with(bytes, "RIFF") && bytes.size() >= 12 && starts_with(bytes.subspan(8), "WEBP")) {
        return webp_orientation(bytes);
    }
    return 1;
}

// The image as its Exif orientation displays it.
Image oriented(Image image, int orientation) {
    if (orientation == 1) { return image; }
    const int width  = image.width;
    const int height = image.height;
    Image rotated;
    const bool swap = orientation >= 5;
    rotated.width   = swap ? height : width;
    rotated.height  = swap ? width : height;
    rotated.rgb.resize(image.rgb.size());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int rx = 0;
            int ry = 0;
            if (orientation == 2) {
                rx = width - 1 - x;
                ry = y;
            } else if (orientation == 3) {
                rx = width - 1 - x;
                ry = height - 1 - y;
            } else if (orientation == 4) {
                rx = x;
                ry = height - 1 - y;
            } else if (orientation == 5) {
                rx = y;
                ry = x;
            } else if (orientation == 6) {
                rx = height - 1 - y;
                ry = x;
            } else if (orientation == 7) {
                rx = height - 1 - y;
                ry = width - 1 - x;
            } else { // orientation 8
                rx = y;
                ry = width - 1 - x;
            }
            const std::size_t src       = (static_cast<std::size_t>(y) * width + x) * 3;
            const std::size_t dst_index = (static_cast<std::size_t>(ry) * rotated.width + rx) * 3;
            std::copy_n(image.rgb.data() + src, 3, rotated.rgb.data() + dst_index);
        }
    }
    return rotated;
}

struct FrameDeleter {
    void operator()(AVFrame* frame) const noexcept { av_frame_free(&frame); }
};

using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;

FramePtr allocate_frame(int width, int height, int format) {
    FramePtr frame(av_frame_alloc());
    if (frame == nullptr) { throw std::bad_alloc(); }
    frame->width  = width;
    frame->height = height;
    frame->format = format;
    const int rc  = av_frame_get_buffer(frame.get(), 0);
    if (rc == AVERROR(ENOMEM)) { throw std::bad_alloc(); }
    if (rc < 0) {
        throw std::runtime_error("failed to allocate media conversion buffer: " + av_error(rc));
    }
    return frame;
}

// A planar frame of width x height, which a whole number of chroma samples covers, from one of an
// odd size: the last column and row of its luma and alpha repeat. swscale stretches the chroma
// planes over the size it is given, and over an odd one every color lands beside its place.
FramePtr whole_chroma(const AVFrame* frame, const AVPixFmtDescriptor& descriptor, int width,
                      int height) {
    FramePtr whole = allocate_frame(width, height, frame->format);
    for (int plane = 0; plane < 4 && frame->data[plane] != nullptr; ++plane) {
        const bool chroma = plane == 1 || plane == 2;
        const int bytes   = av_image_get_linesize(static_cast<AVPixelFormat>(frame->format),
                                                  chroma ? width : frame->width, plane);
        const int padded =
            av_image_get_linesize(static_cast<AVPixelFormat>(frame->format), width, plane);
        if (bytes <= 0 || padded < bytes) {
            throw std::runtime_error("failed to measure a media frame's rows");
        }
        const int rows = chroma ? height >> descriptor.log2_chroma_h : height;
        const int last = chroma ? rows - 1 : frame->height - 1;
        const int step = descriptor.comp[plane].step;
        for (int y = 0; y < rows; ++y) {
            std::uint8_t* row =
                whole->data[plane] + static_cast<std::ptrdiff_t>(y) * whole->linesize[plane];
            std::memcpy(row,
                        frame->data[plane] + static_cast<std::ptrdiff_t>(std::min(y, last)) *
                                                 frame->linesize[plane],
                        static_cast<std::size_t>(bytes));
            for (int x = bytes; x < padded; x += step) {
                std::memcpy(row + x, row + x - step, static_cast<std::size_t>(step));
            }
        }
    }
    return whole;
}

// swscale's conversion of whole frames to RGB, kept between the frames of one video. Chroma planes
// are interpolated, as libjpeg and libwebp do for Pillow; without SWS_ACCURATE_RND swscale takes a
// shortcut that repeats their samples. The frame's own matrix and range apply: HD video has
// BT.709's, and the default is BT.601's.
class RgbConverter {
public:
    RgbConverter() = default;
    ~RgbConverter() { sws_freeContext(context_); }

    RgbConverter(const RgbConverter&)            = delete;
    RgbConverter& operator=(const RgbConverter&) = delete;

    // The frame as `destination` (RGB24 or RGBA), at least as large as the frame.
    FramePtr convert(const AVFrame* frame, AVPixelFormat destination) {
        const AVPixFmtDescriptor* descriptor =
            av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        if (descriptor == nullptr) { throw_invalid_media("media has an unknown pixel format"); }
        int width  = frame->width;
        int height = frame->height;
        FramePtr padded;
        if ((descriptor->flags & AV_PIX_FMT_FLAG_PLANAR) != 0) {
            const int columns = (1 << descriptor->log2_chroma_w) - 1;
            const int rows    = (1 << descriptor->log2_chroma_h) - 1;
            width             = (width + columns) & ~columns;
            height            = (height + rows) & ~rows;
            if (width != frame->width || height != frame->height) {
                padded = whole_chroma(frame, *descriptor, width, height);
            }
        }
        prepare({width, height, frame->format, destination, frame->colorspace, frame->color_range});
        FramePtr rgb = allocate_frame(width, height, destination);
        const int rc = sws_scale_frame(context_, rgb.get(), padded ? padded.get() : frame);
        if (rc == AVERROR(ENOMEM)) { throw std::bad_alloc(); }
        if (rc < 0) {
            throw std::runtime_error("failed to convert media frame to RGB: " + av_error(rc));
        }
        // swscale copies 8-bit gray as it is, black at 16 and white at 235 in most video.
        if (frame->format == AV_PIX_FMT_GRAY8 && frame->color_range == AVCOL_RANGE_MPEG) {
            for (int y = 0; y < height; ++y) {
                std::uint8_t* row = rgb->data[0] + static_cast<std::ptrdiff_t>(y) * rgb->linesize[0];
                std::transform(row, row + std::ptrdiff_t{3} * width, row, [](int value) {
                    return static_cast<std::uint8_t>(
                        std::clamp(((value - 16) * 255 + 109) / 219, 0, 255));
                });
            }
        }
        return rgb;
    }

private:
    struct Conversion {
        int width = 0, height = 0, source = 0, destination = 0, colorspace = 0, range = 0;
        bool operator==(const Conversion&) const = default;
    };

    void prepare(const Conversion& next) {
        if (context_ != nullptr && next == conversion_) { return; }
        sws_freeContext(context_);
        context_ = sws_alloc_context();
        if (context_ == nullptr) { throw std::bad_alloc(); }
        const auto set = [&](const char* name, std::int64_t value) {
            if (av_opt_set_int(context_, name, value, 0) < 0) {
                throw std::runtime_error(std::string("swscale has no option ") + name);
            }
        };
        set("srcw", next.width);
        set("srch", next.height);
        set("dstw", next.width);
        set("dsth", next.height);
        set("sws_flags",
            SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP);
        set("threads", 4);
        if (av_opt_set_pixel_fmt(context_, "src_format", static_cast<AVPixelFormat>(next.source),
                                 0) < 0 ||
            av_opt_set_pixel_fmt(context_, "dst_format",
                                 static_cast<AVPixelFormat>(next.destination), 0) < 0 ||
            sws_init_context(context_, nullptr, nullptr) < 0) {
            throw std::runtime_error("failed to create media color converter");
        }
        int* source_table      = nullptr;
        int* destination_table = nullptr;
        int source_range = 0, destination_range = 0, brightness = 0, contrast = 0, saturation = 0;
        if (sws_getColorspaceDetails(context_, &source_table, &source_range, &destination_table,
                                     &destination_range, &brightness, &contrast,
                                     &saturation) >= 0) {
            // swscale takes a gray source for full range, which a video's luma plane need not be.
            if (next.range == AVCOL_RANGE_JPEG) { source_range = 1; }
            if (next.range == AVCOL_RANGE_MPEG) { source_range = 0; }
            (void)sws_setColorspaceDetails(context_, sws_getCoefficients(next.colorspace),
                                           source_range, destination_table, destination_range,
                                           brightness, contrast, saturation);
        }
        conversion_ = next;
    }

    SwsContext* context_ = nullptr;
    Conversion conversion_;
};

class Decoder : public StreamDecoder {
public:
    Decoder(std::span<const std::uint8_t> input, std::uint64_t max_decoded_pixels)
        : StreamDecoder(input, AVMEDIA_TYPE_VIDEO), max_decoded_pixels_(max_decoded_pixels) {}

    // The frame as upright RGB, a transparent one over white: the color that a file stores under
    // its clear pixels is none of the picture. png_decode.cpp does the same.
    Image rgb(const AVFrame* frame, int orientation) {
        const int width  = frame->width;
        const int height = frame->height;
        if (width <= 0 || height <= 0) {
            throw_invalid_media("decoded media dimensions are invalid");
        }
        if (static_cast<std::uint64_t>(width) * height > max_decoded_pixels_) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        Image out;
        out.width  = width;
        out.height = height;
        const AVPixFmtDescriptor* descriptor =
            av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        const bool alpha =
            descriptor != nullptr && (descriptor->flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
        const FramePtr converted =
            colors_.convert(frame, alpha ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGB24);
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        out.rgb.resize(pixels * 3);
        if (!alpha) {
            const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
            for (int y = 0; y < height; ++y) {
                std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * row_bytes,
                            converted->data[0] +
                                static_cast<std::ptrdiff_t>(y) * converted->linesize[0],
                            row_bytes);
            }
        } else {
            for (int y = 0; y < height; ++y) {
                const std::uint8_t* source =
                    converted->data[0] + static_cast<std::ptrdiff_t>(y) * converted->linesize[0];
                std::uint8_t* destination =
                    out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x) {
                    const int a = source[4 * x + 3];
                    for (int c = 0; c < 3; ++c) {
                        destination[3 * x + c] = static_cast<std::uint8_t>(
                            ((255 - a) * 255 + a * source[4 * x + c] + 127) / 255);
                    }
                }
            }
        }
        return oriented(std::move(out), orientation);
    }

private:
    RgbConverter colors_;
    std::uint64_t max_decoded_pixels_ = 0;
};

// The Exif orientation that a stream's display matrix gives its frames, 1 without one or at an
// angle other than a quarter turn. A mirrored matrix mirrors the frame as well as turning it.
int display_orientation(const AVStream* stream) {
    double clockwise             = 0.0;
    bool mirrored                = false;
    const AVDictionaryEntry* tag = av_dict_get(stream->metadata, "rotate", nullptr, 0);
    if (tag != nullptr) { clockwise = std::strtod(tag->value, nullptr); }
    const AVPacketSideData* side =
        av_packet_side_data_get(stream->codecpar->coded_side_data,
                                stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (side != nullptr && side->size >= 9 * sizeof(std::int32_t)) {
        // A pixel at (x, y) is displayed at (x * m[0] + y * m[3], x * m[1] + y * m[4]).
        std::array<std::int32_t, 9> m{};
        std::memcpy(m.data(), side->data, sizeof(m));
        clockwise = -av_display_rotation_get(m.data());
        mirrored  = static_cast<double>(m[0]) * m[4] < static_cast<double>(m[1]) * m[3];
    }
    if (!std::isfinite(clockwise)) { return 1; }
    const double turned = std::remainder(clockwise, 360.0);
    const double turns  = std::nearbyint(turned / 90.0);
    if (std::abs(turned - 90.0 * turns) > 1.5) { return 1; }
    switch (static_cast<int>(turns)) {
    case 0:
        return mirrored ? 4 : 1;
    case 1:
        return mirrored ? 5 : 6;
    case -1:
        return mirrored ? 7 : 8;
    default:
        return mirrored ? 2 : 3;
    }
}

ImageInfo frame_info(const AVFrame* frame, int orientation, std::uint64_t max_decoded_pixels) {
    const int width  = frame->width;
    const int height = frame->height;
    if (width <= 0 || height <= 0) { throw_invalid_media("decoded media dimensions are invalid"); }
    if (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) >
        max_decoded_pixels) {
        throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
    }
    const bool swap = orientation >= 5;
    return ImageInfo{.width = swap ? height : width, .height = swap ? width : height};
}

double fps_of(const AVStream* stream) {
    double fps = av_q2d(stream->avg_frame_rate);
    if (!(fps > 0.0) || !std::isfinite(fps)) { fps = av_q2d(stream->r_frame_rate); }
    return fps > 0.0 && std::isfinite(fps) ? fps : 24.0;
}

// The displayed frames as their packets count them, without decoding.
int count_packets(Decoder& decoder, const Policy& policy) {
    int count = 0;
    decoder.displayed_packets([&] {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (++count > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded,
                        "video source frame count exceeds processor limit");
        }
    });
    return count;
}

int count_frames(std::span<const std::uint8_t> input, const Policy& policy) {
    Decoder decoder(input, policy.max_decoded_pixels);
    int count = 0;
    decoder.frames([&](int index, const AVFrame*) {
        if (policy.checkpoint) { policy.checkpoint(); }
        count = index + 1;
        if (count > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded,
                        "video source frame count exceeds processor limit");
        }
        return true;
    });
    return count;
}

// FrameSpacing::Seconds: the frames and the second each stands for. An interval whose frame is the
// one of the interval before (a source slower than the target) gives none.
void sample_seconds(int total, double source_fps, double target_fps, int max_frames,
                    std::vector<int>& indices, std::vector<double>& times) {
    const double intervals = total / source_fps * target_fps;
    const double parts     = intervals > max_frames ? 10.0 : 1.0;
    const auto slots = std::max<std::int64_t>(1, std::int64_t(std::floor(intervals * parts + 0.5)));
    const std::int64_t count = parts == 1.0 ? std::min<std::int64_t>(slots, max_frames) : max_frames;
    const double step = count > 1 ? double(slots - 1) / double(count - 1) : 0.0;
    for (std::int64_t i = 0; i < count; ++i) {
        const auto slot = count == slots       ? i
                          : i + 1 == count     ? slots - 1
                                               : std::int64_t(double(i) * step);
        const double end = (double(slot) + 0.5) / parts / target_fps * source_fps;
        const int index  = int(std::clamp<double>(std::ceil(end - 1e-6) - 1.0, 0.0, total - 1.0));
        if (!indices.empty() && indices.back() == index) { continue; }
        indices.push_back(index);
        times.push_back(double(slot) / parts / target_fps);
    }
}

std::vector<int> sample_indices(int total, double source_fps, double target_fps, int min_frames,
                                int max_frames, FrameSpacing spacing) {
    if (total <= 0 || source_fps <= 0.0 || target_fps <= 0.0 || min_frames <= 0 ||
        max_frames < min_frames) {
        throw std::invalid_argument("invalid video sampling configuration");
    }
    if (spacing == FrameSpacing::Floor) {
        const int count = std::min(max_frames, total);
        std::vector<int> indices(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            indices[static_cast<std::size_t>(i)] =
                static_cast<int>(static_cast<std::int64_t>(i) * total / count);
        }
        return indices;
    }
    if (spacing == FrameSpacing::Groups) {
        std::vector<int> indices;
        if (total <= min_frames) {
            for (int i = 0; i < total; ++i) { indices.push_back(i); }
            return indices;
        }
        int count = static_cast<int>(static_cast<double>(total) * target_fps / source_fps);
        count     = std::min({std::max(count, min_frames), max_frames, total});
        count     = std::max(min_frames, count / min_frames * min_frames);
        if (count == 1) { return {0}; }
        // torch.linspace in float64: the first half from the start, the rest back from the end.
        const double end  = static_cast<double>(total - 1);
        const double step = end / static_cast<double>(count - 1);
        indices.resize(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const double value = i < count / 2 ? step * i : end - step * (count - i - 1);
            indices[static_cast<std::size_t>(i)] = static_cast<int>(value);
        }
        return indices;
    }
    int count = static_cast<int>(static_cast<double>(total) / source_fps * target_fps);
    count     = std::min({std::max(count, min_frames), max_frames, total});
    std::vector<int> indices(static_cast<std::size_t>(count));
    if (count == 1) {
        indices[0] = 0;
        return indices;
    }
    for (int i = 0; i < count; ++i) {
        const double value                   = static_cast<double>(i) * (total - 1) / (count - 1);
        indices[static_cast<std::size_t>(i)] = static_cast<int>(std::nearbyint(value));
    }
    return indices;
}

struct VideoPlan {
    int total_frames   = 0;
    int minimum_frames = 0;
    double fps         = 0.0;
    double duration    = 0.0;
    int orientation    = 1;
    std::vector<int> indices;
    std::vector<double> times;
};

VideoPlan make_video_plan(std::span<const std::uint8_t> bytes, const Policy& policy,
                          double target_fps, int min_frames, int max_frames,
                          FrameSpacing spacing) {
    Decoder probe(bytes, policy.max_decoded_pixels);
    VideoPlan plan;
    plan.fps         = fps_of(probe.stream());
    plan.duration    = probe.duration_seconds();
    plan.orientation = display_orientation(probe.stream());
    if (plan.duration > policy.max_video_duration_seconds) {
        throw Error(ErrorKind::BudgetExceeded, "video duration exceeds processor limit");
    }
    const std::int64_t listed = probe.stream()->nb_frames;
    if (listed > 0 && listed <= std::numeric_limits<int>::max()) {
        plan.total_frames =
            probe.edited() ? count_packets(probe, policy) : static_cast<int>(listed);
    } else if (plan.duration > 0.0) {
        // The duration may be another track's and the rate an average, so the packets bound the
        // estimate; some packets hold no displayed frame of their own, so the estimate bounds
        // them.
        plan.total_frames = static_cast<int>(std::min<double>(
            std::nearbyint(plan.duration * plan.fps), count_packets(probe, policy)));
    }
    if (plan.total_frames == 0) { plan.total_frames = count_frames(bytes, policy); }
    if (plan.total_frames == 0) { throw_invalid_media("video contains no decoded frame"); }
    if (plan.total_frames > policy.max_video_source_frames) {
        throw Error(ErrorKind::BudgetExceeded, "video source frame count exceeds processor limit");
    }
    if (spacing == FrameSpacing::Seconds) {
        if (!(plan.fps > 0.0) || !(target_fps > 0.0) || max_frames < 1) {
            throw std::invalid_argument("invalid video sampling configuration");
        }
        sample_seconds(plan.total_frames, plan.fps, target_fps, max_frames, plan.indices,
                       plan.times);
    } else {
        plan.indices = sample_indices(plan.total_frames, plan.fps, target_fps, min_frames,
                                      max_frames, spacing);
    }
    const std::uint64_t coded_pixels =
        static_cast<std::uint64_t>(std::max(probe.stream()->codecpar->width, 0)) *
        static_cast<std::uint64_t>(std::max(probe.stream()->codecpar->height, 0));
    if (coded_pixels != 0 && plan.indices.size() > policy.max_decoded_video_pixels / coded_pixels) {
        throw Error(ErrorKind::BudgetExceeded,
                    "sampled source video pixels exceed processor limit");
    }
    plan.minimum_frames = std::min(min_frames, plan.total_frames);
    return plan;
}

struct VideoScan {
    ImageInfo first_frame;
    int sampled_frames = 0;
    int decoded_frames = 0;
};

template <typename Retain>
VideoScan scan_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                     const VideoPlan& plan, Retain&& retain) {
    Decoder decoder(bytes, policy.max_decoded_pixels);
    VideoScan scan;
    std::size_t wanted            = 0;
    int decoded                   = 0;
    std::uint64_t retained_pixels = 0;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        decoded = index + 1;
        if (wanted < plan.indices.size() && index == plan.indices[wanted]) {
            const ImageInfo info = frame_info(frame, plan.orientation, policy.max_decoded_pixels);
            const std::uint64_t pixels = static_cast<std::uint64_t>(frame->width) *
                                         static_cast<std::uint64_t>(frame->height);
            if (retained_pixels > policy.max_decoded_video_pixels ||
                pixels > policy.max_decoded_video_pixels - retained_pixels) {
                throw Error(ErrorKind::BudgetExceeded,
                            "sampled source video pixels exceed processor limit");
            }
            retained_pixels += pixels;
            if (wanted == 0) { scan.first_frame = info; }
            retain(decoder, frame, plan.orientation);
            ++wanted;
        }
        return wanted != plan.indices.size();
    });
    if (wanted < static_cast<std::size_t>(plan.minimum_frames)) {
        throw_invalid_media("video decoder produced fewer than the minimum sampled frames");
    }
    for (std::size_t index = wanted; index < plan.indices.size(); ++index) {
        if (plan.indices[index] < decoded) {
            throw_invalid_media("video decoder skipped a requested internal frame");
        }
    }
    scan.sampled_frames = static_cast<int>(wanted);
    scan.decoded_frames = decoded;
    return scan;
}

// The times of the frames that were decoded.
std::vector<double> scanned_times(std::vector<double> times, const VideoScan& scan) {
    times.resize(std::min(times.size(), static_cast<std::size_t>(scan.sampled_frames)));
    return times;
}

std::mutex library_log_mutex;
std::shared_ptr<const LibraryLogHandler> library_log_handler;

std::shared_ptr<const LibraryLogHandler> current_library_log_handler() {
    std::lock_guard lock(library_log_mutex);
    return library_log_handler;
}

std::string_view library_log_source(void* context) noexcept {
    if (context == nullptr) { return {}; }
    const AVClass* av_class = *static_cast<const AVClass* const*>(context);
    if (av_class == nullptr || av_class->item_name == nullptr) { return {}; }
    const char* name = av_class->item_name(context);
    return name == nullptr ? std::string_view{} : std::string_view(name);
}

LibraryLogSeverity library_log_severity(int level) noexcept {
    if (level <= AV_LOG_ERROR) { return LibraryLogSeverity::Error; }
    if (level <= AV_LOG_WARNING) { return LibraryLogSeverity::Warning; }
    return LibraryLogSeverity::Info;
}

// FFmpeg may build one line from several calls, so each decoding thread assembles its own; the
// line keeps the source of its first part and the most severe level of any part.
struct PendingLibraryLine {
    std::string text;
    std::string source;
    int level = AV_LOG_QUIET;
};

void forward_library_log(void* context, int level, const char* format, std::va_list args) {
    const std::shared_ptr<const LibraryLogHandler> handler = current_library_log_handler();
    if (!handler) {
        // The default was restored between FFmpeg reading its callback and calling it.
        av_log_default_callback(context, level, format, args);
        return;
    }
    // The high byte carries FFmpeg's colour hint.
    const int severity_level = level & 0xff;
    if (severity_level > av_log_get_level()) { return; }
    thread_local PendingLibraryLine pending;
    try {
        std::array<char, 1024> buffer;
        std::va_list measured;
        va_copy(measured, args);
        const int length = std::vsnprintf(buffer.data(), buffer.size(), format, measured);
        va_end(measured);
        if (length < 0) { return; }
        if (pending.text.empty()) {
            pending.source = library_log_source(context);
            pending.level  = severity_level;
        } else {
            pending.level = std::min(pending.level, severity_level);
        }
        if (static_cast<std::size_t>(length) < buffer.size()) {
            pending.text.append(buffer.data(), static_cast<std::size_t>(length));
        } else {
            const std::size_t offset = pending.text.size();
            pending.text.resize(offset + static_cast<std::size_t>(length));
            std::vsnprintf(pending.text.data() + offset, static_cast<std::size_t>(length) + 1,
                           format, args);
        }
        std::size_t start = 0;
        for (std::size_t end = pending.text.find('\n'); end != std::string::npos;
             start = end + 1, end = pending.text.find('\n', start)) {
            std::string_view message(pending.text.data() + start, end - start);
            if (message.ends_with('\r')) { message.remove_suffix(1); }
            if (message.empty()) { continue; }
            (*handler)(LibraryLogLine{.severity = library_log_severity(pending.level),
                                      .source   = pending.source,
                                      .message  = message});
        }
        pending.text.erase(0, start);
    } catch (...) {
        // An exception must not unwind through FFmpeg; the line is dropped.
        pending.text.clear();
    }
}

} // namespace

ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
#ifdef NINFER_MEDIA_NATIVE_PNG
    if (is_png(bytes)) {
        ImageInfo info = png_image_info(bytes, policy.max_decoded_pixels);
        if (exif_orientation(bytes) >= 5) { std::swap(info.width, info.height); }
        return info;
    }
#endif
    Decoder decoder(bytes, policy.max_decoded_pixels);
    int orientation = exif_orientation(bytes);
    if (orientation == 1) { orientation = display_orientation(decoder.stream()); }
    ImageInfo result;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = frame_info(frame, orientation, policy.max_decoded_pixels);
            return false;
        }
        return true;
    });
    if (result.width == 0 || result.height == 0) {
        throw_invalid_media("image contains no decoded frame");
    }
    return result;
}

VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames, FrameSpacing spacing,
                        int* planned_samples) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan =
        make_video_plan(bytes, policy, target_fps, min_frames, max_frames, spacing);
    if (planned_samples) { *planned_samples = static_cast<int>(plan.indices.size()); }
    const VideoScan scan = scan_video(bytes, policy, plan, [](Decoder&, const AVFrame*, int) {});
    VideoInfo out;
    out.width          = scan.first_frame.width;
    out.height         = scan.first_frame.height;
    out.total_frames   = plan.total_frames;
    out.sampled_frames = scan.sampled_frames;
    out.fps            = plan.fps;
    out.duration =
        plan.duration > 0.0 ? plan.duration : static_cast<double>(plan.total_frames) / plan.fps;
    // When the duration/FPS estimate overstates the actual frame count, never attach
    // a timestamp for a frame that was not decoded. Keep the existing sample selection.
    if (planned_samples && static_cast<std::size_t>(scan.sampled_frames) < plan.indices.size()) {
        out.total_frames = scan.decoded_frames;
        plan.indices.resize(static_cast<std::size_t>(scan.sampled_frames));
    }
    out.indices = std::move(plan.indices);
    out.times   = scanned_times(std::move(plan.times), scan);
    return out;
}

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    // Some FFmpeg builds (the Windows vcpkg tree) ship without the png decoder; the
    // native path decodes png directly so those builds accept png images too.
#ifdef NINFER_MEDIA_NATIVE_PNG
    if (is_png(bytes)) {
        return oriented(decode_png(bytes, policy.max_decoded_pixels), exif_orientation(bytes));
    }
#endif
    Decoder decoder(bytes, policy.max_decoded_pixels);
    int orientation = exif_orientation(bytes);
    if (orientation == 1) { orientation = display_orientation(decoder.stream()); }
    Image result;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = decoder.rgb(frame, orientation);
            return false;
        }
        return true;
    });
    if (result.rgb.empty()) { throw_invalid_media("image contains no decoded frame"); }
    return result;
}

Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames, FrameSpacing spacing,
                   const std::function<void(Image&)>& transform, int* planned_samples) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan = make_video_plan(bytes, policy, target_fps, min_frames, max_frames, spacing);
    if (planned_samples) { *planned_samples = static_cast<int>(plan.indices.size()); }
    Video out;
    out.total_frames = plan.total_frames;
    out.fps          = plan.fps;
    out.duration =
        plan.duration > 0.0 ? plan.duration : static_cast<double>(plan.total_frames) / plan.fps;
    out.frames.reserve(plan.indices.size());
    const VideoScan scan = scan_video(bytes, policy, plan,
                                      [&](Decoder& decoder, const AVFrame* frame, int orientation) {
                                          Image image = decoder.rgb(frame, orientation);
                                          if (transform) { transform(image); }
                                          out.frames.push_back(std::move(image));
                                      });
    out.width   = scan.first_frame.width;
    out.height  = scan.first_frame.height;
    // When the duration/FPS estimate overstates the actual frame count, never attach
    // a timestamp for a frame that was not decoded. Keep the existing sample selection.
    if (planned_samples && static_cast<std::size_t>(scan.sampled_frames) < plan.indices.size()) {
        out.total_frames = scan.decoded_frames;
        plan.indices.resize(static_cast<std::size_t>(scan.sampled_frames));
    }
    out.indices = std::move(plan.indices);
    out.times   = scanned_times(std::move(plan.times), scan);
    return out;
}

LibraryLogHandler set_library_log_handler(LibraryLogHandler handler) {
    std::shared_ptr<const LibraryLogHandler> installed;
    if (handler) { installed = std::make_shared<const LibraryLogHandler>(std::move(handler)); }
    std::shared_ptr<const LibraryLogHandler> previous;
    {
        // FFmpeg's callback changes under the same lock, so concurrent owners cannot leave it
        // disagreeing with the installed handler.
        std::lock_guard lock(library_log_mutex);
        previous = std::exchange(library_log_handler, installed);
        av_log_set_callback(installed ? forward_library_log : av_log_default_callback);
    }
    return previous ? *previous : LibraryLogHandler{};
}

} // namespace ninfer::media::decode
