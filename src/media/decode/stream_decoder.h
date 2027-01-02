#pragma once

// One stream of a media file held in memory, demuxed and decoded by FFmpeg: the part that pictures,
// video and sound share.

#include "media/decode/decode.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
}

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

namespace ninfer::media::decode {

std::string av_error(int code);
[[noreturn]] void throw_invalid_media(std::string message);
void validate_input(std::span<const std::uint8_t> bytes, const Policy& policy);

class StreamDecoder {
public:
    // The file's best stream of `type`: video, or audio. Without one the input is invalid, unless
    // `optional`, which leaves stream() null.
    StreamDecoder(std::span<const std::uint8_t> input, AVMediaType type, bool optional = false);
    ~StreamDecoder();

    StreamDecoder(const StreamDecoder&)            = delete;
    StreamDecoder& operator=(const StreamDecoder&) = delete;

    [[nodiscard]] AVStream* stream() const noexcept { return stream_; }

    // The start of the file's first stream of `type` in seconds, 0 without one.
    [[nodiscard]] double start_seconds(AVMediaType type) const noexcept;

    [[nodiscard]] double duration_seconds() const noexcept;

    // Whether the container displays other frames than it stores: a clip cut without encoding it
    // again keeps the frames from the key frame before the cut and hides them by its edit list.
    [[nodiscard]] bool edited() const noexcept;

    // Reads the media to its end and calls back for each packet of a displayed frame.
    template <typename Callback>
    void displayed_packets(Callback&& callback) {
        while (true) {
            const int rc = av_read_frame(format_, packet_);
            if (rc == AVERROR_EOF) { return; }
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            const bool displayed = packet_->stream_index == stream_index_ &&
                                   (packet_->flags & AV_PKT_FLAG_DISCARD) == 0;
            av_packet_unref(packet_);
            if (displayed) { callback(); }
        }
    }

    // Decodes the media and calls back with each frame and its index until the callback returns
    // false. A damaged packet ends a video as invalid; of a sound it is left out, as players do: a
    // recording cut from a stream begins and ends within one.
    template <typename Callback>
    void frames(Callback&& callback) {
        int index    = 0;
        auto receive = [&] {
            while (true) {
                const int rc = avcodec_receive_frame(codec_, frame_);
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) { return true; }
                if (skipped(rc)) { continue; }
                if (rc < 0) {
                    throw_invalid_media("failed to decode media frame: " + av_error(rc));
                }
                if (frame_->crop_top != 0 || frame_->crop_bottom != 0 || frame_->crop_left != 0 ||
                    frame_->crop_right != 0) {
                    const int crop = av_frame_apply_cropping(frame_, 0);
                    if (crop < 0) {
                        throw_invalid_media("failed to apply media display crop: " +
                                            av_error(crop));
                    }
                }
                const bool keep_decoding = callback(index++, frame_);
                av_frame_unref(frame_);
                if (!keep_decoding) { return false; }
            }
        };
        while (true) {
            const int rc = av_read_frame(format_, packet_);
            if (rc == AVERROR_EOF) { break; }
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            if (packet_->stream_index == stream_index_) {
                const int send = avcodec_send_packet(codec_, packet_);
                if (send < 0 && send != AVERROR(EAGAIN) && !skipped(send)) {
                    av_packet_unref(packet_);
                    throw_invalid_media("failed to submit media packet: " + av_error(send));
                }
                if (!receive()) {
                    av_packet_unref(packet_);
                    return;
                }
            }
            av_packet_unref(packet_);
        }
        const int flush = avcodec_send_packet(codec_, nullptr);
        if (flush < 0 && flush != AVERROR_EOF) {
            throw_invalid_media("failed to flush media decoder: " + av_error(flush));
        }
        (void)receive();
    }

private:
    struct Cursor {
        const std::uint8_t* data = nullptr;
        std::size_t size         = 0;
        std::size_t offset       = 0;
    };

    [[nodiscard]] bool skipped(int code) const noexcept {
        return code == AVERROR_INVALIDDATA && codec_->codec_type == AVMEDIA_TYPE_AUDIO;
    }

    static int read_packet(void* opaque, std::uint8_t* output, int size);
    static std::int64_t seek_packet(void* opaque, std::int64_t offset, int whence);

    void open(std::span<const std::uint8_t> input, AVMediaType type, bool optional);
    void cleanup() noexcept;

    AVFormatContext* format_ = nullptr;
    AVIOContext* io_         = nullptr;
    AVCodecContext* codec_   = nullptr;
    AVPacket* packet_        = nullptr;
    AVFrame* frame_          = nullptr;
    AVStream* stream_        = nullptr;
    Cursor cursor_;
    int stream_index_ = -1;
};

} // namespace ninfer::media::decode
