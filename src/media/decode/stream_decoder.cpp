#include "media/decode/stream_decoder.h"

extern "C" {
#include <libavutil/mem.h>
}

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <stdexcept>

namespace ninfer::media::decode {
namespace {

// The demuxers a request may reach, by libavformat's names: files that hold their own pixels and
// samples. The Linux build has only those of cmake/NinferFFmpeg.cmake; an FFmpeg with every format
// also reads texts that name other files or addresses (playlists, stream descriptions), which stay
// out.
constexpr const char* kFormats =
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,flv,asf,ogg,mpegts,mpeg,mpegvideo,m4v,h264,hevc,av1,"
    "obu,ivf,yuv4mpegpipe,gif,apng,jpeg_pipe,jpegls_pipe,jpegxl_pipe,jpegxl_anim,j2k_pipe,png_pipe,"
    "webp_pipe,webp_anim,bmp_pipe,tiff_pipe,ppm_pipe,pgm_pipe,pbm_pipe,pam_pipe,qoi_pipe,ico,exr_"
    "pipe,"
    "hdr_pipe,psd_pipe,sgi_pipe,sunrast_pipe,xbm_pipe,xpm_pipe,"
    "wav,w64,aiff,caf,au,mp3,flac,aac,amr";

} // namespace

std::string av_error(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return text.data();
}

[[noreturn]] void throw_invalid_media(std::string message) {
    throw Error(ErrorKind::InvalidInput, std::move(message));
}

void validate_input(std::span<const std::uint8_t> bytes, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    if (bytes.empty()) { throw_invalid_media("media bytes are empty"); }
    if (bytes.size() > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
    }
}

StreamDecoder::StreamDecoder(std::span<const std::uint8_t> input, AVMediaType type, bool optional) {
    try {
        open(input, type, optional);
    } catch (...) {
        cleanup();
        throw;
    }
}

StreamDecoder::~StreamDecoder() { cleanup(); }

int StreamDecoder::read_packet(void* opaque, std::uint8_t* output, int size) {
    auto& cursor = *static_cast<Cursor*>(opaque);
    if (cursor.offset == cursor.size) { return AVERROR_EOF; }
    const std::size_t amount =
        std::min<std::size_t>(static_cast<std::size_t>(size), cursor.size - cursor.offset);
    std::memcpy(output, cursor.data + cursor.offset, amount);
    cursor.offset += amount;
    return static_cast<int>(amount);
}

std::int64_t StreamDecoder::seek_packet(void* opaque, std::int64_t offset, int whence) {
    auto& cursor = *static_cast<Cursor*>(opaque);
    if (whence == AVSEEK_SIZE) { return static_cast<std::int64_t>(cursor.size); }
    const int base_kind = whence & ~AVSEEK_FORCE;
    std::int64_t base   = 0;
    if (base_kind == SEEK_CUR) {
        base = static_cast<std::int64_t>(cursor.offset);
    } else if (base_kind == SEEK_END) {
        base = static_cast<std::int64_t>(cursor.size);
    } else if (base_kind != SEEK_SET) {
        return AVERROR(EINVAL);
    }
    if (offset < -base || base + offset < 0 ||
        static_cast<std::uint64_t>(base + offset) > cursor.size) {
        return AVERROR(EINVAL);
    }
    cursor.offset = static_cast<std::size_t>(base + offset);
    return static_cast<std::int64_t>(cursor.offset);
}

void StreamDecoder::open(std::span<const std::uint8_t> input, AVMediaType type, bool optional) {
    format_ = avformat_alloc_context();
    if (format_ == nullptr) { throw std::bad_alloc(); }
    cursor_              = Cursor{input.data(), input.size(), 0};
    std::uint8_t* buffer = static_cast<std::uint8_t*>(av_malloc(32'768));
    if (buffer == nullptr) { throw std::bad_alloc(); }
    io_ = avio_alloc_context(buffer, 32'768, 0, &cursor_, read_packet, nullptr, seek_packet);
    if (io_ == nullptr) {
        av_free(buffer);
        throw std::bad_alloc();
    }
    format_->pb = io_;
    format_->flags |= AVFMT_FLAG_CUSTOM_IO;
    // No protocol is allowed either: a listed format opens nothing beside these bytes.
    format_->format_whitelist   = av_strdup(kFormats);
    format_->protocol_whitelist = av_strdup("");
    if (format_->format_whitelist == nullptr || format_->protocol_whitelist == nullptr) {
        throw std::bad_alloc();
    }
    AVFormatContext* raw = format_;
    int rc               = avformat_open_input(&raw, nullptr, nullptr, nullptr);
    format_              = raw;
    if (rc < 0) { throw_invalid_media("failed to open media: " + av_error(rc)); }
    if ((rc = avformat_find_stream_info(format_, nullptr)) < 0) {
        throw_invalid_media("failed to inspect media: " + av_error(rc));
    }
    stream_index_ = av_find_best_stream(format_, type, -1, -1, nullptr, 0);
    if (stream_index_ < 0) {
        if (optional) { return; }
        throw_invalid_media(type == AVMEDIA_TYPE_AUDIO ? "media has no sound"
                                                       : "media has no decodable video stream");
    }
    stream_              = format_->streams[stream_index_];
    const AVCodec* codec = avcodec_find_decoder(stream_->codecpar->codec_id);
    if (codec == nullptr) { throw_invalid_media("media codec is not supported"); }
    codec_ = avcodec_alloc_context3(codec);
    if (codec_ == nullptr) { throw std::bad_alloc(); }
    if ((rc = avcodec_parameters_to_context(codec_, stream_->codecpar)) < 0) {
        throw_invalid_media("failed to open media codec: " + av_error(rc));
    }
    codec_->pkt_timebase = stream_->time_base;
    if ((rc = avcodec_open2(codec_, codec, nullptr)) < 0) {
        throw_invalid_media("failed to open media codec: " + av_error(rc));
    }
    packet_ = av_packet_alloc();
    frame_  = av_frame_alloc();
    if (packet_ == nullptr || frame_ == nullptr) { throw std::bad_alloc(); }
}

double StreamDecoder::start_seconds(AVMediaType type) const noexcept {
    for (unsigned i = 0; i < format_->nb_streams; ++i) {
        const AVStream* stream = format_->streams[i];
        if (stream->codecpar->codec_type == type && stream->start_time != AV_NOPTS_VALUE &&
            (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
            return static_cast<double>(stream->start_time) * av_q2d(stream->time_base);
        }
    }
    return 0.0;
}

double StreamDecoder::duration_seconds() const noexcept {
    if (stream_->duration > 0) {
        return static_cast<double>(stream_->duration) * av_q2d(stream_->time_base);
    }
    if (format_->duration > 0) { return static_cast<double>(format_->duration) / AV_TIME_BASE; }
    return 0.0;
}

bool StreamDecoder::edited() const noexcept {
    const int entries = avformat_index_get_entries_count(stream_);
    if (entries <= 0) { return false; }
    if (entries != stream_->nb_frames) { return true; }
    for (int i = 0; i < entries; ++i) {
        const AVIndexEntry* entry = avformat_index_get_entry(stream_, i);
        if (entry != nullptr && (entry->flags & AVINDEX_DISCARD_FRAME) != 0) { return true; }
    }
    return false;
}

void StreamDecoder::cleanup() noexcept {
    av_frame_free(&frame_);
    av_packet_free(&packet_);
    avcodec_free_context(&codec_);
    if (format_ != nullptr) { avformat_close_input(&format_); }
    if (io_ != nullptr) {
        // The buffer is the caller's to free, and may not be the one that it allocated.
        av_freep(&io_->buffer);
        avio_context_free(&io_);
    }
}

} // namespace ninfer::media::decode
