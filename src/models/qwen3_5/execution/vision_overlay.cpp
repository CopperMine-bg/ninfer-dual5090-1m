#include "models/qwen3_5/execution/vision_overlay.h"

#include "core/device_wait.h"
#include "core/kv_loan.h"
#include "core/pinned_memory.h"
#include "models/qwen3_5/execution/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::size_t kStagingAlignment = 256;

std::size_t staging_align(std::size_t bytes) {
    return (bytes + kStagingAlignment - 1) / kStagingAlignment * kStagingAlignment;
}

// Moves pointers of one pinned group onto the staging that holds that group. Every non-null
// pointer must address the group's own extent, which also proves the prepared parameters borrow
// the pinned block rather than some other backing.
class GroupRebase {
public:
    GroupRebase(std::span<const std::byte> block, PinnedRange range, std::byte* target)
        : begin_(block.data() + range.offset), bytes_(range.bytes), target_(target) {}

    [[nodiscard]] const void* pointer(const void* source) const {
        if (source == nullptr) { return nullptr; }
        const auto* byte = static_cast<const std::byte*>(source);
        if (byte < begin_ || byte > begin_ + bytes_) {
            throw std::logic_error("Vision overlay weight does not address its pinned group");
        }
        return target_ + (byte - begin_);
    }

    void operator()(Weight& weight) const {
        weight.payload = pointer(weight.payload);
        weight.qdata   = pointer(weight.qdata);
        weight.qhigh   = pointer(weight.qhigh);
        weight.scales  = pointer(weight.scales);
    }

    void operator()(LinearParameters& linear) const { (*this)(linear.weight); }

    void operator()(Tensor& tensor) const {
        tensor.data = const_cast<void*>(pointer(tensor.data));
    }

    void operator()(NormParameters& norm) const {
        (*this)(norm.weight);
        (*this)(norm.bias);
    }

    void operator()(VisionBlockParameters& layer) const {
        for (NormParameters* norm : {&layer.norm1, &layer.norm2}) { (*this)(*norm); }
        for (LinearParameters* matrix : {&layer.qkv, &layer.output, &layer.fc1, &layer.fc2}) {
            (*this)(*matrix);
        }
        for (Tensor* bias :
             {&layer.qkv_bias, &layer.output_bias, &layer.fc1_bias, &layer.fc2_bias}) {
            (*this)(*bias);
        }
    }

private:
    const std::byte* begin_ = nullptr;
    std::size_t bytes_      = 0;
    std::byte* target_      = nullptr;
};

} // namespace

// ---------------------------------------------------------------------------------------------
// VisionWindow and VisionResidencyBroker

VisionWindow::~VisionWindow() { close(); }

VisionWindow::VisionWindow(VisionWindow&& other) noexcept
    : broker_(other.broker_), tier_(other.tier_), weights_(std::move(other.weights_)),
      kv_(std::move(other.kv_)), runs_(std::move(other.runs_)) {
    other.broker_ = nullptr;
}

VisionWindow& VisionWindow::operator=(VisionWindow&& other) noexcept {
    if (this != &other) {
        close();
        broker_       = other.broker_;
        tier_         = other.tier_;
        weights_      = std::move(other.weights_);
        kv_           = std::move(other.kv_);
        runs_         = std::move(other.runs_);
        other.broker_ = nullptr;
    }
    return *this;
}

void VisionWindow::close() noexcept {
    if (broker_ == nullptr) { return; }
    VisionResidencyBroker* const broker = broker_;
    broker_                             = nullptr;
    if (tier_ == Tier::KvGranules) {
        kv_.close();
        broker->return_loan(runs_);
    } else {
        weights_.close();
    }
}

void VisionResidencyBroker::enable_kv_tier(EvictableKVPool& arena, DeviceKVPagePool& pages,
                                           std::function<bool()> can_lend,
                                           std::function<void()> on_change) {
    kv_arena_  = &arena;
    kv_pages_  = &pages;
    can_lend_  = std::move(can_lend);
    on_change_ = std::move(on_change);
}

std::optional<VisionWindow> VisionResidencyBroker::try_acquire_kv(std::size_t bytes) {
    require_closed();
    if (kv_arena_ == nullptr || kv_pages_ == nullptr || kv_arena_->poisoned() ||
        (can_lend_ && !can_lend_())) {
        return std::nullopt;
    }
    KVLoanPlan plan = plan_kv_loan(*kv_arena_, *kv_pages_, bytes);
    if (plan.granules.empty()) { return std::nullopt; }
    // Lending mutates the page pool before any VisionWindow owns the loan, so a throw part-way
    // through this loop would strand the runs already lent: capacity the pool never gets back,
    // because no destructor knows about them. Unwind what this loop did before the failure leaves.
    std::size_t lent = 0;
    try {
        for (; lent < plan.runs.size(); ++lent) {
            kv_pages_->lend_pages(plan.runs[lent].begin, plan.runs[lent].count);
        }
    } catch (...) {
        while (lent-- > 0) {
            try {
                kv_pages_->return_pages(plan.runs[lent].begin, plan.runs[lent].count);
            } catch (...) { std::terminate(); }
        }
        throw;
    }
    VisionWindow window;
    window.broker_ = this;
    window.tier_   = VisionWindow::Tier::KvGranules;
    window.runs_   = std::move(plan.runs);
    // From here the window owns the loan: if the lease throws, unwinding destroys `window`, whose
    // close() returns every run and notifies. Which is why the revision is published only below --
    // a window that never opened must not leave a capacity change behind it.
    window.kv_ = kv_arena_->lease(plan.granules, device_.stream);
    if (on_change_) { on_change_(); }
    return window;
}

VisionWindow VisionResidencyBroker::acquire(std::size_t bytes) {
    // The submitting lane collects its item in a later unit of its own, which cannot run while
    // this encode waits for the window; finish the item here instead.
    if (submitted_ != nullptr) { submitted_->close_window(); }
    std::optional<VisionWindow> borrowed = try_acquire_kv(bytes);
    if (borrowed) { return std::move(*borrowed); }
    VisionWindow window;
    window.broker_  = this;
    window.tier_    = VisionWindow::Tier::WeightTail;
    window.weights_ = pool_.evict(bytes, device_.stream);
    return window;
}

bool VisionResidencyBroker::poisoned() const noexcept {
    return pool_.poisoned() || (kv_arena_ != nullptr && kv_arena_->poisoned());
}

bool VisionResidencyBroker::window_open() const noexcept {
    return pool_.transaction_open() || (kv_arena_ != nullptr && kv_arena_->lease_open());
}

void VisionResidencyBroker::require_closed() const {
    if (window_open()) { throw std::logic_error("a Vision overlay window is already open"); }
}

void VisionResidencyBroker::return_loan(std::vector<KVPageRun>& runs) noexcept {
    if (kv_pages_ == nullptr) { return; }
    for (const KVPageRun& run : runs) {
        try {
            kv_pages_->return_pages(run.begin, run.count);
        } catch (...) { std::terminate(); }
    }
    runs.clear();
    if (on_change_) { on_change_(); }
}

// ---------------------------------------------------------------------------------------------
// PinnedResultPool

PinnedResultPool::Handle::Handle(Handle&& other) noexcept
    : pool_(other.pool_), index_(other.index_), bytes_(other.bytes_) {
    other.pool_ = nullptr;
}

PinnedResultPool::Handle& PinnedResultPool::Handle::operator=(Handle&& other) noexcept {
    if (this != &other) {
        release();
        pool_       = other.pool_;
        index_      = other.index_;
        bytes_      = other.bytes_;
        other.pool_ = nullptr;
    }
    return *this;
}

void PinnedResultPool::Handle::release() noexcept {
    if (pool_ != nullptr) {
        pool_->free_.push_back(index_);
        pool_ = nullptr;
    }
}

PinnedResultPool::PinnedResultPool(std::size_t slots, std::size_t slot_bytes)
    : slot_bytes_(slot_bytes) {
    if (slots == 0 || slot_bytes == 0) {
        throw std::invalid_argument("pinned Vision result pool needs at least one slot");
    }
    buffers_.reserve(slots);
    free_.reserve(slots);
    for (std::size_t index = 0; index < slots; ++index) {
        buffers_.push_back(std::make_unique<PinnedHostBuffer>(slot_bytes));
        free_.push_back(index);
    }
}

PinnedResultPool::Handle PinnedResultPool::acquire() {
    if (free_.empty()) { throw std::logic_error("pinned Vision result pool has no free slot"); }
    const std::size_t index = free_.back();
    free_.pop_back();
    const PinnedHostBuffer& buffer = *buffers_[index];
    return Handle(*this, index,
                  std::span<std::byte>(static_cast<std::byte*>(buffer.data()), buffer.size()));
}

// ---------------------------------------------------------------------------------------------
// Window planning

VisionWorkspacePlan plan_vision_window_workspace(const Parameters& parameters,
                                                 std::uint32_t max_merged_tokens) {
    const auto& config = parameters.model.config();
    VisionWorkspacePlan out;
    if (config.vision) {
        out = plan_vision_window_workspace(*config.vision, parameters.vision.value(),
                                           max_merged_tokens);
    }
    if (config.audio) {
        const VisionWorkspacePlan sound = plan_audio_workspace(
            *config.audio, parameters.audio.value(), config.audio->window_frames(), 1);
        out.output_hidden          = sound.output_hidden;
        out.max_merged_tokens      = std::max(out.max_merged_tokens, sound.max_merged_tokens);
        out.encode_peak_bytes      = std::max(out.encode_peak_bytes, sound.encode_peak_bytes);
        out.handoff_offset_bytes   = std::max(out.handoff_offset_bytes, sound.handoff_offset_bytes);
        out.handoff_capacity_bytes =
            std::max(out.handoff_capacity_bytes, sound.handoff_capacity_bytes);
        out.capacity_bytes = std::max(out.capacity_bytes, sound.capacity_bytes);
    }
    return out;
}

VisionWorkspacePlan plan_vision_window_workspace(const VisionConfig& config,
                                                 const VisionParameters& vision,
                                                 std::uint32_t max_merged_tokens) {
    // A general region sized by the encode itself places the handoff right after the encode
    // scratch instead of after the Text workspace.
    const VisionWorkspacePlan compact =
        VisionContext::plan_workspace(config, vision, max_merged_tokens, 1);
    const std::size_t encode_bytes =
        VisionContext::workspace_bytes(config, vision,
                                       static_cast<std::size_t>(max_merged_tokens) *
                                           config.patches_per_token(),
                                       max_merged_tokens, compact);
    return VisionContext::plan_workspace(config, vision, max_merged_tokens, encode_bytes);
}

std::size_t vision_window_bytes(const VisionOverlayLayout& layout,
                                const VisionWorkspacePlan& window_plan) {
    return staging_align(layout.staging_bytes) + window_plan.capacity_bytes;
}

std::size_t vision_window_bytes(const Parameters& parameters,
                                const VisionWorkspacePlan& window_plan) {
    std::size_t out = 0;
    for (const auto* layout :
         {&parameters.model.vision_overlay(), &parameters.model.audio_overlay()}) {
        if (*layout) { out = std::max(out, vision_window_bytes(**layout, window_plan)); }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// VisionWeightStream

VisionWeightStream::VisionWeightStream(DeviceContext& device, const VisionOverlayLayout& layout,
                                       std::span<const std::byte> pinned_block, std::byte* staging)
    : device_(device), layout_(layout), block_(pinned_block) {
    prelude_ = staging;
    merger_  = prelude_ + staging_align(layout.prelude.bytes);
    slot_[0] = merger_ + staging_align(layout.merger.bytes);
    slot_[1] = slot_[0] + staging_align(layout.slot_bytes);
    // Nothing below may escape without releasing what it already created: construction that throws
    // runs no destructor for this object, so each failed setup would strand its events until the
    // driver runs out. The caller drains the transfer stream before it returns the staging, which
    // covers the copies this constructor may already have enqueued.
    try {
        for (cudaEvent_t& event : uploaded_) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&prelude_event_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&merger_event_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&compute_fence_, cudaEventDisableTiming));

        const cudaStream_t copy = device_.transfer_stream;
        CUDA_CHECK(cudaMemcpyAsync(prelude_, block_.data() + layout.prelude.offset,
                                   layout.prelude.bytes, cudaMemcpyHostToDevice, copy));
        CUDA_CHECK(cudaEventRecord(prelude_event_, copy));
        CUDA_CHECK(cudaMemcpyAsync(merger_, block_.data() + layout.merger.offset,
                                   layout.merger.bytes, cudaMemcpyHostToDevice, copy));
        CUDA_CHECK(cudaEventRecord(merger_event_, copy));
    } catch (...) {
        destroy_events();
        throw;
    }
    upload_bytes_ = layout.prelude.bytes + layout.merger.bytes;
}

VisionWeightStream::~VisionWeightStream() {
    // The owning session drains both streams first; the events are idle here.
    destroy_events();
}

void VisionWeightStream::destroy_events() noexcept {
    for (cudaEvent_t& event : uploaded_) {
        if (event != nullptr) { (void)cudaEventDestroy(event); }
        event = nullptr;
    }
    for (cudaEvent_t* event : {&prelude_event_, &merger_event_, &compute_fence_}) {
        if (*event != nullptr) { (void)cudaEventDestroy(*event); }
        *event = nullptr;
    }
}

VisionParameters VisionWeightStream::window_parameters(const VisionParameters& host) const {
    if (host.layers.size() + (host.window_merger ? 1 : 0) != layout_.layers.size()) {
        throw std::logic_error("Vision overlay layout does not match the prepared tower");
    }
    VisionParameters out = host;
    const GroupRebase prelude(block_, layout_.prelude, prelude_);
    prelude(out.patch_embedding);
    prelude(out.patch_embedding_bias);
    prelude(out.position_embedding);
    std::size_t index   = 0;
    const auto next_slot = [&](VisionBlockParameters& layer) {
        GroupRebase(block_, layout_.layers[index], slot_[index % 2])(layer);
        ++index;
    };
    for (std::size_t layer = 0; layer < out.layers.size(); ++layer) {
        next_slot(out.layers[layer]);
        if (out.window_merger && layer == out.window_merger->after_layer) {
            next_slot(out.window_merger->block);
        }
    }
    const GroupRebase merger(block_, layout_.merger, merger_);
    if (out.post_norm) { merger(*out.post_norm); }
    merger(out.merger_norm);
    merger(out.merger_fc1);
    merger(out.merger_fc2);
    merger(out.merger_fc1_bias);
    merger(out.merger_fc2_bias);
    return out;
}

whisper::Parameters VisionWeightStream::window_parameters(const whisper::Parameters& host) const {
    if (host.layers.size() != layout_.layers.size()) {
        throw std::logic_error("the audio overlay layout does not match the prepared tower");
    }
    whisper::Parameters out = host;
    const GroupRebase prelude(block_, layout_.prelude, prelude_);
    for (Tensor* tensor :
         {&out.conv1, &out.conv1_bias, &out.conv2, &out.conv2_bias, &out.positions}) {
        prelude(*tensor);
    }
    for (std::size_t layer = 0; layer < out.layers.size(); ++layer) {
        GroupRebase(block_, layout_.layers[layer], slot_[layer % 2])(out.layers[layer]);
    }
    const GroupRebase head(block_, layout_.merger, merger_);
    head(out.final_norm);
    head(out.projector1);
    head(out.projector2);
    head(out.projector1_bias);
    head(out.projector2_bias);
    return out;
}

void VisionWeightStream::reset(cudaStream_t compute) {
    CUDA_CHECK(cudaEventRecord(compute_fence_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(device_.transfer_stream, compute_fence_, 0));
    next_upload_ = 0;
    upload_next_layer();
    upload_next_layer();
}

void VisionWeightStream::prelude_ready(cudaStream_t compute) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, prelude_event_, 0));
}

void VisionWeightStream::merger_ready(cudaStream_t compute) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, merger_event_, 0));
}

void VisionWeightStream::arrive(std::uint32_t index, cudaStream_t compute) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, uploaded_[index % 2], 0));
    if (next_upload_ == index + 1 && next_upload_ < layout_.layers.size()) {
        CUDA_CHECK(cudaEventRecord(compute_fence_, compute));
        CUDA_CHECK(cudaStreamWaitEvent(device_.transfer_stream, compute_fence_, 0));
        upload_next_layer();
    }
}

void VisionWeightStream::upload_next_layer() {
    if (next_upload_ >= layout_.layers.size()) { return; }
    const std::uint32_t layer = next_upload_++;
    const PinnedRange range   = layout_.layers[layer];
    CUDA_CHECK(cudaMemcpyAsync(slot_[layer % 2], block_.data() + range.offset, range.bytes,
                               cudaMemcpyHostToDevice, device_.transfer_stream));
    CUDA_CHECK(cudaEventRecord(uploaded_[layer % 2], device_.transfer_stream));
    upload_bytes_ += range.bytes;
}

// ---------------------------------------------------------------------------------------------
// VisionOverlaySession

VisionOverlaySession::VisionOverlaySession(DeviceContext& device, VisionResidencyBroker& broker,
                                           const Parameters& parameters,
                                           const VisionWorkspacePlan& window_plan,
                                           PinnedResultPool::Handle result)
    : device_(device), broker_(broker), parameters_(parameters),
      window_plan_(window_plan),
      result_(std::move(result)), completion_(device) {
    if (vision_window_bytes(parameters_, window_plan_) > broker_.window_capacity_bytes()) {
        throw std::logic_error("Vision overlay window plan exceeds the pool window capacity");
    }
    if (result_.bytes().size() < window_plan_.handoff_capacity_bytes) {
        throw std::logic_error("pinned Vision result slot is smaller than the item handoff");
    }
}

VisionOverlaySession::~VisionOverlaySession() {
    if (broker_.submitted_ == this) { broker_.submitted_ = nullptr; }
    if (!pending_) { return; }
    // The encode still owns the borrowed memory and the staging events; wait it out before the
    // weight stream and the window are destroyed. Failures here are not recoverable and must not
    // escape a destructor.
    (void)ninfer::wait_for_stream(encode_stream_);
    (void)ninfer::wait_for_stream(device_.transfer_stream);
    pending_ = false;
    weights_.reset();
    window_.close();
}

const VisionOverlayLayout&
VisionOverlaySession::layout(const qwen3_5::VisionItemControl& control) const {
    return control.modality == PromptModality::Audio ? parameters_.model.audio_overlay().value()
                                                     : parameters_.model.vision_overlay().value();
}

VisionWorkspacePlan
VisionOverlaySession::item_plan(const qwen3_5::VisionItemControl& control) const {
    // Size the window for this item, not the planned maximum: fewer chunks to remap and fewer
    // bytes to restore. The planned window bounds it.
    if (control.encoded_count == 0 || control.encoded_count > window_plan_.max_merged_tokens) {
        throw std::invalid_argument("Vision item exceeds the overlay window budget");
    }
    const auto& config = parameters_.model.config();
    const VisionWorkspacePlan plan =
        control.modality == PromptModality::Audio
            ? plan_audio_workspace(config.audio.value(), parameters_.audio.value(),
                                   static_cast<std::uint32_t>(control.patch_count), 1)
            : plan_vision_window_workspace(config.vision.value(), parameters_.vision.value(),
                                           static_cast<std::uint32_t>(control.encoded_count));
    if (plan.capacity_bytes > window_plan_.capacity_bytes) {
        throw std::invalid_argument("Vision item exceeds the overlay window budget");
    }
    return plan;
}

void VisionOverlaySession::begin(VisionWindow&& window, std::span<const std::uint16_t> patches,
                                 const qwen3_5::VisionItemControl& control,
                                 const VisionWorkspacePlan& item_plan) {
    const VisionOverlayLayout& tower = layout(control);
    const auto& config               = parameters_.model.config();
    const std::size_t staging        = staging_align(tower.staging_bytes);
    window_                   = std::move(window);
    auto* const base          = static_cast<std::byte*>(window_.memory().data);
    const DeviceSpan backing{base + staging, window_.memory().bytes - staging};
    encode_stream_ = window_.tier() == VisionWindow::Tier::KvGranules ? device_.vision_stream
                                                                     : device_.stream;
    weights_.emplace(device_, tower, parameters_.model.pinned_weights(), base);
    weights_->reset(encode_stream_);
    Tensor output = VisionContext::bind_output(backing, item_plan, control.encoded_count);
    if (control.modality == PromptModality::Audio) {
        window_audio_.emplace(weights_->window_parameters(parameters_.audio.value()));
        encode_audio(config.audio.value(), *window_audio_, patches, output, backing, item_plan,
                     encode_stream_, &*weights_);
    } else {
        window_parameters_.emplace(weights_->window_parameters(parameters_.vision.value()));
        const VisionContext context(device_, config.vision.value(), *window_parameters_,
                                    encode_stream_);
        context.encode(VisionItemView{patches, &control}, output, backing, item_plan, &*weights_);
    }
    result_bytes_ = output.bytes();
    if (result_bytes_ > result_.bytes().size()) {
        throw std::logic_error("Vision item embeddings exceed the pinned result slot");
    }
    CUDA_CHECK(cudaMemcpyAsync(result_.bytes().data(), output.data, result_bytes_,
                               cudaMemcpyDeviceToHost, encode_stream_));
    completion_.record(encode_stream_);
    pending_ = true;
}

bool VisionOverlaySession::submit_item(std::span<const std::uint16_t> patches,
                                       const qwen3_5::VisionItemControl& control) {
    if (pending_) { throw std::logic_error("a Vision item is already in flight"); }
    // Early submission is opportunistic: another session's window keeps this item synchronous.
    if (broker_.window_open()) { return false; }
    const VisionWorkspacePlan plan = item_plan(control);
    // Only a KV-funded window may stay open across unit boundaries: a weight-tail window unmaps
    // Text weights, which would stop every other lane.
    std::optional<VisionWindow> borrowed =
        broker_.try_acquire_kv(vision_window_bytes(layout(control), plan));
    if (!borrowed) { return false; }
    window_start_ = Clock::now();
    try {
        begin(std::move(*borrowed), patches, control, plan);
    } catch (...) {
        if (encode_stream_ != nullptr) { (void)ninfer::wait_for_stream(encode_stream_); }
        (void)ninfer::wait_for_stream(device_.transfer_stream);
        pending_ = false;
        weights_.reset();
        window_.close();
        throw;
    }
    broker_.submitted_ = this;
    return true;
}

std::span<const std::byte> VisionOverlaySession::complete_item() {
    if (!pending_) { throw std::logic_error("no Vision item is in flight"); }
    if (window_.open()) { close_window(); }
    pending_ = false;
    return {result_.bytes().data(), result_bytes_};
}

void VisionOverlaySession::close_window() {
    if (broker_.submitted_ == this) { broker_.submitted_ = nullptr; }
    // Both producers into the borrowed extent are drained before it is handed back: the encode on
    // `encode_stream_`, whose completion event is recorded after the result copy, and the layer
    // uploads on the transfer stream. Nothing below enqueues again -- `weights_.reset()` is
    // std::optional's, so it destroys idle events rather than re-entering the member reset() that
    // issues the first two layer copies.
    completion_.synchronize();
    CUDA_CHECK(ninfer::wait_for_stream(device_.transfer_stream));
    stats_.staged_bytes += weights_->uploaded_bytes();
    weights_.reset();
    window_parameters_.reset();
    window_audio_.reset();
    const bool exclusive       = window_.tier() == VisionWindow::Tier::WeightTail;
    const double open_seconds  = window_.open_seconds();
    const std::size_t borrowed = window_.borrowed_bytes();
    window_.close();
    if (broker_.poisoned()) {
        throw std::runtime_error(
            "Vision overlay window failed to return its memory; the model state is no longer "
            "trustworthy");
    }
    stats_.window_seconds += std::chrono::duration<double>(Clock::now() - window_start_).count();
    stats_.evict_seconds += open_seconds;
    stats_.restore_seconds += window_.close_seconds();
    stats_.evicted_bytes += borrowed;
    stats_.windows += 1;
    stats_.exclusive_windows += exclusive ? 1U : 0U;
}

std::span<const std::byte>
VisionOverlaySession::encode_item(std::span<const std::uint16_t> patches,
                                  const qwen3_5::VisionItemControl& control) {
    if (pending_) { throw std::logic_error("a Vision item is already in flight"); }
    const VisionWorkspacePlan plan = item_plan(control);
    window_start_                  = Clock::now();
    VisionWindow window = broker_.acquire(vision_window_bytes(layout(control), plan));
    try {
        begin(std::move(window), patches, control, plan);
    } catch (...) {
        if (encode_stream_ != nullptr) { (void)ninfer::wait_for_stream(encode_stream_); }
        (void)ninfer::wait_for_stream(device_.transfer_stream);
        pending_ = false;
        weights_.reset();
        window_.close();
        throw;
    }
    return complete_item();
}

} // namespace ninfer::models::qwen3_5::execution
