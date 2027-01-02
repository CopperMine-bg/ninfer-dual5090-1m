#include "serve/generation_http.h"

#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"

#include <atomic>
#include <cstddef>
#include <exception>
#include <utility>

namespace ninfer::serve {
namespace {

ApiError internal_error(const std::string& message) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = message;
    return error;
}

} // namespace

const char* GenerationEncoder::body_type() const { return kJsonType; }

std::string GenerationEncoder::error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

void GenerationEncoder::error(httplib::Response& response, const ApiError& error) {
    write_openai_error(response, error);
}

void HttpServer::answer_generation(const httplib::Request& req, httplib::Response& res,
                                   GenerationAnswer answer) {
    const std::shared_ptr<GenerationEncoder> encoder = std::move(answer.encoder);
    GenerationService* const service                 = &answer.lease.service();
    const std::uint64_t req_id                       = ++request_seq_;
    const bool streams                               = answer.metadata.stream;
    PreparedRequest prepared;
    const auto refuse = [&](const ApiError& error) {
        record_request_rejected(make_request_rejection_log_context(
            req_id, answer.endpoint, answer.request, answer.metadata, error));
        encoder->error(res, error);
    };
    try {
        prepared = service->prepare(
            answer.request,
            streams ? GenerationConsumerMode::Streaming : GenerationConsumerMode::Aggregate,
            ninfer::GenerationObservationOptions{.phase_timings = true},
            [&req] { return client_disconnected(req); });
        prepared.model_hold = std::make_shared<ModelRegistry::Lease>(std::move(answer.lease));
    } catch (const ApiException& exception) {
        refuse(exception.error());
        return;
    } catch (const std::exception& exception) {
        refuse(internal_error(exception.what()));
        return;
    }
    auto lifecycle = begin_request(make_request_log_context(req_id, answer.endpoint, answer.request,
                                                            answer.metadata, prepared));

    if (!streams) {
        GenerationOutcome outcome;
        try {
            outcome = service->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        } catch (const ApiException& exception) {
            lifecycle->failure(make_generation_request_failure(exception.error()));
            encoder->error(res, exception.error());
            return;
        } catch (const std::exception& exception) {
            lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
            encoder->error(res, internal_error(exception.what()));
            return;
        }
        lifecycle->done(outcome);
        try {
            set_owned_content(res, encoder->body(outcome), encoder->body_type(), prepared.lifetime);
        } catch (const std::exception& exception) {
            lifecycle->response_failure(make_internal_request_failure(
                RequestFailurePhase::ResponseRender, exception.what()));
            encoder->error(res, internal_error(exception.what()));
        }
        return;
    }

    auto stream = std::make_shared<HttpGenerationStream>(std::move(prepared));
    prepare_sse_response(res);
    res.set_chunked_content_provider(
        kEventStreamType,
        [service, stream, encoder, lifecycle](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                sink.done();
                return true;
            }
            SseTransport transport(sink, stream->cancelled);
            const auto send = [&](auto&& render) {
                render_and_write(transport, [&] {
                    std::vector<std::string> events;
                    if (std::string event = render(); !event.empty()) {
                        events.push_back(std::move(event));
                    }
                    return events;
                });
            };
            // A failure after the answer began is the stream's last event.
            const auto fail = [&](const ApiError& error) {
                try {
                    send([&] { return encoder->error_event(error); });
                    sink.done();
                    return true;
                } catch (const std::exception&) { return false; }
            };
            GenerationOutcome outcome;
            try {
                send([&] { return encoder->start(); });
                StreamSink output;
                output.on_content = [&](const std::string& text,
                                        std::span<const ninfer::TokenLogprob> logprobs) {
                    send([&] { return encoder->content(text, logprobs); });
                };
                output.on_reasoning = [&](const std::string& text) {
                    send([&] { return encoder->reasoning(text); });
                };
                output.is_cancelled = [&] { return transport.poll(); };
                outcome             = service->run(stream->prepared, &output);
            } catch (const ClientDisconnected&) {
                lifecycle->failure(
                    make_client_disconnected_failure(RequestFailurePhase::Transport));
                return false;
            } catch (const ResponseRenderFailure& exception) {
                lifecycle->failure(make_internal_request_failure(
                    RequestFailurePhase::ResponseRender, exception.what()));
                return fail(internal_error(exception.what()));
            } catch (const ApiException& exception) {
                lifecycle->failure(make_generation_request_failure(exception.error()));
                return fail(exception.error());
            } catch (const std::exception& exception) {
                lifecycle->failure(make_internal_request_failure(RequestFailurePhase::Generation,
                                                                 exception.what()));
                return fail(internal_error(exception.what()));
            }
            lifecycle->done(outcome);
            try {
                render_and_write(transport, [&] { return encoder->finish(outcome); });
                sink.done();
                return true;
            } catch (const ClientDisconnected&) {
                lifecycle->response_failure(
                    make_client_disconnected_failure(RequestFailurePhase::Transport));
                return false;
            } catch (const std::exception& exception) {
                lifecycle->response_failure(make_internal_request_failure(
                    RequestFailurePhase::ResponseRender, exception.what()));
                return fail(internal_error(exception.what()));
            }
        },
        [stream, lifecycle](bool successful) {
            stream->cancelled.store(true, std::memory_order_release);
            if (!successful || !stream->started.load(std::memory_order_acquire)) {
                lifecycle->failure(
                    make_client_disconnected_failure(RequestFailurePhase::Transport));
            }
        });
}

} // namespace ninfer::serve
