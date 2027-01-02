#pragma once

// One generation answered over HTTP: preparation, log records, and the whole answer or its
// server-sent events. An endpoint brings the request and an encoder of its protocol.

#include "serve/generation_service.h"
#include "serve/model_registry.h"
#include "serve/request_log.h"

#include <httplib.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

class GenerationEncoder {
public:
    virtual ~GenerationEncoder() = default;

    // The answer of a request that does not stream.
    [[nodiscard]] virtual std::string body(const GenerationOutcome& outcome) = 0;
    [[nodiscard]] virtual const char* body_type() const;

    // The events of one that does; empty text sends nothing.
    [[nodiscard]] virtual std::string start() { return {}; }
    [[nodiscard]] virtual std::string content(const std::string&,
                                              std::span<const ninfer::TokenLogprob>) {
        return {};
    }
    [[nodiscard]] virtual std::string reasoning(const std::string&) { return {}; }
    [[nodiscard]] virtual std::vector<std::string> finish(const GenerationOutcome& outcome) = 0;
    [[nodiscard]] virtual std::string error_event(const ApiError& error);

    // An error before the first byte of the answer.
    virtual void error(httplib::Response& response, const ApiError& error);
};

struct GenerationAnswer {
    const char* endpoint = ""; // the request log's name of it
    GenerationRequest request;
    RequestLogMetadata metadata;
    ModelRegistry::Lease lease;
    std::shared_ptr<GenerationEncoder> encoder;
};

} // namespace ninfer::serve
