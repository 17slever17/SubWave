#include "transcribe_bridge.h"

#include <transcribe.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>

#ifndef RT_ASR_ENGINE_VERSION
#define RT_ASR_ENGINE_VERSION "transcribe.cpp+rt_asr-abi-1"
#endif

namespace {

constexpr int k_bridge_error_invalid_argument = 1;
constexpr int k_bridge_error_native = 100;
constexpr int k_bridge_error_output_too_small = 2;
constexpr int k_bridge_error_truncated = 3;
constexpr int k_funasr_context_limit = 512;
constexpr int64_t k_funasr_min_audio_limit_ms = 11000;

struct Context {
    struct transcribe_model *model = nullptr;
    struct transcribe_session *session = nullptr;
    std::string language;
    std::mutex run_mutex;

    ~Context() {
        if (session != nullptr) {
            transcribe_session_free(session);
        }
        if (model != nullptr) {
            transcribe_model_free(model);
        }
    }
};

void clear_error(char *err, size_t errcap) {
    if (err != nullptr && errcap > 0) {
        err[0] = '\0';
    }
}

void set_error(char *err, size_t errcap, const char *message) {
    if (err == nullptr || errcap == 0) {
        return;
    }
    std::snprintf(err, errcap, "%s", message != nullptr ? message : "native ASR error");
}

void set_native_error(char *err, size_t errcap, const char *operation, transcribe_status status) {
    if (err == nullptr || errcap == 0) {
        return;
    }
    const char *detail = transcribe_status_string(static_cast<int>(status));
    std::snprintf(err, errcap, "%s failed (%d): %s", operation, static_cast<int>(status),
                  detail != nullptr ? detail : "unknown transcribe.cpp status");
}

bool is_funasr_nano_model(const transcribe_model *model) {
    const char *architecture = transcribe_model_arch_string(model);
    return architecture != nullptr && std::strcmp(architecture, "funasr_nano") == 0;
}

}  // namespace

extern "C" {

int RT_ASR_CALL rt_asr_abi_version(void) {
    return 1;
}

const char *RT_ASR_CALL rt_asr_engine_version(void) {
    return RT_ASR_ENGINE_VERSION;
}

void *RT_ASR_CALL rt_asr_create(const char *model, int threads, const char *device,
                                const char *language, char *err, size_t errcap) {
    clear_error(err, errcap);
    if (model == nullptr || model[0] == '\0' || threads < 0) {
        set_error(err, errcap, "model must be non-empty and threads must be >= 0");
        return nullptr;
    }
    if (device != nullptr && device[0] != '\0' && std::strcmp(device, "cpu") != 0) {
        set_error(err, errcap, "this bridge build supports only explicit device='cpu'");
        return nullptr;
    }

    try {
        auto context = std::make_unique<Context>();
        if (language != nullptr) {
            context->language = language;
        }

        transcribe_status status = transcribe_init_backends_default();
        if (status != TRANSCRIBE_OK) {
            set_native_error(err, errcap, "transcribe_init_backends_default", status);
            return nullptr;
        }

        transcribe_model_load_params load_params;
        transcribe_model_load_params_init(&load_params);
        load_params.backend = TRANSCRIBE_BACKEND_CPU;
        load_params.device = nullptr;
        status = transcribe_model_load_file(model, &load_params, &context->model);
        if (status != TRANSCRIBE_OK) {
            set_native_error(err, errcap, "transcribe_model_load_file", status);
            return nullptr;
        }

        const bool funasr_nano = is_funasr_nano_model(context->model);
        transcribe_session_params session_params;
        transcribe_session_params_init(&session_params);
        session_params.n_threads = threads;
        if (funasr_nano) {
            // The C run API has no separate generation-token override. This
            // context ceiling bounds decoding while preserving the native reserve.
            session_params.n_ctx = k_funasr_context_limit;
        }
        status = transcribe_session_init(context->model, &session_params, &context->session);
        if (status != TRANSCRIBE_OK) {
            set_native_error(err, errcap, "transcribe_session_init", status);
            return nullptr;
        }
        if (funasr_nano) {
            transcribe_session_limits limits;
            transcribe_session_limits_init(&limits);
            status = transcribe_session_get_limits(context->session, &limits);
            if (status != TRANSCRIBE_OK) {
                set_native_error(err, errcap, "transcribe_session_get_limits", status);
                return nullptr;
            }
            if (limits.effective_n_ctx != k_funasr_context_limit ||
                limits.effective_max_audio_ms < k_funasr_min_audio_limit_ms) {
                if (err != nullptr && errcap > 0) {
                    std::snprintf(err, errcap,
                                  "FunASR Nano safety bound unexpected (context=%d, max_audio_ms=%lld)",
                                  limits.effective_n_ctx,
                                  static_cast<long long>(limits.effective_max_audio_ms));
                }
                return nullptr;
            }
        }
        return context.release();
    } catch (const std::bad_alloc &) {
        set_error(err, errcap, "out of memory while creating ASR context");
    } catch (const std::exception &e) {
        set_error(err, errcap, e.what());
    } catch (...) {
        set_error(err, errcap, "unexpected exception while creating ASR context");
    }
    return nullptr;
}

int RT_ASR_CALL rt_asr_transcribe(void *opaque, const float *pcm, int n_samples,
                                  char *out, size_t outcap, char *err, size_t errcap) {
    clear_error(err, errcap);
    if (out != nullptr && outcap > 0) {
        out[0] = '\0';
    }
    if (opaque == nullptr || pcm == nullptr || n_samples <= 0 || out == nullptr || outcap == 0) {
        set_error(err, errcap, "context, PCM, positive sample count, and output buffer are required");
        return k_bridge_error_invalid_argument;
    }

    auto *context = static_cast<Context *>(opaque);
    std::lock_guard<std::mutex> lock(context->run_mutex);
    try {
        transcribe_run_params params;
        transcribe_run_params_init(&params);
        params.language = context->language.empty() ? nullptr : context->language.c_str();
        params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;

        const transcribe_status status = transcribe_run(context->session, pcm, n_samples, &params);
        if (transcribe_was_truncated(context->session)) {
            set_error(err, errcap, "transcription output reached the native generation limit; result discarded");
            return k_bridge_error_truncated;
        }
        if (status != TRANSCRIBE_OK) {
            set_native_error(err, errcap, "transcribe_run", status);
            return k_bridge_error_native + static_cast<int>(status);
        }

        const char *text = transcribe_full_text(context->session);
        if (text == nullptr) {
            set_error(err, errcap, "transcribe_full_text returned null");
            return k_bridge_error_native;
        }
        const size_t text_size = std::strlen(text);
        if (text_size >= outcap) {
            if (err != nullptr && errcap > 0) {
                std::snprintf(err, errcap, "output buffer too small: need %zu bytes including NUL", text_size + 1);
            }
            return k_bridge_error_output_too_small;
        }
        std::memcpy(out, text, text_size + 1);
        return 0;
    } catch (const std::bad_alloc &) {
        set_error(err, errcap, "out of memory during ASR inference");
    } catch (const std::exception &e) {
        set_error(err, errcap, e.what());
    } catch (...) {
        set_error(err, errcap, "unexpected exception during ASR inference");
    }
    return k_bridge_error_native;
}

void RT_ASR_CALL rt_asr_free(void *opaque) {
    delete static_cast<Context *>(opaque);
}

}  // extern "C"
