#ifndef RT_ASR_TRANSCRIBE_BRIDGE_H
#define RT_ASR_TRANSCRIBE_BRIDGE_H

#include <stddef.h>

#if defined(_WIN32)
#define RT_ASR_API __declspec(dllexport)
#define RT_ASR_CALL __cdecl
#else
#define RT_ASR_API __attribute__((visibility("default")))
#define RT_ASR_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

RT_ASR_API int RT_ASR_CALL rt_asr_abi_version(void);
RT_ASR_API const char *RT_ASR_CALL rt_asr_engine_version(void);
RT_ASR_API void *RT_ASR_CALL rt_asr_create(const char *model, int threads, const char *device,
                                           const char *language, char *err, size_t errcap);
RT_ASR_API int RT_ASR_CALL rt_asr_transcribe(void *ctx, const float *pcm, int n_samples,
                                             char *out, size_t outcap, char *err, size_t errcap);
RT_ASR_API void RT_ASR_CALL rt_asr_free(void *ctx);

#ifdef __cplusplus
}
#endif

#endif
