// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Subwave contributors
#include <stdint.h>
#include <cpuid.h>

namespace rt_asr_cpu {
static bool supports_xgetbv(uint32_t leaf1_ecx) {
    constexpr uint32_t required = (1u << 26) | (1u << 27);
    return (leaf1_ecx & required) == required;
}

static uint64_t decode_features(uint32_t leaf1_edx, uint32_t leaf1_ecx,
                                uint32_t leaf7_ebx, uint64_t xcr0) {
    uint64_t features = 0;
    if (leaf1_edx & (1u << 26)) features |= UINT64_C(1) << 0;
    if (leaf1_ecx & (1u << 20)) features |= UINT64_C(1) << 1;
    if (leaf1_ecx & (1u << 28)) features |= UINT64_C(1) << 2;
    if (leaf7_ebx & (1u << 5))  features |= UINT64_C(1) << 3;
    if (leaf1_ecx & (1u << 12)) features |= UINT64_C(1) << 4;
    if (leaf1_ecx & (1u << 29)) features |= UINT64_C(1) << 5;
    if (leaf7_ebx & (1u << 8))  features |= UINT64_C(1) << 6;
    if (supports_xgetbv(leaf1_ecx) && (xcr0 & 6u) == 6u) features |= UINT64_C(1) << 7;
    if (leaf1_ecx & 1u) features |= UINT64_C(1) << 8;
    return features;
}
}  // namespace rt_asr_cpu

extern "C" __declspec(dllexport) int rt_asr_cpu_probe_abi_version(void) {
    return 1;
}

extern "C" __declspec(dllexport) uint64_t rt_asr_cpu_probe_features(void) {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    const uint32_t leaf1_ecx = ecx;
    const uint32_t leaf1_edx = edx;
    uint64_t xcr0 = 0;
    if (rt_asr_cpu::supports_xgetbv(leaf1_ecx)) {
        // XGETBV is legal only after both XSAVE and OSXSAVE are reported.
        uint32_t low = 0, high = 0;
        __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
        xcr0 = (static_cast<uint64_t>(high) << 32) | low;
    }
    uint32_t leaf7_ebx = 0;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) leaf7_ebx = ebx;
    return rt_asr_cpu::decode_features(leaf1_edx, leaf1_ecx, leaf7_ebx, xcr0);
}
