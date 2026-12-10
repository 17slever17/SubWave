#pragma once

#include <cstdint>
#include <string>

namespace rt_asr {

inline bool valid_fallback_utf8(const std::string & bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[i++]);
        if (lead < 0x80) continue;
        int extra;
        uint32_t codepoint;
        uint32_t minimum;
        if (lead >= 0xC2 && lead <= 0xDF) {
            extra = 1; codepoint = lead & 0x1F; minimum = 0x80;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            extra = 2; codepoint = lead & 0x0F; minimum = 0x800;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            extra = 3; codepoint = lead & 0x07; minimum = 0x10000;
        } else {
            return false;
        }
        if (bytes.size() - i < static_cast<size_t>(extra)) return false;
        while (extra-- > 0) {
            const auto next = static_cast<unsigned char>(bytes[i++]);
            if ((next & 0xC0) != 0x80) return false;
            codepoint = (codepoint << 6) | (next & 0x3F);
        }
        if (codepoint < minimum || codepoint > 0x10FFFF ||
            (codepoint >= 0xD800 && codepoint <= 0xDFFF)) return false;
    }
    return true;
}

inline void flush_byte_fallback(std::string & out, std::string & bytes) {
    // HF tokenizers ByteFallback validates each complete contiguous byte run.
    // One invalid byte makes the WHOLE run one U+FFFD per byte, not lossy UTF-8.
    if (valid_fallback_utf8(bytes)) {
        out.append(bytes);
    } else {
        for (size_t i = 0; i < bytes.size(); ++i) out.append("\xEF\xBF\xBD");
    }
    bytes.clear();
}

}  // namespace rt_asr
