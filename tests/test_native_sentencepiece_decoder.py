from __future__ import annotations

from pathlib import Path
import random
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
# Pinned IBM tokenizer.json: Replace(U+2581, space), ByteFallback, Fuse, Strip.
# HF's ByteFallback replaces EACH byte in an invalid contiguous fallback run.
PIECES = ["\u2581", "\u3042\u308b", "v", "<0xE5>", "\u30c1", "\u30e5\u30fc", "\u30d0\u30fc", "\u3055\u3093\u304c", "\u5b9f\u306f", "\u52d5", "\u753b", "\u306b\u304a", "\u91d1", "\u3092", "\u6255", "\u3063\u3066", "\u304f", "\u308c\u308b", "\u3053\u3068\u3092", "\u77e5", "\u3063\u3066"]
CASES = [
    (PIECES, " \u3042\u308bv\ufffd\u30c1\u30e5\u30fc\u30d0\u30fc\u3055\u3093\u304c\u5b9f\u306f\u52d5\u753b\u306b\u304a\u91d1\u3092\u6255\u3063\u3066\u304f\u308c\u308b\u3053\u3068\u3092\u77e5\u3063\u3066"),
    (["\u65e5\u672c\u8a9e"], "\u65e5\u672c\u8a9e"),
    (["<0xE3>", "<0x81>", "<0x82>"], "\u3042"),
    (["<0xF0>", "<0x9F>", "<0x98>", "<0x80>"], "\U0001f600"),
    (["<0xE5>"], "\ufffd"),
    (["<0xE5>", "<0x8F>"], "\ufffd\ufffd"),
    (["<0xE5>", "<0x8F>", "a"], "\ufffd\ufffda"),
    (["<0x61>", "<0xE5>"], "\ufffd\ufffd"),
    (["<0xE5>", "<0xE3>", "<0x81>", "<0x82>"], "\ufffd" * 4),
    (["<0xE5>", "\u30c1"], "\ufffd\u30c1"),
    (["<0xED>", "<0xA0>", "<0x80>"], "\ufffd" * 3),
    (["<0xC0>", "<0xAF>"], "\ufffd" * 2),
    (["<0xF4>", "<0x90>", "<0x80>", "<0x80>"], "\ufffd" * 4),
    (["<0x80>", "a", "<0xBF>"], "\ufffda\ufffd"),
    ([], ""),
]


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    compiler = shutil.which("g++") or ("C:/mingw64/bin/g++.exe" if Path("C:/mingw64/bin/g++.exe").is_file() else None)
    if compiler is None:
        pytest.skip("C++ compiler required for native decoder parity test")
    root = tmp_path_factory.mktemp("byte-fallback")
    source = root / "decoder.cpp"
    source.write_text(r'''
#include "sentencepiece_byte_fallback.h"
#include <iostream>
#include <iomanip>

std::string unhex(const std::string & text) {
    std::string out;
    for (size_t i = 0; i < text.size(); i += 2) out += char(std::stoi(text.substr(i, 2), nullptr, 16));
    return out;
}

int main() {
    std::string line, out, pending;
    while (std::getline(std::cin, line)) {
        if (line[0] == 'b') pending += unhex(line.substr(1));
        else if (line[0] == 't') {
            rt_asr::flush_byte_fallback(out, pending);
            out += unhex(line.substr(1));
        } else {
            rt_asr::flush_byte_fallback(out, pending);
            for (unsigned char byte : out) std::cout << std::hex << std::setw(2) << std::setfill('0') << int(byte);
            std::cout << '\n';
            out.clear();
        }
    }
}
''', encoding="utf-8")
    binary = root / "decoder.exe"
    subprocess.run([compiler, "-std=c++17", "-static", "-I", str(ROOT / "native_asr"), str(source), "-o", str(binary)], check=True, capture_output=True, timeout=60)
    return binary


@pytest.mark.parametrize("pieces,expected", CASES)
def test_native_byte_fallback_matches_hf_fixture(decoder, pieces, expected):
    lines = []
    for piece in pieces:
        if piece.startswith("<0x"):
            lines.append("b" + piece[3:5])
        else:
            lines.append("t" + piece.replace("\u2581", " ").encode("utf-8").hex())
    result = subprocess.run([str(decoder)], input="\n".join([*lines, "end", ""]), text=True, encoding="utf-8", capture_output=True, check=True, timeout=5)
    assert bytes.fromhex(result.stdout.strip()).decode("utf-8") == expected


def test_fixtures_agree_with_official_hf_decoder():
    tokenizers = pytest.importorskip("tokenizers")
    decoder = tokenizers.decoders.Sequence([
        tokenizers.decoders.Replace("\u2581", " "),
        tokenizers.decoders.ByteFallback(), tokenizers.decoders.Fuse(),
    ])
    for pieces, expected in CASES:
        assert decoder.decode(pieces) == expected


def test_byte_run_utf8_validation_matches_hf_for_all_bytes_and_seeded_runs(decoder):
    tokenizers = pytest.importorskip("tokenizers")
    reference = tokenizers.decoders.ByteFallback()
    rng = random.Random(20261024)
    runs = [bytes([value]) for value in range(256)]
    runs.extend(bytes(rng.randrange(256) for _ in range(rng.randrange(9))) for _ in range(512))
    runs.extend(bytes.fromhex(value) for value in ("c280", "dfbf", "e0a080", "ed9fbf", "ee8080", "f0908080", "f48fbfbf"))
    lines = [line for run in runs for line in ("b" + run.hex(), "end")]
    result = subprocess.run([str(decoder)], input="\n".join([*lines, ""]), text=True, encoding="utf-8", capture_output=True, check=True, timeout=10)
    actual = [bytes.fromhex(line).decode("utf-8") for line in result.stdout.splitlines()]
    expected = [reference.decode([f"<0x{value:02X}>" for value in run]) for run in runs]
    assert actual == expected
