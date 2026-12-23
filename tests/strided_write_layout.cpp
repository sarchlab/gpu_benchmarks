// Host check of the strided_write address layout and final-content oracle.
#include "../tier1/strided_write/hip/store_layout.h"

#include <algorithm>
#include <cassert>
#include <set>
#include <vector>

// The kernel's stores in program order, applied to a filled allocation.
static std::vector<uint32_t> run(const StoreLayout &layout, uint32_t writes)
{
    std::vector<uint32_t> words(layout.bytes() / store_bytes, fill_word);
    for (uint32_t round = 0; round < writes; ++round)
        for (uint32_t wave = 0; wave < layout.waves; ++wave)
            for (uint32_t lane = 0; lane < wave_size; ++lane)
                words.at(layout.offset(wave, lane) / store_bytes) = stored_value(lane, round);
    return words;
}

int main()
{
    std::vector<uint32_t> strides{1024, 2048, 4096, 16384, 524288};
    for (uint32_t stride = 0; stride <= 256; stride += 4) strides.push_back(stride);
    assert(strides.size() == 70);
    for (uint32_t stride : {2u, 6u, 260u, 512u, 8192u, 1048576u}) assert(!supported_stride(stride));

    for (unsigned stride = 128; stride <= 32768; stride += 128) {
        const StoreLayout layout{stride, 16, false};
        assert(layout.bytes() == 63 * stride + store_bytes);
        for (unsigned lane = 0; lane < wave_size; ++lane)
            assert(layout.offset(15, lane) == lane * stride);
    }

    size_t largest_image = 0;
    bool lane_gap_at_1024 = false, wave_gap_at_1024 = false;
    for (uint32_t stride : strides) {
        assert(supported_stride(stride));
        for (uint32_t waves : {1u, 2u, 4u, 8u, 16u}) {
            for (bool private_waves : {false, true}) {
                const StoreLayout layout{stride, waves, private_waves};
                assert(layout.bytes() < (size_t(1) << 31));  // offsets stay positive in 32 bits
                assert(layout.pitch() % line_bytes == 0 && (private_waves || layout.pitch() == 0));
                std::set<uint32_t> offsets;
                for (uint32_t wave = 0; wave < waves; ++wave) {
                    for (uint32_t lane = 0; lane < wave_size; ++lane) {
                        const uint32_t offset = layout.offset(wave, lane);
                        assert(offset % store_bytes == 0 && offset + store_bytes <= layout.bytes());
                        assert(offset == wave * layout.pitch() + lane * stride);  // as the kernel adds
                        offsets.insert(offset);
                    }
                    // A private wave ends in an earlier line than the next begins.
                    if (private_waves && wave + 1 < waves)
                        assert((layout.offset(wave, wave_size - 1) + store_bytes - 1) / line_bytes <
                               layout.offset(wave + 1, 0) / line_bytes);
                }
                assert(offsets.size() == (private_waves ? waves : 1) * (stride ? wave_size : 1));

                for (uint32_t lane = 0; lane < wave_size; ++lane) {
                    assert(final_value_ok(layout, lane, 512, stored_value(lane, 511)));
                    assert(!final_value_ok(layout, lane, 512, stored_value(lane, 510)));
                    assert(!final_value_ok(layout, lane, 512, fill_word));
                    // Only a broadcast admits another lane's value.
                    assert(final_value_ok(layout, lane, 512, stored_value(lane ^ 1, 511)) == (stride == 0));
                }
                // The whole-image oracle. Images at the five large strides reach
                // 504 MiB, so those are replayed for one loop count.
                for (uint32_t writes : {1u, 8u, 64u, 512u}) {
                    if (stride > 256 && writes != 512) continue;
                    std::vector<uint32_t> words = run(layout, writes);
                    assert(first_wrong_word(layout, writes, words.data()) == -1);
                    const size_t last = layout.offset(waves - 1, wave_size - 1) / store_bytes;
                    assert(last == words.size() - 1);
                    largest_image = std::max(largest_image, layout.bytes());
                    const auto rejects = [&](size_t word, uint32_t value) {
                        const uint32_t correct = words[word];
                        words[word] = value;
                        assert(first_wrong_word(layout, writes, words.data()) == ptrdiff_t(word));
                        words[word] = correct;
                    };

                    // A store of the last wave that never landed, or landed from an earlier round.
                    rejects(last, fill_word);
                    rejects(last, words[last] - 1);

                    // A store between two lanes, in the first wave and in the last.
                    const uint32_t stray = stored_value(0, writes - 1);
                    if (stride > store_bytes) {
                        rejects(1, stray);
                        rejects((layout.offset(waves - 1, wave_size - 2) + stride / 2) / store_bytes, stray);
                        lane_gap_at_1024 |= stride == 1024;
                    }
                    // A store between two private waves: just past the first, just before the last.
                    if (private_waves && waves > 1 && layout.pitch() > layout.span()) {
                        rejects(layout.span() / store_bytes, stray);
                        rejects(layout.offset(waves - 1, 0) / store_bytes - 1, stray);
                        wave_gap_at_1024 |= stride == 1024;
                    }
                }
                // At a broadcast any lane of the last round may win.
                if (stride == 0) {
                    std::vector<uint32_t> words = run(layout, 8);
                    words[0] = stored_value(17, 7);
                    assert(first_wrong_word(layout, 8, words.data()) == -1);
                    words[0] = stored_value(17, 6);
                    assert(first_wrong_word(layout, 8, words.data()) == 0);
                }
            }
        }
    }
    // Neither the stride-1024 gaps nor the largest layout was skipped:
    // 16 private waves at 524288 bytes.
    assert(lane_gap_at_1024 && wave_gap_at_1024);
    assert(largest_image == 15 * size_t(33030272) + 33030148);
}
