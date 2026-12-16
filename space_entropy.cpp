// Symbol Elimination Archiver, Mode 20 (SE20 version 9).
// All codec code in this project belongs to the version 9 encoder/decoder.
#include "libsais/libsais.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Count = std::uint64_t;
using Bytes = std::vector<unsigned char>;

constexpr auto maximum_input_size = std::numeric_limits<std::int32_t>::max();
constexpr std::string_view archive_magic = "SE20";
constexpr unsigned archive_version = 9;
constexpr unsigned adaptive_offsets = 1;
constexpr unsigned predict_one_runs = 4;
constexpr unsigned pool_specific_predictors = 8;
constexpr unsigned default_options = adaptive_offsets | predict_one_runs | pool_specific_predictors;
constexpr unsigned minimum_threshold = 3;
constexpr unsigned maximum_threshold = 18;
constexpr unsigned maximum_pools = 32;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Exclusive stage timings. Enter and leave a phase at each coarse boundary.
enum class EncodingPhase {
    read, bwt, order, runs, threshold, regions, literals,
    coding, headers, framing, write, other, count
};

struct EncodingTimes {
    using Clock = std::chrono::steady_clock;
    std::array<double, static_cast<std::size_t>(EncodingPhase::count)> seconds{};
    EncodingPhase phase = EncodingPhase::other;
    Clock::time_point last = Clock::now();

    void switch_to(EncodingPhase next) {
        const auto now = Clock::now();
        seconds[static_cast<std::size_t>(phase)] += std::chrono::duration<double>(now - last).count();
        last = now;
        phase = next;
    }
};

EncodingTimes* encoding_times = nullptr;

bool encoding_phase_is(EncodingPhase phase) {
    return encoding_times && encoding_times->phase == phase;
}

class EncodingStage {
    EncodingTimes* times;
    EncodingPhase previous = EncodingPhase::other;

public:
    explicit EncodingStage(EncodingPhase phase, bool enabled = true)
        : times(enabled ? encoding_times : nullptr) {
        if (times) {
            previous = times->phase;
            times->switch_to(phase);
        }
    }
    ~EncodingStage() {
        if (times) times->switch_to(previous);
    }
    EncodingStage(const EncodingStage&) = delete;
    EncodingStage& operator=(const EncodingStage&) = delete;
};

class EncodingTimingReport {
    EncodingTimes times;
    bool enabled;

public:
    explicit EncodingTimingReport(bool active) : enabled(active) {
        if (enabled) encoding_times = &times;
    }
    ~EncodingTimingReport() {
        if (!enabled) return;
        times.switch_to(times.phase);
        encoding_times = nullptr;
        constexpr std::array<const char*, static_cast<std::size_t>(EncodingPhase::count)> names{
            "Input read", "Cyclic BWT", "Frequency count and symbol ordering",
            "Run extraction and residual filtering", "Threshold selection",
            "Regional model selection", "Literal model selection",
            "Arithmetic coding and predictors", "Model headers and selectors",
            "Archive framing and packing", "Output write", "Other setup and cleanup"
        };
        const auto flags = std::cout.flags();
        const auto precision = std::cout.precision();
        std::cout << "Encoding stages (exclusive wall time):\n" << std::fixed << std::setprecision(3);
        double total = 0;
        for (std::size_t i = 0; i < times.seconds.size(); ++i) {
            total += times.seconds[i];
            if (times.seconds[i] > 0) {
                std::cout << names[i] << ": " << times.seconds[i] * 1000 << " ms\n";
            }
        }
        std::cout << "Total encoding command: " << total * 1000 << " ms\n";
        std::cout.flags(flags);
        std::cout.precision(precision);
    }
};

// Elias-delta code length for a positive integer.
Count delta_bits(Count value) {
    if (value == 0) throw std::invalid_argument("Delta coding requires a positive integer.");
    Count width = 0, width_width = 0;
    for (Count x = value; x; x >>= 1) ++width;
    for (Count x = width; x; x >>= 1) ++width_width;
    return width + 2 * width_width - 2;
}

// Positive Fib2 weights F2=1 through F93, the largest that fits in Count.
constexpr auto fib_weights = [] {
    std::array<Count, 92> w{1, 2};
    for (std::size_t i = 2; i < w.size(); ++i) w[i] = w[i-1] + w[i-2];
    return w;
}();

// MSB-first bit packing. Payloads can start at any bit in the archive.
struct PackedBits {
    std::vector<unsigned char> data;
    Count size = 0;
    void bit(bool b) {
        if ((size & 7) == 0) data.push_back(0);
        if (b) data.back() |= static_cast<unsigned char>(128u >> (size & 7));
        ++size;
    }
    void byte(unsigned char value) {
        const unsigned used = size % 8;
        if (used == 0) data.push_back(value);
        else {
            data.back() |= value >> used;
            data.push_back(static_cast<unsigned char>(value << (8 - used)));
        }
        size += 8;
    }
    // The arithmetic payload starts on a byte boundary in its own buffer.
    void word64(std::uint64_t value) {
        const unsigned char bytes[] = {
            static_cast<unsigned char>(value >> 56), static_cast<unsigned char>(value >> 48),
            static_cast<unsigned char>(value >> 40), static_cast<unsigned char>(value >> 32),
            static_cast<unsigned char>(value >> 24), static_cast<unsigned char>(value >> 16),
            static_cast<unsigned char>(value >> 8), static_cast<unsigned char>(value)
        };
        data.insert(data.end(), bytes, bytes + sizeof(bytes));
        size += 64;
    }
    void fixed(Count x, unsigned width) {
        if (width > 64) throw std::invalid_argument("Bit field exceeds 64 bits");
        while (width >= 8) {
            width -= 8;
            byte(static_cast<unsigned char>(x >> width));
        }
        while (width) bit((x >> --width) & 1);
    }
    void delta(Count x) {
        if (!x) throw std::invalid_argument("delta(0)");
        unsigned width = 0, prefix = 0;
        for (Count v = x; v; v >>= 1) ++width;
        for (unsigned v = width; v; v >>= 1) ++prefix;
        fixed(0, prefix - 1);
        fixed(width, prefix);
        fixed(x, width - 1);
    }
    void append(const PackedBits& other) {
        const Count whole = other.size / 8;
        if ((size & 7) == 0) {
            data.insert(data.end(), other.data.begin(), other.data.begin() + whole);
            size += whole * 8;
        } else {
            for (Count i = 0; i < whole; ++i) byte(other.data[i]);
        }
        for (Count i = whole * 8; i < other.size; ++i)
            bit(other.data[i / 8] & (128u >> (i & 7)));
    }
};

// Checked MSB-first reader used by the archive decoder. The archive has a
// byte-level magic/version/mode prefix; its payload is the bitstream below.
struct BitReader {
    const std::vector<unsigned char>& data;
    Count position = 0;
    Count size;
    BitReader(const std::vector<unsigned char>& bytes, Count bit_count)
        : data(bytes), size(bit_count) {}
    bool bit() {
        if (position >= size) throw std::runtime_error("Unexpected end of archive bitstream.");
        const bool value = (data[position / 8] & (128u >> (position & 7))) != 0;
        ++position;
        return value;
    }
    unsigned char byte() {
        if (size - position < 8) throw std::runtime_error("Truncated archive byte.");
        const auto index = position / 8;
        const unsigned used = position % 8;
        position += 8;
        if (!used) return data[index];
        return static_cast<unsigned char>((data[index] << used) | (data[index + 1] >> (8 - used)));
    }
    Count fixed(unsigned width) {
        if (width > 64 || position > size || width > size - position)
            throw std::runtime_error("Truncated or oversized bit field.");
        Count value = 0;
        while (width) {
            const unsigned take = std::min(width, 8u - unsigned(position & 7));
            const unsigned chunk = (data[position / 8] >> (8 - unsigned(position & 7) - take)) & ((1u << take) - 1);
            value = (value << take) | chunk;
            position += take;
            width -= take;
        }
        return value;
    }
    Count fib2() {
        Count value = 0;
        bool previous = false;
        for (std::size_t i = 0; ; ++i) {
            const bool digit = bit();
            if (previous && digit) return value;
            if (i == fib_weights.size())
                throw std::runtime_error("Unterminated Fib2 integer.");
            if (digit) {
                if (fib_weights[i] > std::numeric_limits<Count>::max() - value)
                    throw std::runtime_error("Fib2 integer overflow.");
                value += fib_weights[i];
            }
            previous = digit;
        }
    }
    Count delta() {
        unsigned zeros = 0;
        while (!bit()) {
            if (++zeros >= 64) throw std::runtime_error("Invalid Elias-delta integer.");
        }
        Count width = 1;
        for (unsigned i = 0; i < zeros; ++i) width = (width << 1) | bit();
        if (width > 64) throw std::runtime_error("Elias-delta integer is too large.");
        Count value = 1;
        for (unsigned i = 1; i < width; ++i) value = (value << 1) | bit();
        return value;
    }
};

unsigned fib2_digits(Count value) {
    if (!value) throw std::overflow_error("Fib2 frequency overflow.");
    return std::upper_bound(fib_weights.begin(), fib_weights.end(), value) - fib_weights.begin();
}

Count frequency_header_bits(const std::vector<std::vector<Count>>& tables) {
    Count bits = 0;
    for (const auto& row : tables)
        for (Count f : row) bits += fib2_digits(f + 1) + 1;
    return bits;
}

void write_fib2_frequency(PackedBits& out, Count f) {
    Count value = f + 1;
    const unsigned digits = fib2_digits(value);
    std::array<bool, fib_weights.size()> selected{};
    for (unsigned i = digits; i-- > 0;) {
        if (value >= fib_weights[i]) {
            value -= fib_weights[i];
            selected[i] = true;
        }
    }
    for (unsigned i = 0; i < digits; ++i) out.bit(selected[i]);
    out.bit(true);
}

unsigned run_exponent(Count x) {
    unsigned exponent = 0;
    while (x >>= 1) ++exponent;
    return exponent;
}

Count primary_index_bits(std::size_t length) {
    Count bits = 0;
    for (std::size_t v = length == 0 ? 0 : length - 1; v; v >>= 1) ++bits;
    return bits;
}

struct BWTResult {
    Bytes text;
    std::size_t primary = 0;
};

// The input is a single cyclic block. The primary row is zero-based.
BWTResult cyclic_bwt(const Bytes& text) {
    EncodingStage timing(EncodingPhase::bwt);
    if (text.empty()) return {};
    const auto n = static_cast<std::int32_t>(text.size());
    std::vector<std::int32_t> workspace(text.size());
    BWTResult result;
    result.text.resize(text.size());
    const auto row = libsais_bwt_cyclic(text.data(), result.text.data(), workspace.data(), n, 0, nullptr);
    require(row >= 0, "libsais cyclic BWT construction failed");
    result.primary = static_cast<std::size_t>(row);
    return result;
}

Bytes inverse_cyclic_bwt(const Bytes& last, std::size_t primary) {
    const auto n = last.size();
    if (!n) return {};
    require(primary < n, "BWT primary index is out of range");
    // The inverse API needs a workspace of n + 1 indices.
    std::vector<std::int32_t> workspace(n + 1);
    Bytes text(n);
    const auto status = libsais_unbwt_cyclic(last.data(), text.data(), workspace.data(),
                                           static_cast<std::int32_t>(n), nullptr,
                                           static_cast<std::int32_t>(primary));
    require(status == 0, "libsais cyclic inverse BWT failed");
    return text;
}

std::vector<unsigned> elimination_order(const std::array<Count, 256>& frequencies) {
    EncodingStage encoding_phase(EncodingPhase::order, true);
    std::vector<unsigned int> order;
    for (unsigned int c = 0; c < 256; ++c)
        if (frequencies[c] != 0) order.push_back(c);
    std::sort(order.begin(), order.end(), [&](unsigned int a, unsigned int b) {
        return frequencies[a] != frequencies[b]
            ? frequencies[a] < frequencies[b]
            : a < b;
    });
    return order;
}

// Position in symbol r's filtered stream is the number of preceding bytes
// with elimination rank >= r. A Fenwick tree counts the earlier ranks.
struct Stream {
    std::array<std::vector<Count>, 2> runs;
    Count end = 0;
    Count ones = 0;
    bool starts_with_one = false;
};

std::vector<Stream> extract_run_streams(const std::vector<unsigned char>& bwt,
        const std::array<Count, 256>& frequencies, const std::vector<unsigned>& order) {
    EncodingStage encoding_phase(EncodingPhase::runs, true);
    std::array<unsigned, 256> ranks{};
    for (unsigned r = 0; r < order.size(); ++r) ranks[order[r]] = r;
    std::vector<Stream> streams(order.size());
    std::array<Count, 257> tree{};
    Count seen = 0;
    for (auto byte : bwt) {
        const unsigned r = ranks[byte];
        // Subtract previously seen bytes eliminated before this symbol.
        // The result is the current byte's zero-based position at stage r.
        Count position = seen++;
        for (unsigned i = r; i; i &= i - 1) position -= tree[i];
        for (unsigned i = r + 1; i <= order.size(); i += i & -i) ++tree[i];
        auto& stream = streams[r];
        if (position == 0) stream.starts_with_one = true;
        // A positive gap closes the current one-run and starts a zero-run.
        // A byte at stream.end extends the current one-run across any
        // intervening bytes that were eliminated before stage r.
        if (position > stream.end) {
            if (stream.ones) stream.runs[1].push_back(stream.ones);
            stream.ones = 0;
            stream.runs[0].push_back(position - stream.end);
        }
        ++stream.ones;
        stream.end = position + 1;
    }
    // Close the final one-run and record any zeros through the end of each
    // filtered stage, whose length comes from the elimination histogram.
    Count remaining = bwt.size();
    for (unsigned r = 0; r < order.size(); ++r) {
        auto& stream = streams[r];
        stream.runs[1].push_back(stream.ones);
        if (remaining > stream.end) stream.runs[0].push_back(remaining - stream.end);
        remaining -= frequencies[order[r]];
    }
    return streams;
}

constexpr unsigned runs_per_block(unsigned bit, Count runs) {
    if (runs < 3000) return 40;
    unsigned zero_block = 160;
    if (runs < 30000) zero_block = 40;
    else if (runs < 150000) zero_block = 80;
    else if (runs <= 1000000) zero_block = 120;
    return zero_block + 40 * bit;
}

unsigned pool_limit(Count runs) {
    const auto estimate = static_cast<unsigned>(std::sqrt(static_cast<long double>(runs)) / 10.0L);
    return std::clamp(estimate, 1u, maximum_pools);
}

// Shared across the candidate table counts for one tokenization.
struct RegionHistograms {
    std::vector<std::pair<unsigned, unsigned>> bins;
    std::vector<std::size_t> offsets{0};
    std::vector<std::pair<double, std::size_t>> means;

    RegionHistograms() = default;
    RegionHistograms(const std::vector<unsigned>& tokens, unsigned alphabet, unsigned block_length) {
        std::vector<unsigned> counts(alphabet, 0), seen;
        for (std::size_t begin = 0; begin < tokens.size();) {
            const auto length = std::min<std::size_t>(block_length, tokens.size() - begin);
            unsigned sum = 0;
            for (std::size_t i = begin; i < begin + length; ++i) {
                const unsigned token = tokens[i];
                if (counts[token]++ == 0) seen.push_back(token);
                sum += token;
            }
            means.emplace_back(static_cast<double>(sum) / length, means.size());
            for (unsigned token : seen) {
                bins.emplace_back(token, counts[token]);
                counts[token] = 0;
            }
            seen.clear();
            offsets.push_back(bins.size());
            begin += length;
        }
        std::sort(means.begin(), means.end());
    }
};

struct RunModel {
    unsigned threshold = 0;
    std::vector<std::vector<Count>> frequencies;
    std::vector<unsigned> choices;
    double estimate = std::numeric_limits<double>::infinity();
};

// The preliminary logarithmic tokens are used only to fit the pools.
unsigned partition_token(Count length, unsigned threshold) {
    if (length <= threshold) return static_cast<unsigned>(length - 1);
    return threshold + run_exponent(length - threshold);
}

// Five base-K digits fit in a Count for all supported K (2..32).
unsigned selector_width(unsigned tables, std::size_t digits) {
    Count range = 1;
    for (std::size_t j = 0; j < digits; ++j) range *= tables;
    return run_exponent(range - 1) + 1;
}

double table_bits_estimate(const std::vector<Count>& f) {
    double bits = 0;
    Count total = 0;
    unsigned distinct = 0;
    double log_factorials = 0;
    for (Count n : f) {

        total += n;
        distinct += n != 0;
        if (n > 1) log_factorials += std::lgamma(double(n) + 1);
    }
    if (distinct > 1) {
        const double ideal = (std::lgamma(double(total) + 1) - log_factorials) / std::log(2.0);
        const double payload = std::max(0.0, ideal) + 1; // Estimate coder termination.
        bits += payload + delta_bits(static_cast<Count>(payload));
    }
    return bits;
}

double model_bits_estimate(const RunModel& model, unsigned limit, Count literals) {
    const unsigned tables = model.frequencies.size();
    const auto alphabet = model.frequencies.front().size();
    double bits = double(literals) + 4 + delta_bits(alphabet - model.threshold + 1);
    if (tables > 1) {
        bits += tables - 2 + (tables < limit);
        const auto groups = model.choices.size();
        bits += double(groups / 5) * selector_width(tables, 5);
        if (groups % 5) bits += selector_width(tables, groups % 5);
    }
    for (const auto& f : model.frequencies) bits += table_bits_estimate(f);
    bits += frequency_header_bits(model.frequencies);
    return bits;
}

RunModel fit_regions(unsigned alphabet, unsigned threshold, unsigned tables,
                     const RegionHistograms& regions, const RunModel* initial = nullptr) {
    const auto groups = regions.means.size();
    const unsigned passes = initial ? 1 : 4;
    std::vector<unsigned> choice(groups);
    if (initial) {
        choice = initial->choices;
    } else {
        for (unsigned k = 0; k < tables; ++k) {
            const auto boundary = [&](unsigned j) {
                return groups / tables * j + (groups % tables) * j / tables;
            };
            for (auto i = boundary(k); i < boundary(k + 1); ++i) choice[regions.means[i].second] = k;
        }
    }
    std::vector<std::vector<Count>> freq(tables);
    for (unsigned pass = 0; ; ++pass) {
        for (auto& f : freq) f.assign(alphabet, 0);
        for (std::size_t g = 0; g < groups; ++g) {
            auto& target = freq[choice[g]];
            for (auto i = regions.offsets[g]; i < regions.offsets[g+1]; ++i) {
                const auto [token, count] = regions.bins[i];
                target[token] += count;
            }
        }
        if (pass == passes) break;
        // Smoothed costs are used only during table assignment.
        std::vector<std::vector<double>> costs(tables);
        for (unsigned k = 0; k < tables; ++k) {
            double total = std::accumulate(freq[k].begin(), freq[k].end(), 0.0) + 0.5 * alphabet;
            for (Count n : freq[k]) costs[k].push_back(-std::log2((n + 0.5) / total));
        }
        bool changed = false;
        std::vector<double> score(tables);
        for (std::size_t g = 0; g < groups; ++g) {
            for (unsigned k = 0; k < tables; ++k) {
                double estimate = 0;
                for (auto i = regions.offsets[g]; i < regions.offsets[g+1]; ++i) {
                    const auto [token, count] = regions.bins[i];
                    estimate += count * costs[k][token];
                }
                score[k] = estimate;
            }
            unsigned next = std::min_element(score.begin(), score.begin() + tables) - score.begin();
            changed |= choice[g] != next;
            choice[g] = next;
        }
        if (!changed) break;
    }
    RunModel model;
    model.threshold = threshold;
    model.frequencies = std::move(freq);
    model.choices = std::move(choice);
    return model;
}

struct RegionalSplit {
    std::vector<std::size_t> groups;
    RunModel children;
    double saving = -std::numeric_limits<double>::infinity();
};

RegionalSplit propose_split(std::vector<std::size_t> groups, const RegionHistograms& all,
                            const std::vector<Count>& parent, unsigned threshold) {
    RegionalSplit split;
    split.groups = std::move(groups);
    if (split.groups.size() < 2) return split;
    RegionHistograms subset;
    for (auto g : split.groups) {
        subset.bins.insert(subset.bins.end(), all.bins.begin() + all.offsets[g],
                           all.bins.begin() + all.offsets[g + 1]);
        subset.offsets.push_back(subset.bins.size());
        // Members already follow the parent's mean-token order.
        subset.means.emplace_back(0, subset.means.size());
    }
    split.children = fit_regions(parent.size(), threshold, 2, subset);
    const auto& choices = split.children.choices;
    const auto right = std::count(choices.begin(), choices.end(), 1u);
    if (right && static_cast<std::size_t>(right) < choices.size())
        split.saving = double(frequency_header_bits({parent})) - frequency_header_bits(split.children.frequencies)
                       + table_bits_estimate(parent) - table_bits_estimate(split.children.frequencies[0])
                       - table_bits_estimate(split.children.frequencies[1]);
    return split;
}

RunModel grow_tables(RunModel best, const RegionHistograms& regions, unsigned limit,
                     unsigned framing_limit, Count literals) {
    RunModel current = best;
    current.choices.assign(regions.means.size(), 0);
    std::vector<std::size_t> groups;
    for (const auto& entry : regions.means) groups.push_back(entry.second);
    std::vector<RegionalSplit> splits;
    splits.push_back(propose_split(std::move(groups), regions, current.frequencies[0], current.threshold));
    while (current.frequencies.size() < limit) {
        auto winner = std::max_element(splits.begin(), splits.end(),
            [](const RegionalSplit& a, const RegionalSplit& b) { return a.saving < b.saving; });
        if (!std::isfinite(winner->saving)) break;
        const unsigned left = static_cast<unsigned>(winner - splits.begin());
        const unsigned right = static_cast<unsigned>(splits.size());
        std::array<std::vector<std::size_t>, 2> members;
        for (std::size_t i = 0; i < winner->groups.size(); ++i) {
            const auto side = winner->children.choices[i];
            const auto g = winner->groups[i];
            current.choices[g] = side ? right : left;
            members[side].push_back(g);
        }
        current.frequencies[left] = std::move(winner->children.frequencies[0]);
        current.frequencies.push_back(std::move(winner->children.frequencies[1]));
        current.estimate = model_bits_estimate(current, framing_limit, literals);
        if (current.estimate < best.estimate) best = current;
        if (current.frequencies.size() == limit) break;
        splits[left] = propose_split(std::move(members[0]), regions, current.frequencies[left], current.threshold);
        splits.push_back(propose_split(std::move(members[1]), regions, current.frequencies[right], current.threshold));
    }
    return best;
}

RunModel fit_pool_partition(const std::vector<Count>& runs, unsigned threshold, unsigned limit,
                            unsigned framing_limit, unsigned block_length) {
    EncodingStage timing(EncodingPhase::regions, !encoding_phase_is(EncodingPhase::threshold));
    std::vector<unsigned> tokens;
    tokens.reserve(runs.size());
    std::vector<Count> frequencies(threshold, 0);
    Count literals = 0;
    for (Count length : runs) {
        const unsigned token = partition_token(length, threshold);
        if (token >= frequencies.size()) frequencies.resize(token + 1);
        ++frequencies[token];
        if (token >= threshold) literals += token - threshold;
        tokens.push_back(token);
    }
    const unsigned alphabet = static_cast<unsigned>(frequencies.size());
    RunModel best;
    best.threshold = threshold;
    best.frequencies.push_back(std::move(frequencies));
    best.estimate = model_bits_estimate(best, framing_limit, literals);
    const RegionHistograms regions(tokens, alphabet, block_length);
    best = grow_tables(std::move(best), regions, limit, framing_limit, literals);
    const unsigned pools = static_cast<unsigned>(best.frequencies.size());
    if (pools > 1) {
        auto refined = fit_regions(alphabet, threshold, pools, regions, &best);
        refined.estimate = model_bits_estimate(refined, framing_limit, literals);
        if (refined.estimate < best.estimate) best = std::move(refined);
    }
    return best;
}

constexpr uint64_t probability_total = uint64_t(1) << 24;

unsigned common_prefix(uint64_t low, uint64_t high) {
    uint32_t different = static_cast<uint32_t>(low ^ high);
    if (!different) return 32;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_clz(different));
#else
    unsigned width = 0;
    while (!(different & 0x80000000u)) { ++width; different <<= 1; }
    return width;
#endif
}

// 32-bit arithmetic interval, 64-bit products and 64-bit output buffering.
class Encoder {
    uint64_t low = 0, high = 0xffffffffULL, pending = 0, buffer = 0;
    unsigned used = 0;
    void append_bits(uint64_t value, unsigned width) {
        while (width) {
            unsigned take = std::min(width, 64 - used);
            width -= take;
            uint64_t chunk = value >> width;
            if (take < 64) chunk &= (uint64_t(1) << take) - 1;
            buffer = take == 64 ? chunk : (buffer << take) | chunk;
            used += take;
            if (used == 64) { output.word64(buffer); used = 0; buffer = 0; }
        }
    }
    void emit(bool bit) {
        append_bits(bit, 1);
        while (pending) {
            unsigned take = static_cast<unsigned>(std::min<uint64_t>(pending, 64));
            append_bits(bit ? 0 : ~uint64_t(0), take); pending -= take;
        }
    }
    void emit_prefix(uint64_t prefix, unsigned width) {
        if (pending) { emit(prefix >> (width - 1)); --width; }
        append_bits(prefix, width);
    }

public:
    PackedBits output;
    void interval(uint64_t begin, uint64_t end, uint64_t total) {
        require(begin < end && end <= total && total <= probability_total, "Invalid coding interval");
        uint64_t span = high - low + 1;
        high = low + span * end / total - 1;
        low += span * begin / total;
        // All values in the new interval share these leading bits. Emit the
        // entire prefix into the 64-bit output buffer before renormalizing.
        unsigned width = common_prefix(low, high);
        if (width) {
            emit_prefix(low >> (32 - width), width);
            low = (low << width) & 0xffffffffULL;
            high = ((high << width) & 0xffffffffULL) | ((uint64_t(1) << width) - 1);
        }
        while (low >= 0x40000000ULL && high < 0xc0000000ULL) {
            ++pending; low = 2 * (low - 0x40000000ULL); high = 2 * (high - 0x40000000ULL) + 1;
        }
    }

    PackedBits finish() {
        ++pending; emit(low >= 0x40000000ULL);
        while (used >= 8) { used -= 8; output.byte(static_cast<unsigned char>(buffer >> used)); }
        output.fixed(buffer, used);
        return std::move(output);
    }
};

// A bounded view of the framed payload. Lookahead reads virtual zero bits.
class PayloadReader {
    const std::vector<unsigned char>& data;
    Count position, end;
    uint64_t buffer = 0;
    unsigned available = 0, padding = 0;
public:
    explicit PayloadReader(BitReader& archive) : data(archive.data) {
        Count length = archive.delta();
        require(length <= archive.size - archive.position, "Truncated arithmetic payload");
        position = archive.position; end = position + length; archive.position = end;
    }
    uint64_t read(unsigned width) {
        while (available < width) {
            unsigned take = 8;
            uint64_t chunk = 0;
            if (position < end) {
                take = static_cast<unsigned>(std::min<Count>(8, end - position));
                size_t byte = position / 8;
                unsigned pair = unsigned(data[byte]) << 8;
                if (byte + 1 < data.size()) pair |= data[byte + 1];
                chunk = (pair >> (16 - unsigned(position & 7) - take)) & ((1u << take) - 1);
                position += take;
            } else {
                padding += take;
                require(padding <= 40, "Arithmetic lookahead exceeded precision");
            }
            buffer = (buffer << take) | chunk; available += take;
        }
        available -= width;
        return (buffer >> available) & ((uint64_t(1) << width) - 1);
    }
};

class Decoder {
    PayloadReader input;
    uint64_t low = 0, high = 0xffffffffULL, value = 0;
public:
    explicit Decoder(BitReader& archive) : input(archive) { value = input.read(32); }
    uint64_t position(uint64_t total) const {
        return ((value - low + 1) * total - 1) / (high - low + 1);
    }
    bool uniform_bit() {
        bool upper = value >= low + (high - low + 1) / 2;
        interval(upper, unsigned(upper) + 1, 2);
        return upper;
    }
    void interval(uint64_t begin, uint64_t end, uint64_t total) {
        uint64_t span = high - low + 1;
        high = low + span * end / total - 1;
        low += span * begin / total;
        unsigned width = common_prefix(low, high);
        if (width) {
            low = (low << width) & 0xffffffffULL;
            high = ((high << width) & 0xffffffffULL) | ((uint64_t(1) << width) - 1);
            value = ((value << width) & 0xffffffffULL) | input.read(width);
        }
        while (low >= 0x40000000ULL && high < 0xc0000000ULL) {
            low = 2 * (low - 0x40000000ULL); high = 2 * (high - 0x40000000ULL) + 1;
            value = 2 * (value - 0x40000000ULL) + input.read(1);
        }
    }

};

// Cumulative masses are evaluated only as far as the selected token.
template<bool encode, class Mass>
unsigned code_token(Encoder* writer, Decoder* reader, unsigned alphabet,
                    unsigned active, double total, Mass mass, unsigned actual = 0) {
    require(total > 0 && std::isfinite(total), "Invalid probability mass");
    double scale = (probability_total - active) / total;
    double prefix = 0;
    unsigned seen = 0;
    uint64_t begin = 0;
    uint64_t position = 0;
    if constexpr (!encode) position = reader->position(probability_total);
    for (unsigned a = 0; a < alphabet; ++a) {
        double p = mass(a);
        prefix += p; seen += p > 0;
        uint64_t end = seen == active ? probability_total : seen + static_cast<uint64_t>(prefix * scale);
        if (p > 0) end = std::clamp<uint64_t>(end, begin + 1, probability_total - (active - seen));
        if constexpr (encode) {
            if (a == actual) {
                require(p > 0, "Impossible arithmetic token");
                writer->interval(begin, end, probability_total); return a;
            }
        } else {
            if (position < end) { reader->interval(begin, end, probability_total); return a; }
        }
        begin = end;
    }
    throw std::runtime_error("Invalid arithmetic token");
}

template<bool encode>
unsigned token(Encoder* writer, Decoder* reader, const std::vector<double>& masses, unsigned actual = 0) {
    double total = 0;
    unsigned active = 0;
    for (double p : masses) { total += p; active += p > 0; }
    return code_token<encode>(writer, reader, masses.size(), active, total,
                             [&](unsigned a) { return masses[a]; }, actual);
}

template<bool encode>
bool binary(Encoder* writer, Decoder* reader, double left, double right, bool actual = false) {
    if (left == right) {
        require(left > 0, "Empty binary probability");
        if constexpr (encode) { writer->interval(actual, unsigned(actual) + 1, 2); return actual; }
        else return reader->uniform_bit();
    }
    if (left == 0) { require(right > 0, "Empty literal interval"); if constexpr (encode) require(actual, "Impossible literal"); return true; }
    if (right == 0) { if constexpr (encode) require(!actual, "Impossible literal"); return false; }
    uint64_t split = std::clamp<uint64_t>(static_cast<uint64_t>(left / (left + right) * probability_total), 1, probability_total - 1);
    bool selected = actual;
    if constexpr (!encode) selected = reader->position(probability_total) >= split;
    uint64_t begin = selected ? split : 0, end = selected ? probability_total : split;
    if constexpr (encode) writer->interval(begin, end, probability_total);
    else reader->interval(begin, end, probability_total);
    return selected;
}

struct Shape {
    Count count = 0;
    unsigned threshold = 0, alphabet = 0, pools = 0;
    std::vector<unsigned> choices;
    unsigned first_group = 1;
};

// With threshold t and first-group size g, group e contains g*2^e lengths,
// beginning at t+1+g*(2^e-1). Offsets within a group are zero-based.
Count length_group_size(unsigned first_group, unsigned group) {
    return Count(first_group) << group;
}

unsigned length_token(Count length, unsigned threshold, unsigned first_group) {
    // A run of length L <= t uses token L-1. Above t, the token t+e
    // identifies the group and the codec also emits its within-group offset.
    if (length <= threshold) return static_cast<unsigned>(length - 1);
    return threshold + run_exponent((length - threshold - 1) / first_group + 1);
}

unsigned truncated_width(Count value, Count size) {
    const unsigned width = run_exponent(size);
    return width + (value >= (Count(1) << (width + 1)) - size);
}

// The first 2^(b+1)-size offsets use b bits, where b=floor(log2(size)).
// The others use b+1 bits. Equiprobable binary decisions carry these bits
// inside the same arithmetic stream as the tokens.
template<bool encode>
Count truncated_offset(Encoder* writer, Decoder* reader, Count size, Count value = 0) {
    unsigned width = run_exponent(size);
    const Count short_codes = (Count(1) << (width + 1)) - size;
    if constexpr (encode) {
        if (value >= short_codes) {
            value += short_codes;
            ++width;
        }
        for (unsigned j = width; j > 0; --j) {
            const auto bit = (value >> (j-1)) & 1;
            writer->interval(bit, bit+1, 2);
        }
        return 0;
    } else {
        for (unsigned j = 0; j < width; ++j) value = (value << 1) | reader->uniform_bit();
        if (value >= short_codes) value = ((value << 1) | reader->uniform_bit()) - short_codes;
        return value;
    }
}

// The weights start at a mean factor of one. Each pool updates its own
// posterior over mixtures of the same KT and recent-length distributions.
class RecentWeightPosterior {
    static constexpr std::array<double, 9> factors{0., .25, .5, .75, 1., 1.5, 2., 3., 4.};
    static constexpr std::array<double, 9> prior{6., 4., 8., 8., 64., 8., 4., 2., 1.};
    std::array<double, factors.size()> weights{};
    double mean;

public:
    explicit RecentWeightPosterior(double baseline) : mean(baseline) {
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = prior[i] / 105.;
    }

    double lambda() const { return mean; }

    void update(double kt, double recent, double baseline) {
        // Multiply each candidate's weight by its probability of the observed
        // token, then normalize and compute the next mixture weight.
        const double contrast = baseline * (recent - kt);
        double sum = 0., first_moment = 0.;
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] *= kt + factors[i] * contrast;
            sum += weights[i];
            first_moment += factors[i] * weights[i];
        }
        const double scale = 1. / sum;
        for (auto& weight : weights) weight *= scale;
        mean = baseline * first_moment * scale;
    }
};

// A pool's KT probabilities use the preceding token counts in that pool.
// The recent-length component integrates a Gaussian on log2(length) across
// each token's interval, centered near the preceding run in stream order.

class LengthModel {
    const Shape& shape;
    const double baseline_lambda;
    std::vector<std::vector<int32_t>> seen;
    std::vector<Count> totals;
    std::vector<double> edges;
    std::vector<std::vector<double>> kernels;
    std::vector<RecentWeightPosterior> weight_posts;
    const std::vector<double>* pending_kernel = nullptr;
public:
    LengthModel(const Shape& s, unsigned run_bit) : shape(s), baseline_lambda(run_bit ? .05 : .15),
        seen(s.pools, std::vector<int32_t>(s.alphabet)), totals(s.pools), edges(s.alphabet + 1),
        weight_posts(s.pools, RecentWeightPosterior(baseline_lambda)) {
        edges[0] = std::log2(.5);
        for (unsigned a = 0; a < s.alphabet; ++a) {
            double upper = a < s.threshold ? double(a + 1) + .5 :
                double(s.threshold) + std::ldexp(double(s.first_group), a - s.threshold + 1)
                - double(s.first_group) + .5;
            edges[a + 1] = std::log2(upper);
        }
    }
    void probabilities(unsigned pool, size_t event, Count previous, std::vector<double>& result) {
        static const auto small_buckets = [] {
            std::array<unsigned short,4097> values{};
            for (unsigned n = 1; n < values.size(); ++n) values[n] = unsigned(std::round(std::log2(double(n)) * 8));
            return values;
        }();
        unsigned bucket = previous < small_buckets.size() ? small_buckets[previous] : unsigned(std::round(std::log2(double(previous)) * 8));
        if (kernels.size() <= bucket) kernels.resize(bucket + 1);
        auto& kernel = kernels[bucket];
        if (event && kernel.empty()) {
            double mu = bucket / 8.;
            auto cdf = [&](double edge) { return .5 * std::erfc(-(edge - mu) / std::sqrt(2.)); };
            double mass = cdf(edges.back()) - cdf(edges.front());
            kernel.resize(shape.alphabet);
            for (unsigned a = 0; a < shape.alphabet; ++a) kernel[a] = .99 * (cdf(edges[a + 1]) - cdf(edges[a])) / mass + .01 / shape.alphabet;
        }
        pending_kernel = event ? &kernel : nullptr;
        const double lambda = weight_posts[pool].lambda();
        double reciprocal = 1. / (totals[pool] + .5 * shape.alphabet);
        for (unsigned a = 0; a < shape.alphabet; ++a) {
            double p = (seen[pool][a] + .5) * reciprocal;
            result[a] = event ? (1 - lambda) * p + lambda * kernel[a] : p;
        }
    }
    void observe(unsigned pool, unsigned a) {
        // Use the predictive probabilities of this observation in the
        // posterior update before adding it to the KT counts.
        if (pending_kernel) {
            const double kt = (seen[pool][a] + .5) / (totals[pool] + .5 * shape.alphabet);
            weight_posts[pool].update(kt, (*pending_kernel)[a], baseline_lambda);
        }
        ++seen[pool][a];
        ++totals[pool];
    }
};

// Store selector frequencies with Fib2 fields. The arithmetic code uses the
// remaining selector counts in block order and decrements each chosen count.
// The run-token models learn their own counts during coding.
template<bool encode>
void selectors(PackedBits* out, BitReader* in, Shape& shape) {
    std::vector<Count> counts(shape.pools);
    if constexpr (encode) {
        for (unsigned p : shape.choices) ++counts[p];
        for (auto n : counts) write_fib2_frequency(*out, n);
    } else {
        Count total = 0;
        for (auto& n : counts) { n = in->fib2() - 1; require(n <= shape.choices.size() - total, "Invalid selector histogram"); total += n; }
        require(total == shape.choices.size(), "Selector count mismatch");
    }
    Encoder writer;
    std::unique_ptr<Decoder> reader;
    if constexpr (!encode) reader = std::make_unique<Decoder>(*in);
    std::vector<double> masses(shape.pools);
    for (auto& p : shape.choices) {
        std::copy(counts.begin(), counts.end(), masses.begin());
        p = token<encode>(&writer, reader.get(), masses, p);
        require(counts[p] > 0, "Invalid pool selector"); --counts[p];
    }
    if constexpr (encode) { auto payload = writer.finish(); out->delta(payload.size); out->append(payload); }
}

// The current stream header has a 4-bit threshold and a 4-bit first-group size.
template<bool encode>
void shape_io(PackedBits* out, BitReader* in, Shape& shape, unsigned bit, Count maximum_runs) {
    EncodingStage timing(EncodingPhase::headers);
    if constexpr (encode) {
        out->delta(shape.count + 1);
        if (!shape.count) return;
        out->fixed(shape.threshold - minimum_threshold, 4);
        out->fixed(shape.pools - 1, 5);
        out->delta(shape.alphabet - shape.threshold + 1);
        out->fixed(shape.first_group - 1, 4);
    } else {
        shape.count = in->delta() - 1;
        require(shape.count <= maximum_runs, "Invalid run count");
        if (!shape.count) return;
        shape.threshold = minimum_threshold + in->fixed(4);
        shape.pools = 1 + in->fixed(5);
        const Count extra = in->delta() - 1;
        require(extra <= 32, "Invalid length alphabet");
        shape.alphabet = shape.threshold + extra;
        shape.first_group = 1 + in->fixed(4);
        const unsigned block = runs_per_block(bit, shape.count);
        shape.choices.resize((shape.count + block - 1) / block);
    }
    if (shape.pools > 1) selectors<encode>(out, in, shape);
}

// Exact global forward model for literal VALUES within one (byte, run bit, e).
// Frequency tables are dense in value order, with fixed-width zigzag deltas.
// The runtime tree contains only initially nonzero values, so large holes cost
// no arithmetic traversal or storage after the table has been read.
struct LiteralModel {
    std::vector<Count> values, tree;
    size_t base = 1;
    explicit LiteralModel(const std::map<Count,Count>& histogram) {
        for (auto [value, count] : histogram) if (count) values.push_back(value);
        require(!values.empty(), "Empty literal model");
        while (base < values.size()) base *= 2;
        tree.assign(2 * base, 0);
        for (size_t j = 0; j < values.size(); ++j) tree[base + j] = histogram.at(values[j]);
        for (size_t j = base; --j > 0;) tree[j] = tree[2*j] + tree[2*j+1];
    }
    Count remaining() const { return tree[1]; }
    template<bool encode>
    Count code(Encoder* writer, Decoder* reader, Count actual = 0) {
        require(remaining() > 0, "Exhausted literal model");
        size_t rank = 0;
        if constexpr (encode) {
            rank = std::lower_bound(values.begin(), values.end(), actual) - values.begin();
            require(rank < values.size() && values[rank] == actual, "Unknown literal value");
        }
        size_t node = 1, left = 0, right = base;
        while (node < base) {
            size_t middle = (left + right) / 2;
            bool go_right = binary<encode>(writer, reader, tree[2*node], tree[2*node+1], rank >= middle);
            node = 2 * node + unsigned(go_right);
            if (go_right) left = middle; else right = middle;
        }
        require(left < values.size() && tree[node] > 0, "Invalid literal leaf");
        Count value = values[left];
        for (; node; node /= 2) --tree[node];
        return value;
    }
};

struct LiteralSpec {
    std::map<Count,Count> counts;
    std::vector<Count> sequence;
    Count total = 0, first = 0, header_bits = 0, coded_bits = 0, uniform_bits = 0;
    unsigned delta_width = 0;
    bool selected = false;
};

Count literal_zigzag(int64_t difference) {
    return difference < 0 ? Count(-difference) * 2 - 1 : Count(difference) * 2;
}
Count literal_frequency(const std::map<Count,Count>& f, Count value) {
    auto found = f.find(value); return found == f.end() ? 0 : found->second;
}
void literal_header_cost(LiteralSpec& spec, Count size) {
    spec.first = literal_frequency(spec.counts, 0);
    Count maximum = 0;
    // Only a nonzero entry or its successor can have a nonzero difference.
    for (auto [value, count] : spec.counts) {
        if (value >= 1 && value + 1 < size)
            maximum = std::max(maximum, literal_zigzag(int64_t(count) - int64_t(literal_frequency(spec.counts, value - 1))));
        if (value + 2 < size)
            maximum = std::max(maximum, literal_zigzag(int64_t(literal_frequency(spec.counts, value + 1)) - int64_t(count)));
    }
    spec.delta_width = maximum ? run_exponent(maximum) + 1 : 0;
    spec.header_bits = delta_bits(spec.total) + delta_bits(spec.first + 1) + 6 + (size - 2) * spec.delta_width;
}

void write_literal_header(PackedBits& out, const LiteralSpec& spec, Count size) {
    Count begin = out.size;
    out.delta(spec.total); out.delta(spec.first + 1); out.fixed(spec.delta_width, 6);
    if (spec.delta_width) {
        Count previous = spec.first;
        auto it = spec.counts.lower_bound(1);
        for (Count value = 1; value + 1 < size; ++value) {
            Count frequency = it != spec.counts.end() && it->first == value ? (it++)->second : 0;
            out.fixed(literal_zigzag(int64_t(frequency) - int64_t(previous)), spec.delta_width);
            previous = frequency;
        }
    }
    require(out.size - begin == spec.header_bits, "Literal header size mismatch");
}

std::map<Count,Count> read_literal_header(BitReader& in, Count size, Count maximum_count) {
    Count total = in.delta(), first = in.delta() - 1;
    unsigned width = in.fixed(6);
    require(total <= maximum_count && first <= total && width <= 32, "Invalid literal histogram");
    require(!width || (size - 2) <= (in.size - in.position) / width, "Truncated literal histogram");
    std::map<Count,Count> counts;
    Count sum = 0, previous = first;
    if (!width && !first) {
        counts[size - 1] = total; return counts;
    }
    require(width || first <= total / (size - 1), "Literal histogram overflow");
    for (Count value = 0; value + 1 < size; ++value) {
        int64_t frequency = previous;
        if (value && width) {
            Count zigzag = in.fixed(width);
            frequency += (zigzag & 1) ? -int64_t((zigzag + 1) / 2) : int64_t(zigzag / 2);
        }
        require(frequency >= 0 && Count(frequency) <= total - sum, "Invalid literal frequency delta");
        previous = Count(frequency); sum += previous;
        if (previous) counts[value] = previous;
    }
    if (sum < total) counts[size - 1] = total - sum;
    require(!counts.empty(), "Empty literal histogram");
    return counts;
}

// Test forward offset models separately for each group in this stream.
// Compare their counts header and measured coding cost with truncated binary.
// The decoder reads the selected counts and decrements them as values arrive.
template<bool encode>
std::vector<std::unique_ptr<LiteralModel>> literal_models_io(PackedBits* out, BitReader* in,
    const Shape& shape, const std::vector<Count>& source, std::ostream* report,
    unsigned symbol, unsigned bit) {
    EncodingStage timing(EncodingPhase::literals);
    if (shape.alphabet <= shape.threshold) return {};
    const unsigned first_e = shape.first_group == 1 ? 1u : 0u;
    const unsigned max_e = shape.alphabet - shape.threshold - 1;
    if (max_e < first_e) return {};
    std::vector<std::unique_ptr<LiteralModel>> models(max_e + 1);
    if constexpr (encode) {
        std::vector<LiteralSpec> specs(max_e + 1);
        for (Count length : source) {
            if (length <= shape.threshold) continue;
            const Count x = length - shape.threshold - 1;
            const unsigned e = run_exponent(x / shape.first_group + 1);
            if (e < first_e) continue;
            const Count low = x + shape.first_group - length_group_size(shape.first_group, e);
            auto& spec = specs[e]; ++spec.counts[low]; ++spec.total; spec.sequence.push_back(low);
        }
        bool any = false;
        Count combined_gain = 0;
        for (unsigned e = first_e; e <= max_e; ++e) {
            auto& spec = specs[e]; if (!spec.total) continue;
            const Count domain = length_group_size(shape.first_group, e);
            literal_header_cost(spec, domain);
            long double cost = lgammal(spec.total + 1.L);
            for (auto [value, count] : spec.counts) cost -= lgammal(count + 1.L);
            cost /= logl(2.L);
            Count uniform = 0;
            for (const auto& [value, count] : spec.counts) uniform += count * truncated_width(value, domain);
            spec.uniform_bits = uniform;
            // First screen by the exact ideal forward cost, then measure a real
            // coder. The stream's selection mask is charged only once below.
            if (cost + spec.header_bits + 10 >= uniform) continue;
            Encoder trial; LiteralModel model(spec.counts);
            for (Count low : spec.sequence) model.code<true>(&trial, nullptr, low);
            auto encoded = trial.finish(); spec.coded_bits = encoded.size;
            spec.selected = spec.header_bits + spec.coded_bits + 8 < uniform;
            if (spec.selected) combined_gain += uniform - spec.header_bits - spec.coded_bits;
            any |= spec.selected;
        }
        any &= combined_gain > max_e - first_e + 1 + 8;
        out->bit(any);
        if (any) for (unsigned e = first_e; e <= max_e; ++e) {
            auto& spec = specs[e]; out->bit(spec.selected);
            if (!spec.selected) continue;
            write_literal_header(*out, spec, length_group_size(shape.first_group, e));
            models[e] = std::make_unique<LiteralModel>(spec.counts);
            if (report) *report << "LITERAL " << symbol << ' ' << bit << ' ' << e << ' ' << spec.total << ' '
                << spec.header_bits << ' ' << spec.uniform_bits << ' ' << spec.coded_bits << '\n';
        }
    } else {
        if (in->bit()) for (unsigned e = first_e; e <= max_e; ++e)
            if (in->bit()) models[e] = std::make_unique<LiteralModel>(read_literal_header(*in, length_group_size(shape.first_group, e), shape.count));
    }
    return models;
}

// Predict length 1 versus length >1 using the gap since the last longer run
// or the number of longer runs in the sliding window. Context counters are
// local to each pool. The history follows stream order across block boundaries.
class OneRunPredictor {
    static constexpr unsigned window_length = 8;
    static constexpr double prior = 16.;
    struct Counts { unsigned longer=0, total=0; };
    std::vector<std::array<Counts,9>> pools;
    unsigned shared;
    const std::vector<unsigned>& choices;
    unsigned gap=0, window=0, population=0;
    bool had_longer=false;
    unsigned bucket(unsigned strategy) const {
        if (strategy==2) return std::min(population * (16 / window_length), 5u);
        if (!had_longer) return 8;
        if (gap<4) return gap;
        if (gap<8) return 4;
        return gap<16 ? 5 : 6;
    }
public:
    OneRunPredictor(unsigned kind,unsigned pool_count,const std::vector<unsigned>& ids)
        : pools((kind || !ids.empty()) ? pool_count : 0), shared(kind), choices(ids) {}
    unsigned strategy(unsigned pool) const { return choices.empty() ? shared : choices[pool]; }
    void adjust(unsigned pool,std::vector<double>& masses) const {
        const unsigned kind=strategy(pool);
        if (!kind) return;
        const auto& counts=pools[pool][bucket(kind)];
        if (!counts.total || masses.size()==1) return;
        const double longer=std::accumulate(masses.begin()+1,masses.end(),0.);
        const double baseline=longer/(masses[0]+longer);
        const double q=(counts.longer+prior*baseline)/(counts.total+prior);
        // Scale only the singleton mass. The longer-length ratios are unchanged.
        masses[0]=longer*(1.-q)/q;
    }
    void observe(unsigned pool,bool longer) {
        const unsigned kind=strategy(pool);
        if (kind) {
            auto& counts=pools[pool][bucket(kind)];
            ++counts.total;
            counts.longer+=longer;
        }
        if (shared==2 || !choices.empty()) {
            population -= window >> (window_length - 1);
            window = ((window << 1) | unsigned(longer)) & ((1u << window_length) - 1);
            population+=longer;
        }
        if (longer) {
            had_longer=true;
            gap=0;
        } else gap=std::min(gap+1,16u);
    }
};

// One arithmetic state carries a complete zero-run or one-run stream.
template<bool encode>
std::vector<Count> code_run_stream(PackedBits* out, BitReader* in, const Shape& shape,
                                  unsigned bit, Count total_length,
                                  const std::vector<Count>& source = {}, bool nonuniform = false,
                                  std::ostream* report = nullptr, unsigned symbol = 0, unsigned strategy = 0,
                                  const std::vector<unsigned>& pool_ids = {},
                                  std::vector<double>* pool_cost = nullptr) {
    EncodingStage timing(EncodingPhase::coding);
    if (!shape.count) {
        require(total_length == 0, "Missing run stream");
        return {};
    }
    auto literals = nonuniform ? literal_models_io<encode>(out, in, shape, source, report, symbol, bit)
                              : std::vector<std::unique_ptr<LiteralModel>>{};
    Encoder writer;
    std::unique_ptr<Decoder> reader;
    if constexpr (!encode) reader = std::make_unique<Decoder>(*in);
    LengthModel model(shape, bit);
    const bool predict = strategy || !pool_ids.empty();
    OneRunPredictor predictor(strategy, shape.pools, pool_ids);
    std::vector<double> masses(shape.alphabet);
    std::vector<Count> result;
    if constexpr (!encode) result.reserve(shape.count);
    const unsigned block = runs_per_block(bit, shape.count);
    Count previous = 0, remaining = total_length;
    for (Count i = 0; i < shape.count; ++i) {
        const unsigned pool = shape.pools == 1 ? 0 : shape.choices[i / block];
        model.probabilities(pool, i, previous, masses);
        if (predict) predictor.adjust(pool, masses);
        unsigned actual = 0;
        if constexpr (encode) {
            actual = length_token(source[i], shape.threshold, shape.first_group);
            if (pool_cost) {
                // The candidates share the conditional distribution of the longer lengths.
                const double longer = std::accumulate(masses.begin() + 1, masses.end(), 0.);
                (*pool_cost)[pool] += std::log2((longer + masses[0]) / (actual ? longer : masses[0]));
            }
        }
        const unsigned selected = token<encode>(&writer, reader.get(), masses, actual);
        Count length = selected + 1;
        if (selected >= shape.threshold) {
            const unsigned group = selected - shape.threshold;
            const Count domain = length_group_size(shape.first_group, group);
            const Count lower = shape.threshold + 1 + domain - shape.first_group;
            Count offset = 0;
            if constexpr (encode) offset = source[i] - lower;
            if (group < literals.size() && literals[group]) {
                offset = literals[group]->template code<encode>(&writer, reader.get(), offset);
            } else if constexpr (encode) {
                truncated_offset<true>(&writer, nullptr, domain, offset);
            } else {
                offset = truncated_offset<false>(nullptr, reader.get(), domain);
            }
            length = lower + offset;
        }
        require(length <= remaining, "Run exceeds stream length");
        remaining -= length;
        if constexpr (encode) require(length == source[i], "Run encoder mismatch");
        else result.push_back(length);
        model.observe(pool, selected);
        if (predict) predictor.observe(pool, length > 1);
        previous = length;
    }
    require(remaining == 0, "Run stream coverage mismatch");
    for (auto& literal : literals) {
        if (literal) require(literal->remaining() == 0, "Unused literal frequencies");
    }
    if constexpr (encode) {
        auto payload = writer.finish();
        out->delta(payload.size);
        out->append(payload);
    }
    return result;
}

// Encode the three shared one-run predictor choices. When several pools
// exist, their measured binary-decision costs also propose a per-pool
// assignment. Keep it if its encoded size, including IDs, is smaller.
PackedBits encode_one_stream(PackedBits& out,const Shape& shape,Count total,
                       const std::vector<Count>& lengths,bool literals,
                       std::ostream* report,unsigned symbol,bool allow_pool_ids) {
    const bool compare_pools=allow_pool_ids && shape.pools>1;
    // Gap=0, recent count=10, baseline=11 when per-pool IDs are enabled.
    auto id_width=[&](unsigned id) -> unsigned {
        return allow_pool_ids && id==1 ? 1 : 2;
    };
    auto write_id=[&](unsigned id) {
        if (!allow_pool_ids) out.fixed(id,2);
        else {
            out.bit(id!=1);
            if (id!=1) out.bit(id==0);
        }
    };
    std::array<std::vector<double>,3> costs;
    auto encode_trial = [&](PackedBits& trial, unsigned strategy, const std::vector<unsigned>& ids,
                            std::ostream* diagnostics, std::vector<double>* pool_cost) {
        code_run_stream<true>(&trial, nullptr, shape, 1, total, lengths,
                              literals, diagnostics, symbol, strategy, ids, pool_cost);
    };
    PackedBits best;
    unsigned choice=0;
    for(unsigned strategy=0;strategy<3;++strategy) {
        PackedBits trial;
        if(compare_pools) costs[strategy].resize(shape.pools);
        encode_trial(trial, strategy, {}, strategy == 0 ? report : nullptr,
                     compare_pools ? &costs[strategy] : nullptr);
        if(strategy==0 || trial.size+id_width(strategy)<best.size+id_width(choice)) {
            choice=strategy;
            best=std::move(trial);
        }
    }
    std::vector<unsigned> ids(shape.pools);
    bool individual=false;
    if(compare_pools) {
        for(unsigned pool=0;pool<shape.pools;++pool)
            for(unsigned kind=1;kind<3;++kind)
                if(costs[kind][pool]+id_width(kind)<costs[ids[pool]][pool]+id_width(ids[pool])) ids[pool]=kind;
        if(!std::all_of(ids.begin(),ids.end(),[&](unsigned id){return id==ids.front();})) {
            PackedBits trial;
            encode_trial(trial, 0, ids, nullptr, nullptr);
            unsigned selector_bits=0;
            for(unsigned id:ids) selector_bits+=id_width(id);
            individual=trial.size+selector_bits < best.size+id_width(choice);
            if(individual) {
                best=std::move(trial);
            }
        }
        out.bit(individual);
    }
    if(individual) {
        for(unsigned id:ids) write_id(id);
        if(report) {
            *report<<"POOL_IDS "<<symbol;
            for(unsigned id:ids) *report<<' '<<id;
            *report<<'\n';
        }
    } else write_id(choice);
    if(report) *report<<"BINARY "<<symbol<<' '<<(individual ? 3u : choice)<<' '<<best.size<<'\n';
    return best;
}

class RunLengthHistogram {
    std::array<Count, 128> small{};
    std::unordered_map<Count, Count> large;

public:
    Count total = 0;

    void add(Count length) {
        if (length < small.size()) ++small[length];
        else ++large[length];
        ++total;
    }

    std::vector<std::pair<Count, Count>> entries() const {
        std::vector<std::pair<Count, Count>> result;
        for (Count length = 1; length < small.size(); ++length)
            if (small[length]) result.emplace_back(length, small[length]);
        result.insert(result.end(), large.begin(), large.end());
        return result;
    }
};

// Fit the regional partition with the original run tokens. Hold those
// block-to-pool assignments fixed while choosing the final pair (t,g).
// Histograms of distinct lengths suffice to score each pair.
Shape fit_mode20_groups(const std::vector<Count>& lengths, unsigned bit, unsigned limit, unsigned framing) {
    Shape shape;
    shape.count = lengths.size();
    if (!shape.count) return shape;
    shape.pools = 1;
    const unsigned block = runs_per_block(bit, shape.count);
    RunLengthHistogram global;
    Count maximum = 0;
    for (Count length : lengths) {
        global.add(length);
        maximum = std::max(maximum, length);
    }
    const auto global_counts = global.entries();
    if (limit > 1 && lengths.size() > block) {
        // Fit the existing pool partition before changing the tokenization.
        auto threshold = [&] {
            EncodingStage timing(EncodingPhase::threshold);
            RunModel trial;
            trial.frequencies.resize(1);
            unsigned best = minimum_threshold;
            double best_cost = std::numeric_limits<double>::infinity();
            for (unsigned t = minimum_threshold; t <= maximum_threshold; ++t) {
                trial.threshold = t;
                auto& counts = trial.frequencies.front();
                counts.assign(std::max(t, partition_token(maximum, t) + 1), 0);
                Count offsets = 0;
                for (const auto& [length, count] : global_counts) {
                    const unsigned a = partition_token(length, t);
                    counts[a] += count;
                    if (a >= t) offsets += count * (a - t);
                }
                const double cost = model_bits_estimate(trial, 1, offsets);
                if (cost < best_cost) {
                    best = trial.threshold;
                    best_cost = cost;
                }
            }
            return best;
        }();
        auto model = fit_pool_partition(lengths, threshold, limit, framing, block);
        shape.pools = static_cast<unsigned>(model.frequencies.size());
        shape.choices = std::move(model.choices);
    }

    EncodingStage timing(EncodingPhase::threshold);
    std::vector<Count> totals(shape.pools, shape.count);
    std::vector<std::vector<std::pair<Count, Count>>> entries;
    if (shape.pools == 1) entries.push_back(global_counts);
    else {
        std::vector<RunLengthHistogram> pools(shape.pools);
        for (size_t j = 0; j < lengths.size(); ++j) pools[shape.choices[j / block]].add(lengths[j]);
        for (unsigned k = 0; k < shape.pools; ++k) {
            totals[k] = pools[k].total;
            entries.push_back(pools[k].entries());
        }
    }
    const double log_gamma_half = std::lgamma(.5);
    const double inv_ln2 = 1. / std::log(2.);
    double best_cost = std::numeric_limits<double>::infinity();
    // Score the KT token probability in each pool, the exact truncated-binary
    // offset widths, and the estimated framing cost for this tokenization.
    for (unsigned t = minimum_threshold; t <= maximum_threshold; ++t) {
        for (unsigned g = 2; g <= 16; ++g) {
            const unsigned alphabet = std::max(t, length_token(maximum, t, g) + 1);
            const double half_alphabet = .5 * alphabet;
            const double log_normalizer = std::lgamma(half_alphabet);
            double token_bits = 0;
            Count offset_bits = 0;
            for (unsigned k = 0; k < shape.pools; ++k) {
                if (!totals[k]) continue;
                std::array<Count, maximum_threshold + 32> counts{};
                for (const auto& [length, count] : entries[k]) {
                    const unsigned a = length_token(length, t, g);
                    counts[a] += count;
                    if (a >= t) {
                        const Count size = length_group_size(g, a - t);
                        const Count offset = length - (t + 1 + size - g);
                        offset_bits += count * truncated_width(offset, size);
                    }
                }
                double log_cost = std::lgamma(totals[k] + half_alphabet) - log_normalizer;
                for (unsigned a = 0; a < alphabet; ++a)
                    if (counts[a]) log_cost -= std::lgamma(counts[a] + .5) - log_gamma_half;
                token_bits += log_cost * inv_ln2;
            }
            const double payload = double(offset_bits) + std::max(0., token_bits) + 2;
            const double cost = 8 + delta_bits(alphabet - t + 1) + payload + delta_bits(Count(payload));
            if (cost < best_cost) {
                best_cost = cost;
                shape.threshold = t;
                shape.first_group = g;
                shape.alphabet = alphabet;
            }
        }
    }
    return shape;
}

void report_run_shape(std::ostream* report, const Shape& shape, unsigned target, unsigned bit) {
    if (report && shape.count)
        *report << "STREAM " << target << ' ' << bit << ' ' << shape.count << ' '
                << shape.threshold << ' ' << shape.pools << '\n';
    if (report && shape.count && shape.first_group > 1)
        *report << "GROUP_SIZE " << target << ' ' << bit << ' ' << shape.first_group << '\n';
}

// Each packet represents the zero-runs and one-runs of one eliminated byte.
PackedBits encode_stage(const Stream& stream, Count remaining, Count frequency, unsigned target,
                        unsigned options, std::ostream* report) {
    PackedBits stage;
    const bool trailing_zero = stream.runs[0].size() + unsigned(stream.starts_with_one) > stream.runs[1].size();
    stage.bit(stream.starts_with_one);
    stage.bit(trailing_zero);
    const unsigned limit = pool_limit(stream.runs[0].size() + stream.runs[1].size());
    const unsigned framing_limit = pool_limit(remaining);
    const bool literals = options & adaptive_offsets;
    for (unsigned bit = 0; bit < 2; ++bit) {
        const auto& lengths = stream.runs[bit];
        auto shape = fit_mode20_groups(lengths, bit, limit, framing_limit);
        report_run_shape(report, shape, target, bit);
        shape_io<true>(&stage, nullptr, shape, bit, remaining);
        const Count total_length = bit ? frequency : remaining - frequency;
        if (bit && shape.count && (options & predict_one_runs)) {
            auto payload = encode_one_stream(stage, shape, total_length, lengths, literals,
                                             report, target, options & pool_specific_predictors);
            stage.append(payload);
        } else {
            code_run_stream<true>(&stage, nullptr, shape, bit, total_length, lengths, literals, report, target);
        }
    }
    return stage;
}

// FNV-1a checksum of the original bytes.
std::uint64_t checksum(const Bytes& data) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto byte : data) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

Bytes compress(Bytes data, unsigned options, std::ostream* report) {
    require(data.size() <= maximum_input_size, "Archive format supports at most INT32_MAX input bytes");
    const Count original_size = data.size();
    const auto original_checksum = checksum(data);
    std::array<Count, 256> frequencies{};
    {
        EncodingStage timing(EncodingPhase::order);
        for (auto byte : data) ++frequencies[byte];
    }
    const auto order = elimination_order(frequencies);
    auto bwt = cyclic_bwt(data);
    Bytes().swap(data);

    std::vector<PackedBits> stages;
    stages.reserve(order.size());
    {
        auto streams = extract_run_streams(bwt.text, frequencies, order);
        Bytes().swap(bwt.text);
        Count remaining = original_size;
        // The last remaining byte is already determined by the histogram.
        for (std::size_t i = 0; i + 1 < order.size(); ++i) {
            const auto target = order[i];
            stages.push_back(encode_stage(streams[i], remaining, frequencies[target], target, options, report));
            remaining -= frequencies[target];
            streams[i] = {};
        }
    }

    EncodingStage timing(EncodingPhase::framing);
    PackedBits archive;
    for (unsigned char byte : archive_magic) archive.byte(byte);
    archive.byte(archive_version);
    archive.byte(options);
    archive.delta(original_size + 1);
    archive.fixed(original_checksum, 64);
    archive.fixed(bwt.primary, primary_index_bits(original_size));
    archive.fixed(order.size(), 9);
    for (auto byte : order) {
        archive.byte(byte);
        archive.delta(frequencies[byte]);
    }
    // Packet order matches reconstruction order, from the last elimination to the first.
    for (auto it = stages.rbegin(); it != stages.rend(); ++it) archive.append(*it);
    return std::move(archive.data);
}

struct OneRunChoice {
    unsigned shared = 0;
    std::vector<unsigned> per_pool;
};

OneRunChoice read_predictors(BitReader& in, const Shape& shape, unsigned options) {
    const bool allow_pool_ids = options & pool_specific_predictors;
    const bool individual = allow_pool_ids && shape.pools > 1 && in.bit();
    const auto read_id = [&]() -> unsigned {
        if (allow_pool_ids) {
            if (!in.bit()) return 1;
            return in.bit() ? 0 : 2;
        }
        const unsigned id = in.fixed(2);
        require(id < 3, "Invalid one-run predictor");
        return id;
    };
    OneRunChoice choice;
    if (individual) {
        choice.per_pool.resize(shape.pools);
        for (auto& id : choice.per_pool) id = read_id();
    } else {
        choice.shared = read_id();
    }
    return choice;
}

Bytes decompress(const Bytes& archive) {
    BitReader in(archive, Count(archive.size()) * 8);
    for (unsigned char byte : archive_magic)
        require(in.byte() == byte, "Not an SE20 archive");
    require(in.byte() == archive_version, "Unsupported SE20 archive version (expected version 9)");
    const unsigned options = in.byte();
    require((options & ~default_options) == 0 &&
                (!(options & pool_specific_predictors) || (options & predict_one_runs)),
            "Invalid archive options");
    const Count size = in.delta() - 1;
    require(size <= maximum_input_size, "Archive exceeds format limit");
    const auto expected_checksum = in.fixed(64);
    const Count primary = in.fixed(primary_index_bits(size));
    const unsigned symbols = in.fixed(9);
    require(symbols <= 256, "Invalid alphabet size");

    std::array<Count, 256> frequencies{};
    std::vector<unsigned> order;
    Count total = 0;
    for (unsigned j = 0; j < symbols; ++j) {
        const auto byte = in.byte();
        require(!frequencies[byte], "Duplicate symbol");
        const Count frequency = in.delta();
        require(frequency <= size - total, "Invalid symbol frequency");
        frequencies[byte] = frequency;
        total += frequency;
        order.push_back(byte);
    }
    require(total == size, "Archive length mismatch");
    require(order == elimination_order(frequencies), "Invalid elimination order");

    // The two reconstruction buffers are reused across the elimination stages.
    Bytes current;
    if (symbols) current.assign(frequencies[order.back()], order.back());
    current.reserve(size);
    Bytes restored;
    restored.reserve(size);
    for (std::size_t remaining = order.size(); remaining > 1; --remaining) {
        const auto target = order[remaining - 2];
        const bool starts_one = in.bit();
        const bool trailing_zero = in.bit();
        const Count stage_size = current.size() + frequencies[target];
        std::array<std::vector<Count>, 2> runs;
        for (unsigned bit = 0; bit < 2; ++bit) {
            Shape shape;
            shape_io<false>(nullptr, &in, shape, bit, stage_size);
            const Count total_length = bit ? frequencies[target] : current.size();
            OneRunChoice predictor;
            if (bit && shape.count && (options & predict_one_runs))
                predictor = read_predictors(in, shape, options);
            runs[bit] = code_run_stream<false>(nullptr, &in, shape, bit, total_length, {},
                                               options & adaptive_offsets, nullptr, 0,
                                               predictor.shared, predictor.per_pool);
        }
        restored.resize(stage_size);
        std::size_t destination = 0, residual_cursor = 0;
        std::array<std::size_t, 2> cursors{};
        Count target_count = 0;
        bool bit = starts_one;
        while (cursors[0] < runs[0].size() || cursors[1] < runs[1].size()) {
            require(cursors[bit] < runs[bit].size(), "Invalid alternating run framing");
            const Count length = runs[bit][cursors[bit]++];
            require(length && length <= stage_size - destination, "Invalid reconstruction length");
            if (bit) {
                std::memset(restored.data() + destination, target, length);
                target_count += length;
            } else {
                require(length <= current.size() - residual_cursor, "Residual reconstruction overflow");
                std::memcpy(restored.data() + destination, current.data() + residual_cursor, length);
                residual_cursor += length;
            }
            destination += length;
            bit = !bit;
        }
        require(destination == stage_size && residual_cursor == current.size() &&
                    target_count == frequencies[target],
                "Reconstruction count mismatch");
        require(trailing_zero == (restored.back() != target), "Invalid trailing-gap flag");
        current.swap(restored);
    }
    require(in.size - in.position < 8, "Extra archive data");
    while (in.position < in.size) require(!in.bit(), "Nonzero archive padding");
    auto data = inverse_cyclic_bwt(current, primary);
    require(checksum(data) == expected_checksum, "Decoded checksum mismatch");
    return data;
}

Bytes read_file(const std::string& name) {
    EncodingStage timing(EncodingPhase::read);
    std::ifstream input(name, std::ios::binary);
    require(bool(input), "Cannot open input file");
    input.seekg(0, std::ios::end);
    const auto length = input.tellg();
    require(length >= 0, "Cannot measure input file");
    input.seekg(0, std::ios::beg);
    Bytes data(static_cast<std::size_t>(length));
    if (length) input.read(reinterpret_cast<char*>(data.data()), length);
    require(bool(input), "Input read failed");
    return data;
}

void write_file(const std::string& name, const Bytes& data) {
    EncodingStage timing(EncodingPhase::write);
    std::ofstream output(name, std::ios::binary);
    require(bool(output), "Cannot create output file");
    if (!data.empty()) output.write(reinterpret_cast<const char*>(data.data()), data.size());
    output.close();
    require(bool(output), "Output write failed");
}

void print_help(const char* program) {
    std::cout << "Symbol Elimination Archiver, Mode 20 (SE20 version 9)\n"
              << "  " << program << " 20 encode INPUT ARCHIVE [options]\n"
              << "  " << program << " 20 decode ARCHIVE OUTPUT\n"
              << "  " << program << " 20 INPUT [ARCHIVE]\n"
              << "  " << program << " --build-info\n\n"
              << "Encoding options:\n"
              << "  --uniform-literals         Use truncated-binary offsets in all groups\n"
              << "  --shared-binary-predictor  Choose one binary predictor for each one-run stream\n"
              << "  --no-binary-predictor      Disable the binary predictor for one-runs\n"
              << "  --report FILE              Write optional per-stream model details\n";
}

void print_build_info() {
    std::cout << "Archive format: SE20 version 9\n"
              << "BWT backend: libsais cyclic BWT and inverse BWT (" LIBSAIS_VERSION_STRING ")\n"
              << "Arithmetic output: 64-bit buffer, batched prefixes\n"
              << "Arithmetic decoding: bounded payload view, batched prefixes\n"
              << "Run reconstruction: reused buffers, memcpy/memset\n";
#ifdef __OPTIMIZE__
    std::cout << "Compiler optimization: enabled\n";
#else
    std::cout << "Compiler optimization: disabled (use Release -O3)\n";
#endif
}

bool is_mode20(std::string_view argument) {
    return argument == "20" || argument == "mode20";
}

struct Command {
    bool encode = true;
    std::string input, output, report;
    unsigned options = default_options;
};

Command parse_command(int argc, char** argv) {
    const bool mode_first = is_mode20(argv[1]);
    int next = mode_first ? 2 : 1;
    require(next < argc, "Missing command or input file");
    const std::string_view action = argv[next++];
    Command result;
    if (action == "encode" || action == "decode") {
        require(argc - next >= 2, "Expected input and output paths");
        result.encode = action == "encode";
        result.input = argv[next++];
        result.output = argv[next++];
    } else {
        // Keep the Mode 20 positional forms used by existing invocations.
        require(mode_first || (next < argc && is_mode20(argv[next++])), "Expected Mode 20 encode or decode");
        require(argc - next <= 1, "Unexpected positional arguments");
        result.input = action;
        result.output = next < argc ? argv[next++] : result.input + ".mode20.se20";
    }
    require(result.encode || next == argc, "Unexpected decoder arguments");
    while (next < argc) {
        const std::string_view option = argv[next++];
        if (option == "--uniform-literals") {
            result.options &= ~adaptive_offsets;
        } else if (option == "--shared-binary-predictor") {
            result.options &= ~pool_specific_predictors;
        } else if (option == "--no-binary-predictor") {
            result.options &= ~(predict_one_runs | pool_specific_predictors);
        } else if (option == "--report") {
            require(next < argc && result.report.empty(), "Expected one report path");
            result.report = argv[next++];
        } else {
            throw std::runtime_error("Unknown codec option: " + std::string(option));
        }
    }
    return result;
}

bool same_path(const std::filesystem::path& first, const std::filesystem::path& second) {
    if (std::filesystem::weakly_canonical(first) == std::filesystem::weakly_canonical(second))
        return true;
    std::error_code error;
    return std::filesystem::equivalent(first, second, error);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") {
        print_help(argv[0]);
        return argc == 1 ? 1 : 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
        print_build_info();
        return 0;
    }
    try {
        const Command command = parse_command(argc, argv);
        EncodingTimingReport timings(command.encode);
        std::ofstream report;
        if (!command.report.empty()) {
            require(!same_path(command.report, command.input) && !same_path(command.report, command.output),
                    "Report path collides with input or archive");
            report.open(command.report);
            require(bool(report), "Cannot create report");
        }
        auto input = read_file(command.input);
        const auto input_size = input.size();
        const auto begin = std::chrono::steady_clock::now();
        auto output = command.encode
            ? compress(std::move(input), command.options, report.is_open() ? &report : nullptr)
            : decompress(input);
        write_file(command.output, output);
        const double milliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        std::cout << "Mode 20 " << (command.encode ? "encode" : "decode")
                  << "\nInput bytes: " << input_size
                  << "\nOutput bytes: " << output.size()
                  << "\nTime including output: " << std::fixed << std::setprecision(3) << milliseconds << " ms\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Archive error: " << error.what() << '\n';
        return 1;
    }
}
