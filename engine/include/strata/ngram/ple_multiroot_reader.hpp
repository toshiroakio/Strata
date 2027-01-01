// Multi-root adapter over the validated PleReader. Each root owns one reader,
// one DirectFile and one independent submission/completion queue.
#pragma once

#include "strata/ngram/ple_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::ngram {

class PleMultiRootReader {
public:
    struct Ticket {
        uint64_t id = 0;
    };

    PleMultiRootReader();
    ~PleMultiRootReader();
    PleMultiRootReader(const PleMultiRootReader&) = delete;
    PleMultiRootReader& operator=(const PleMultiRootReader&) = delete;

    // The manifest is immutable while tickets are in flight. A root-set change
    // is rejected until every ticket has been collected.
    bool open(const std::string& manifest_path, uint64_t expected_rows, uint32_t expected_row_bytes,
              uint32_t max_inflight, uint64_t cache_rows, std::string& err, bool io_thread = true);
    void close();
    bool is_open() const;
    uint64_t rows() const;
    uint32_t row_bytes() const;
    size_t root_count() const;

    // Raw bytes are scattered back into the caller's row order. Out-of-range
    // rows are zeroed. out_raw must remain valid until collect returns.
    Ticket issue(const uint32_t* rows, size_t n, uint8_t* out_raw);
    bool collect(Ticket ticket, std::string& err);

    void set_keepalive(double period_ms, double window_s);
    void set_injected_delay_us(double delay_us);
    ReaderStats snapshot() const;
    uint64_t cache_capacity() const;
    uint64_t cache_size() const;
    size_t outstanding_tickets() const;
    std::string root_report() const;

    // Deterministic root-level failure seam for the host ticket-accounting test.
    // It is inert unless a test explicitly enables a root ID.
    void set_injected_error_root(uint64_t root_id, bool enabled);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::ngram
