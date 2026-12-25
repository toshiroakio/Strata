// Multi-root PLE reader: manifest validation is separate; each disjoint row
// range is served by its own existing PleReader / DirectFile queue.
#include "strata/ngram/ple_multiroot_reader.hpp"
#include "strata/ngram/ple_multiroot_manifest.hpp"
#include "strata/core/sha256.hpp"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::ngram {

namespace {

bool ple_verify_hashes_enabled() {
    const char* value = std::getenv("STRATA_PLE_MULTIROOT_VERIFY_HASHES");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

bool same_sha256(std::string a, std::string b) {
    if (a.size() != 64 || b.size() != 64) return false;
    const auto lower = [](unsigned char c) { return static_cast<char>(std::tolower(c)); };
    std::transform(a.begin(), a.end(), a.begin(), lower);
    std::transform(b.begin(), b.end(), b.begin(), lower);
    return a == b;
}

}  // namespace

struct PleMultiRootReader::Impl {
    struct RootState {
        uint64_t id = 0;
        uint64_t first_row = 0;
        uint64_t row_count = 0;
        std::unique_ptr<PleReader> reader;
        std::mutex caller_io_mu;  // used only when the child reader has no worker thread
    };

    struct Part {
        size_t root_index = 0;
        PleReader::Ticket ticket{};
        std::vector<size_t> destinations;
        std::vector<uint8_t> raw;
        bool submitted = false;
    };

    struct TicketState {
        uint8_t* output = nullptr;
        size_t row_count = 0;
        std::vector<Part> parts;
        std::string error;
    };

    mutable std::shared_mutex lifecycle_mu;
    mutable std::mutex tickets_mu;
    mutable std::mutex injected_mu;
    std::unordered_map<uint64_t, TicketState> tickets;
    std::unordered_set<uint64_t> injected_error_roots;
    std::vector<std::unique_ptr<RootState>> roots;
    uint64_t next_ticket = 1;
    uint64_t total_rows = 0;
    uint32_t row_bytes = 0;
    bool opened = false;
    bool io_thread = true;
    uint32_t max_parent_tickets = 0;
    multiroot::Manifest manifest;

    bool collect_part(Part& part, std::string& err) {
        if (!part.submitted || part.root_index >= roots.size()) return true;
        RootState& root = *roots[part.root_index];
        bool ok = false;
        if (io_thread) {
            ok = root.reader->collect(part.ticket, err);
        } else {
            std::lock_guard<std::mutex> lk(root.caller_io_mu);
            ok = root.reader->collect(part.ticket, err);
        }
        bool injected = false;
        {
            std::lock_guard<std::mutex> lk(injected_mu);
            injected = injected_error_roots.find(root.id) != injected_error_roots.end();
        }
        if (injected) {
            if (ok) err = "PLE multi-root reader: injected failure for root " + std::to_string(root.id);
            ok = false;
        }
        return ok;
    }

    void close_roots() {
        for (auto& root : roots)
            if (root && root->reader) root->reader->close();
        roots.clear();
        opened = false;
        total_rows = 0;
        row_bytes = 0;
        manifest = multiroot::Manifest{};
    }
};

PleMultiRootReader::PleMultiRootReader() : impl_(new Impl) {}
PleMultiRootReader::~PleMultiRootReader() { close(); }

bool PleMultiRootReader::open(const std::string& manifest_path, uint64_t expected_rows,
                              uint32_t expected_row_bytes, uint32_t max_inflight,
                              uint64_t cache_rows, std::string& err, bool io_thread) {
    multiroot::Manifest manifest;
    if (!multiroot::load_file(manifest_path, manifest, err)) return false;
    if (manifest.total_rows != expected_rows || manifest.row_bytes != expected_row_bytes) {
        err = "PLE multi-root reader: manifest geometry does not match the model tensor";
        return false;
    }
    if (max_inflight == 0 || max_inflight > 1024 || manifest.roots.size() > max_inflight) {
        err = "PLE multi-root reader: max_inflight must be 1..1024 and at least the root count";
        return false;
    }

    std::unique_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    {
        std::lock_guard<std::mutex> tickets(impl_->tickets_mu);
        if (!impl_->tickets.empty()) {
            err = "PLE multi-root reader: cannot change roots while tickets are outstanding";
            return false;
        }
    }

    std::unordered_map<uint64_t, const multiroot::Root*> root_by_id;
    for (const auto& root : manifest.roots) root_by_id.emplace(root.id, &root);

    std::vector<multiroot::Shard> shards = manifest.shards;
    std::sort(shards.begin(), shards.end(), [](const auto& a, const auto& b) {
        return a.first_row < b.first_row;
    });

    std::vector<std::unique_ptr<Impl::RootState>> fresh;
    fresh.reserve(shards.size());
    const uint32_t base_inflight = max_inflight / static_cast<uint32_t>(shards.size());
    const uint32_t extra_inflight = max_inflight % static_cast<uint32_t>(shards.size());
    const uint64_t base_cache = cache_rows / shards.size();
    const uint64_t extra_cache = cache_rows % shards.size();

    for (size_t i = 0; i < shards.size(); ++i) {
        const auto root_it = root_by_id.find(shards[i].root_id);
        if (root_it == root_by_id.end()) {
            err = "PLE multi-root reader: shard refers to an unknown root";
            for (auto& item : fresh) item->reader->close();
            return false;
        }

        std::error_code ec;
        const std::filesystem::path canonical_root =
            std::filesystem::canonical(std::filesystem::path(root_it->second->path), ec);
        if (ec) {
            err = "PLE multi-root reader: cannot resolve root path " + root_it->second->path;
            for (auto& item : fresh) item->reader->close();
            return false;
        }
        const std::filesystem::path candidate =
            canonical_root / std::filesystem::path(shards[i].relative_path);
        const std::filesystem::path canonical_file = std::filesystem::canonical(candidate, ec);
        if (ec || !std::filesystem::is_regular_file(canonical_file, ec) || ec) {
            err = "PLE multi-root reader: cannot resolve shard file " + candidate.string();
            for (auto& item : fresh) item->reader->close();
            return false;
        }
        const std::filesystem::path relative = canonical_file.lexically_relative(canonical_root);
        bool escapes = relative.empty();
        for (const auto& component : relative)
            if (component == "..") escapes = true;
        if (escapes) {
            err = "PLE multi-root reader: shard path escapes its declared root";
            for (auto& item : fresh) item->reader->close();
            return false;
        }

        const uint64_t extent_end = shards[i].byte_offset + shards[i].byte_length;
        if (extent_end > (std::numeric_limits<uint64_t>::max)() - (PAGE - 1)) {
            err = "PLE multi-root reader: shard aligned extent overflows";
            for (auto& item : fresh) item->reader->close();
            return false;
        }
        const uint64_t padded_end = ((extent_end + PAGE - 1) / PAGE) * PAGE;
        const uint64_t physical_size = std::filesystem::file_size(canonical_file, ec);
        if (ec || physical_size < padded_end) {
            err = "PLE multi-root reader: shard file is not padded to the final direct-I/O page";
            for (auto& item : fresh) item->reader->close();
            return false;
        }

        // Expensive by design: opt-in only. Hash the logical shard extent, not
        // the page padding, before any fresh root becomes visible to callers.
        if (ple_verify_hashes_enabled()) {
            std::string actual_sha256;
            if (!strata::core::sha256::file_range(canonical_file.string(),
                                                  shards[i].byte_offset,
                                                  shards[i].byte_length,
                                                  actual_sha256, err)) {
                for (auto& item : fresh) item->reader->close();
                return false;
            }
            if (!same_sha256(actual_sha256, shards[i].sha256)) {
                err = "PLE multi-root reader: SHA-256 mismatch for shard " + canonical_file.string();
                for (auto& item : fresh) item->reader->close();
                return false;
            }
        }

        auto root = std::make_unique<Impl::RootState>();
        root->id = shards[i].root_id;
        root->first_row = shards[i].first_row;
        root->row_count = shards[i].row_count;
        root->reader.reset(new PleReader());
        const uint32_t depth = base_inflight + (i < extra_inflight ? 1u : 0u);
        const uint64_t rows_in_cache = base_cache + (i < extra_cache ? 1ull : 0ull);
        if (!root->reader->open(canonical_file.string(), shards[i].byte_offset,
                                shards[i].row_count, depth, rows_in_cache, err,
                                io_thread, expected_row_bytes)) {
            err = "PLE multi-root reader: " + err;
            root->reader->close();
            for (auto& item : fresh) item->reader->close();
            return false;
        }
        fresh.push_back(std::move(root));
    }

    // No ticket can be live here. Swap only after every root has opened, so a
    // failed manifest never leaves a half-open reader or a mixed root set.
    impl_->close_roots();
    impl_->roots.swap(fresh);
    impl_->manifest = std::move(manifest);
    impl_->total_rows = expected_rows;
    impl_->row_bytes = expected_row_bytes;
    impl_->io_thread = io_thread;
    impl_->max_parent_tickets = max_inflight;
    impl_->opened = true;
    err.clear();
    return true;
}

void PleMultiRootReader::close() {
    if (!impl_) return;
    std::unique_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    std::vector<Impl::TicketState> pending;
    {
        std::lock_guard<std::mutex> lk(impl_->tickets_mu);
        pending.reserve(impl_->tickets.size());
        for (auto& item : impl_->tickets) pending.push_back(std::move(item.second));
        impl_->tickets.clear();
    }
    // Drain every submitted child ticket before releasing its scratch buffer.
    // close() cancels delivery to the old caller output; normal use collects first.
    for (auto& state : pending)
        for (auto& part : state.parts) {
            std::string ignored;
            (void) impl_->collect_part(part, ignored);
        }
    impl_->close_roots();
}

bool PleMultiRootReader::is_open() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    return impl_->opened;
}

uint64_t PleMultiRootReader::rows() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    return impl_->total_rows;
}

uint32_t PleMultiRootReader::row_bytes() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    return impl_->row_bytes;
}

size_t PleMultiRootReader::root_count() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    return impl_->roots.size();
}

PleMultiRootReader::Ticket PleMultiRootReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    Ticket ticket;
    {
        std::lock_guard<std::mutex> lk(impl_->tickets_mu);
        if (impl_->tickets.size() >= impl_->max_parent_tickets) {
            ticket.id = 0;  // explicit back-pressure: no unbounded parent scratch buffers
            return ticket;
        }
        do {
            ticket.id = impl_->next_ticket++;
            if (impl_->next_ticket == 0) impl_->next_ticket = 1;
        } while (ticket.id == 0 || impl_->tickets.find(ticket.id) != impl_->tickets.end());
        impl_->tickets.emplace(ticket.id, Impl::TicketState{});  // reserve before submitting child work
    }

    Impl::TicketState state;
    state.output = out_raw;
    state.row_count = n;
    if (!impl_->opened) {
        state.error = "PLE multi-root reader: issue on a closed reader";
    } else if ((n != 0 && (rows == nullptr || out_raw == nullptr)) ||
               (impl_->row_bytes != 0 && n > (std::numeric_limits<size_t>::max)() / impl_->row_bytes)) {
        state.error = "PLE multi-root reader: invalid rows/output buffer or size overflow";
    } else {
        const size_t bytes = n * static_cast<size_t>(impl_->row_bytes);
        if (out_raw && bytes) std::memset(out_raw, 0, bytes);

        struct Group {
            std::vector<uint32_t> local_rows;
            std::vector<size_t> destinations;
        };
        std::vector<Group> groups;
        try {
            groups.resize(impl_->roots.size());
            for (size_t i = 0; i < n; ++i) {
                const uint32_t row = rows[i];
                if (row >= impl_->total_rows) continue;  // out-of-range means zero bytes
                size_t lo = 0, hi = impl_->roots.size();
                while (lo < hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (impl_->roots[mid]->first_row <= row) lo = mid + 1;
                    else hi = mid;
                }
                if (lo == 0) {
                    state.error = "PLE multi-root reader: no shard owns a requested row";
                    break;
                }
                const size_t root_index = lo - 1;
                const auto& root = *impl_->roots[root_index];
                if (static_cast<uint64_t>(row) >= root.first_row + root.row_count) {
                    state.error = "PLE multi-root reader: row falls into a manifest gap";
                    break;
                }
                groups[root_index].local_rows.push_back(
                    static_cast<uint32_t>(static_cast<uint64_t>(row) - root.first_row));
                groups[root_index].destinations.push_back(i);
            }

            if (state.error.empty()) {
                for (size_t i = 0; i < groups.size(); ++i) {
                    if (groups[i].local_rows.empty()) continue;
                    Impl::Part part;
                    part.root_index = i;
                    part.destinations = std::move(groups[i].destinations);
                    part.raw.resize(part.destinations.size() * impl_->row_bytes);
                    state.parts.push_back(std::move(part));
                    Impl::Part& submitted = state.parts.back();
                    auto& root = *impl_->roots[i];
                    if (impl_->io_thread) {
                        submitted.ticket = root.reader->issue(groups[i].local_rows.data(),
                                                               groups[i].local_rows.size(),
                                                               submitted.raw.data());
                    } else {
                        std::lock_guard<std::mutex> lk(root.caller_io_mu);
                        submitted.ticket = root.reader->issue(groups[i].local_rows.data(),
                                                               groups[i].local_rows.size(),
                                                               submitted.raw.data());
                    }
                    submitted.submitted = true;
                }
            }
        } catch (const std::exception& e) {
            state.error = std::string("PLE multi-root reader: issue failed: ") + e.what();
        } catch (...) {
            state.error = "PLE multi-root reader: issue failed";
        }
    }

    if (!state.error.empty()) {
        for (auto& part : state.parts) {
            std::string ignored;
            (void) impl_->collect_part(part, ignored);
        }
        state.parts.clear();
        if (state.output && n <= (std::numeric_limits<size_t>::max)() / std::max<uint32_t>(1, impl_->row_bytes))
            std::memset(state.output, 0, n * static_cast<size_t>(impl_->row_bytes));
    }

    {
        std::lock_guard<std::mutex> lk(impl_->tickets_mu);
        auto reserved = impl_->tickets.find(ticket.id);
        if (reserved != impl_->tickets.end()) reserved->second = std::move(state);
    }
    return ticket;
}

bool PleMultiRootReader::collect(Ticket ticket, std::string& err) {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    if (ticket.id == 0) {
        err = "PLE multi-root reader: too many outstanding parent tickets";
        return false;
    }
    Impl::TicketState state;
    {
        std::lock_guard<std::mutex> lk(impl_->tickets_mu);
        const auto found = impl_->tickets.find(ticket.id);
        if (found == impl_->tickets.end()) {
            err = "PLE multi-root reader: unknown ticket";
            return false;
        }
        state = std::move(found->second);
        impl_->tickets.erase(found);
    }

    bool ok = state.error.empty();
    std::string first_error = state.error;
    // Do not stop at the first failed root. Every child ticket is collected so
    // no worker retains a scratch buffer or leaves a parent ticket half-live.
    for (auto& part : state.parts) {
        std::string child_error;
        if (!impl_->collect_part(part, child_error)) {
            ok = false;
            if (first_error.empty())
                first_error = child_error.empty() ? "PLE multi-root reader: root read failed" : child_error;
        }
    }

    if (ok && state.output) {
        const size_t rb = impl_->row_bytes;
        for (const auto& part : state.parts) {
            for (size_t i = 0; i < part.destinations.size(); ++i)
                std::memcpy(state.output + part.destinations[i] * rb,
                            part.raw.data() + i * rb, rb);
        }
    } else if (state.output && state.row_count <=
               (std::numeric_limits<size_t>::max)() / std::max<uint32_t>(1, impl_->row_bytes)) {
        std::memset(state.output, 0, state.row_count * static_cast<size_t>(impl_->row_bytes));
    }

    if (!ok) {
        err = first_error.empty() ? "PLE multi-root reader: read failed" : first_error;
        return false;
    }
    err.clear();
    return true;
}

void PleMultiRootReader::set_keepalive(double period_ms, double window_s) {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    for (auto& root : impl_->roots) root->reader->set_keepalive(period_ms, window_s);
}

void PleMultiRootReader::set_injected_delay_us(double delay_us) {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    for (auto& root : impl_->roots) root->reader->set_injected_delay_us(delay_us);
}

ReaderStats PleMultiRootReader::snapshot() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    ReaderStats total;
    constexpr size_t kMaxLatencies = 65536;
    for (const auto& root : impl_->roots) {
        const ReaderStats part = root->reader->snapshot();
        total.requests += part.requests;
        total.cache_hits += part.cache_hits;
        total.dedup_rows += part.dedup_rows;
        total.reads += part.reads;
        total.bytes += part.bytes;
        total.wait_us += part.wait_us;
        total.submit_us += part.submit_us;
        total.read_us_sum += part.read_us_sum;
        total.late_injected += part.late_injected;
        total.keepalive_reads += part.keepalive_reads;
        total.keepalive_us_max = std::max(total.keepalive_us_max, part.keepalive_us_max);
        const size_t take = std::min(kMaxLatencies - total.read_us.size(), part.read_us.size());
        total.read_us.insert(total.read_us.end(), part.read_us.begin(), part.read_us.begin() + take);
    }
    return total;
}

uint64_t PleMultiRootReader::cache_capacity() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    uint64_t total = 0;
    for (const auto& root : impl_->roots) total += root->reader->cache_capacity();
    return total;
}

uint64_t PleMultiRootReader::cache_size() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    uint64_t total = 0;
    for (const auto& root : impl_->roots) total += root->reader->cache_size();
    return total;
}

size_t PleMultiRootReader::outstanding_tickets() const {
    std::lock_guard<std::mutex> lk(impl_->tickets_mu);
    return impl_->tickets.size();
}

std::string PleMultiRootReader::root_report() const {
    std::shared_lock<std::shared_mutex> life(impl_->lifecycle_mu);
    std::string report;
    char line[320];
    for (const auto& root : impl_->roots) {
        const ReaderStats stats = root->reader->snapshot();
        const int n = std::snprintf(line, sizeof(line),
            "  root=%016llx reads=%llu bytes=%llu read_p50_us=%.0f read_p95_us=%.0f cache=%llu/%llu rows\n",
            static_cast<unsigned long long>(root->id),
            static_cast<unsigned long long>(stats.reads),
            static_cast<unsigned long long>(stats.bytes),
            stats.percentile(0.50), stats.percentile(0.95),
            static_cast<unsigned long long>(root->reader->cache_size()),
            static_cast<unsigned long long>(root->reader->cache_capacity()));
        if (n > 0) report.append(line, static_cast<size_t>(std::min(n, static_cast<int>(sizeof(line) - 1))));
    }
    return report;
}

void PleMultiRootReader::set_injected_error_root(uint64_t root_id, bool enabled) {
    std::lock_guard<std::mutex> lk(impl_->injected_mu);
    if (enabled) impl_->injected_error_roots.insert(root_id);
    else impl_->injected_error_roots.erase(root_id);
}

}  // namespace strata::ngram
