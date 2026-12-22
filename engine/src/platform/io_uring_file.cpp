// Linux io_uring PLE reader, implemented against the kernel UAPI without liburing.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "strata/platform/io_uring_file.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <mutex>
#endif
namespace strata::platform {
#if defined(__linux__)
struct IoUringFile::Impl {
    int file_fd = -1, ring_fd = -1, event_fd = -1;
    bool eventfd_registered = false;
    uint64_t file_size = 0;
    void* sq_ring = MAP_FAILED;
    void* cq_ring = MAP_FAILED;
    void* sqes_map = MAP_FAILED;
    size_t sq_ring_size = 0, cq_ring_size = 0, sqes_size = 0;
    bool single_map = false;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_entries = nullptr, *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    io_uring_sqe* sqes = nullptr;
    std::mutex submit_mutex;
    void release() {
        if (sqes_map != MAP_FAILED) munmap(sqes_map, sqes_size);
        if (single_map) {
            if (sq_ring != MAP_FAILED) munmap(sq_ring, std::max(sq_ring_size, cq_ring_size));
        } else {
            if (sq_ring != MAP_FAILED) munmap(sq_ring, sq_ring_size);
            if (cq_ring != MAP_FAILED) munmap(cq_ring, cq_ring_size);
        }
        sq_ring = cq_ring = sqes_map = MAP_FAILED;
        sq_ring_size = cq_ring_size = sqes_size = 0;
        if (ring_fd >= 0 && eventfd_registered)
            (void) syscall(SYS_io_uring_register, ring_fd, IORING_UNREGISTER_EVENTFD, nullptr, 0u);
        eventfd_registered = false;
        if (ring_fd >= 0) ::close(ring_fd);
        if (event_fd >= 0) ::close(event_fd);
        if (file_fd >= 0) ::close(file_fd);
        ring_fd = file_fd = event_fd = -1;
        file_size = 0;
        single_map = false;
        sq_head = sq_tail = sq_mask = sq_entries = sq_array = nullptr;
        cq_head = cq_tail = cq_mask = nullptr;
        cqes = nullptr; sqes = nullptr;
    }
    void enqueue_nop() {
        std::lock_guard<std::mutex> lock(submit_mutex);
        if (ring_fd < 0 || sq_head == nullptr) return;
        const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        const unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        // A wake NOP is advisory: a full SQ already contains submitted work (normally reads),
        // and their completions notify this worker through the registered eventfd. Dropping this
        // redundant NOP therefore cannot strand the worker; it will wake for the in-flight CQE.
        if (tail - head >= *sq_entries) return;
        const unsigned index = tail & *sq_mask;
        io_uring_sqe& sqe = sqes[index];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_NOP;
        sqe.user_data = DirectFile::WAKE_TAG;
        sq_array[index] = index;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        if (syscall(SYS_io_uring_enter, ring_fd, 1u, 0u, 0u, nullptr, 0u) <= 0)
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
    }
};
#else
struct IoUringFile::Impl {};
#endif
IoUringFile::IoUringFile() = default;
IoUringFile::~IoUringFile() { close(); delete impl_; }
bool IoUringFile::open(const std::string& path, uint32_t queue_depth, std::string& err) {
    if (impl_ == nullptr) impl_ = new Impl;
    close();
#if defined(__linux__)
    if (queue_depth < 2 || queue_depth > 1024) { err = "IoUringFile: queue depth must be 2..1024"; return false; }
    impl_->file_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->file_fd < 0) {
        err = "IoUringFile: cannot open " + path + ": " + std::strerror(errno);
        impl_->release(); return false;
    }
    struct stat st {};
    if (fstat(impl_->file_fd, &st) != 0 || st.st_size < 0) {
        err = "IoUringFile: cannot size " + path + ": " + std::strerror(errno);
        impl_->release(); return false;
    }
    impl_->file_size = static_cast<uint64_t>(st.st_size);
    unsigned entries = 2;
    while (entries < queue_depth + 8) entries <<= 1;
    io_uring_params params {};
    impl_->ring_fd = static_cast<int>(syscall(SYS_io_uring_setup, entries, &params));
    if (impl_->ring_fd < 0) {
        const int e = errno;
        err = "IoUringFile: io_uring unavailable (io_uring_setup): " + std::string(std::strerror(e));
        impl_->release(); return false;
    }
    impl_->event_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (impl_->event_fd < 0) {
        err = "IoUringFile: cannot create completion eventfd: " + std::string(std::strerror(errno));
        impl_->release(); return false;
    }
    if (syscall(SYS_io_uring_register, impl_->ring_fd, IORING_REGISTER_EVENTFD, &impl_->event_fd, 1u) < 0) {
        err = "IoUringFile: cannot register completion eventfd: " + std::string(std::strerror(errno));
        impl_->release(); return false;
    }
    impl_->eventfd_registered = true;
    impl_->sq_ring_size = params.sq_off.array + params.sq_entries * sizeof(unsigned);
    impl_->cq_ring_size = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
    impl_->sqes_size = params.sq_entries * sizeof(io_uring_sqe);
    impl_->single_map = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (impl_->single_map) {
        const size_t ring_size = std::max(impl_->sq_ring_size, impl_->cq_ring_size);
        impl_->sq_ring = mmap(nullptr, ring_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                              impl_->ring_fd, IORING_OFF_SQ_RING);
        impl_->cq_ring = impl_->sq_ring;
        if (impl_->sq_ring == MAP_FAILED) {
            err = "IoUringFile: cannot map shared ring: " + std::string(std::strerror(errno));
            impl_->release(); return false;
        }
    } else {
        impl_->sq_ring = mmap(nullptr, impl_->sq_ring_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                              impl_->ring_fd, IORING_OFF_SQ_RING);
        if (impl_->sq_ring == MAP_FAILED) {
            err = "IoUringFile: cannot map submission ring: " + std::string(std::strerror(errno));
            impl_->release(); return false;
        }
        impl_->cq_ring = mmap(nullptr, impl_->cq_ring_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                              impl_->ring_fd, IORING_OFF_CQ_RING);
        if (impl_->cq_ring == MAP_FAILED) {
            err = "IoUringFile: cannot map completion ring: " + std::string(std::strerror(errno));
            impl_->release(); return false;
        }
    }
    impl_->sqes_map = mmap(nullptr, impl_->sqes_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                           impl_->ring_fd, IORING_OFF_SQES);
    if (impl_->sqes_map == MAP_FAILED) {
        err = "IoUringFile: cannot map submission entries: " + std::string(std::strerror(errno));
        impl_->release(); return false;
    }
    auto* sq_base = static_cast<char*>(impl_->sq_ring);
    auto* cq_base = static_cast<char*>(impl_->cq_ring);
    impl_->sq_head = reinterpret_cast<unsigned*>(sq_base + params.sq_off.head);
    impl_->sq_tail = reinterpret_cast<unsigned*>(sq_base + params.sq_off.tail);
    impl_->sq_mask = reinterpret_cast<unsigned*>(sq_base + params.sq_off.ring_mask);
    impl_->sq_entries = reinterpret_cast<unsigned*>(sq_base + params.sq_off.ring_entries);
    impl_->sq_array = reinterpret_cast<unsigned*>(sq_base + params.sq_off.array);
    impl_->cq_head = reinterpret_cast<unsigned*>(cq_base + params.cq_off.head);
    impl_->cq_tail = reinterpret_cast<unsigned*>(cq_base + params.cq_off.tail);
    impl_->cq_mask = reinterpret_cast<unsigned*>(cq_base + params.cq_off.ring_mask);
    impl_->cqes = reinterpret_cast<io_uring_cqe*>(cq_base + params.cq_off.cqes);
    impl_->sqes = static_cast<io_uring_sqe*>(impl_->sqes_map);
    if (*impl_->sq_entries < queue_depth + 1) {
        err = "IoUringFile: kernel created a submission ring smaller than requested";
        impl_->release(); return false;
    }
    return true;
#else
    (void) path; (void) queue_depth;
    err = "IoUringFile: io_uring is supported only on Linux";
    return false;
#endif
}
void IoUringFile::close() {
#if defined(__linux__)
    if (impl_ != nullptr) impl_->release();
#endif
}
bool IoUringFile::is_open() const {
#if defined(__linux__)
    return impl_ != nullptr && impl_->ring_fd >= 0 && impl_->file_fd >= 0;
#else
    return false;
#endif
}
uint64_t IoUringFile::size() const {
#if defined(__linux__)
    return impl_ != nullptr ? impl_->file_size : 0;
#else
    return 0;
#endif
}
bool IoUringFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
#if defined(__linux__)
    if (!is_open()) { err = "IoUringFile: not open"; return false; }
    if (length == 0 || offset % 4096 || length % 4096 || (reinterpret_cast<uintptr_t>(buffer) % 4096)) {
        err = "IoUringFile: unaligned request"; return false;
    }
    std::lock_guard<std::mutex> lock(impl_->submit_mutex);
    const unsigned head = __atomic_load_n(impl_->sq_head, __ATOMIC_ACQUIRE);
    const unsigned tail = __atomic_load_n(impl_->sq_tail, __ATOMIC_RELAXED);
    if (tail - head >= *impl_->sq_entries) { err = "IoUringFile: submission ring is full"; return false; }
    const unsigned index = tail & *impl_->sq_mask;
    io_uring_sqe& sqe = impl_->sqes[index];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ;
    sqe.fd = impl_->file_fd;
    sqe.off = offset;
    sqe.addr = reinterpret_cast<uint64_t>(buffer);
    sqe.len = length;
    sqe.user_data = tag;
    impl_->sq_array[index] = index;
    __atomic_store_n(impl_->sq_tail, tail + 1, __ATOMIC_RELEASE);
    const long submitted = syscall(SYS_io_uring_enter, impl_->ring_fd, 1u, 0u, 0u, nullptr, 0u);
    if (submitted <= 0) {
        const int e = errno;
        __atomic_store_n(impl_->sq_tail, tail, __ATOMIC_RELEASE);
        err = submitted < 0
            ? "IoUringFile: io_uring_enter submit failed: " + std::string(std::strerror(e))
            : "IoUringFile: io_uring_enter submitted no request";
        return false;
    }
    return true;
#else
    (void) offset; (void) buffer; (void) length; (void) tag;
    err = "IoUringFile: io_uring is supported only on Linux";
    return false;
#endif
}
int IoUringFile::wait(Completion* out, int max, int timeout_ms) {
#if defined(__linux__)
    if (!is_open() || out == nullptr || max <= 0) return 0;
    auto drain = [&]() {
        // Clear the notification before sampling CQ tail. If a completion races with this
        // read, either its CQE is included below or its eventfd count remains readable.
        if (impl_->event_fd >= 0) {
            uint64_t value = 0;
            for (;;) {
                const ssize_t n = ::read(impl_->event_fd, &value, sizeof(value));
                if (n == static_cast<ssize_t>(sizeof(value))) continue;
                if (n < 0 && errno == EINTR) continue;
                break;  // nonblocking eventfd is empty (or unavailable)
            }
        }
        int count = 0;
        unsigned head = __atomic_load_n(impl_->cq_head, __ATOMIC_RELAXED);
        const unsigned tail = __atomic_load_n(impl_->cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail && count < max) {
            const io_uring_cqe& cqe = impl_->cqes[head & *impl_->cq_mask];
            const int result = cqe.res;
            out[count++] = Completion{cqe.user_data, result < 0 ? 0u : static_cast<uint32_t>(result), result >= 0};
            ++head;
        }
        __atomic_store_n(impl_->cq_head, head, __ATOMIC_RELEASE);
        return count;
    };
    int count = drain();
    if (count > 0 || timeout_ms == 0) return count;
    if (timeout_ms > 0) {
        pollfd pfd {}; pfd.fd = impl_->event_fd; pfd.events = POLLIN;
        int rc;
        do { rc = ::poll(&pfd, 1, timeout_ms); } while (rc < 0 && errno == EINTR);
        if (rc <= 0) return 0;
    } else {
        const long rc = syscall(SYS_io_uring_enter, impl_->ring_fd, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0u);
        if (rc < 0 && errno != EINTR) return 0;
    }
    return drain();
#else
    (void) out; (void) max; (void) timeout_ms; return 0;
#endif
}
void IoUringFile::wake() {
#if defined(__linux__)
    if (impl_ != nullptr) impl_->enqueue_nop();
#endif
}
}  // namespace strata::platform
