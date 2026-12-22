#include "strata/platform/io_uring_file.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif
int main() {
#if !defined(__linux__)
    return 77;
#else
    char path[] = "/tmp/strata-io-uring-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    std::vector<unsigned char> expected(4096);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<unsigned char>((i * 73u + 19u) & 255u);
    if (write(fd, expected.data(), expected.size()) != static_cast<ssize_t>(expected.size())) {
        close(fd); unlink(path); return 1;
    }
    close(fd);
    // Queue-depth validation is independent of kernel io_uring availability.
    strata::platform::IoUringFile invalid_depth_file;
    std::string depth_error;
    if (invalid_depth_file.open(path, 1, depth_error) ||
        depth_error.find("must be 2..1024") == std::string::npos ||
        invalid_depth_file.is_open()) {
        std::fprintf(stderr, "queue_depth=1 was not rejected with the documented 2..1024 error: %s\n",
                     depth_error.c_str());
        invalid_depth_file.close();
        unlink(path);
        return 1;
    }

    strata::platform::IoUringFile file;
    std::string err;
    if (!file.open(path, 8, err)) {
        unlink(path);
        std::fprintf(stderr, "SKIPPED: %s\n", err.c_str());
        return err.find("io_uring unavailable") != std::string::npos ? 77 : 1;
    }
    unlink(path);
    void* buffer = nullptr;
    if (posix_memalign(&buffer, 4096, 4096) != 0 || buffer == nullptr) return 1;
    std::memset(buffer, 0, 4096);
    if (!file.submit(0, buffer, 4096, 17, err)) {
        std::fprintf(stderr, "submit failed: %s\n", err.c_str());
        std::free(buffer); return 1;
    }
    strata::platform::Completion completion[4];
    const int n = file.wait(completion, 4, -1);
    const bool read_ok = n == 1 && completion[0].tag == 17 && completion[0].ok &&
                         completion[0].bytes == 4096 && std::memcmp(buffer, expected.data(), 4096) == 0;

    // Force wait(timeout_ms > 0) to enter poll(eventfd): the read is submitted only
    // after wait has started, so an already-present CQE cannot make this test pass.
    std::memset(buffer, 0, 4096);
    bool timeout_submit_ok = false;
    std::string timeout_submit_error;
    std::thread delayed_submit([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        timeout_submit_ok = file.submit(0, buffer, 4096, 18, timeout_submit_error);
    });
    const int timeout_n = file.wait(completion, 4, 5000);
    delayed_submit.join();
    const bool timeout_ok = timeout_submit_ok && timeout_n == 1 &&
                            completion[0].tag == 18 && completion[0].ok &&
                            completion[0].bytes == 4096 &&
                            std::memcmp(buffer, expected.data(), 4096) == 0;

    file.wake();
    const int wake_n = file.wait(completion, 4, -1);
    const bool wake_ok = wake_n == 1 && completion[0].tag == strata::platform::DirectFile::WAKE_TAG;
    std::free(buffer); file.close();
    if (!read_ok || !timeout_ok || !wake_ok) {
        std::fprintf(stderr,
                     "io_uring read/wait(timeout)/wake mismatch (read_n=%d timeout_n=%d "
                     "timeout_submit=%d submit_error=%s wake_n=%d)\n",
                     n, timeout_n, timeout_submit_ok ? 1 : 0, timeout_submit_error.c_str(), wake_n);
        return 1;
    }
    return 0;
#endif
}
