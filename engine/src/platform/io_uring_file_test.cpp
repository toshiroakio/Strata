#include "strata/platform/io_uring_file.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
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
    file.wake();
    const int wake_n = file.wait(completion, 4, -1);
    const bool wake_ok = wake_n == 1 && completion[0].tag == strata::platform::DirectFile::WAKE_TAG;
    std::free(buffer); file.close();
    if (!read_ok || !wake_ok) {
        std::fprintf(stderr, "io_uring read/wake mismatch (read_n=%d wake_n=%d)\n", n, wake_n);
        return 1;
    }
    return 0;
#endif
}
