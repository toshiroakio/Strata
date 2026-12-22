#pragma once
#include "strata/platform/direct_file.hpp"
namespace strata::platform {
class IoUringFile {
public:
    IoUringFile();
    ~IoUringFile();
    IoUringFile(const IoUringFile&) = delete;
    IoUringFile& operator=(const IoUringFile&) = delete;
    bool open(const std::string& path, uint32_t queue_depth, std::string& err);
    void close();
    bool is_open() const;
    uint64_t size() const;
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);
    int wait(Completion* out, int max, int timeout_ms);
    void wake();
private:
    struct Impl;
    Impl* impl_ = nullptr;
};
}  // namespace strata::platform
