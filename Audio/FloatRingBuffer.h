#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// One capture producer and one GPU consumer.
class FloatRingBuffer
{
  public:
    void init(uint32_t totalSamples)
    {
        buffer.resize(totalSamples);
        size = totalSamples;
        sizeMask = std::has_single_bit(size) ? size - 1 : 0;
        writePos.store(0, std::memory_order_relaxed);
        readPos.store(0, std::memory_order_relaxed);

        printf("[+] Ring buffer initialized: %u samples (%.1f KB)\n", size, (size * sizeof(float)) / 1024.0f);
    }

    struct PushResult
    {
        uint32_t acceptedSamples;
        uint32_t overwrittenSamples;
    };

    PushResult push(const float *data, uint32_t count) noexcept
    {
        if (count == 0 || count > size) [[unlikely]]
        {
            return {};
        }

        uint32_t overwritten = 0;
        const uint64_t writeIdx = writePos.load(std::memory_order_relaxed);
        const uint64_t nextWrite = writeIdx + count;
        if (nextWrite - readPos.load(std::memory_order_acquire) > size) [[unlikely]]
        {
            // Never overwrite a range while pop is copying it. Drop this block rather than wait.
            if (reading.test_and_set(std::memory_order_acquire))
            {
                return {};
            }
            const uint64_t oldest = nextWrite - size;
            const uint64_t currentRead = readPos.load(std::memory_order_relaxed);
            if (currentRead < oldest)
            {
                overwritten = static_cast<uint32_t>(oldest - currentRead);
                readPos.store(oldest, std::memory_order_release);
            }
            reading.clear(std::memory_order_release);
        }

        const uint32_t writeOffset = offset(writeIdx);
        const uint32_t endSpace = size - writeOffset;
        if (count <= endSpace)
        {
            std::memcpy(&buffer[writeOffset], data, count * sizeof(float));
        }
        else
        {
            std::memcpy(&buffer[writeOffset], data, endSpace * sizeof(float));
            std::memcpy(&buffer[0], data + endSpace, (count - endSpace) * sizeof(float));
        }

        writePos.store(writeIdx + count, std::memory_order_release);
        return {count, overwritten};
    }

    uint32_t pop(float *out, uint32_t count) noexcept
    {
        if (reading.test_and_set(std::memory_order_acquire)) [[unlikely]]
        {
            return 0;
        }

        const uint64_t readIdx = readPos.load(std::memory_order_relaxed);
        const uint64_t writeIdx = writePos.load(std::memory_order_acquire);
        const auto toRead = static_cast<uint32_t>(std::min<uint64_t>(count, writeIdx - readIdx));
        if (toRead == 0) [[unlikely]]
        {
            reading.clear(std::memory_order_release);
            return 0;
        }

        const uint32_t readOffset = offset(readIdx);
        const uint32_t endSpace = size - readOffset;
        if (toRead <= endSpace)
        {
            std::memcpy(out, &buffer[readOffset], toRead * sizeof(float));
        }
        else
        {
            std::memcpy(out, &buffer[readOffset], endSpace * sizeof(float));
            std::memcpy(out + endSpace, &buffer[0], (toRead - endSpace) * sizeof(float));
        }

        readPos.store(readIdx + toRead, std::memory_order_release);
        reading.clear(std::memory_order_release);
        return toRead;
    }

    uint32_t available() const noexcept
    {
        const uint64_t readIdx = readPos.load(std::memory_order_relaxed);
        const uint64_t writeIdx = writePos.load(std::memory_order_acquire);
        return static_cast<uint32_t>(std::min<uint64_t>(writeIdx - readIdx, size));
    }

  private:
    uint32_t offset(uint64_t index) const noexcept
    {
        return static_cast<uint32_t>(sizeMask ? index & sizeMask : index % size);
    }

    std::vector<float> buffer;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    alignas(64) std::atomic<uint64_t> writePos{0};
    alignas(64) std::atomic<uint64_t> readPos{0};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    uint32_t size{0};
    uint32_t sizeMask{0};
    std::atomic_flag reading{};
};
