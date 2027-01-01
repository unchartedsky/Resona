#pragma once

#include "../Audio/FloatRingBuffer.h"
#include "../Audio/OutputBufferQueue.h"
#include "../VulkanUpsampler.h"

#include <atomic>
#include <cstdint>
#include <thread>

struct GpuProcessingContext
{
    VulkanUpsampler *upsampler = nullptr;
    FloatRingBuffer *inputRing = nullptr;
    OutputBufferQueue *outputQueue = nullptr;
    std::atomic<uint64_t> *processedInputFrames = nullptr;
    uint32_t inputSampleRate = 0;
    uint32_t outputSampleRate = 0;
    uint32_t channels = 0;
    uint32_t outputRingCapacityFrames = 0;
    uint32_t idleSleepMs = 0;
};

class GpuProcessingThread
{
  public:
    explicit GpuProcessingThread(GpuProcessingContext *context);

    void start();
    void stop();
    [[nodiscard]] bool hasFailed() const noexcept { return failed.load(std::memory_order_acquire); }

  private:
    void runLoop(std::stop_token stopToken);

    GpuProcessingContext *context = nullptr;
    std::atomic<bool> failed{false};
    std::jthread thread;
};
