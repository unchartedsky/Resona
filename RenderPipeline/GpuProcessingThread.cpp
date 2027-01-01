#include "GpuProcessingThread.h"

#include "SubmissionPlanner.h"

#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace
{
void ReleaseCompletedOutputSlot(void *ownerContext, uint32_t slotIndex)
{
    if (!ownerContext)
    {
        return;
    }

    static_cast<VulkanUpsampler *>(ownerContext)->releaseCompletedSlot(slotIndex);
}
} // namespace

GpuProcessingThread::GpuProcessingThread(GpuProcessingContext *context)
    : context(context)
{
}

void GpuProcessingThread::start()
{
    if (!thread.joinable())
    {
        failed.store(false, std::memory_order_relaxed);
        thread = std::jthread([this](std::stop_token token) { runLoop(token); });
    }
}

void GpuProcessingThread::stop()
{
    if (thread.joinable())
    {
        thread.request_stop();
        thread.join();
    }
}

void GpuProcessingThread::runLoop(std::stop_token stopToken)
{
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif

    printf("[+] GPU processing thread started (adaptive mode)\n");

    constexpr uint32_t batchFrames = VulkanUpsampler::AdaptivePolicy::FixedBatchFrames;
    const uint32_t batchSamples = batchFrames * context->channels;
    std::vector<float> inputBuffer(batchSamples);
    const float baseRatio = static_cast<float>(context->outputSampleRate) / context->inputSampleRate;
    const uint32_t bootstrapTarget =
        context->outputRingCapacityFrames * VulkanUpsampler::AdaptivePolicy::TargetBufferPercent / 100;
    constexpr uint32_t maxAttempts = 3;
    uint32_t pendingFrames = 0;
    uint32_t attempts = 0;

    while (!stopToken.stop_requested())
    {
        // Completions must be delivered even if there are no free slots or no new input.
        if (!context->upsampler->tryPollAll().has_value() || hasFailed())
        {
            failed.store(true, std::memory_order_release);
            break;
        }
        const uint32_t outputBufferFrames = context->outputQueue->available() / context->channels;
        const uint32_t availableInputFrames = context->inputRing->available() / context->channels;
        const size_t availableSlots = context->upsampler->getAvailableSlots();
        const float adaptiveRatio = context->upsampler->getCurrentRatio();
        const float plannerRatio = adaptiveRatio > 0.0f ? adaptiveRatio : baseRatio;
        const uint32_t expectedOutputFramesPerBatch = static_cast<uint32_t>(batchFrames * plannerRatio);

        SubmissionInputs plannerInputs{};
        plannerInputs.outputBufferFrames = outputBufferFrames;
        plannerInputs.outputRingCapacityFrames = context->outputRingCapacityFrames;
        plannerInputs.availableInputFrames = availableInputFrames + (pendingFrames ? batchFrames : 0);
        plannerInputs.availableSlots = static_cast<uint32_t>(availableSlots);
        plannerInputs.batchFrames = batchFrames;
        plannerInputs.expectedOutputFramesPerBatch = expectedOutputFramesPerBatch;
        plannerInputs.idleSleepMs = context->idleSleepMs;
        const uint32_t target = context->upsampler->getTargetBufferLevel();
        plannerInputs.targetBufferFrames = target ? target : bootstrapTarget;
        plannerInputs.maxSubmittedBatches = VulkanUpsampler::AdaptivePolicy::MaxSubmittedBatches;
        plannerInputs.submitCriticalThreshold = VulkanUpsampler::AdaptivePolicy::SubmitCriticalThreshold;
        plannerInputs.submitLowThreshold = VulkanUpsampler::AdaptivePolicy::SubmitLowThreshold;
        plannerInputs.sleepCriticalThreshold = VulkanUpsampler::AdaptivePolicy::SleepCriticalThreshold;
        plannerInputs.sleepLowThreshold = VulkanUpsampler::AdaptivePolicy::SleepLowThreshold;

        const SubmissionPlan plan = SubmissionPlanner::Build(plannerInputs);

        context->upsampler->updateAdaptiveParams(outputBufferFrames, plannerInputs.targetBufferFrames);

        for (uint32_t i = 0; i < plan.batchesToSubmit; ++i)
        {
            // Keep the oldest batch in place until Vulkan has accepted it.
            if (pendingFrames == 0)
            {
                pendingFrames = context->inputRing->pop(inputBuffer.data(), batchSamples) / context->channels;
                if (pendingFrames == 0)
                {
                    break;
                }
            }

            const uint64_t sequenceId = context->upsampler->processAsync(
                inputBuffer.data(), pendingFrames,
                [this, readFrames = pendingFrames](const float *output, uint32_t outputFrames, uint32_t slotIndex) {
                    const uint32_t outputSamples = outputFrames * context->channels;

                    if (!context->outputQueue->pushBlock(output, outputSamples, context->upsampler, slotIndex,
                                                         ReleaseCompletedOutputSlot))
                    {
                        ReleaseCompletedOutputSlot(context->upsampler, slotIndex);
                        printf("[!] Output queue rejected a completed GPU batch\n");
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    if (context->processedInputFrames)
                    {
                        context->processedInputFrames->fetch_add(readFrames, std::memory_order_relaxed);
                    }
                });

            if (sequenceId == 0)
            {
                if (++attempts == maxAttempts)
                {
                    printf("[!] GPU submission failed after %u attempts (%u input frames)\n", attempts, pendingFrames);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                break;
            }
            pendingFrames = 0;
            attempts = 0;
        }

        if (plan.sleepMs > 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(plan.sleepMs));
        }
    }

    printf("[+] GPU processing thread stopped\n");
}
