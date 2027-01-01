#pragma once
#include "GpuUpsampler.h"
#include <array>
#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

struct GpuSlot
{
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkBuffer inputBuffer = VK_NULL_HANDLE;
    VkDeviceMemory inputMemory = VK_NULL_HANDLE;
    void *inputPtr = nullptr;

    VkBuffer outputBuffer = VK_NULL_HANDLE;
    VkDeviceMemory outputMemory = VK_NULL_HANDLE;
    void *outputPtr = nullptr;

    // Per-slot descriptor set for independent resource binding
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    bool descriptorNeedsUpdate = true;

    // Per-slot buffer size tracking
    VkDeviceSize inputBufferSize = 0;
    VkDeviceSize outputBufferSize = 0;

    // async state
    // Only the GPU worker changes slot data. Playback releases ownership after its last read.
    std::atomic<bool> inFlight{false};
    uint32_t expectedOutSamples = 0;
    uint32_t skipOffset = 0; // samples to skip due to tail

    // Callback storage for async API
    std::function<void(const float *, uint32_t, uint32_t)> callback;
};

/**
 * @brief Vulkan-based GPU audio upsampler implementation.
 */
class VulkanUpsampler : public GpuUpsampler
{
  public:
    struct AdaptivePolicy
    {
        static constexpr uint32_t FixedBatchFrames = 512;
        static constexpr uint32_t TargetBufferPercent = 15;
        static constexpr uint32_t MaxSubmittedBatches = 4;

        static constexpr float SubmitCriticalThreshold = 0.4f;
        static constexpr float SubmitLowThreshold = 0.7f;

        static constexpr float SleepCriticalThreshold = 0.3f;
        static constexpr float SleepLowThreshold = 0.6f;

        static constexpr float DriftDeadbandRatioDelta = 0.02f;
        static constexpr float DriftMaxCorrection = 0.002f;
        static constexpr float DriftSmoothingFactor = 0.05f;
    };

    // A callback owns the mapped output until it calls releaseCompletedSlot exactly once.
    using CompletionCallback = std::function<void(const float *output, uint32_t outputFrames, uint32_t slotIndex)>;

    // === Multi-Slot Configuration ===
    static constexpr uint32_t NUM_SLOTS = 48;

    bool initialize(uint32_t inputRate, uint32_t outputRate, uint32_t channels) override;

    ~VulkanUpsampler() override;

    [[nodiscard]] bool setKernel(ResampleKernel kernel) override;

    // Submission and polling belong to one GPU worker. Playback may release slots concurrently.

    /// @brief Submit work without waiting (fully async)
    /// @param input Stereo input, copied before returning
    /// @param inputFrames Number of input frames
    /// @param callback Runs on the polling thread and owns the slot until releaseCompletedSlot
    /// @return Sequence ID for tracking, or 0 on failure
    uint64_t processAsync(const float *input, uint32_t inputFrames, CompletionCallback callback = nullptr);

    /// @brief Poll and process all completed work without blocking
    /// @return Number of completed jobs, or nullopt on a fence error.
    [[nodiscard]] std::optional<size_t> tryPollAll();

    void releaseCompletedSlot(uint32_t slotIndex);

    /// @brief Get number of available slots
    size_t getAvailableSlots() const;

    /// @brief Set adaptive processing parameters based on buffer state
    /// @param outputBufferLevel Current output buffer level in frames
    /// @param target Target used by the submission planner for this iteration
    void updateAdaptiveParams(uint32_t outputBufferLevel, uint32_t target);

    /// @brief Get current adaptive ratio
    /// @return Current ratio being used for resampling
    float getCurrentRatio() const;

    /// @brief Get current target buffer level
    /// @return Target buffer level in frames
    uint32_t getTargetBufferLevel() const;

    void resetAdaptiveTarget(uint32_t frames = 0) override;

    GpuUpsamplerRuntimeStatus getRuntimeStatus() const override;

    void shutdown() override;

  private:
    // === Initialization and Cleanup ===

    /// @brief Initialize Vulkan instance, device, and command objects
    bool initVulkan();

    /// @brief Clean up all Vulkan resources in proper order
    void cleanupVulkan();

    /// @brief Clean up compute pipeline objects
    void cleanupPipeline();

    /// @brief Create shader module from SPIR-V bytecode file
    VkShaderModule createShaderModule(const std::string &filename);

    void cleanupSlotBuffers(GpuSlot &slotRef);

    void cleanupGpuSlot(GpuSlot &cleanupSlot);

    // === Vulkan Initialization Functions ===
    bool createInstance();
    bool selectPhysicalDevice();
    bool createLogicalDevice();
    bool createCommandObjects();

    // === Resource Management ===

    bool ensureBuffers(GpuSlot &slot, VkDeviceSize inputBytes, VkDeviceSize outputBytes);

    /// @brief Create descriptor set for specific slot
    /// @param slotIndex Target slot index
    bool createDescriptorSet(uint32_t slotIndex);

    /// @brief Create compute pipeline with given shader
    /// @param shaderModule Compiled shader module
    bool createPipeline(VkShaderModule shaderModule);

    // === Buffer Management Functions ===
    bool createBuffer(VkDeviceSize size, VkBuffer &buffer, VkDeviceMemory &memory, void **mappedPtr, const char *label);
    std::optional<uint32_t> findMemoryType(uint32_t typeFilter) const;

    /// @brief Dispatch compute shader with given sample counts for specific slot
    /// @param inSamples Input sample count
    /// @param outSamples Output sample count
    /// @param slotIndex Target slot index
    bool dispatch(uint32_t inSamples, uint32_t outSamples, uint32_t slotIndex);

    std::optional<uint32_t> findAvailableSlot() const;

    // === Utility Functions ===
    void updateTailBuffer(const float *input, uint32_t inSamples);

    // === Constants ===
    static constexpr uint32_t DEFAULT_CHANNELS = 2;

    // OPTIMIZED: ReBAR-aware memory properties for maximum performance
    // Priority order (tries each in sequence):
    // 1. DEVICE_LOCAL + HOST_VISIBLE (ReBAR): GPU VRAM with CPU direct access
    // 2. HOST_VISIBLE + HOST_CACHED: Shared memory with CPU cache
    // 3. HOST_VISIBLE + HOST_COHERENT: Fallback shared memory

    // Best: ReBAR-enabled (DEVICE_LOCAL + HOST_VISIBLE)
    // GPU reads from fast VRAM, CPU writes directly via ReBAR
    static constexpr VkMemoryPropertyFlags BUFFER_MEMORY_PROPS_REBAR =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | // GPU VRAM (fastest for GPU)
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | // CPU can write (ReBAR)
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT; // Auto sync

    // Good: Cached shared memory (without ReBAR)
    static constexpr VkMemoryPropertyFlags BUFFER_MEMORY_PROPS =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    // Fallback: Non-cached shared memory
    static constexpr VkMemoryPropertyFlags BUFFER_MEMORY_PROPS_FALLBACK =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    /**
     * @brief Push constant structure (must match shader layout exactly)
     */
    struct PushConstants
    {
        uint32_t inFrameCount;  ///< Number of input frames
        uint32_t outFrameCount; ///< Number of output frames
        float ratio;            ///< Resample ratio (output/input)
    };

    // === Configuration ===
    ResampleKernel selectedKernel = ResampleKernel::Linear;
    uint32_t numChannels = DEFAULT_CHANNELS;

    std::vector<float> previousTail;

    VkPhysicalDeviceMemoryProperties memoryProperties{};
    uint32_t computeQueueFamily = 0;

    // === Core Vulkan Objects ===
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;

    // === Command Objects ===
    VkCommandPool commandPool = VK_NULL_HANDLE;

    // === Pipeline Objects ===
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline computePipeline = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    // Note: individual descriptor sets now stored per-slot

    // === Multi-Slot State ===
    std::array<GpuSlot, NUM_SLOTS> slots;
    uint32_t currentSlotIndex = 0; // Round-robin slot selection

    // One pending entry per submitted slot, in submission order.
    uint64_t nextSequenceId = 1;
    std::array<uint32_t, NUM_SLOTS> pendingSlots{};
    uint32_t pendingHead = 0;
    uint32_t pendingCount = 0;

    float baseRatio = 1.0f;
    std::atomic<float> currentRatio{1.0f};
    std::atomic<uint32_t> targetBufferLevel{0};
};
