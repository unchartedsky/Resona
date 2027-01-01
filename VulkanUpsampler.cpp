#include "VulkanUpsampler.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

// === Configuration Constants ===
namespace VulkanConfig
{
static constexpr uint32_t WORKGROUP_SIZE = 64;
static constexpr uint32_t MAX_TAIL_FRAMES = 16;             // Increased from 4 for better boundary handling
static constexpr uint32_t API_VERSION = VK_API_VERSION_1_2; // Support GPUs from ~2017+
static constexpr float QUEUE_PRIORITY = 1.0f;
static constexpr const char *APP_NAME = "Resona";
} // namespace VulkanConfig

// === Public Interface Implementation ===

bool VulkanUpsampler::initialize(uint32_t inputRate, uint32_t outputRate, uint32_t channels)
{
    if (inputRate == 0 || outputRate == 0 || channels != DEFAULT_CHANNELS || instance != VK_NULL_HANDLE)
    {
        return false;
    }

    numChannels = channels;
    baseRatio = static_cast<float>(outputRate) / inputRate;
    currentRatio.store(baseRatio, std::memory_order_relaxed);
    previousTail.reserve(VulkanConfig::MAX_TAIL_FRAMES * channels);

    if (!initVulkan())
    {
        printf("[!] Vulkan initialization failed\n");
        cleanupVulkan();
        return false;
    }

    // Preallocate for the fixed batch, its history and the maximum adaptive correction.
    constexpr uint32_t maxInputFrames = AdaptivePolicy::FixedBatchFrames + VulkanConfig::MAX_TAIL_FRAMES;
    const VkDeviceSize inputSize = sizeof(float) * maxInputFrames * channels;
    const auto maxOutputFrames = std::ceil(maxInputFrames * baseRatio * (1.0f + AdaptivePolicy::DriftMaxCorrection));
    const VkDeviceSize outputSize = sizeof(float) * static_cast<VkDeviceSize>(maxOutputFrames) * channels;

    for (uint32_t i = 0; i < NUM_SLOTS; ++i)
    {
        // Create fence for async synchronization
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(device, &fenceInfo, nullptr, &slots[i].fence) != VK_SUCCESS)
        {
            printf("[!] Failed to create fence for slot %u\n", i);
            shutdown();
            return false;
        }

        if (!ensureBuffers(slots[i], inputSize, outputSize))
        {
            shutdown();
            return false;
        }
    }

    printf("[+] VulkanUpsampler initialized: %uHz -> %uHz (%u channels, %u slots)\n", inputRate, outputRate, channels,
           NUM_SLOTS);
    printf("[+] Initial buffer capacity: input=%u KB, output=%u KB per slot\n", static_cast<uint32_t>(inputSize / 1024),
           static_cast<uint32_t>(outputSize / 1024));
    printf("[+] Base ratio: %.6f (adaptive ratio enabled)\n", baseRatio);

    return true;
}

bool VulkanUpsampler::setKernel(ResampleKernel kernel)
{
    // If kernel hasn't changed and pipeline already exists, skip recreation
    if (kernel == selectedKernel && computePipeline != VK_NULL_HANDLE)
    {
        return true;
    }

    if (!device || getAvailableSlots() != NUM_SLOTS)
    {
        return false;
    }
    selectedKernel = kernel;

    // Clean up old shader and pipeline if they exist
    if (computePipeline != VK_NULL_HANDLE)
    {
        cleanupPipeline();
    }

    if (shaderModule != VK_NULL_HANDLE)
    {
        vkDestroyShaderModule(device, shaderModule, nullptr);
        shaderModule = VK_NULL_HANDLE;
    }

    // Load new shader
    std::string filename;
    switch (kernel)
    {
    case ResampleKernel::Nearest:
        filename = "nearest.spv";
        break;
    case ResampleKernel::Linear:
        filename = "linear.spv";
        break;
    case ResampleKernel::Cubic:
        filename = "cubic.spv";
        break;
    case ResampleKernel::Sinc:
        filename = "sinc.spv";
        break;
    default:
        printf("[!] Unknown resampling kernel selected\n");
        return false;
    }

    shaderModule = createShaderModule(filename);
    if (shaderModule == VK_NULL_HANDLE)
    {
        printf("[!] Failed to load shader module: %s\n", filename.c_str());
        return false;
    }

    // Create pipeline with new shader
    if (!createPipeline(shaderModule))
    {
        printf("[!] Failed to create compute pipeline\n");
        cleanupPipeline();
        vkDestroyShaderModule(device, shaderModule, nullptr);
        shaderModule = VK_NULL_HANDLE;
        return false;
    }

    // Recreate descriptor sets for all slots with new pipeline
    for (uint32_t i = 0; i < NUM_SLOTS; ++i)
    {
        // Mark descriptor as needing update
        slots[i].descriptorNeedsUpdate = true;

        if (!createDescriptorSet(i))
        {
            printf("[!] Failed to create descriptor set for slot %u\n", i);
            cleanupPipeline();
            vkDestroyShaderModule(device, shaderModule, nullptr);
            shaderModule = VK_NULL_HANDLE;
            return false;
        }
    }

    printf("[+] Pipeline ready (%s kernel)\n", filename.c_str());
    return true;
}

VulkanUpsampler::~VulkanUpsampler()
{
    shutdown();
}

void VulkanUpsampler::shutdown()
{
    if (!instance)
    {
        return;
    }

    if (device)
    {
        // The worker and playback have stopped. Only submitted GPU work can still own buffers.
        vkDeviceWaitIdle(device);
        cleanupPipeline();
        for (auto &slot : slots)
        {
            cleanupGpuSlot(slot);
        }
    }
    cleanupVulkan();
    previousTail.clear();
    pendingHead = pendingCount = currentSlotIndex = 0;
    resetAdaptiveTarget();

    printf("[+] VulkanUpsampler shutdown complete\n");
}

// === Private Implementation ===

bool VulkanUpsampler::initVulkan()
{
    if (!createInstance())
        return false;
    if (!selectPhysicalDevice())
        return false;
    if (!createLogicalDevice())
        return false;
    if (!createCommandObjects())
        return false;

    printf("[+] Vulkan initialization successful\n");
    return true;
}

bool VulkanUpsampler::createInstance()
{
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = VulkanConfig::APP_NAME;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VulkanConfig::API_VERSION;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS)
    {
        printf("[!] Failed to create Vulkan instance\n");
        return false;
    }

    return true;
}

bool VulkanUpsampler::selectPhysicalDevice()
{
    uint32_t deviceCount = 0;
    if (vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr) != VK_SUCCESS || deviceCount == 0)
    {
        printf("[!] No Vulkan-compatible GPUs found\n");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    if (vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()) != VK_SUCCESS || deviceCount == 0)
    {
        return false;
    }

    // Select first suitable device (could be improved with device scoring)
    physicalDevice = devices.front();
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

    VkPhysicalDeviceProperties deviceProps;
    vkGetPhysicalDeviceProperties(physicalDevice, &deviceProps);
    printf("[+] Selected GPU: %s\n", deviceProps.deviceName);
    if (deviceProps.apiVersion < VulkanConfig::API_VERSION)
    {
        printf("[!] Selected GPU does not support required Vulkan API version 1.2 (supported: %d.%d.%d)\n",
               VK_VERSION_MAJOR(deviceProps.apiVersion),
               VK_VERSION_MINOR(deviceProps.apiVersion),
               VK_VERSION_PATCH(deviceProps.apiVersion));
        return false;
    }

    return true;
}

bool VulkanUpsampler::createLogicalDevice()
{
    // Find compute queue family
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);

    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

    const auto family = std::ranges::find_if(queueFamilies, [](const auto &props) {
        return (props.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    });
    if (family == queueFamilies.end())
    {
        printf("[!] No compute-capable queue family found\n");
        return false;
    }
    computeQueueFamily = static_cast<uint32_t>(family - queueFamilies.begin());

    // Create logical device
    VkDeviceQueueCreateInfo queueCreateInfo{};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = computeQueueFamily;
    queueCreateInfo.queueCount = 1;
    queueCreateInfo.pQueuePriorities = &VulkanConfig::QUEUE_PRIORITY;

    VkDeviceCreateInfo deviceCreateInfo{};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.queueCreateInfoCount = 1;
    deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

    if (vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device) != VK_SUCCESS)
    {
        printf("[!] Failed to create logical device\n");
        return false;
    }

    vkGetDeviceQueue(device, computeQueueFamily, 0, &computeQueue);
    return true;
}

bool VulkanUpsampler::createCommandObjects()
{
    // Create command pool with proper flags for command buffer reset
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = computeQueueFamily;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    if (vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS)
    {
        printf("[!] Failed to create command pool\n");
        return false;
    }

    // Allocate command buffers for all slots
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = NUM_SLOTS;

    std::array<VkCommandBuffer, NUM_SLOTS> commandBuffers;
    if (vkAllocateCommandBuffers(device, &allocInfo, commandBuffers.data()) != VK_SUCCESS)
    {
        printf("[!] Failed to allocate command buffers\n");
        return false;
    }

    // Assign command buffers to slots
    for (uint32_t i = 0; i < NUM_SLOTS; ++i)
    {
        slots[i].commandBuffer = commandBuffers[i];
    }

    return true;
}

VkShaderModule VulkanUpsampler::createShaderModule(const std::string &filename)
{
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open())
    {
        printf("[!] Failed to open shader file: %s\n", filename.c_str());
        return VK_NULL_HANDLE;
    }

    const std::streamoff fileSize = file.tellg();
    if (fileSize <= 0 || fileSize % sizeof(uint32_t) != 0)
    {
        printf("[!] Invalid SPIR-V file size: %s\n", filename.c_str());
        return VK_NULL_HANDLE;
    }

    std::vector<uint32_t> words(static_cast<size_t>(fileSize) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(words.data()), fileSize))
    {
        printf("[!] Failed to read shader: %s\n", filename.c_str());
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo createInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    createInfo.codeSize = static_cast<size_t>(fileSize);
    createInfo.pCode = words.data();

    VkShaderModule module;
    if (vkCreateShaderModule(device, &createInfo, nullptr, &module) != VK_SUCCESS)
    {
        printf("[!] Failed to create shader module\n");
        return VK_NULL_HANDLE;
    }

    printf("[+] Shader loaded: %s (%.1f KB)\n", filename.c_str(), fileSize / 1024.0);
    return module;
}

bool VulkanUpsampler::ensureBuffers(GpuSlot &slot, VkDeviceSize inputBytes, VkDeviceSize outputBytes)
{
    if (inputBytes <= slot.inputBufferSize && outputBytes <= slot.outputBufferSize)
    {
        return true;
    }

    inputBytes = std::max(inputBytes, slot.inputBufferSize);
    outputBytes = std::max(outputBytes, slot.outputBufferSize);
    cleanupSlotBuffers(slot);
    if (!createBuffer(inputBytes, slot.inputBuffer, slot.inputMemory, &slot.inputPtr, "input") ||
        !createBuffer(outputBytes, slot.outputBuffer, slot.outputMemory, &slot.outputPtr, "output"))
    {
        cleanupSlotBuffers(slot);
        return false;
    }

    slot.inputBufferSize = inputBytes;
    slot.outputBufferSize = outputBytes;
    slot.descriptorNeedsUpdate = true;
    return true;
}

bool VulkanUpsampler::createBuffer(VkDeviceSize size, VkBuffer &buffer, VkDeviceMemory &memory, void **mappedPtr,
                                   const char *label)
{
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS)
    {
        printf("[!] Failed to create %s buffer\n", label);
        return false;
    }

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

    const auto typeIndex = findMemoryType(memRequirements.memoryTypeBits);
    if (!typeIndex)
    {
        printf("[!] No coherent host-visible memory for %s buffer\n", label);
        return false;
    }

    // ensureBuffers owns all partial allocations and cleans them up together on failure.
    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = *typeIndex;
    if (vkAllocateMemory(device, &allocInfo, nullptr, &memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS ||
        vkMapMemory(device, memory, 0, size, 0, mappedPtr) != VK_SUCCESS)
    {
        printf("[!] Failed to allocate, bind or map %s memory\n", label);
        return false;
    }
    return true;
}

std::optional<uint32_t> VulkanUpsampler::findMemoryType(uint32_t typeFilter) const
{
    // All candidates are host coherent, so mapped reads/writes need no invalidate/flush.
    for (const auto flags : {BUFFER_MEMORY_PROPS_REBAR, BUFFER_MEMORY_PROPS, BUFFER_MEMORY_PROPS_FALLBACK})
    {
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i)
        {
            if ((typeFilter & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & flags) == flags)
            {
                return i;
            }
        }
    }
    return std::nullopt;
}

bool VulkanUpsampler::createPipeline(VkShaderModule shader)
{
    VkDescriptorSetLayoutBinding bindings[2]{};

    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS)
    {
        printf("[!] Failed to create descriptor set layout\n");
        return false;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;

    if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS)
    {
        printf("[!] Failed to create pipeline layout\n");
        return false;
    }

    VkPipelineShaderStageCreateInfo shaderStage{};
    shaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shaderStage.module = shader;
    shaderStage.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = shaderStage;
    pipelineInfo.layout = pipelineLayout;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &computePipeline) != VK_SUCCESS)
    {
        printf("[!] Failed to create compute pipeline\n");
        return false;
    }

    return true;
}

bool VulkanUpsampler::createDescriptorSet(uint32_t slotIndex)
{
    if (descriptorSetLayout == VK_NULL_HANDLE || pipelineLayout == VK_NULL_HANDLE)
    {
        printf("[!] Descriptor set layout or pipeline layout not initialized\n");
        return false;
    }

    if (slotIndex >= NUM_SLOTS)
    {
        printf("[!] Invalid slot index: %u\n", slotIndex);
        return false;
    }

    GpuSlot &slot = slots[slotIndex];

    // Create descriptor pool if not exists (shared across all slots)
    if (descriptorPool == VK_NULL_HANDLE)
    {
        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * NUM_SLOTS};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &poolSize;
        pi.maxSets = NUM_SLOTS;
        if (vkCreateDescriptorPool(device, &pi, nullptr, &descriptorPool) != VK_SUCCESS)
        {
            printf("[!] Failed to create descriptor pool\n");
            return false;
        }
    }

    // Allocate descriptor set for this slot if not exists
    if (slot.descriptorSet == VK_NULL_HANDLE)
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &descriptorSetLayout;
        if (vkAllocateDescriptorSets(device, &ai, &slot.descriptorSet) != VK_SUCCESS)
        {
            printf("[!] Failed to allocate descriptor set for slot %u\n", slotIndex);
            return false;
        }
        slot.descriptorNeedsUpdate = true;
    }

    // Update descriptor set if needed
    if (slot.descriptorNeedsUpdate)
    {
        VkDescriptorBufferInfo inInfo{slot.inputBuffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo outInfo{slot.outputBuffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     slot.descriptorSet,
                     0,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &inInfo,
                     nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.descriptorSet, 1,      0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &outInfo,           nullptr};
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        slot.descriptorNeedsUpdate = false;
    }

    return true;
}

bool VulkanUpsampler::dispatch(uint32_t inSamples, uint32_t outSamples, uint32_t slotIndex)
{
    if (slotIndex >= NUM_SLOTS)
    {
        printf("[!] Invalid slot index: %u\n", slotIndex);
        return false;
    }

    GpuSlot &slot = slots[slotIndex];

    // Reset command buffer
    if (vkResetCommandBuffer(slot.commandBuffer, 0) != VK_SUCCESS)
    {
        printf("[!] Failed to reset command buffer for slot %u\n", slotIndex);
        return false;
    }

    // Begin command buffer
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(slot.commandBuffer, &beginInfo) != VK_SUCCESS)
    {
        printf("[!] Failed to begin command buffer for slot %u\n", slotIndex);
        return false;
    }

    // Bind pipeline and descriptor sets
    vkCmdBindPipeline(slot.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
    vkCmdBindDescriptorSets(slot.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1,
                            &slot.descriptorSet, 0, nullptr);

    // Set push constants with adaptive ratio
    PushConstants push{};
    push.inFrameCount = inSamples / numChannels;
    push.outFrameCount = outSamples / numChannels;

    // Use adaptive ratio if enabled, otherwise use base ratio
    push.ratio = getCurrentRatio();

    vkCmdPushConstants(slot.commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants),
                       &push);

    // Dispatch compute work
    const uint32_t groupCount = (outSamples + VulkanConfig::WORKGROUP_SIZE - 1) / VulkanConfig::WORKGROUP_SIZE;
    vkCmdDispatch(slot.commandBuffer, groupCount, 1, 1);

    // The fence signals completion; this dependency makes shader writes visible to host reads.
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(slot.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);

    // End command buffer
    if (vkEndCommandBuffer(slot.commandBuffer) != VK_SUCCESS)
    {
        printf("[!] Failed to record command buffer for slot %u\n", slotIndex);
        return false;
    }

    // Submit to queue with fence
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &slot.commandBuffer;

    if (vkResetFences(device, 1, &slot.fence) != VK_SUCCESS ||
        vkQueueSubmit(computeQueue, 1, &submit, slot.fence) != VK_SUCCESS)
    {
        printf("[!] Failed to submit compute work for slot %u\n", slotIndex);
        return false;
    }

    return true;
}

uint64_t VulkanUpsampler::processAsync(const float *input, uint32_t inputFrames, CompletionCallback callback)
{
    if (!computePipeline || !input || inputFrames == 0 || pendingCount == NUM_SLOTS)
    {
        return 0;
    }

    const auto index = findAvailableSlot();
    if (!index)
    {
        return 0;
    }

    const uint32_t tailSamples = static_cast<uint32_t>(previousTail.size());
    if (inputFrames > (UINT32_MAX - tailSamples) / numChannels)
    {
        return 0;
    }
    const uint32_t inSamples = inputFrames * numChannels;
    const uint32_t fullInSamples = tailSamples + inSamples;
    const float ratio = getCurrentRatio();
    const float frameCount = (fullInSamples / numChannels) * ratio;
    if (frameCount < 1.0f || frameCount >= static_cast<float>(UINT32_MAX / numChannels))
    {
        return 0;
    }
    const uint32_t outSamples = static_cast<uint32_t>(frameCount) * numChannels;
    const uint32_t skip = static_cast<uint32_t>((tailSamples / numChannels) * ratio) * numChannels;

    auto &slot = slots[*index];
    if (!ensureBuffers(slot, sizeof(float) * fullInSamples, sizeof(float) * outSamples) ||
        (slot.descriptorNeedsUpdate && !createDescriptorSet(*index)))
    {
        return 0;
    }

    // Copy directly to mapped storage. The caller can reuse its input as soon as we return.
    auto *mapped = static_cast<float *>(slot.inputPtr);
    if (tailSamples != 0)
    {
        std::memcpy(mapped, previousTail.data(), sizeof(float) * tailSamples);
    }
    std::memcpy(mapped + tailSamples, input, sizeof(float) * inSamples);
    if (!dispatch(fullInSamples, outSamples, *index))
    {
        return 0;
    }

    slot.expectedOutSamples = outSamples;
    slot.skipOffset = skip;
    slot.callback = std::move(callback);
    slot.inFlight.store(true, std::memory_order_release);
    pendingSlots[(pendingHead + pendingCount) % NUM_SLOTS] = *index;
    ++pendingCount;
    currentSlotIndex = (*index + 1) % NUM_SLOTS;
    updateTailBuffer(input, inSamples);
    return nextSequenceId++;
}

std::optional<size_t> VulkanUpsampler::tryPollAll()
{
    size_t completedCount = 0;
    while (pendingCount > 0)
    {
        const uint32_t index = pendingSlots[pendingHead];
        auto &slot = slots[index];
        const VkResult status = vkGetFenceStatus(device, slot.fence);
        if (status == VK_NOT_READY)
        {
            break; // Keep playback in submission order.
        }

        pendingHead = (pendingHead + 1) % NUM_SLOTS;
        --pendingCount;
        auto callback = std::move(slot.callback);
        if (status != VK_SUCCESS)
        {
            printf("[!] Fence status error for slot %u: %d\n", index, status);
            releaseCompletedSlot(index);
            return std::nullopt;
        }

        if (callback)
        {
            const auto *output = static_cast<const float *>(slot.outputPtr) + slot.skipOffset;
            const uint32_t frames = (slot.expectedOutSamples - slot.skipOffset) / numChannels;
            callback(output, frames, index);
        }
        else
        {
            releaseCompletedSlot(index);
        }
        ++completedCount;
    }
    return completedCount;
}

void VulkanUpsampler::releaseCompletedSlot(uint32_t slotIndex)
{
    if (slotIndex < NUM_SLOTS)
    {
        slots[slotIndex].inFlight.store(false, std::memory_order_release);
    }
}

size_t VulkanUpsampler::getAvailableSlots() const
{
    return std::ranges::count_if(slots, [](const auto &slot) {
        return !slot.inFlight.load(std::memory_order_relaxed);
    });
}

void VulkanUpsampler::updateTailBuffer(const float *input, uint32_t inSamples)
{
    const uint32_t count = std::min(inSamples, VulkanConfig::MAX_TAIL_FRAMES * numChannels);
    previousTail.assign(input + (inSamples - count), input + inSamples);
}

std::optional<uint32_t> VulkanUpsampler::findAvailableSlot() const
{
    for (uint32_t i = 0; i < NUM_SLOTS; ++i)
    {
        const uint32_t index = (currentSlotIndex + i) % NUM_SLOTS;
        if (!slots[index].inFlight.load(std::memory_order_acquire))
        {
            return index;
        }
    }
    return std::nullopt;
}

void VulkanUpsampler::cleanupPipeline()
{
    if (computePipeline != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device, computePipeline, nullptr);
        computePipeline = VK_NULL_HANDLE;
    }
    if (pipelineLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
    }
    if (descriptorSetLayout != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        descriptorSetLayout = VK_NULL_HANDLE;
    }
    if (descriptorPool != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        descriptorPool = VK_NULL_HANDLE;

        // Descriptor sets are automatically freed with pool
        for (uint32_t i = 0; i < NUM_SLOTS; ++i)
        {
            slots[i].descriptorSet = VK_NULL_HANDLE;
        }
    }
}

void VulkanUpsampler::cleanupVulkan()
{
    if (shaderModule != VK_NULL_HANDLE)
    {
        vkDestroyShaderModule(device, shaderModule, nullptr);
        shaderModule = VK_NULL_HANDLE;
    }

    if (device != VK_NULL_HANDLE)
    {
        if (commandPool != VK_NULL_HANDLE)
        {
            vkDestroyCommandPool(device, commandPool, nullptr);
            commandPool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }

    if (instance != VK_NULL_HANDLE)
    {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }

    physicalDevice = VK_NULL_HANDLE;
    computeQueue = VK_NULL_HANDLE;
}

void VulkanUpsampler::cleanupGpuSlot(GpuSlot &cleanupSlot)
{
    cleanupSlot.commandBuffer = VK_NULL_HANDLE;

    if (cleanupSlot.fence != VK_NULL_HANDLE)
    {
        vkDestroyFence(device, cleanupSlot.fence, nullptr);
        cleanupSlot.fence = VK_NULL_HANDLE;
    }

    cleanupSlotBuffers(cleanupSlot);
    cleanupSlot.callback = nullptr;
    cleanupSlot.inFlight.store(false, std::memory_order_relaxed);
}

void VulkanUpsampler::cleanupSlotBuffers(GpuSlot &slotRef)
{
    slotRef.inputBufferSize = 0;
    slotRef.outputBufferSize = 0;
    if (slotRef.inputPtr)
    {
        vkUnmapMemory(device, slotRef.inputMemory);
        slotRef.inputPtr = nullptr;
    }
    if (slotRef.inputBuffer != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device, slotRef.inputBuffer, nullptr);
        slotRef.inputBuffer = VK_NULL_HANDLE;
    }
    if (slotRef.inputMemory != VK_NULL_HANDLE)
    {
        vkFreeMemory(device, slotRef.inputMemory, nullptr);
        slotRef.inputMemory = VK_NULL_HANDLE;
    }

    if (slotRef.outputPtr)
    {
        vkUnmapMemory(device, slotRef.outputMemory);
        slotRef.outputPtr = nullptr;
    }
    if (slotRef.outputBuffer != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device, slotRef.outputBuffer, nullptr);
        slotRef.outputBuffer = VK_NULL_HANDLE;
    }
    if (slotRef.outputMemory != VK_NULL_HANDLE)
    {
        vkFreeMemory(device, slotRef.outputMemory, nullptr);
        slotRef.outputMemory = VK_NULL_HANDLE;
    }
}

// === Adaptive Frame Generation Implementation ===

void VulkanUpsampler::updateAdaptiveParams(uint32_t outputBufferLevel, uint32_t target)
{
    const float pressure = target ? static_cast<float>(outputBufferLevel) / target : 1.0f;
    float targetRatio = baseRatio;
    const float delta = pressure - 1.0f;
    if (std::abs(delta) > AdaptivePolicy::DriftDeadbandRatioDelta)
    {
        const float correction = std::clamp(delta, -1.0f, 1.0f) * AdaptivePolicy::DriftMaxCorrection;
        targetRatio = baseRatio * (1.0f - correction);
    }

    constexpr float weight = AdaptivePolicy::DriftSmoothingFactor;
    currentRatio.store(getCurrentRatio() * (1.0f - weight) + targetRatio * weight, std::memory_order_relaxed);
}

float VulkanUpsampler::getCurrentRatio() const
{
    return currentRatio.load(std::memory_order_relaxed);
}

uint32_t VulkanUpsampler::getTargetBufferLevel() const
{
    return targetBufferLevel.load(std::memory_order_relaxed);
}

GpuUpsamplerRuntimeStatus VulkanUpsampler::getRuntimeStatus() const
{
    GpuUpsamplerRuntimeStatus status{};
    const size_t availableSlots = getAvailableSlots();
    status.totalSlots = NUM_SLOTS;
    status.busySlots = static_cast<uint32_t>(NUM_SLOTS - availableSlots);
    status.currentRatio = getCurrentRatio();
    status.targetBufferLevel = getTargetBufferLevel();
    return status;
}

void VulkanUpsampler::resetAdaptiveTarget(uint32_t frames)
{
    targetBufferLevel.store(frames, std::memory_order_relaxed);
}
