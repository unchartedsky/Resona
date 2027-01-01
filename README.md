# Resona

Resona is a GPU-accelerated audio resampling and sound modeling engine, built for maximizing audio playback potential across platforms.

## Windows Build Requirements (x64)

Use Visual Studio 2026 with the **Desktop development with C++** workload, a Windows SDK (10.0), and the MSVC toolset for your configuration.

| Configuration | MSVC toolset | C++ standard | Vulkan SDK location |
| --- | --- | --- | --- |
| Debug x64 | v145 | C++23 | `C:\VulkanSDK\1.4.370.0` in [Resona.vcxproj](Resona.vcxproj) |
| Release x64 | v145 | C++23 | `$(VULKAN_SDK)` via [Vulkan.props](Vulkan.props) |

- **[miniaudio v0.11.26](https://github.com/mackron/miniaudio)**: Place `miniaudio.h` next to `Resona.sln`. The header is not included in the repository.
- **[Vulkan SDK 1.4.370.0](https://vulkan.lunarg.com/)**: Set `VULKAN_SDK` to the SDK root. For Debug, update both the include and library paths in the project if you install the SDK elsewhere.
- **Vulkan 1.2 or later**: The GPU and driver must support this API version at runtime. It is independent of the SDK version.

### Check Dependencies

Run these commands in PowerShell from the repository root:

```powershell
Select-String -Path .\miniaudio.h -Pattern '^miniaudio - v'
$env:VULKAN_SDK
vulkaninfo --summary | Select-String 'apiVersion|deviceName'
```

Check for `miniaudio - v0.11.26`, the SDK path ending in `1.4.370.0`, and an `apiVersion` of at least `1.2` for the GPU running Resona.

## Build and Run

Open `Resona.sln`, select **x64** and either **Debug** or **Release**, then choose **Build > Build Solution**.

Visual Studio does not compile the GLSL shaders automatically. Run these commands from the repository root before the first launch and after editing the shaders:

```powershell
& "$env:VULKAN_SDK\Bin\glslangValidator.exe" -V nearest.comp -o nearest.spv
& "$env:VULKAN_SDK\Bin\glslangValidator.exe" -V linear.comp -o linear.spv
```

Resona loads the SPIR-V files from the process working directory. Use the repository root as the working directory in Visual Studio, or copy both `.spv` files to the directory you launch `Resona.exe` from.

## 🔊 Current Audio Pipeline (Windows)

Application (e.g. Spotify) → VB-CABLE → Resona → DAC

- **Application (Spotify, etc.)**:  
  Any application that can select **VB-CABLE** as the output device via Windows Volume Mixer.
- **VB-CABLE**: Virtual audio device for routing output  
- **Resona**: GPU-based audio upsampler (Vulkan)  
- **DAC**: Final audio output device  
  - Must support **384kHz** output.  
  - ✅ Tested devices: **Questyle M12i**, **iFi Uno**

## Runtime Buffering And Drift Control

Resona currently uses a startup calibration model for output buffer control.

- At startup and after an underrun, Resona samples the output buffer once when prebuffering completes, before starting playback.
- The submission planner and drift controller use a **15%** bootstrap target until that measurement is available. Both then use the measured frame count.
- After startup, drift handling is intended to follow observed device behavior rather than force a permanent fixed setpoint.
- Playback restarts or diagnostic flows may explicitly reinitialize the pressure/target state.

This is important because different DACs may drift in different directions over time. One device may slowly drain the output margin while another may slowly accumulate it.

## Runtime Telemetry

The live status line is intended to help diagnose underruns, drift behavior, and device-specific playback characteristics.

Example shape:

`Out:160417(15%-15238) Min:120000 GPU:36/48 Ratio:8.707962(+0.005%) Target:95% ZF:0 InDrop:0 159s`

Field meanings:

- `Out`
  - Current output ring buffer level in frames.
  - The percentage in parentheses is the current fill ratio versus total output ring capacity.
  - The signed value in parentheses is the recent output buffer change rate.
- `Min`
  - Lowest observed output buffer level since the last prebuffer.
  - This is usually more important than average fill level when diagnosing audible glitches.
- `GPU`
  - Busy GPU processing slots versus total available slots.
- `Ratio`
  - Current resampling ratio.
  - The percentage in parentheses shows drift relative to the base ratio.
- `Target`
  - Current output buffer level relative to the adaptive target/baseline.
- `ZF`
  - Zero-fill event count since the last prebuffer.
  - A zero-fill event means playback requested samples that were not ready, so the remaining region was filled with silence.
- `InDrop`
  - Total input frames lost at the capture ring, including across playback restarts.
  - The session summary separates rejected new frames from overwritten old frames. Accepted frames include those later overwritten.
  - GPU submission errors are reported separately, not counted as capture drops.

When diagnosing playback quality, prioritize these signals in this order:

1. `ZF` or `InDrop` increasing
2. `Min` trending too low
3. `Ratio` drifting persistently in one direction for a specific DAC

## Underrun And Recovery Notes

- Playback callbacks zero-fill any missing samples rather than reading invalid data.
- If the remaining output margin drops below the configured minimum threshold, the runtime marks an underrun condition.
- `AppRuntime` owns recovery orchestration: it reacts to the underrun signal, requests playback restart through `AudioDeviceManager`, resets recovery telemetry, and triggers adaptive target recalibration.
- `AudioDeviceManager` remains responsible only for device lifecycle operations such as playback restart.
- A failed GPU submission is retried with the same audio, up to three attempts in total. Persistent failure, a fence error, a rejected output block or a failed playback restart ends the session with a nonzero exit code.

This behavior is intentionally conservative and is meant to keep the audio I/O path predictable while drift tuning continues.

## 🪪 License

This project is licensed under the [MIT No Attribution (MIT-0)](LICENSE) license.  
You may use, modify, and distribute it freely without attribution.
