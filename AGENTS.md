# AGENTS.md

Use this file as the shared source of development instructions for Resona.

## Working Agreements

- State assumptions and surface alternative interpretations. If the requirements are ambiguous, ask before changing code.
- Define success criteria first. For multi-step tasks, outline a short plan with verification points.
- Implement only the requested behavior. Point out simpler options and avoid speculative abstractions or configuration.
- Match the surrounding style. Avoid unrelated refactoring, formatting, and cleanup. Unless cleanup is requested, remove only code made obsolete by your changes.
- Verify changes with the relevant builds, tests, or reproduction steps. Report what was checked and what remains unverified.
- Leave rollbacks to the user. After a rollback, investigate the root cause rather than automatically reverting other changes.

## Warnings And Documentation

- Fix warnings in Resona code at the source rather than suppressing them. Leave third-party code and its warnings alone unless explicitly asked.
- Keep explicit miniaudio and Vulkan version checks in `README.md`. Distinguish the installed Vulkan SDK from the GPU's supported API version.
- Document how to reset or override buffer pressure and adaptive targets, including the available configuration options.
- Keep this file current. Remove completed one-off tasks and obsolete guidance, but retain ongoing design constraints.

## Project Direction

Resona is evolving from a GPU upsampler into a broader sound rendering engine.

### Long-term goals
- Support **Windows, Linux, Android, iOS, and macOS**
- Keep the **input/output path robust and predictable**
- Allow the **upsampler / renderer side** to evolve more aggressively as rendering features grow
- Provide a simple UI for viewing input/output sources and configuring filter combinations and settings

## Architecture Priorities

### 1. Input / Output stability first
The audio device layer, buffering model, restart/recovery behavior, and platform-facing I/O code should remain conservative and reliable.

This part of the system should prioritize:
- predictable behavior
- clean shutdown and restart handling
- minimal glitching / underrun risk
- platform portability
- clear synchronization rules

### 2. Renderer / upsampler evolution second
The GPU processing path can evolve toward a sound rendering engine with more advanced behavior over time.

This part of the system may eventually include:
- multiple rendering kernels
- composition of multiple renderer backends within one render pipeline
- chaining or combining AI models with renderer stages
- richer interpolation / synthesis strategies
- GPU-driven sound generation or transformation
- more flexible scheduling and buffering policies

## Current Runtime Shape

The current codebase is moving toward a thin application entry point with explicit subsystem boundaries.

### Runtime layers
- `main.cpp`
  - process entry point
  - signal handling
  - handoff into `AppRuntime`
- `Runtime/`
  - application orchestration
  - shared runtime hooks
  - status and session reporting
- `Audio/`
  - device lifecycle
  - callback-facing state
  - ring buffer transport
  - shared audio configuration
- `RenderPipeline/`
  - GPU worker thread
  - submission planning and scheduling policy
- `VulkanUpsampler`
  - one renderer backend implementation inside the broader rendering direction

### Near-term intent
- keep `main.cpp` as a thin entry point and high-level control handoff
- keep audio callback paths explicit and minimal
- keep renderer scheduling policy separable from device and buffer management
- treat `VulkanUpsampler` as one backend path, not the final architecture boundary

## Buffering And Drift Control Notes

- At startup and after an underrun, capture the output buffer level when prebuffering completes, before playback starts.
- Use the fixed 15% bootstrap target only until calibration. The submission planner and drift controller should then share the measured baseline.
- Ongoing pressure / target behavior should be driven primarily by captured startup conditions and live drift telemetry, not by a permanently enforced fixed setpoint.
- Reinitializing or overriding pressure / target state should remain an explicit runtime action so device restarts and diagnostics can reset the controller cleanly.

## Telemetry Priorities

When diagnosing playback quality, prioritize worst-case margin over average fill level.

Important runtime signals:
- current output buffer level
- minimum observed output buffer level
- zero-fill event count
- zero-fill sample count
- dropped input frames, distinguishing rejected new frames from overwritten old frames
- adaptive ratio drift relative to base ratio

These metrics should guide tuning for device-specific drift behavior and underrun recovery.

## API Design Guidance

When possible:
- keep the public API surface small
- move implementation helpers to private scope
- prefer stable high-level entry points over exposing low-level internal helpers

## Cleanup Guidance

When cleanup is in scope:
- remove completed, already-applied temporary code paths
- remove pilot / proof-of-concept code once it is no longer used
- prefer simplifying legacy synchronous or unused helper paths if the active architecture is async

## Practical Interpretation For Current Codebase

- Treat the **audio I/O path** as the stable foundation
- Treat the **GPU upsampler path** as the main experimentation and expansion area
- Favor correctness, recoverability, and maintainability over premature optimization in shared infrastructure
