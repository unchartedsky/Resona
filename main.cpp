#define NOMINMAX

#include <atomic>
#include <csignal>
#include <cstdlib>

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#include "Runtime/AppRuntime.h"

namespace
{
AppRuntime appRuntime;
static_assert(std::atomic<bool>::is_always_lock_free);

void signal_handler(int) noexcept
{
    appRuntime.RequestStop();
}
} // namespace

int main()
{
    std::signal(SIGINT, signal_handler);
    const int exitCode = appRuntime.Initialize() ? appRuntime.Run() : EXIT_FAILURE;
    std::signal(SIGINT, SIG_DFL);
    appRuntime.Shutdown();
    return exitCode;
}
