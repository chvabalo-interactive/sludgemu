#pragma once

// Scope only an open desktop list, never a console list that can split during preparation.
// PIX records the CPU side on the recording thread as well as the GPU range on the list.
#ifdef SLUDGE_PIX_EVENTS
#include <windows.h>
#include <d3d12.h>
#define USE_PIX
#include <WinPixEventRuntime/pix3.h>
#define SLUDGE_PIX_GPU(list, ...) PIXScopedEvent(list, PIX_COLOR_DEFAULT, "SludgeMu/" __VA_ARGS__)
#define SLUDGE_PIX_CPU(...) PIXScopedEvent(PIX_COLOR_DEFAULT, "SludgeMu/" __VA_ARGS__)
#else
#define SLUDGE_PIX_GPU(list, ...) ((void)0)
#define SLUDGE_PIX_CPU(...) ((void)0)
#endif
