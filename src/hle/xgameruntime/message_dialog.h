#pragma once

#include <windows.h>

#include "hle/xgameruntime/runtime_api.h"

// The console's message and error dialogs, as Windows task dialogs on a thread of their own: titles may
// stop presenting, or block, until the player has answered. While one is open it has the input, as on
// console.

struct XAsyncBlock;

bool message_dialog_open();

HRESULT WINAPI XGameUiShowMessageDialogAsync(RuntimeSelf, XAsyncBlock* async, const char* title,
                                             const char* content, const char* first, const char* second,
                                             const char* third, u32 default_button, u32 cancel_button);
HRESULT WINAPI XGameUiShowMessageDialogResult(RuntimeSelf, XAsyncBlock* async, u32* button);
HRESULT WINAPI XGameUiShowErrorDialogAsync(RuntimeSelf, XAsyncBlock* async, HRESULT error,
                                           const char* context);
HRESULT WINAPI XGameUiShowErrorDialogResult(RuntimeSelf, XAsyncBlock* async);
