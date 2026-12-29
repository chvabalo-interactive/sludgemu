// Shell and online services: system UI, app capture and broadcasting, speech synthesis, game
// invites and activation, protocol activation and game streaming.

#include "hle/xgameruntime/runtime_api.h"

#include <string.h>

#include <atomic>

#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/message_dialog.h"
#include "hle/xgameruntime/text_entry.h"
#include "hle/xgameruntime/user.h"

static std::atomic<u32> g_notification_position;
static std::atomic<bool> g_open_achievements;

u32 achievements_position() {
    return g_notification_position;
}

bool achievements_take_open() {
    return g_open_achievements.load() && g_open_achievements.exchange(false);
}

static HRESULT WINAPI XGameUiSetNotificationPositionHint(RuntimeSelf, u32 position) {
    if (position > 5)
        return E_INVALIDARG;
    g_notification_position = position;
    return S_OK;
}

static HRESULT CALLBACK show_achievements(XAsyncOp op, const XAsyncProviderData* data) {
    if (op == XASYNC_OP_BEGIN)
        return XAsyncSchedule(nullptr, data->async, 0);
    if (op == XASYNC_OP_DO_WORK) {
        g_open_achievements = true;
        XAsyncComplete(nullptr, data->async, S_OK, 0);
    }
    return S_OK;
}

static HRESULT WINAPI XGameUiShowAchievementsAsync(RuntimeSelf, XAsyncBlock* async, void* user, u32 title) {
    if (!local_user_handle(user) || !title || title != achievements_title_id())
        return E_INVALIDARG;
    static const char identity[] = "XGameUiShowAchievementsAsync";
    return XAsyncBegin(nullptr, async, nullptr, identity, identity, show_achievements);
}

static HRESULT WINAPI XGameUiShowAchievementsResult(RuntimeSelf, XAsyncBlock* async) {
    return XAsyncGetStatus(nullptr, async, false);
}

// --- speech synthesis ----------------------------------------------------------------------------

static void* const k_speech_synth_handle = (void*)(uintptr_t)0x53504348ull;
static void* const k_speech_stream_handle = (void*)(uintptr_t)0x53505354ull;

// Minimal valid PCM WAV (1 channel, 16-bit, 22050 Hz, 2 silent samples).
static const u8 k_silent_wav[48] = {
    'R',  'I',  'F',  'F',  0x28, 0x00, 0x00, 0x00, 'W',  'A',  'V',  'E',  'f',  'm',  't',  ' ',
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x22, 0x56, 0x00, 0x00, 0x44, 0xAC, 0x00, 0x00,
    0x02, 0x00, 0x10, 0x00, 'd',  'a',  't',  'a',  0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static HRESULT WINAPI XSpeechSynthesizerEnumerateInstalledVoices(RuntimeSelf, void* context, void* callback) {
    (void)context;
    if (!callback)
        return E_INVALIDARG;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerCreate(RuntimeSelf, void** synthesizer) {
    if (!synthesizer)
        return E_INVALIDARG;
    *synthesizer = k_speech_synth_handle;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerCloseHandle(RuntimeSelf, void* synthesizer) {
    (void)synthesizer;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerSetDefaultVoice(RuntimeSelf, void* synthesizer) {
    if (!synthesizer)
        return E_INVALIDARG;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerSetCustomVoice(RuntimeSelf, void* synthesizer, const char* voice_id) {
    if (!synthesizer || !voice_id)
        return E_INVALIDARG;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerCreateStreamFromText(RuntimeSelf, void* synthesizer, const char* text,
                                                             void** stream) {
    if (!synthesizer || !text || !stream)
        return E_INVALIDARG;
    *stream = k_speech_stream_handle;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerCreateStreamFromSsml(RuntimeSelf, void* synthesizer, const char* ssml,
                                                             void** stream) {
    if (!synthesizer || !ssml || !stream)
        return E_INVALIDARG;
    *stream = k_speech_stream_handle;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerCloseStreamHandle(RuntimeSelf, void* stream) {
    (void)stream;
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerGetStreamDataSize(RuntimeSelf, void* stream, usize* buffer_size) {
    if (!stream || !buffer_size)
        return E_INVALIDARG;
    *buffer_size = sizeof(k_silent_wav);
    return S_OK;
}

static HRESULT WINAPI XSpeechSynthesizerGetStreamData(RuntimeSelf, void* stream, usize buffer_size,
                                                      void* buffer, usize* buffer_used) {
    if (!stream || !buffer)
        return E_INVALIDARG;
    if (buffer_size < sizeof(k_silent_wav))
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(buffer, k_silent_wav, sizeof(k_silent_wav));
    if (buffer_used)
        *buffer_used = sizeof(k_silent_wav);
    return S_OK;
}

// --- invites -------------------------------------------------------------------------------------

// The local service has no other players, so an invite never arrives.
static HRESULT WINAPI register_invites(RuntimeSelf, void*, void*, void* callback, u64* token) {
    if (!callback || !token)
        return E_INVALIDARG;
    static std::atomic<u64> next;
    *token = ++next;
    return S_OK;
}

static bool WINAPI unregister_invites(RuntimeSelf, u64, bool) {
    return true;
}

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XGameUi_provider = {
    0xdfcd4649, 0x4ff8, 0x4043, {0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0}};
// Every version so far: each only adds methods after those of the one before.
static const GUID k_XGameUi_iids[] = {
    {0xeaf669df, 0x5542, 0x4590, {0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc}},
    {0xade7eba1, 0x2093, 0x42ce, {0xa5, 0x44, 0xa5, 0x23, 0xa6, 0x67, 0x90, 0xe0}},
    {0x36a03122, 0x9ea3, 0x4a3a, {0xa8, 0xa4, 0x89, 0x9c, 0xfd, 0x85, 0xd7, 0xdb}},
    {0x72c4e70f, 0x4a67, 0x481b, {0xbb, 0x84, 0xaa, 0x72, 0xed, 0xa1, 0x4f, 0xe5}},
    {0xfc0b9bd0, 0x8898, 0x4643, {0xbe, 0xe0, 0x4e, 0xe6, 0xee, 0x03, 0x4c, 0xb6}},
    {0x6eeaa73e, 0x9669, 0x43ad, {0xa2, 0xc7, 0xd0, 0xda, 0x4e, 0x1f, 0x50, 0xa1}},
    {0x121248e5, 0x0f5e, 0x48d7, {0x85, 0x4a, 0x7c, 0x92, 0x6a, 0xe8, 0x91, 0x62}},
    {0xa26365fb, 0xfb36, 0x415c, {0x89, 0xc7, 0xec, 0x76, 0x38, 0x80, 0xc1, 0xf5}},
    {0x22e851e4, 0xd503, 0x4d4f, {0xa4, 0xc8, 0x05, 0x08, 0xe3, 0x47, 0x0d, 0x45}},
    {0xdfcd4649, 0x4ff8, 0x4043, {0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0}},
};
static const RuntimeMethod k_XGameUi_methods[] = {
    {3, "XGameUiShowMessageDialogAsync", (void*)&XGameUiShowMessageDialogAsync},
    {4, "XGameUiShowMessageDialogResult", (void*)&XGameUiShowMessageDialogResult},
    {5, "XGameUiShowSendGameInviteAsync", nullptr},
    {6, "XGameUiShowSendGameInviteResult", nullptr},
    {7, "XGameUiShowPlayerProfileCardAsync", nullptr},
    {8, "XGameUiShowPlayerProfileCardResult", nullptr},
    {9, "XGameUiShowAchievementsAsync", (void*)&XGameUiShowAchievementsAsync},
    {10, "XGameUiShowAchievementsResult", (void*)&XGameUiShowAchievementsResult},
    {11, "XGameUiShowPlayerPickerAsync", nullptr},
    {12, "XGameUiShowPlayerPickerResultCount", nullptr},
    {13, "XGameUiShowPlayerPickerResult", nullptr},
    {14, "XGameUiShowErrorDialogAsync", (void*)&XGameUiShowErrorDialogAsync},
    {15, "XGameUiShowErrorDialogResult", (void*)&XGameUiShowErrorDialogResult},
    {16, "XGameUiSetNotificationPositionHint", (void*)&XGameUiSetNotificationPositionHint},
    {17, "XGameUiShowTextEntryAsync", (void*)&XGameUiShowTextEntryAsync},
    {18, "XGameUiShowTextEntryResultSize", (void*)&XGameUiShowTextEntryResultSize},
    {19, "XGameUiShowTextEntryResult", (void*)&XGameUiShowTextEntryResult},
    {24, "XGameUiShowWebAuthenticationAsync", nullptr},
    {25, "XGameUiShowWebAuthenticationResultSize", nullptr},
    {26, "XGameUiShowWebAuthenticationResult", nullptr},
    {27, "XGameUiShowWebAuthenticationWithOptionsAsync", nullptr},
    {28, "XGameUiShowManageSpaceAsync", nullptr},
    {29, "XGameUiShowManageSpaceResult", nullptr},
    {30, "XGameUiShowMultiplayerActivityGameInviteAsync", nullptr},
    {31, "XGameUiShowMultiplayerActivityGameInviteResult", nullptr},
    {34, "XGameUiTextEntryOpen", nullptr},
    {35, "XGameUiTextEntryClose", nullptr},
    {36, "XGameUiTextEntryGetState", nullptr},
    {37, "XGameUiTextEntryGetExtents", nullptr},
    {38, "XGameUiTextEntryUpdatePositionHint", nullptr},
    {39, "XGameUiTextEntryUpdateVisibility", nullptr},
    {40, "XGameUiShowStateShareAsync", nullptr},
    {41, "XGameUiShowStateShareResult", nullptr},
    {42, "XGameUiSetUiCallbacks", nullptr},
    {43, "XGameUiSetMessageDialogUiResponse", nullptr},
    {44, "XGameUiSetPlayerPickerUiResponse", nullptr},
    {45, "XGameUiSetTextEntryUiResponse", nullptr},
    {46, "XGameUiSetPlayerProfileCardUiResponse", nullptr},
    {47, "XGameUiSetSendGameInviteUiResponse", nullptr},
    {48, "XGameUiSetAchievementsUiResponse", nullptr},
    {49, "XGameUiSetMultiplayerActivityGameInviteUiResponse", nullptr},
    {50, "XGameUiSetErrorDialogUiResponse", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameUi =
    RUNTIME_API("XGameUi", &k_XGameUi_provider, k_XGameUi_iids, k_XGameUi_methods);

static const GUID k_XAppCapture_provider = {
    0xa4f1aee2, 0x4bf1, 0x4485, {0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27}};
static const GUID k_XAppCapture_iids[] = {
    {0x22e672d7, 0xb4e3, 0x406c, {0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e}},
};
static const RuntimeMethod k_XAppCapture_methods[] = {
    {3, "XAppCaptureTakeDiagnosticScreenshot", nullptr},
    {4, "XAppCaptureRecordDiagnosticClip", nullptr},
    {5, "XAppCaptureTakeScreenshot", nullptr},
    {6, "XAppCaptureOpenScreenshotStream", nullptr},
    {7, "XAppCaptureReadScreenshotStream", nullptr},
    {8, "XAppCaptureCloseScreenshotStream", nullptr},
    {9, "XAppCaptureEnableRecord", nullptr},
    {10, "XAppCaptureDisableRecord", nullptr},
    {11, "XAppCaptureGetVideoCaptureSettings", nullptr},
    {12, "XAppCaptureRecordTimespan", nullptr},
    {13, "XAppCaptureReadLocalStream", nullptr},
    {14, "XAppCaptureCloseLocalStream", nullptr},
    {15, "XAppCaptureStartUserRecord", nullptr},
    {16, "XAppCaptureStopUserRecord", nullptr},
    {17, "XAppCaptureCancelUserRecord", nullptr},
};
extern const RuntimeApi g_runtime_api_XAppCapture =
    RUNTIME_API("XAppCapture", &k_XAppCapture_provider, k_XAppCapture_iids, k_XAppCapture_methods);

static const GUID k_XAppBroadcast_provider = {
    0x186d5592, 0xa72d, 0x45fb, {0x95, 0x60, 0x11, 0xae, 0xd0, 0xe6, 0x64, 0x7a}};
static const GUID k_XAppBroadcast_iids[] = {
    {0x186d5592, 0xa72d, 0x45fb, {0x95, 0x60, 0x11, 0xae, 0xd0, 0xe6, 0x64, 0x7a}},
};
static const RuntimeMethod k_XAppBroadcast_methods[] = {
    {3, "XAppBroadcastIsAppBroadcasting", nullptr},
    {4, "XAppBroadcastShowUI", nullptr},
    {5, "XAppBroadcastGetStatus", nullptr},
    {6, "XAppBroadcastRegisterIsAppBroadcastingChanged", nullptr},
    {7, "XAppBroadcastUnregisterIsAppBroadcastingChanged", nullptr},
    {8, "XAppCaptureMetadataAddStringEvent", nullptr},
    {9, "XAppCaptureMetadataAddInt32Event", nullptr},
    {10, "XAppCaptureMetadataAddDoubleEvent", nullptr},
    {11, "XAppCaptureMetadataStartStringState", nullptr},
    {12, "XAppCaptureMetadataStartInt32State", nullptr},
    {13, "XAppCaptureMetadataStartDoubleState", nullptr},
    {14, "XAppCaptureMetadataStopState", nullptr},
    {15, "XAppCaptureMetadataStopAllStates", nullptr},
    {16, "XAppCaptureMetadataRemainingStorageBytesAvailable", nullptr},
    {17, "XAppCaptureRegisterMetadataPurged", nullptr},
    {18, "XAppCaptureUnRegisterMetadataPurged", nullptr},
};
extern const RuntimeApi g_runtime_api_XAppBroadcast =
    RUNTIME_API("XAppBroadcast", &k_XAppBroadcast_provider, k_XAppBroadcast_iids, k_XAppBroadcast_methods);

static const GUID k_XSpeech_provider = {
    0x3e241977, 0x6237, 0x41e9, {0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1}};
static const GUID k_XSpeech_iids[] = {
    {0xd722b373, 0x8c4d, 0x4692, {0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d}},
};
static const RuntimeMethod k_XSpeech_methods[] = {
    {3, "XClosedCaptionGetProperties", nullptr},
    {4, "XClosedCaptionSetEnabled", nullptr},
    {5, "XHighContrastGetMode", nullptr},
    {6, "XSpeechToTextSetPositionHint", nullptr},
    {7, "XSpeechToTextSendString", nullptr},
    {8, "XSpeechSynthesizerEnumerateInstalledVoices", (void*)&XSpeechSynthesizerEnumerateInstalledVoices},
    {9, "XSpeechSynthesizerCreate", (void*)&XSpeechSynthesizerCreate},
    {10, "XSpeechSynthesizerCloseHandle", (void*)&XSpeechSynthesizerCloseHandle},
    {11, "XSpeechSynthesizerSetDefaultVoice", (void*)&XSpeechSynthesizerSetDefaultVoice},
    {12, "XSpeechSynthesizerSetCustomVoice", (void*)&XSpeechSynthesizerSetCustomVoice},
    {13, "XSpeechSynthesizerCreateStreamFromText", (void*)&XSpeechSynthesizerCreateStreamFromText},
    {14, "XSpeechSynthesizerCloseStreamHandle", (void*)&XSpeechSynthesizerCloseStreamHandle},
    {15, "XSpeechSynthesizerGetStreamDataSize", (void*)&XSpeechSynthesizerGetStreamDataSize},
    {16, "XSpeechSynthesizerGetStreamData", (void*)&XSpeechSynthesizerGetStreamData},
    {17, "XSpeechToTextBeginHypothesisString", nullptr},
    {18, "XSpeechToTextUpdateHypothesisString", nullptr},
    {19, "XSpeechToTextFinalizeHypothesisString", nullptr},
    {20, "XSpeechToTextCancelHypothesisString", nullptr},
    {21, "XSpeechSynthesizerCreateStreamFromSsml", (void*)&XSpeechSynthesizerCreateStreamFromSsml},
};
extern const RuntimeApi g_runtime_api_XSpeech =
    RUNTIME_API("XSpeech", &k_XSpeech_provider, k_XSpeech_iids, k_XSpeech_methods);

static const GUID k_XGameInvite_provider = {
    0x0651aae2, 0x4012, 0x4077, {0xbf, 0x84, 0x8b, 0x90, 0x97, 0x09, 0x0e, 0x2c}};
static const GUID k_XGameInvite_iids[] = {
    {0x0651aae2, 0x4012, 0x4077, {0xbf, 0x84, 0x8b, 0x90, 0x97, 0x09, 0x0e, 0x2c}},
    {0x014d1cc3, 0xbcfe, 0x41ff, {0xb2, 0xf0, 0xe1, 0xef, 0x07, 0x15, 0x58, 0x28}},
};
static const RuntimeMethod k_XGameInvite_methods[] = {
    {3, "XGameInviteRegisterForEvent", (void*)&register_invites},
    {4, "XGameInviteUnregisterForEvent", (void*)&unregister_invites},
    {5, "XGameInviteRegisterForPendingEvent", (void*)&register_invites},
    {6, "XGameInviteUnregisterForPendingEvent", (void*)&unregister_invites},
    {7, "XGameInviteAcceptPendingInvite", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameInvite =
    RUNTIME_API("XGameInvite", &k_XGameInvite_provider, k_XGameInvite_iids, k_XGameInvite_methods);

static const GUID k_XGameActivation_provider = {
    0x7f0fe8b8, 0xe075, 0x49ab, {0x9a, 0xa7, 0xa1, 0xe0, 0x65, 0x48, 0x9a, 0x9e}};
static const GUID k_XGameActivation_iids[] = {
    {0x2e4f76fe, 0x0fc7, 0x461e, {0xab, 0x4d, 0xa4, 0x49, 0x94, 0x34, 0xc3, 0xcf}},
};
static const RuntimeMethod k_XGameActivation_methods[] = {
    {3, "XGameActivationRegisterForEvent", nullptr},
    {4, "XGameActivationUnregisterForEvent", nullptr},
    {5, "XGameActivationAcceptPendingInvite", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameActivation = RUNTIME_API(
    "XGameActivation", &k_XGameActivation_provider, k_XGameActivation_iids, k_XGameActivation_methods);

static const GUID k_XGameProtocol_provider = {
    0x95fd18d2, 0x74dd, 0x4d7c, {0xaa, 0x1b, 0x0b, 0x51, 0x82, 0x76, 0x65, 0xd6}};
static const GUID k_XGameProtocol_iids[] = {
    {0x026b010c, 0x06c3, 0x4cdd, {0xbb, 0xcb, 0x43, 0xf2, 0x29, 0xdb, 0x1c, 0xff}},
};
static const RuntimeMethod k_XGameProtocol_methods[] = {
    {3, "XGameProtocolRegisterForActivation", nullptr},
    {4, "XGameProtocolUnregisterForActivation", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameProtocol =
    RUNTIME_API("XGameProtocol", &k_XGameProtocol_provider, k_XGameProtocol_iids, k_XGameProtocol_methods);

static const GUID k_XGameStreaming_provider = {
    0x0a2192aa, 0xb2d5, 0x4d58, {0x83, 0xbe, 0x38, 0x3b, 0x6d, 0x80, 0x79, 0x9e}};
static const GUID k_XGameStreaming_iids[] = {
    {0x57786622, 0x6605, 0x46d0, {0xb9, 0x17, 0x0f, 0x22, 0xbb, 0xcd, 0x9c, 0x52}},
    {0x5f5e5169, 0x746c, 0x4001, {0xad, 0x1c, 0xda, 0x72, 0x8d, 0x01, 0xc9, 0xeb}},
};
static const RuntimeMethod k_XGameStreaming_methods[] = {
    {3, "XGameStreamingInitialize", nullptr},
    {4, "XGameStreamingUninitialize", nullptr},
    {5, "XGameStreamingIsStreaming", nullptr},
    {6, "XGameStreamingRegisterClientPropertiesChanged", nullptr},
    {7, "XGameStreamingUnregisterClientPropertiesChanged", nullptr},
    {8, "XGameStreamingGetStreamPhysicalDimensions", nullptr},
    {9, "XGameStreamingGetClientCount", nullptr},
    {10, "XGameStreamingGetClients", nullptr},
    {11, "XGameStreamingGetConnectionState", nullptr},
    {12, "XGameStreamingRegisterConnectionStateChanged", nullptr},
    {13, "XGameStreamingUnregisterConnectionStateChanged", nullptr},
    {14, "XGameStreamingGetStreamAddedLatency", nullptr},
    {15, "XGameStreamingGetServerLocationNameSize", nullptr},
    {16, "XGameStreamingGetServerLocationName", nullptr},
    {17, "XGameStreamingHideTouchControls", nullptr},
    {18, "XGameStreamingShowTouchControlLayout", nullptr},
    {19, "XGameStreamingHideTouchControlsOnClient", nullptr},
    {20, "XGameStreamingShowTouchControlLayoutOnClient", nullptr},
    {21, "XGameStreamingIsTouchInputEnabled", nullptr},
    {22, "XGameStreamingGetLastFrameDisplayed", nullptr},
    {23, "XGameStreamingGetAssociatedFrame", nullptr},
    {24, "XGameStreamingGetGamepadPhysicality", nullptr},
    {25, "XGameStreamingUpdateTouchControlsState", nullptr},
    {26, "XGameStreamingUpdateTouchControlsStateOnClient", nullptr},
    {27, "XGameStreamingShowTouchControlsWithStateUpdate", nullptr},
    {28, "XGameStreamingShowTouchControlsWithStateUpdateOnClient", nullptr},
    {29, "XGameStreamingGetTouchBundleVersionNameSize", nullptr},
    {30, "XGameStreamingGetTouchBundleVersion", nullptr},
    {31, "XGameStreamingGetClientIPAddress", nullptr},
    {32, "XGameStreamingGetSessionId", nullptr},
    {33, "XGameStreamingGetDisplayDetails", nullptr},
    {34, "XGameStreamingSetResolution", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameStreaming = RUNTIME_API(
    "XGameStreaming", &k_XGameStreaming_provider, k_XGameStreaming_iids, k_XGameStreaming_methods);

static const GUID k_XGameStreamingExperimental_provider = {
    0x0a2192aa, 0xb2d5, 0x4d58, {0x83, 0xbe, 0x38, 0x3b, 0x6d, 0x80, 0x79, 0x9e}};
static const GUID k_XGameStreamingExperimental_iids[] = {
    {0xaebdfe78, 0x4394, 0x49ff, {0xba, 0x3a, 0x00, 0x19, 0x56, 0x45, 0x70, 0x44}},
};
static const RuntimeMethod k_XGameStreamingExperimental_methods[] = {
    {3, "EXPERIMENTAL_XGameStreamingGetClientOrientation", nullptr},
    {4, "EXPERIMENTAL_XGameStreamingGetMotionState", nullptr},
    {5, "EXPERIMENTAL_XGameStreamingGetMotionInfo", nullptr},
    {6, "XGameStreamingSendDebugMessageToClient", nullptr},
};
extern const RuntimeApi g_runtime_api_XGameStreamingExperimental =
    RUNTIME_API("XGameStreamingExperimental", &k_XGameStreamingExperimental_provider,
                k_XGameStreamingExperimental_iids, k_XGameStreamingExperimental_methods);
