#pragma once

#include <windows.h>
#include <EventToken.h>
#include <WeakReference.h>
#include <windows.foundation.h>
#include <wrl/client.h>
#include <wrl/event.h>

#include <vector>

#include "common/log.h"
#include "common/types.h"

// Windows Runtime classes of the first Xbox One system: the app model (CoreApplication, CoreWindow) and
// Windows.Xbox.*. The host has no such classes, or only gives them to apps installed as packages.
//
// Interfaces the console changed or added are declared by their slots; the rest are the Windows SDK's.

// Every event handler's shape: Invoke(sender, args).
MIDL_INTERFACE("9de1c534-6ae1-11e0-84e1-18a905bcc53f")
WinRtHandler : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(IInspectable * sender, IInspectable * args) = 0;
};

typedef Microsoft::WRL::EventSource<WinRtHandler> WinRtEvent;

// An event in an interface, and in the class that implements it.
#define WINRT_EVENT_SLOTS(name)                                                                              \
    virtual HRESULT STDMETHODCALLTYPE add_##name(WinRtHandler* handler, EventRegistrationToken* token) = 0;  \
    virtual HRESULT STDMETHODCALLTYPE remove_##name(EventRegistrationToken token) = 0
#define WINRT_EVENT(name)                                                                                    \
    WinRtEvent name;                                                                                         \
    HRESULT STDMETHODCALLTYPE add_##name(WinRtHandler* handler, EventRegistrationToken* token) override {    \
        return name.Add(handler, token);                                                                     \
    }                                                                                                        \
    HRESULT STDMETHODCALLTYPE remove_##name(EventRegistrationToken token) override {                         \
        return name.Remove(token);                                                                           \
    }

// A weak reference to a console object. The object holds one reference to it, and clears it when it goes.
struct WinRtWeakReference final : IWeakReference {
    volatile LONG m_refs = 1;
    SRWLOCK m_lock = SRWLOCK_INIT;
    IInspectable* m_object;
    volatile LONG* m_object_refs;

    WinRtWeakReference(IInspectable* object, volatile LONG* refs) : m_object(object), m_object_refs(refs) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override;
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&m_refs); }
    ULONG STDMETHODCALLTYPE Release() override;
    HRESULT STDMETHODCALLTYPE Resolve(REFIID iid, IInspectable** out) override;
    void clear();
};

// What gives out an object's weak reference.
struct WinRtWeakSource : IWeakReferenceSource {
    IInspectable* m_object;
    volatile LONG* m_object_refs;
    WinRtWeakReference* volatile m_reference = nullptr; // made when first asked for

    WinRtWeakSource(IInspectable* object, volatile LONG* refs) : m_object(object), m_object_refs(refs) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        return m_object->QueryInterface(iid, out);
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return m_object->AddRef(); }
    ULONG STDMETHODCALLTYPE Release() override { return m_object->Release(); }
    HRESULT STDMETHODCALLTYPE GetWeakReference(IWeakReference** out) override;
};

// A console object with one interface of its own. `iid`: that interface's ID, if anything asks for it.
template <typename Interface> struct WinRtObject : Interface {
    volatile LONG m_refs = 1;
    const wchar_t* m_name;
    IID m_iid;
    WinRtWeakSource m_weak{this, &m_refs};

    WinRtObject(const wchar_t* name, REFIID iid = __uuidof(IInspectable)) : m_name(name), m_iid(iid) {}
    virtual ~WinRtObject() {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid == m_iid || iid == __uuidof(IUnknown) || iid == __uuidof(IInspectable) ||
            iid == __uuidof(IAgileObject)) {
            this->AddRef();
            *out = static_cast<Interface*>(this);
            return S_OK;
        }
        if (iid == __uuidof(IWeakReferenceSource)) {
            this->AddRef();
            *out = &m_weak;
            return S_OK;
        }
        *out = nullptr;
        LOG_D("winrt", "%ls has no interface %08lx", m_name, iid.Data1);
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&m_refs); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG refs = (ULONG)InterlockedDecrement(&m_refs);
        if (!refs) {
            if (m_weak.m_reference)
                m_weak.m_reference->clear();
            delete this;
        }
        return refs;
    }
    HRESULT STDMETHODCALLTYPE GetIids(ULONG* count, IID** iids) override {
        *count = 0;
        *iids = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRuntimeClassName(HSTRING* name) override {
        return WindowsCreateString(m_name, (UINT32)wcslen(m_name), name);
    }
    HRESULT STDMETHODCALLTYPE GetTrustLevel(TrustLevel* level) override {
        *level = BaseTrust;
        return S_OK;
    }
};

// Event arguments with one value to read.
template <typename T> struct WinRtValueInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Value(T* value) = 0;
};
template <typename T> struct WinRtValue : WinRtObject<WinRtValueInterface<T>> {
    T m_value;
    WinRtValue(const wchar_t* name, T value) : WinRtObject<WinRtValueInterface<T>>(name), m_value(value) {}
    HRESULT STDMETHODCALLTYPE get_Value(T* value) override {
        *value = m_value;
        return S_OK;
    }
};

#define WINRT_NOT_IMPLEMENTED() (LOG_E("winrt", "%ls: %s isn't implemented", m_name, __FUNCTION__), E_NOTIMPL)

// A method no title is known to call, by its slot in the interface: only its place matters.
#define UNKNOWN_SLOT(slot) virtual HRESULT STDMETHODCALLTYPE Unknown##slot() = 0
#define UNKNOWN(slot)                                                                                        \
    HRESULT STDMETHODCALLTYPE Unknown##slot() override {                                                     \
        return WINRT_NOT_IMPLEMENTED();                                                                      \
    }

// A read-only list (IVectorView). `iid`: its interface ID, which goes by the element type.
struct WinRtListInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE GetAt(u32 index, IInspectable** item) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Size(u32* size) = 0;
    virtual HRESULT STDMETHODCALLTYPE IndexOf(IInspectable* item, u32* index, boolean* found) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetMany(u32 start, u32 capacity, IInspectable** items, u32* count) = 0;
};
struct WinRtList : WinRtObject<WinRtListInterface> {
    std::vector<Microsoft::WRL::ComPtr<IInspectable>> m_items;
    WinRtList(IInspectable* item, REFIID iid) // nullptr: the list is empty
        : WinRtObject(L"Windows.Foundation.Collections.IVectorView", iid) {
        if (item)
            m_items.push_back(item);
    }
    HRESULT STDMETHODCALLTYPE GetAt(u32 index, IInspectable** item) override {
        u32 count;
        GetMany(index, 1, item, &count);
        return count ? S_OK : E_BOUNDS;
    }
    HRESULT STDMETHODCALLTYPE get_Size(u32* size) override {
        *size = (u32)m_items.size();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE IndexOf(IInspectable* item, u32* index, boolean* found) override {
        u32 i = 0;
        while (i < m_items.size() && m_items[i].Get() != item)
            i++;
        *found = i < m_items.size();
        *index = *found ? i : 0;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetMany(u32 start, u32 capacity, IInspectable** items, u32* count) override {
        *count = 0;
        for (usize i = start; i < m_items.size() && *count < capacity; i++)
            m_items[i].CopyTo(&items[(*count)++]);
        return S_OK;
    }
};

// An asynchronous operation (IAsyncOperation) that ended before it was returned, with a result or an error:
// its handler runs as soon as it's set.
struct WinRtAsyncInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE set_Completed(WinRtHandler* handler) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Completed(WinRtHandler** handler) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetResults(IInspectable** result) = 0;
};
struct WinRtAsync : WinRtObject<WinRtAsyncInterface> {
    struct Info : IAsyncInfo {
        WinRtAsync* m_operation;
        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
            return m_operation->QueryInterface(iid, out);
        }
        ULONG STDMETHODCALLTYPE AddRef() override { return m_operation->AddRef(); }
        ULONG STDMETHODCALLTYPE Release() override { return m_operation->Release(); }
        HRESULT STDMETHODCALLTYPE GetIids(ULONG* count, IID** iids) override {
            return m_operation->GetIids(count, iids);
        }
        HRESULT STDMETHODCALLTYPE GetRuntimeClassName(HSTRING* name) override {
            return m_operation->GetRuntimeClassName(name);
        }
        HRESULT STDMETHODCALLTYPE GetTrustLevel(TrustLevel* level) override {
            return m_operation->GetTrustLevel(level);
        }
        HRESULT STDMETHODCALLTYPE get_Id(u32* value) override {
            *value = 1;
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE get_Status(AsyncStatus* value) override {
            *value = m_operation->status();
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE get_ErrorCode(HRESULT* value) override {
            *value = m_operation->m_error;
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE Cancel() override { return S_OK; }
        HRESULT STDMETHODCALLTYPE Close() override { return S_OK; }
    };
    Info m_info;
    Microsoft::WRL::ComPtr<IInspectable> m_result;
    Microsoft::WRL::ComPtr<WinRtHandler> m_handler;

    HRESULT m_error;

    WinRtAsync(IInspectable* result, HRESULT error = S_OK)
        : WinRtObject(L"Windows.Foundation.IAsyncOperation"), m_error(error) {
        m_info.m_operation = this;
        m_result.Attach(result); // takes over the reference
    }
    AsyncStatus status() const { return FAILED(m_error) ? AsyncStatus::Error : AsyncStatus::Completed; }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid != __uuidof(IAsyncInfo))
            return WinRtObject::QueryInterface(iid, out);
        AddRef();
        *out = &m_info;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE set_Completed(WinRtHandler* handler) override {
        m_handler = handler;
        // The second argument is the status, not an object.
        return handler ? handler->Invoke(this, (IInspectable*)(uintptr_t)status()) : S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Completed(WinRtHandler** handler) override {
        return m_handler.CopyTo(handler);
    }
    HRESULT STDMETHODCALLTYPE GetResults(IInspectable** result) override {
        return FAILED(m_error) ? m_error : m_result.CopyTo(result);
    }
};

// Creates a string from UTF-8 text.
HRESULT winrt_string(const char* text, HSTRING* out);

struct WinRtClass {
    const wchar_t* name;
    // Its statics; they live as long as the process. nullptr if `iid` isn't one of them.
    IInspectable* (*statics)(REFIID iid);
    HRESULT (*activate)(IInspectable** instance); // nullptr if the class has no default constructor
};

extern const WinRtClass g_core_classes[];
extern const u32 g_core_class_count;
extern const WinRtClass g_user_classes[];
extern const u32 g_user_class_count;
extern const WinRtClass g_network_classes[];
extern const u32 g_network_class_count;
extern const WinRtClass g_input_classes[];
extern const u32 g_input_class_count;
extern const WinRtClass g_package_classes[];
extern const u32 g_package_class_count;
extern const WinRtClass g_chat_classes[];
extern const u32 g_chat_class_count;
extern const WinRtClass g_smart_glass_classes[];
extern const u32 g_smart_glass_class_count;
extern const WinRtClass g_storage_classes[];
extern const u32 g_storage_class_count;
extern const WinRtClass g_party_classes[];
extern const u32 g_party_class_count;
extern const WinRtClass g_application_data_classes[];
extern const u32 g_application_data_class_count;

// The one user and the one controller; borrowed references.
IInspectable* winrt_user();
IInspectable* winrt_controller();

// RoGetActivationFactory, as the title and its C++/CX runtime reach it.
HRESULT WINAPI hk_RoGetActivationFactory(HSTRING name, REFIID iid, void** out);
