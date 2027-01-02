cmake_minimum_required(VERSION 3.24)
project(sludgemu LANGUAGES C CXX)

# The title ABI is MSVC x64; sludgemu is built with clang-cl (Visual Studio 18 / 2026, see
# CMakePresets.json): it speaks that ABI and its flags below are what the code is written against.
if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    message(FATAL_ERROR "sludgemu requires clang-cl (Visual Studio 18 2026 with the C++ Clang tools); "
        "use a preset from CMakePresets.json.")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "sludgemu must be built for x64.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# We build without C++ exceptions; drop CMake's default /EHsc so it doesn't fight /EHs-c-.
string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

# Static CRT: our own code must not share CRT state with the title's (host) CRT DLLs.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
set(SLUDGE_BIN_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
if(CMAKE_CONFIGURATION_TYPES)
    string(APPEND SLUDGE_BIN_DIR "/$<CONFIG>")
endif()

option(SLUDGE_BUILD_LAUNCHER "Build the desktop app and its private session host" ON)
option(SLUDGE_RUNTIME_TESTS "Build the GPU runtime integration tests" OFF)
option(SLUDGE_BUILD_TESTS "Build native tests" ${SLUDGE_RUNTIME_TESTS})
option(SLUDGE_BUILD_TOOLS "Build developer tools including shader_tool" OFF)
option(SLUDGE_PIX_EVENTS "Instrument native hosts with PIX CPU and GPU events" OFF)
if(SLUDGE_RUNTIME_TESTS AND NOT SLUDGE_BUILD_TESTS)
    message(FATAL_ERROR "SLUDGE_RUNTIME_TESTS requires SLUDGE_BUILD_TESTS=ON")
endif()

# Optimized builds of everything, third-party libraries included: ThinLTO (cross translation unit
# inlining at link time, in parallel and cached), full inlining (CMake's RelWithDebInfo default is
# /Ob1) and one section per function and variable so the linker can drop unreferenced and fold
# identical ones (/DEBUG turns that off unless asked for).
option(SLUDGE_LTO "Enable ThinLTO in optimized builds" ON)
option(SLUDGE_PGO "Enable profile-guided optimization" ON)
set(SLUDGE_PGO_PROFILE "${CMAKE_SOURCE_DIR}/cmake/sludgemu.profdata" CACHE FILEPATH "PGO profile data file")
set(SLUDGE_LTO_JOBS "" CACHE STRING "ThinLTO backend threads at link time (empty: one per physical core)")
if(SLUDGE_LTO)
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:-flto=thin;/Ob2;/Gy;/Gw>")
else()
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:/Ob2;/Gy;/Gw>")
endif()
# /INCREMENTAL:NO: lld-link never links incrementally, and CMake's default /INCREMENTAL for
# RelWithDebInfo only earns a warning next to /OPT:REF.
add_link_options("$<$<NOT:$<CONFIG:Debug>>:/OPT:REF;/OPT:ICF;/INCREMENTAL:NO>")
if(SLUDGE_LTO)
    add_link_options("$<$<NOT:$<CONFIG:Debug>>:/lldltocache:${CMAKE_BINARY_DIR}/lto_cache>")
    if(SLUDGE_LTO_JOBS)
        add_link_options("$<$<NOT:$<CONFIG:Debug>>:/opt:lldltojobs=${SLUDGE_LTO_JOBS}>")
    endif()
endif()

# Profile-guided optimization: cmake/sludgemu.profdata counts how often code ran while titles played, so
# the compiler inlines and lays out by what runs often. Code changed since simply goes without. To renew it,
# configure another build folder with -DSLUDGE_RECORD_PROFILE=<folder>, play, close the window, and run its
# `shader_tool dxil-all` on some hundred dumped shaders, as titles rarely translate any with warm caches.
# Then merge the .profraw files this leaves and build anew:
#   llvm-profdata merge -sparse -o cmake/sludgemu.profdata <folder>/*.profraw
# -sparse leaves out the code that never ran, which is then optimized as usual instead of for size.
set(SLUDGE_RECORD_PROFILE "" CACHE PATH "Record a profile of optimized builds into this folder")
# The profile names static functions by file: without the folder, so it fits every checkout.
add_compile_options("$<$<NOT:$<CONFIG:Debug>>:SHELL:-mllvm -static-func-full-module-prefix=false>")
if(SLUDGE_RECORD_PROFILE)
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} /clang:-print-resource-dir
        OUTPUT_VARIABLE resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:/clang:-fprofile-generate=${SLUDGE_RECORD_PROFILE}>")
    add_link_options("$<$<NOT:$<CONFIG:Debug>>:/libpath:${resource_dir}/lib/windows>")
    link_libraries("$<$<NOT:$<CONFIG:Debug>>:clang_rt.profile-x86_64.lib>")
    add_compile_definitions("$<$<NOT:$<CONFIG:Debug>>:SLUDGE_RECORD_PROFILE>")
elseif(SLUDGE_PGO AND EXISTS "${SLUDGE_PGO_PROFILE}")
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:/clang:-fprofile-use=${SLUDGE_PGO_PROFILE}>")
    # Changed functions going without is expected: no warning for each.
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:SHELL:-mllvm -no-pgo-warn-mismatch>")
endif()

# Everything targets the AVX2 generation of x86-64 (x86-64-v3: AVX2, FMA, BMI1/2, F16C, LZCNT, MOVBE):
# titles we run require AVX2, so every machine that runs them has it. The entry point checks it first
# (src/cpu_check.cpp).
set(SLUDGE_ARCH /clang:-march=x86-64-v3)
set(SLUDGE_BASELINE_ARCH /clang:-march=x86-64)

# Common compile options for our own code.
add_library(sludge_options INTERFACE)
target_compile_options(sludge_options INTERFACE
    /W4 /WX- /permissive- /utf-8 /Zi
    ${SLUDGE_ARCH}
    /GR-                    # no RTTI
    /EHs-c-                 # no C++ exceptions
    # The code reinterprets console descriptors, command packets and title memory through other
    # types; type-based alias analysis would be free to reorder those accesses. clang-cl already
    # defaults to this (as MSVC behaves), stated so that it never silently changes.
    -fno-strict-aliasing
    -Wno-unused-parameter   # stubs and fixed-signature callbacks have lots of these
    # Partial aggregate initialization (`MEMORYSTATUSEX m = {sizeof(m)};`) zero-fills the rest by
    # definition; it is the intended idiom for Win32 and D3D12 structures, not an oversight.
    -Wno-missing-field-initializers
    # COM-compatible objects declare their interface's methods as virtual directly in the final class
    # that implements them: the virtual methods are the vtable ABI, not an invitation to override.
    -Wno-unnecessary-virtual-specifier
)
target_compile_definitions(sludge_options INTERFACE
    _HAS_EXCEPTIONS=0
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    UNICODE
    _UNICODE
    _CRT_SECURE_NO_WARNINGS
)
target_link_options(sludge_options INTERFACE /DEBUG:FULL)

# Third-party libraries are fetched at configure time; nothing is vendored into the repo.
include(FetchContent)
set(CMAKE_TLS_VERIFY ON)

FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
FetchContent_MakeAvailable(nlohmann_json)

# libdeflate: fast zlib/deflate decompression (console DirectStorage requests).
set(LIBDEFLATE_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_BUILD_GZIP OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_COMPRESSION_SUPPORT OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_GZIP_SUPPORT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(libdeflate
    URL https://codeload.github.com/ebiggers/libdeflate/tar.gz/refs/tags/v1.26
    DOWNLOAD_NAME libdeflate-1.26.tar.gz
    URL_HASH SHA256=bba03fffc5538576213675ce6968fcff6ce2e67d82e4d5febea2d05f9f13cf85)
FetchContent_MakeAvailable(libdeflate)
target_compile_options(libdeflate_static PRIVATE /w ${SLUDGE_ARCH}) # /w: not our warnings to fix

# libopus: Opus decoding for the console audio decoder (XApu). It picks its C runtime itself.
set(OPUS_STATIC_RUNTIME ON CACHE BOOL "" FORCE)
set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
# Its AVX2/FMA code paths, called directly (no run-time CPU dispatch).
set(OPUS_X86_MAY_HAVE_AVX2 ON CACHE BOOL "" FORCE)
set(OPUS_X86_PRESUME_SSE ON CACHE BOOL "" FORCE)
set(OPUS_X86_PRESUME_SSE2 ON CACHE BOOL "" FORCE)
set(OPUS_X86_PRESUME_SSE4_1 ON CACHE BOOL "" FORCE)
set(OPUS_X86_PRESUME_AVX2 ON CACHE BOOL "" FORCE)
FetchContent_Declare(opus
    URL https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz
    URL_HASH SHA256=65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1)
FetchContent_MakeAvailable(opus)
target_compile_options(opus PRIVATE /w ${SLUDGE_ARCH}) # /w: not our warnings to fix

include(cmake/addrlib.cmake)

include(cmake/nuget.cmake)

if(SLUDGE_PIX_EVENTS)
    sludge_fetch_nuget(pix_pkg WinPixEventRuntime 1.0.240308001
        726acc93d6968e2146261a1e415521747d50ad69894c2b42b5d0d4c29fd66ec4)
    add_library(winpix SHARED IMPORTED)
    set_target_properties(winpix PROPERTIES
        IMPORTED_IMPLIB "${pix_pkg_SOURCE_DIR}/bin/x64/WinPixEventRuntime.lib"
        IMPORTED_LOCATION "${pix_pkg_SOURCE_DIR}/bin/x64/WinPixEventRuntime.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${pix_pkg_SOURCE_DIR}/Include"
        INTERFACE_COMPILE_DEFINITIONS SLUDGE_PIX_EVENTS)
endif()

# DirectStorage (desktop): backs the console DirectStorage API. Redistributable DLLs are copied
# next to the native hosts.
sludge_fetch_nuget(dstorage_pkg Microsoft.Direct3D.DirectStorage 1.3.0
    8ab6c1082537565388b79050d94fdd7f5f437cd0f1d909e7b19f786042b97177)
add_library(dstorage SHARED IMPORTED GLOBAL)
set_target_properties(dstorage PROPERTIES
    IMPORTED_IMPLIB ${dstorage_pkg_SOURCE_DIR}/native/lib/x64/dstorage.lib
    IMPORTED_LOCATION ${dstorage_pkg_SOURCE_DIR}/native/bin/x64/dstorage.dll
    INTERFACE_INCLUDE_DIRECTORIES ${dstorage_pkg_SOURCE_DIR}/native/include)
set(SLUDGE_DSTORAGE_DLLS
    ${dstorage_pkg_SOURCE_DIR}/native/bin/x64/dstorage.dll
    ${dstorage_pkg_SOURCE_DIR}/native/bin/x64/dstoragecore.dll)

# D3D12 Agility SDK: the desktop D3D12 runtime we translate to, independent of the OS build.
# D3D12Core.dll (and the debug layer) go to bin/<config>/D3D12/, found through the
# D3D12SDKVersion / D3D12SDKPath exports of the native hosts. Its headers take precedence over the
# Windows SDK's.
sludge_fetch_nuget(agility_pkg Microsoft.Direct3D.D3D12 1.620.2
    70489669c2bbeaf318b62d72b0ac3e753d521387bfc848c9763791c4e920bfcc)
add_library(agility INTERFACE)
target_include_directories(agility BEFORE INTERFACE ${agility_pkg_SOURCE_DIR}/build/native/include)
set(SLUDGE_AGILITY_DLLS
    ${agility_pkg_SOURCE_DIR}/build/native/bin/x64/D3D12Core.dll
    ${agility_pkg_SOURCE_DIR}/build/native/bin/x64/d3d12SDKLayers.dll)

# DirectX Shader Compiler: compiles our own shaders at build time (dxc.exe) and translated title
# shaders at run time (dxcompiler.dll, with dxil.dll for validation and signing, copied next to
# the native hosts).
sludge_fetch_nuget(dxc_pkg Microsoft.Direct3D.DXC 1.9.2609.5
    73cfa082245918c2cc1ec6740250eb7377e83a757b3b3a3e16e0d71535bfbfc3)
set(SLUDGE_DXC_EXE ${dxc_pkg_SOURCE_DIR}/build/native/bin/x64/dxc.exe)
add_library(dxc INTERFACE)
target_include_directories(dxc INTERFACE ${dxc_pkg_SOURCE_DIR}/build/native/include)
set(SLUDGE_DXC_DLLS
    ${dxc_pkg_SOURCE_DIR}/build/native/bin/x64/dxcompiler.dll
    ${dxc_pkg_SOURCE_DIR}/build/native/bin/x64/dxil.dll)

# AMD FidelityFX SDK: host C headers and signed DX12 upscaler DLLs (FSR 3 / FSR 4).
FetchContent_Declare(fidelityfx_sdk
    URL https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/archive/refs/tags/v2.4.0.tar.gz
    URL_HASH SHA256=111f9b19c0c9b8a1f24d2a5104095b8e626f12deb4eca53cd0c29921aa1fd43a
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(fidelityfx_sdk)
add_library(fidelityfx INTERFACE)
target_include_directories(fidelityfx INTERFACE
    ${fidelityfx_sdk_SOURCE_DIR}/Kits/FidelityFX/api/include
    ${fidelityfx_sdk_SOURCE_DIR}/Kits/FidelityFX/api/include/dx12
    ${fidelityfx_sdk_SOURCE_DIR}/Kits/FidelityFX/upscalers/include)
set(SLUDGE_FIDELITYFX_DLLS
    ${fidelityfx_sdk_SOURCE_DIR}/Kits/FidelityFX/signedbin/amd_fidelityfx_loader_dx12.dll
    ${fidelityfx_sdk_SOURCE_DIR}/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll)

# Do not configure Streamline's own CMake project. The optional local runtime target
# uses the production DLLs from the same pinned archive as the headers.
FetchContent_Declare(streamline_sdk
    URL https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip
    URL_HASH SHA256=32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR sludgemu-no-subproject)
FetchContent_MakeAvailable(streamline_sdk)
add_library(streamline_headers INTERFACE)
target_include_directories(streamline_headers INTERFACE ${streamline_sdk_SOURCE_DIR}/include)

# Dear ImGui + ImPlot: the native in-game overlay (src/gpu/overlay.cpp). Official upstream D3D12
# backend, fetched at configure time like libdeflate; only the core and the DX12 backend are
# compiled (no Win32 backend and no demo code: see overlay.cpp's threading model).
FetchContent_Declare(imgui
    URL https://codeload.github.com/ocornut/imgui/tar.gz/f1cc2ae15e53a861a874c3034aae6798fde194ab
    DOWNLOAD_NAME imgui-1.92.9b.tar.gz
    URL_HASH SHA256=f30be7f3e2136615b1848a9afb72f6dfd8a60820ddf1c1a85997bf3b722e7cfc)
FetchContent_MakeAvailable(imgui)
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_compile_options(imgui PRIVATE /w ${SLUDGE_ARCH} /Zc:threadSafeInit-) # /w: not our warnings to fix

FetchContent_Declare(implot
    URL https://codeload.github.com/epezent/implot/tar.gz/819f200639455a58b6b3d4156b70e4271aeb2d00
    DOWNLOAD_NAME implot-1.1.tar.gz
    URL_HASH SHA256=75491b25e1027ed0d1c9b1cd1fdcfb94efabfc45328d4356461e96419833960d)
FetchContent_MakeAvailable(implot)
add_library(implot STATIC
    ${implot_SOURCE_DIR}/implot.cpp
    ${implot_SOURCE_DIR}/implot_items.cpp)
target_link_libraries(implot PUBLIC imgui)
target_include_directories(implot PUBLIC ${implot_SOURCE_DIR})
target_compile_options(implot PRIVATE /w ${SLUDGE_ARCH} /Zc:threadSafeInit-)

# Inter fonts for the overlay (Regular = default/text, SemiBold = FPS value; Medium is not
# loaded): the static TrueType instances from the official v4.1 release zip
# (extras/ttf; ImGui rasterises with stb_truetype, which cannot read the CFF .otf halves).
# src/CMakeLists.txt copies them next to the native hosts under assets/fonts/ with the OFL license text.
FetchContent_Declare(inter
    URL https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip
    URL_HASH SHA256=9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR sludgemu-no-subproject)
FetchContent_MakeAvailable(inter)
set(SLUDGE_INTER_FONTS
    ${inter_SOURCE_DIR}/extras/ttf/Inter-Regular.ttf
    ${inter_SOURCE_DIR}/extras/ttf/Inter-SemiBold.ttf)
set(SLUDGE_INTER_LICENSE ${inter_SOURCE_DIR}/LICENSE.txt)

include(cmake/shaders.cmake)

add_subdirectory(src)

add_custom_target(sludgemu ALL DEPENDS sludgemu-cli)
if(SLUDGE_BUILD_LAUNCHER)
    add_subdirectory(launcher)
    add_dependencies(sludgemu sludgemu-launcher sludgemu-runtime)
endif()

if(SLUDGE_BUILD_TOOLS)
    add_subdirectory(tools)
endif()
if(SLUDGE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
