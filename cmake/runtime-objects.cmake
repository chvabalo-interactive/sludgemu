# All runtime objects must use the same ABI and flags. The executable's implicit TLS slot
# belongs to the title, so do not allocate the CRT thread-local epoch for static initialization.
add_library(sludge_runtime_compile INTERFACE)
target_include_directories(sludge_runtime_compile INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}" "${runtime_generated}")
target_compile_options(sludge_runtime_compile INTERFACE /Zc:threadSafeInit-)
target_link_libraries(sludge_runtime_compile INTERFACE sludge_options agility nlohmann_json::nlohmann_json
    dstorage libdeflate::libdeflate_static opus addrlib dxc fidelityfx streamline_headers imgui implot)
if(SLUDGE_PIX_EVENTS)
    target_link_libraries(sludge_runtime_compile INTERFACE winpix)
endif()

add_library(sludge_runtime_link INTERFACE)
target_link_libraries(sludge_runtime_link INTERFACE sludge_runtime_compile sludge_shader
    shell32 user32 hid cfgmgr32 winmm winhttp ws2_32 iphlpapi bcrypt synchronization delayimp runtimeobject xmllite shlwapi
    windowscodecs ole32 crypt32 comctl32 xaudio2 d3d12 dxgi)
# Loaded only when a title uses DirectStorage or XAudio2.
target_link_options(sludge_runtime_link INTERFACE /DELAYLOAD:dstorage.dll /DELAYLOAD:xaudio2_9.dll)

function(sludge_runtime_objects target)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PRIVATE sludge_runtime_compile)
endfunction()

# Keep the Agility opt-in exports as objects; an archive need not load unreferenced exports.
set(graphics_sources common/log.cpp gpu/code_store.cpp gpu/agility.cpp)
set(achievement_sources hle/xgameruntime/achievement_art.cpp hle/xgameruntime/achievements.cpp hle/xgameruntime/xbl.cpp)
set(x86_length_source core/x86_length.cpp)
set(pipeline_store_source gpu/pipeline_store.cpp)
set(on_taken_sources gpu/gpu.cpp gpu/page_tables.cpp hle/d3d12/target_tiles.cpp hle/d3d12/texture_sync.cpp)

# The unit executable links these objects with its test doubles, rather than pulling in the
# rest of the emulator (which defines the real functions the doubles stand in for).
set(unit_runtime_sources
    common/profile.cpp
    common/str.cpp
    core/memory.cpp
    core/memory_tracking.cpp
    core/render_scale_profile.cpp
    core/thread_parking.cpp
    core/title.cpp
    core/vfs.cpp
    hle/kernel/file_overrides.cpp
    core/store_patch.cpp
    gpu/overlay_telemetry.cpp
    gpu/console_layout.cpp
    gpu/tile_mode_layout.cpp
    gpu/formats.cpp
    gpu/image_formats.cpp
    gpu/shader_cache.cpp
    gpu/shader_programs.cpp
    gpu/shader_build.cpp
    gpu/shader_schedule.cpp
    gpu/pipeline_book.cpp
    gpu/graphics_pipeline.cpp
    gpu/warm_pool.cpp
    gpu/pipeline_admission.cpp
    gpu/static_samplers.cpp
    gpu/reuse_order.cpp
    gpu/ring_space.cpp
    gpu/shared_tiles.cpp
    gpu/tile_classes.cpp
    gpu/page_entries.cpp
    gpu/page_origins.cpp
    gpu/page_write.cpp
    gpu/depth_plane_pass.cpp
    gpu/indirect_check.cpp
    hle/dstorage/bcpack.cpp
    hle/dstorage/swizzle.cpp
    hle/d3d11/d3d11_tables.cpp
    hle/d3d12/queue_backlog.cpp
    hle/d3d12/submit_group.cpp
    hle/d3d12/frame_pacing.cpp
    hle/d3d12/descriptor_shadow.cpp
    hle/d3d12/view_records.cpp
    hle/d3d12/placed_targets.cpp
    hle/d3d12/depth_twins.cpp
    hle/d3d12/command_args.cpp
    hle/d3d12/command_fixups.cpp
    hle/d3d12/d3d12_tables.cpp
    hle/d3d12/console_object.cpp
    hle/d3d12/root_deserializer.cpp
    hle/d3d12/pixel_link.cpp
    hle/input/hid_pad.cpp
    hle/input/pad_script.cpp
    hle/xgameruntime/async.cpp
    hle/xgameruntime/task_queue.cpp
    hle/xgameruntime/user.cpp
    hle/xgameruntime/live_http.cpp
    hle/xgameruntime/live_services.cpp
    hle/xgameruntime/title_storage.cpp
    hle/xgameruntime/message_dialog.cpp
    hle/xgameruntime/networking.cpp
    hle/winrt/package.cpp
    hle/xgameruntime/package.cpp
    hle/xgameruntime/store.cpp
    hle/xgameruntime/launcher_profile.cpp
    hle/xgameruntime/game_save.cpp
    hle/xgameruntime/game_save_store.cpp
    hle/xgameruntime/launch.cpp
    hle/xgameruntime/display_timeout.cpp
    hle/audio/xapu.cpp
    hle/audio/shape.cpp
    hle/audio/xdsp.cpp
    hle/audio/xma.cpp
    hle/audio/xma_decoder.cpp
    loader/pe_image.cpp
    loader/tls_donor_pool.cpp)

sludge_runtime_objects(sludge_graphics_common ${graphics_sources})
sludge_runtime_objects(sludge_achievement_common ${achievement_sources})
sludge_runtime_objects(sludge_x86_length ${x86_length_source})
sludge_runtime_objects(sludge_pipeline_store ${pipeline_store_source})
if(SLUDGE_BUILD_TESTS)
    sludge_runtime_objects(sludge_pipeline_store_test ${pipeline_store_source})
    target_compile_definitions(sludge_pipeline_store_test PRIVATE SLUDGE_PIPELINE_STORE_TEST)
endif()
sludge_runtime_objects(sludge_runtime_unit ${unit_runtime_sources})
add_dependencies(sludge_runtime_unit sludge_runtime_headers)
sludge_runtime_objects(sludge_runtime_on_taken ${on_taken_sources})
add_dependencies(sludge_runtime_on_taken sludge_runtime_headers)
if(SLUDGE_RUNTIME_TESTS)
    sludge_runtime_objects(sludge_runtime_on_taken_test ${on_taken_sources})
    target_compile_definitions(sludge_runtime_on_taken_test PRIVATE SLUDGE_ON_TAKEN_TEST)
    add_dependencies(sludge_runtime_on_taken_test sludge_runtime_headers)
endif()

sludge_runtime_objects(sludge_runtime ${SLUDGE_RUNTIME_SOURCES})
add_dependencies(sludge_runtime sludge_runtime_headers)
