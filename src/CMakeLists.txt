# Console shader decoding and translation: platform independent, shared by sludgemu, the unit tests
# and the shader tool.
set(SLUDGE_SHADER_SOURCES
    shader/rdna.h
    shader/rdna_ops.inc
    shader/rdna_decode.cpp
    shader/rdna_disasm.cpp
    shader/text.h
    shader/text.cpp
    shader/translate.h
    shader/translate_internal.h
    shader/translate.cpp
    shader/translate_emit.cpp
    shader/translate_flow.cpp
    shader/translate_lanes.cpp
    shader/translate_split.cpp
    shader/translate_rt.h
    shader/translate_rt.cpp
    shader/translate_alu.cpp
    shader/translate_memory.cpp
    shader/translate_ir.h
    shader/translate_ir_internal.h
    shader/translate_ir.cpp
    shader/translate_ir_alu.cpp
    shader/translate_ir_memory.cpp
    shader/translate_ir_mesh.cpp
    shader/translate_ir_wave.cpp
    shader/translate_ir_graphics.cpp
    shader/translate_ir_rt.cpp
    shader/console_pipeline.h
    shader/console_pipeline.cpp
    shader/console_container.h
    shader/console_container.cpp
    shader/dxil/dxil_buffer.h
    shader/dxil/dxil_bitstream.h
    shader/dxil/dxil_bitstream.cpp
    shader/dxil/dxil_module.h
    shader/dxil/dxil_module.cpp
    shader/dxil/dxil_shader.h
    shader/dxil/dxil_shader.cpp
    shader/dxil/dxil_container.h
    shader/dxil/dxil_container.cpp
    shader/dxil/dxil_from_ir.h
    shader/dxil/dxil_from_ir.cpp
    shader/ir.h
    shader/ir.cpp
    shader/dxil_ops.h
    shader/dxil_ops.inc
    shader/dxil_ops.cpp
)
add_library(sludge_shader STATIC ${SLUDGE_SHADER_SOURCES})
target_include_directories(sludge_shader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sludge_shader PRIVATE sludge_options libdeflate::libdeflate_static)
target_compile_options(sludge_shader PRIVATE /Zc:threadSafeInit-) # linked into both native hosts

# The native runtime is built into reusable object targets. Only the files with test hooks
# are compiled again for the integration executable.
set(SLUDGE_RUNTIME_SOURCES
    common/types.h
    common/log.h
    common/profile.h
    common/str.h
    common/thread_slot.h
    common/array.h

    core/title.h
    core/memory.h
    core/vfs.h
    core/console_profile.h
    core/console_profile.cpp
    core/cpu_compat.h
    core/cpu_compat.cpp
    core/x86_length.h
    core/store_patch.h

    loader/pe_image.h
    loader/loader.h
    loader/loader.cpp
    loader/tls_reserve.h
    loader/tls_reserve.cpp
    loader/tls_donor_pool.h
    loader/stubs.h
    loader/stubs.cpp
    loader/crash.h
    loader/crash.cpp

    hle/hle.h
    hle/hle.cpp
    hle/xbox_modules.cpp
    hle/audio/apu.h
    hle/audio/acphal.cpp
    hle/audio/xma_decoder.h
    hle/audio/xma_tables.h
    hle/audio/xaudio2.cpp
    hle/audio/mmdevice.cpp
    hle/input/gameinput.h
    hle/input/gameinput.cpp
    hle/input/hid_pad.h
    hle/input/pad_script.h
    hle/kernel/overrides.h
    hle/kernel/kernelx.cpp
    hle/winrt/winrt.h
    hle/winrt/winrt.cpp
    hle/winrt/core_application.cpp
    hle/winrt/user.cpp
    hle/winrt/input.cpp
    hle/winrt/network.cpp
    hle/winrt/package.cpp
    hle/winrt/application_data.cpp
    hle/winrt/chat.cpp
    hle/winrt/smart_glass.cpp
    hle/winrt/connected_storage.cpp
    hle/winrt/party.cpp
    hle/kernel/module_overrides.cpp
    hle/kernel/memory_overrides.cpp
    hle/kernel/cpu_overrides.cpp
    hle/kernel/copy_overrides.cpp
    hle/kernel/registry_overrides.cpp
    hle/xmem/xmem.h
    hle/xmem/xmem.cpp
    hle/xmem/xmem_defs.h
    hle/d3d12/d3d12_x.cpp
    hle/d3d12/d3d12_xs.cpp
    hle/d3d12/d3d12_tables.h
    hle/d3d12/console_iids.h
    hle/d3d12/console_object.h
    hle/d3d12/device.h
    hle/d3d12/device.cpp
    hle/d3d12/dxgi.cpp
    hle/d3d12/d3d12_objects.h
    hle/d3d12/command_queue.cpp
    hle/d3d12/fence.cpp
    hle/d3d12/reserved_pool.h
    hle/d3d12/resource.cpp
    hle/d3d12/resource_cpu.cpp
    hle/d3d12/heap.cpp
    hle/d3d12/device_x.cpp
    hle/d3d12/descriptor_heap.cpp
    hle/d3d12/descriptor_shadow.h
    hle/d3d12/view_records.h
    hle/d3d12/query_heap.cpp
    hle/d3d12/pixel_link.h
    hle/d3d12/pipeline_state.cpp
    hle/d3d12/command_signature.cpp
    hle/d3d12/root_signature.h
    hle/d3d12/root_signature.cpp
    hle/d3d12/page_pool.cpp
    hle/d3d12/texture_sync.h
    hle/d3d12/target_tiles.h
    hle/d3d12/target_readback.h
    hle/d3d12/target_readback.cpp
    hle/d3d12/placed_targets.h
    hle/d3d12/views.h
    hle/d3d12/views.cpp
    hle/d3d12/command_allocator.cpp
    hle/d3d12/command_list.h
    hle/d3d12/command_list.cpp
    hle/d3d12/command_list_work.cpp
    hle/d3d12/command_list_x.cpp
    hle/d3d12/deferred_dispatch.h
    hle/d3d12/deferred_dispatch.cpp
    hle/d3d12/command_args.h
    hle/d3d12/command_fixups.h
    hle/d3d12/barriers.h
    hle/d3d12/barriers.cpp
    hle/d3d12/depth_twins.h
    hle/d3d12/queue_backlog.h
    hle/d3d12/submit_group.h
    hle/d3d12/mirror_ahead.cpp
    hle/d3d12/frame_pacing.h
    hle/d3d12/bvh_builder.cpp
    hle/fidelityfx/fidelityfx.h
    hle/fidelityfx/fidelityfx.cpp
    hle/dstorage/dstorage.cpp

    gpu/streamline.h
    gpu/streamline.cpp
    gpu/appearance_theme.h
    gpu/appearance_palette.h
    gpu/appearance_theme.cpp
    gpu/user_settings.h
    gpu/user_settings.cpp
    gpu/presenter.h
    gpu/presenter.cpp
    gpu/overlay.h
    gpu/overlay.cpp
    gpu/achievement_ui.cpp
    gpu/achievement_toast.cpp
    gpu/achievement_ui.h
    gpu/overlay_telemetry.h
    gpu/shader_notice.h
    gpu/gpu.h
    gpu/gpu_ring.h
    gpu/gpu_ring.cpp
    gpu/ring_space.h
    gpu/reuse_order.h
    gpu/list_pool.h
    gpu/list_pool.cpp
    gpu/texture_untile.h
    gpu/texture_untile.cpp
    gpu/x360_texture.h
    gpu/x360_texture.cpp
    gpu/rt_structures.h
    gpu/rt_structures.cpp
    gpu/indirect_check.h
    gpu/eager_units.h
    gpu/eager_units.cpp
    gpu/frame_dump.h
    gpu/frame_dump.cpp
    gpu/timestamps.h
    gpu/timestamps.cpp
    gpu/gpu_window.h
    gpu/address_directory.cpp
    gpu/gpu_window.cpp
    gpu/tile_pool.h
    gpu/tile_pool.cpp
    gpu/shared_tiles.h
    gpu/tile_classes.h
    gpu/page_tables.h
    gpu/pt_watch_map.h
    gpu/page_entries.h
    gpu/page_origins.h
    gpu/page_write.h
    gpu/compiler_prime.h
    gpu/compiler_prime.cpp
    gpu/driver_cache_pages.cpp
    gpu/shader_programs.h
    gpu/shader_build.h
    gpu/shader_cache.h
    gpu/code_store.h
    gpu/shader_schedule.h
    gpu/pipeline_book.h
    gpu/pipeline_store.h
    gpu/graphics_pipeline.h
    gpu/pipeline_admission.h
    gpu/static_samplers.h
    gpu/pipeline_warmup.h
    gpu/pipeline_warmup.cpp
    gpu/warm_pool.h
    gpu/warm_programs.h
    gpu/formats.h
    gpu/image_formats.h
    gpu/console_layout.h
    gpu/tile_mode_layout.h
    hle/xg/xg_xs.cpp
    hle/xg/xg_xs.h
    hle/d3d11/d3d11_context.cpp
    hle/d3d11/d3d11_draw.cpp
    hle/d3d11/d3d11_dxgi.cpp
    hle/d3d11/d3d11_media.cpp
    hle/d3d11/d3d11_private.cpp
    hle/d3d11/d3d11_objects.cpp
    hle/d3d11/d3d11_objects.h
    hle/d3d11/d3d11_resource.cpp
    hle/d3d11/d3d11_state.cpp
    hle/d3d11/d3d11_tables.h
    hle/d3d11/d3d11_translated.cpp
    hle/d3d11/d3d11_translated.h
    hle/d3d11/d3d11_x.cpp
    hle/xfrontpaneldisplay/xfrontpaneldisplay.cpp
    hle/xgameruntime/runtime_api.h
    hle/xgameruntime/xgameruntime.h
    hle/xgameruntime/xgameruntime.cpp
    hle/xgameruntime/task_queue.h
    hle/xgameruntime/async.h
    hle/xgameruntime/system.cpp
    hle/xgameruntime/display_timeout.h
    hle/xgameruntime/launch.h
    hle/xgameruntime/achievements.h
    hle/xgameruntime/live.h
    hle/xgameruntime/xbl_http.cpp
    hle/xgameruntime/game_save_store.h
    hle/xgameruntime/user.h
    hle/xgameruntime/store.cpp
    hle/xgameruntime/services.cpp
    hle/xgameruntime/text_entry.h
    hle/xgameruntime/text_entry.cpp

    platform/window.h
    platform/window.cpp
)

# Native TLS slot donor for hand-mapped title DLLs (see loader/tls_donor.cpp): an ordinary MSVC DLL
# loaded natively once per title DLL that needs implicit TLS. /Zc:threadSafeInit- keeps the CRT's
# own thread_local out of its TLS block, leaving the reserve at the block's start.
# Every thread has a block of each donor, so only one copy is of the kind that holds large templates.
foreach(_tls_donor sludgemu_tls_donor sludgemu_tls_donor_large)
    add_library(${_tls_donor} SHARED loader/tls_donor.cpp)
    target_include_directories(${_tls_donor} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${_tls_donor} PRIVATE /Zc:threadSafeInit-)
    target_link_options(${_tls_donor} PRIVATE /EXPORT:_tls_index)
endforeach()
target_compile_definitions(sludgemu_tls_donor PRIVATE TLS_DONOR_RESERVE=0x4000)
target_compile_definitions(sludgemu_tls_donor_large PRIVATE TLS_DONOR_RESERVE=0x14000)

include(${PROJECT_SOURCE_DIR}/cmake/runtime.cmake)

# Embedded shaders are common to the runtime and tests.
sludge_shader(runtime_headers gpu/shaders/present.hlsl vs_main vs_6_0 present_vs)
sludge_shader(runtime_headers gpu/shaders/present.hlsl ps_main ps_6_0 present_ps)
sludge_shader(runtime_headers gpu/shaders/mip.hlsl vs_main vs_6_0 mip_vs)
sludge_shader(runtime_headers gpu/shaders/mip.hlsl ps_main ps_6_0 mip_ps)
sludge_shader(runtime_headers gpu/shaders/float_10.hlsl ps_main ps_6_0 float_10_pack_ps PACK)
sludge_shader(runtime_headers gpu/shaders/float_10.hlsl ps_main ps_6_0 float_10_pack_samples_ps PACK SAMPLES)
sludge_shader(runtime_headers gpu/shaders/float_10.hlsl ps_main ps_6_0 float_10_unpack_ps)
sludge_shader(runtime_headers gpu/shaders/float_10.hlsl ps_main ps_6_0 float_10_unpack_samples_ps SAMPLES)
sludge_shader(runtime_headers gpu/shaders/untile.hlsl cs_main cs_6_0 untile_cs)
sludge_shader(runtime_headers gpu/shaders/untile.hlsl cs_main cs_6_0 untile_mixed_cs UNTILE_MIXED)
sludge_shader(runtime_headers gpu/shaders/untile.hlsl cs_retile cs_6_0 retile_uint_cs RETILE_UINT)
sludge_shader(runtime_headers gpu/shaders/untile.hlsl cs_retile cs_6_0 retile_float_cs RETILE_FLOAT)
sludge_shader(runtime_headers gpu/shaders/untile_x360.hlsl cs_main cs_6_0 untile_x360_cs)
sludge_shader(runtime_headers gpu/shaders/sample_count.hlsl cs_main cs_6_0 sample_count_cs)
sludge_shader(runtime_headers gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_cs)
# As SHADER_EAGER_* in shader/translate.h and GPU_EAGER_SLOTS in gpu/eager_units.h (gpu/eager_units.cpp checks them).
set(EAGER_DEFINES EAGER_GRANULES=4096 EAGER_BLOCKS=8192 EAGER_BLOCK_BYTES=131072 EAGER_SUMMARY=1056768
    EAGER_BITS=1064960 EAGER_SLOT_BITS=2048 EAGER_SLOTS=1536)
sludge_shader(runtime_headers gpu/shaders/eager.hlsl cs_flush cs_6_6 eager_flush_cs ${EAGER_DEFINES} EAGER_FLUSH=1)
sludge_shader(runtime_headers gpu/shaders/eager.hlsl cs_sync cs_6_6 eager_sync_cs ${EAGER_DEFINES})
sludge_shader(runtime_headers gpu/shaders/eager.hlsl cs_mark cs_6_6 eager_mark_cs ${EAGER_DEFINES})
sludge_shader(runtime_headers gpu/shaders/page_write.hlsl cs_main cs_6_0 page_write_cs)
sludge_shader(runtime_headers gpu/shaders/rt_instances.hlsl cs_main cs_6_0 rt_instances_cs)
sludge_shader(runtime_headers gpu/shaders/rt_indices.hlsl cs_main cs_6_0 rt_indices_cs)
sludge_shader(runtime_headers gpu/shaders/rt_vertices.hlsl cs_main cs_6_0 rt_vertices_cs)
sludge_shader(runtime_headers gpu/shaders/rt_nodes.hlsl cs_leaves cs_6_0 rt_leaves_cs)
sludge_shader(runtime_headers gpu/shaders/rt_nodes.hlsl cs_copy cs_6_0 rt_node_copy_cs)
sludge_shader(runtime_headers gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_wide_cs WIDE_DISPATCH_X)
sludge_shader(runtime_headers gpu/shaders/indirect_check.hlsl cs_batch cs_6_0 indirect_check_batch_cs)
sludge_shader(runtime_headers gpu/shaders/indirect_check.hlsl cs_batch cs_6_0 indirect_check_batch_wide_cs WIDE_DISPATCH_X)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_cs)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_int_cs INTEGER_TEXTURE)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_volume_cs VOLUME_TEXTURE)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_cs)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_int_cs INTEGER_TEXTURE)
sludge_shader(runtime_headers gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_volume_cs VOLUME_TEXTURE)
sludge_shader(runtime_headers gpu/shaders/timestamp_convert.hlsl cs_main cs_6_0 timestamp_convert_cs)
sludge_shader(runtime_headers gpu/shaders/depth_plane.hlsl vs_main vs_6_0 depth_plane_vs)
sludge_shader(runtime_headers gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_steps_ps STEPS)
sludge_shader(runtime_headers gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_floats_ps)
sludge_shader(runtime_headers gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_steps_cs STEPS)
sludge_shader(runtime_headers gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_floats_cs)

# The shader cache generation: a hash of every source that can change what a translated program comes
# out as (or how the cache stores it). Derived from the sources rather than bumped by hand, so that no
# edit can leave stale translations in use: an unneeded rebuild of the cache is the worst case.
set(SLUDGE_TRANSLATOR_SOURCES ${SLUDGE_SHADER_SOURCES}
    gpu/shader_build.h gpu/shader_build.cpp gpu/shader_cache.h gpu/shader_cache.cpp)
list(TRANSFORM SLUDGE_TRANSLATOR_SOURCES PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
set(runtime_generated "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
set(translator_hash "${runtime_generated}/generated/shader_translator_hash.h")
add_custom_command(OUTPUT "${translator_hash}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${runtime_generated}/generated"
    COMMAND ${CMAKE_COMMAND} -DNAME=SHADER_TRANSLATOR_HASH "-DOUT=${translator_hash}"
        "-DSOURCES=${SLUDGE_TRANSLATOR_SOURCES}" -P "${PROJECT_SOURCE_DIR}/cmake/source_hash.cmake"
    DEPENDS ${SLUDGE_TRANSLATOR_SOURCES} "${PROJECT_SOURCE_DIR}/cmake/source_hash.cmake"
    COMMENT "Hashing the shader translator sources"
    VERBATIM)

# The overlay icon: sludgemu32.png decoded at build time into RGBA
# bytes the overlay blits into its font atlas at first activation (see
# gpu/overlay.cpp). Baked into the executable: no decoder linked, no file shipped.
set(overlay_png ${PROJECT_SOURCE_DIR}/assets/icons/sludgemu32.png)
set(overlay_icon "${runtime_generated}/generated/overlay_icon.h")
add_custom_command(OUTPUT "${overlay_icon}"
    COMMAND powershell.exe -NoProfile -ExecutionPolicy Bypass
        -File "${PROJECT_SOURCE_DIR}/cmake/png_to_rgba_header.ps1"
        -Png "${overlay_png}" -Out "${overlay_icon}"
    DEPENDS "${overlay_png}" "${PROJECT_SOURCE_DIR}/cmake/png_to_rgba_header.ps1"
    COMMENT "Embedding sludgemu32.png as overlay icon pixels"
    VERBATIM)
# Use the project-owned higher-resolution mascot for the toast's initial badge.
# Build-time decoding and the existing atlas keep the renderer dependency-free.
set(achievement_logo_png ${PROJECT_SOURCE_DIR}/assets/icons/sludgemu64.png)
set(achievement_logo "${runtime_generated}/generated/achievement_logo.h")
add_custom_command(OUTPUT "${achievement_logo}"
    COMMAND powershell.exe -NoProfile -ExecutionPolicy Bypass
        -File "${PROJECT_SOURCE_DIR}/cmake/png_to_rgba_header.ps1"
        -Png "${achievement_logo_png}" -Out "${achievement_logo}" -Name achievement_logo
    DEPENDS "${achievement_logo_png}" "${PROJECT_SOURCE_DIR}/cmake/png_to_rgba_header.ps1"
    COMMENT "Embedding the SludgeMu achievement logo"
    VERBATIM)
# Pack the bundled trophy icons and rare achievement strip into the same atlas format.
set(toast_art_dir "${PROJECT_SOURCE_DIR}/assets/achievement-toast")
set(toast_art "${runtime_generated}/generated/achievement_toast_art.h")
add_custom_command(OUTPUT "${toast_art}"
    COMMAND powershell.exe -NoProfile -ExecutionPolicy Bypass
        -File "${PROJECT_SOURCE_DIR}/cmake/pack_toast_art.ps1"
        -Source "${toast_art_dir}" -Out "${toast_art}"
    DEPENDS "${PROJECT_SOURCE_DIR}/cmake/pack_toast_art.ps1"
        "${toast_art_dir}/fulltrophynew.svg"
        "${toast_art_dir}/nohandletrophynew.svg"
        "${toast_art_dir}/newpritenew.png"
    COMMENT "Embedding achievement trophy and rare badge artwork"
    VERBATIM)
add_custom_target(sludge_runtime_headers DEPENDS ${runtime_headers} "${translator_hash}" "${overlay_icon}"
    "${achievement_logo}" "${toast_art}")

include(${PROJECT_SOURCE_DIR}/cmake/runtime-objects.cmake)

# The entry point checks the CPU before the C runtime (or anything built for x86-64-v3) runs.
set_source_files_properties(cpu_check.cpp PROPERTIES COMPILE_OPTIONS "${SLUDGE_BASELINE_ARCH};/GS-")
sludge_runtime_objects(sludge_host_common runtime.cpp runtime.h cpu_check.cpp)
function(sludge_host target entry)
    add_executable(${target} ${entry})
    target_link_libraries(${target} PRIVATE sludge_host_common sludge_runtime sludge_runtime_on_taken
        sludge_pipeline_store sludge_runtime_unit sludge_graphics_common sludge_achievement_common
        sludge_x86_length sludge_runtime_link)
    # Leave the title's preferred base free. Incremental linking pads the TLS reserve.
    target_link_options(${target} PRIVATE /ENTRY:sludge_entry /BASE:0x7FF600000000 /DYNAMICBASE
        /HIGHENTROPYVA /LARGEADDRESSAWARE /INCREMENTAL:NO)
    add_dependencies(${target} stage_sludgemu_runtime)
endfunction()
sludge_host(sludgemu-cli main.cpp)
if(SLUDGE_BUILD_LAUNCHER)
    sludge_host(sludgemu-runtime session.cpp)
    set_target_properties(sludgemu-runtime PROPERTIES WIN32_EXECUTABLE TRUE)
endif()

# Explicit local install only. Neither the normal build nor the launcher package
# redistributes the separately licensed NVIDIA binaries.
set(streamline_bin "${streamline_sdk_SOURCE_DIR}/bin/x64")
add_custom_target(sludgemu-dlss
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${streamline_bin}/sl.interposer.dll"
        "${streamline_bin}/sl.common.dll"
        "${streamline_bin}/sl.dlss.dll"
        "${streamline_bin}/nvngx_dlss.dll"
        "$<TARGET_FILE_DIR:sludgemu-cli>"
    DEPENDS sludgemu-cli
    COMMENT "Installing signed DLSS Super Resolution runtime for local use"
    VERBATIM)

# Optional Windows GDK account sign-in host, loaded only when --xbox-sign-in is passed.
set(SLUDGE_GRDK "" CACHE PATH "Path to the Windows GDK GRDK/GameKit directory")
if(SLUDGE_GRDK)
    add_library(sludgemu_account SHARED hle/xgameruntime/host_account_gdk.cpp)
    target_include_directories(sludgemu_account PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SLUDGE_GRDK}/Include)
    target_link_libraries(sludgemu_account PRIVATE sludge_options ${SLUDGE_GRDK}/Lib/amd64/xgameruntime.lib)
    target_link_directories(sludgemu_account PRIVATE ${SLUDGE_GRDK}/Lib/amd64)
    add_dependencies(sludge_host_common sludgemu_account)
endif()

