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
target_compile_options(sludge_shader PRIVATE /Zc:threadSafeInit-) # linked into sludgemu.exe (see below)

add_executable(sludgemu WIN32
    main.cpp
    cpu_check.cpp

    common/types.h
    common/log.h
    common/log.cpp
    common/profile.h
    common/profile.cpp
    common/str.h
    common/str.cpp
    common/thread_slot.h
    common/array.h

    core/title.h
    core/title.cpp
    core/memory.h
    core/memory.cpp
    core/memory_tracking.cpp
    core/vfs.h
    core/vfs.cpp
    core/console_profile.h
    core/console_profile.cpp
    core/cpu_compat.h
    core/cpu_compat.cpp

    loader/pe_image.h
    loader/pe_image.cpp
    loader/loader.h
    loader/loader.cpp
    loader/tls_reserve.h
    loader/tls_reserve.cpp
    loader/stubs.h
    loader/stubs.cpp
    loader/crash.h
    loader/crash.cpp

    hle/hle.h
    hle/hle.cpp
    hle/xbox_modules.cpp
    hle/audio/apu.h
    hle/audio/acphal.cpp
    hle/audio/xma.cpp
    hle/audio/xma_decoder.h
    hle/audio/xma_decoder.cpp
    hle/audio/xma_tables.h
    hle/audio/xapu.cpp
    hle/audio/xdsp.cpp
    hle/input/gameinput.h
    hle/input/gameinput.cpp
    hle/kernel/overrides.h
    hle/kernel/module_overrides.cpp
    hle/kernel/memory_overrides.cpp
    hle/kernel/cpu_overrides.cpp
    hle/kernel/file_overrides.cpp
    hle/kernel/registry_overrides.cpp
    hle/xmem/xmem.h
    hle/xmem/xmem.cpp
    hle/xmem/xmem_defs.h
    hle/d3d12/d3d12_xs.cpp
    hle/d3d12/d3d12_tables.h
    hle/d3d12/d3d12_tables.cpp
    hle/d3d12/console_iids.h
    hle/d3d12/console_object.h
    hle/d3d12/console_object.cpp
    hle/d3d12/device.h
    hle/d3d12/device.cpp
    hle/d3d12/d3d12_objects.h
    hle/d3d12/command_queue.cpp
    hle/d3d12/fence.cpp
    hle/d3d12/resource.cpp
    hle/d3d12/resource_cpu.cpp
    hle/d3d12/heap.cpp
    hle/d3d12/device_x.cpp
    hle/d3d12/descriptor_heap.cpp
    hle/d3d12/descriptor_shadow.h
    hle/d3d12/descriptor_shadow.cpp
    hle/d3d12/view_records.h
    hle/d3d12/view_records.cpp
    hle/d3d12/query_heap.cpp
    hle/d3d12/pixel_link.h
    hle/d3d12/pixel_link.cpp
    hle/d3d12/pipeline_state.cpp
    hle/d3d12/command_signature.cpp
    hle/d3d12/root_signature.h
    hle/d3d12/root_signature.cpp
    hle/d3d12/root_deserializer.cpp
    hle/d3d12/page_pool.cpp
    hle/d3d12/texture_sync.h
    hle/d3d12/texture_sync.cpp
    hle/d3d12/target_tiles.h
    hle/d3d12/target_tiles.cpp
    hle/d3d12/target_readback.h
    hle/d3d12/target_readback.cpp
    hle/d3d12/target_writes.h
    hle/d3d12/target_writes.cpp
    hle/d3d12/placed_targets.h
    hle/d3d12/placed_targets.cpp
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
    hle/d3d12/command_args.cpp
    hle/d3d12/command_fixups.h
    hle/d3d12/command_fixups.cpp
    hle/d3d12/barriers.h
    hle/d3d12/barriers.cpp
    hle/d3d12/depth_twins.h
    hle/d3d12/depth_twins.cpp
    hle/d3d12/queue_backlog.h
    hle/d3d12/queue_backlog.cpp
    hle/d3d12/frame_pacing.h
    hle/d3d12/frame_pacing.cpp
    hle/d3d12/bvh_builder.cpp
    hle/fidelityfx/fidelityfx.cpp
    hle/dstorage/bcpack.cpp
    hle/dstorage/dstorage.cpp

    gpu/agility.cpp
    gpu/streamline_probe.h
    gpu/streamline_probe.cpp
    gpu/presenter.h
    gpu/presenter.cpp
    gpu/gpu.h
    gpu/gpu.cpp
    gpu/gpu_ring.h
    gpu/gpu_ring.cpp
    gpu/ring_space.h
    gpu/ring_space.cpp
    gpu/reuse_order.h
    gpu/reuse_order.cpp
    gpu/list_pool.h
    gpu/list_pool.cpp
    gpu/texture_untile.h
    gpu/texture_untile.cpp
    gpu/depth_plane_pass.cpp
    gpu/indirect_check.h
    gpu/indirect_check.cpp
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
    gpu/shared_tiles.cpp
    gpu/tile_classes.h
    gpu/tile_classes.cpp
    gpu/page_tables.h
    gpu/page_tables.cpp
    gpu/page_entries.h
    gpu/page_entries.cpp
    gpu/shader_programs.h
    gpu/shader_build.h
    gpu/shader_build.cpp
    gpu/shader_programs.cpp
    gpu/shader_cache.h
    gpu/shader_cache.cpp
    gpu/code_store.h
    gpu/code_store.cpp
    gpu/shader_schedule.h
    gpu/shader_schedule.cpp
    gpu/pipeline_book.h
    gpu/pipeline_book.cpp
    gpu/pipeline_store.h
    gpu/pipeline_store.cpp
    gpu/graphics_pipeline.h
    gpu/graphics_pipeline.cpp
    gpu/pipeline_admission.h
    gpu/pipeline_admission.cpp
    gpu/static_samplers.h
    gpu/static_samplers.cpp
    gpu/pipeline_warmup.h
    gpu/pipeline_warmup.cpp
    gpu/warm_pool.h
    gpu/warm_pool.cpp
    gpu/formats.h
    gpu/formats.cpp
    gpu/image_formats.h
    gpu/image_formats.cpp
    gpu/console_layout.h
    gpu/console_layout.cpp
    hle/xg/xg_xs.cpp
    hle/xgameruntime/runtime_api.h
    hle/xgameruntime/xgameruntime.h
    hle/xgameruntime/xgameruntime.cpp
    hle/xgameruntime/task_queue.h
    hle/xgameruntime/task_queue.cpp
    hle/xgameruntime/async.h
    hle/xgameruntime/async.cpp
    hle/xgameruntime/system.cpp
    hle/xgameruntime/user.cpp
    hle/xgameruntime/game_save.cpp
    hle/xgameruntime/game_save_store.h
    hle/xgameruntime/game_save_store.cpp
    hle/xgameruntime/user.h
    hle/xgameruntime/package.cpp
    hle/xgameruntime/store.cpp
    hle/xgameruntime/services.cpp

    platform/window.h
    platform/window.cpp
)
target_include_directories(sludgemu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The repository has no numbered engine release yet; identify this build by its Git revision.
execute_process(COMMAND git describe --always --dirty
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE SLUDGE_ENGINE_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT SLUDGE_ENGINE_VERSION)
    set(SLUDGE_ENGINE_VERSION "unversioned")
endif()
set_source_files_properties(gpu/streamline_probe.cpp PROPERTIES
    COMPILE_DEFINITIONS "SLUDGE_ENGINE_VERSION=\"${SLUDGE_ENGINE_VERSION}\"")

# Our own shaders, compiled at build time into headers holding the bytecode as `k_<name>`.
# Extra arguments are preprocessor definitions (NAME or NAME=VALUE).
function(sludge_shader target hlsl entry profile name)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}.h)
    set(defines)
    foreach(d ${ARGN})
        list(APPEND defines -D ${d})
    endforeach()
    add_custom_command(OUTPUT ${out}
        COMMAND ${SLUDGE_DXC_EXE} -nologo -O3 -T ${profile} -E ${entry} ${defines} -Vn k_${name} -Fh ${out}
            ${CMAKE_CURRENT_SOURCE_DIR}/${hlsl}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${hlsl}
        COMMENT "Compiling ${hlsl} (${entry})")
    target_sources(${target} PRIVATE ${out})
endfunction()
sludge_shader(sludgemu gpu/shaders/present.hlsl vs_main vs_6_0 present_vs)
sludge_shader(sludgemu gpu/shaders/present.hlsl ps_main ps_6_0 present_ps)
sludge_shader(sludgemu gpu/shaders/untile.hlsl cs_main cs_6_0 untile_cs)
sludge_shader(sludgemu gpu/shaders/untile.hlsl cs_retile cs_6_0 retile_uint_cs RETILE_UINT)
sludge_shader(sludgemu gpu/shaders/untile.hlsl cs_retile cs_6_0 retile_float_cs RETILE_FLOAT)
sludge_shader(sludgemu gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_cs)
sludge_shader(sludgemu gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_wide_cs WIDE_DISPATCH_X)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_cs)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_int_cs INTEGER_TEXTURE)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_thumbnail cs_6_0 frame_dump_thumb_volume_cs VOLUME_TEXTURE)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_cs)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_int_cs INTEGER_TEXTURE)
sludge_shader(sludgemu gpu/shaders/frame_dump.hlsl cs_stats cs_6_0 frame_dump_stats_volume_cs VOLUME_TEXTURE)
sludge_shader(sludgemu gpu/shaders/timestamp_convert.hlsl cs_main cs_6_0 timestamp_convert_cs)
sludge_shader(sludgemu gpu/shaders/depth_plane.hlsl vs_main vs_6_0 depth_plane_vs)
sludge_shader(sludgemu gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_steps_ps STEPS)
sludge_shader(sludgemu gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_floats_ps)
sludge_shader(sludgemu gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_steps_cs STEPS)
sludge_shader(sludgemu gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_floats_cs)
target_include_directories(sludgemu PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# The shader cache generation: a hash of every source that can change what a translated program comes
# out as (or how the cache stores it). Derived from the sources rather than bumped by hand, so that no
# edit can leave stale translations in use: an unneeded rebuild of the cache is the worst case.
set(SLUDGE_TRANSLATOR_SOURCES ${SLUDGE_SHADER_SOURCES}
    gpu/shader_build.h gpu/shader_build.cpp gpu/shader_cache.h gpu/shader_cache.cpp)
list(TRANSFORM SLUDGE_TRANSLATOR_SOURCES PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
set(translator_hash ${CMAKE_CURRENT_BINARY_DIR}/generated/shader_translator_hash.h)
add_custom_command(OUTPUT ${translator_hash}
    COMMAND ${CMAKE_COMMAND} -DNAME=SHADER_TRANSLATOR_HASH -DOUT=${translator_hash}
        "-DSOURCES=${SLUDGE_TRANSLATOR_SOURCES}" -P ${PROJECT_SOURCE_DIR}/cmake/source_hash.cmake
    DEPENDS ${SLUDGE_TRANSLATOR_SOURCES} ${PROJECT_SOURCE_DIR}/cmake/source_hash.cmake
    COMMENT "Hashing the shader translator sources")
target_sources(sludgemu PRIVATE ${translator_hash})
target_link_libraries(sludgemu PRIVATE sludge_shader agility sludge_options shell32 user32 winmm synchronization delayimp
    dstorage libdeflate::libdeflate_static opus addrlib d3d12 dxgi dxc fidelityfx streamline_headers)

# Loaded only when a title uses DirectStorage.
target_link_options(sludgemu PRIVATE /DELAYLOAD:dstorage.dll)
# The entry point checks the CPU before the C runtime (or anything built for x86-64-v3) runs: built for
# baseline x86-64, without stack cookies (the C runtime sets the cookie while the entry's frame is live).
set_source_files_properties(cpu_check.cpp PROPERTIES COMPILE_OPTIONS "${SLUDGE_BASELINE_ARCH};/GS-")
target_link_options(sludgemu PRIVATE /ENTRY:sludge_entry)
add_custom_command(TARGET sludgemu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_DSTORAGE_DLLS} $<TARGET_FILE_DIR:sludgemu>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_DXC_DLLS} $<TARGET_FILE_DIR:sludgemu>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_FIDELITYFX_DLLS} $<TARGET_FILE_DIR:sludgemu>
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:sludgemu>/D3D12
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_AGILITY_DLLS} $<TARGET_FILE_DIR:sludgemu>/D3D12)

# sludgemu.exe's implicit TLS slot (index 0) belongs to the title exe (see loader/tls_reserve.h),
# so nothing else may use implicit TLS: no thread_local in our code, and no thread-safe static
# initialization (the CRT implements it with a thread_local epoch counter). /Zc:threadSafeInit- is
# clang-cl's spelling of -fno-threadsafe-statics.
target_compile_options(sludgemu PRIVATE /Zc:threadSafeInit-)

# Keep our own image far away from where titles want to live (0x140000000 and up), so the title
# can be mapped at its preferred base and addresses match the disassembler.
target_link_options(sludgemu PRIVATE /BASE:0x7FF600000000 /DYNAMICBASE /HIGHENTROPYVA /LARGEADDRESSAWARE
    /INCREMENTAL:NO) # incremental linking pads section contributions, including the TLS reserve
