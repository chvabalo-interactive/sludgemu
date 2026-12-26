# Unit tests for platform-independent parts of sludgemu. Run with ctest or directly.
add_executable(sludgemu_tests
    test.h
    memory_test.cpp
    audio_test.cpp
    dsp_test.cpp
    xma_test.cpp
    layout_test.cpp
    bcpack_test.cpp
    swizzle_test.cpp
    shader_translate_test.cpp
    console_pipeline_test.cpp
    shader_lanes_test.cpp
    shader_mesh_test.cpp
    shader_graphics_test.cpp
    shader_cache_test.cpp
    shader_dxil_shrink_test.cpp
    shader_schedule_test.cpp
    pipeline_book_test.cpp
    pipeline_fixed_intern_test.cpp
    code_store_test.cpp
    warm_pool_test.cpp
    pipeline_store_test.cpp
    graphics_pipeline_test.cpp
    submission_test.cpp
    command_args_test.cpp
    shared_tiles_test.cpp
    tile_classes_test.cpp
    texture_source_plan_test.cpp
    reserved_pool_test.cpp
    page_entries_test.cpp
    page_origins_test.cpp
    submit_group_test.cpp
    page_write_test.cpp
    dxil_writer_test.cpp
    dxil_from_ir_test.cpp
    dxil_test_gpu.h
    dxil_test_gpu.cpp
    shader_ir_test.cpp
    shader_translate_ir_test.cpp
    indirect_check_test.cpp
    rt_standin_test.cpp
    view_records_test.cpp
    placed_targets_test.cpp
    launch_test.cpp
    pad_script_test.cpp
    thread_parking_test.cpp
    task_queue_test.cpp
    hid_pad_test.cpp
    user_test.cpp
    sync_span_index_test.cpp
    depth_twins_test.cpp
    srgb_uav_test.cpp
    tile_compaction_test.cpp
    pipeline_admission_test.cpp
    static_samplers_test.cpp
    dlss_params_test.cpp
    command_fixups_test.cpp
    root_deserializer_test.cpp
    table_layout_test.cpp
    pixel_link_test.cpp
    game_save_test.cpp
    title_test.cpp
    local_datagram_test.cpp
    profile_test.cpp
    frame_pacing_test.cpp
    clzero_test.cpp
    tls_donor_test.cpp
    overlay_test.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/overlay_telemetry.cpp
    ${PROJECT_SOURCE_DIR}/src/common/log.cpp
    ${PROJECT_SOURCE_DIR}/src/common/profile.cpp
    ${PROJECT_SOURCE_DIR}/src/common/str.cpp
    ${PROJECT_SOURCE_DIR}/src/core/memory.cpp
    ${PROJECT_SOURCE_DIR}/src/core/memory_tracking.cpp
    ${PROJECT_SOURCE_DIR}/src/core/thread_parking.cpp
    ${PROJECT_SOURCE_DIR}/src/core/title.cpp
    ${PROJECT_SOURCE_DIR}/src/core/vfs.cpp
    ${PROJECT_SOURCE_DIR}/src/core/store_patch.cpp
    ${PROJECT_SOURCE_DIR}/src/core/x86_length.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/console_layout.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/tile_mode_layout.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/formats.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/image_formats.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shader_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shader_programs.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shader_build.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/code_store.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shader_schedule.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/pipeline_book.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/pipeline_store.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/graphics_pipeline.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/warm_pool.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/pipeline_admission.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/static_samplers.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/reuse_order.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/ring_space.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/queue_backlog.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/submit_group.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/frame_pacing.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shared_tiles.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/tile_classes.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/page_entries.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/page_origins.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/page_write.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/dstorage/bcpack.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/dstorage/swizzle.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/descriptor_shadow.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/view_records.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/placed_targets.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/depth_twins.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/depth_plane_pass.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/command_args.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/command_fixups.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d11/d3d11_tables.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/d3d12_tables.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/console_object.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/root_deserializer.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/pixel_link.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/input/hid_pad.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/input/pad_script.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/async.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/task_queue.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/user.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/achievement_http.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/achievement_art.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/achievements.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/xbl.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/networking.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/package.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/launcher_profile.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xapu.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/shape.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xdsp.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xma.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xma_decoder.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/agility.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/indirect_check.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/game_save.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/game_save_store.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/launch.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/display_timeout.cpp
    ${PROJECT_SOURCE_DIR}/src/loader/pe_image.cpp
    ${PROJECT_SOURCE_DIR}/src/loader/tls_donor_pool.cpp
)
target_compile_definitions(sludgemu_tests PRIVATE SLUDGE_PIPELINE_STORE_TEST)
sludge_shader(sludgemu_tests ../src/gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/indirect_check.hlsl cs_main cs_6_0 indirect_check_wide_cs
    WIDE_DISPATCH_X)
sludge_shader(sludgemu_tests ../src/gpu/shaders/indirect_check.hlsl cs_batch cs_6_0 indirect_check_batch_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/indirect_check.hlsl cs_batch cs_6_0 indirect_check_batch_wide_cs
    WIDE_DISPATCH_X)
sludge_shader(sludgemu_tests ../src/gpu/shaders/page_write.hlsl cs_main cs_6_0 page_write_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/depth_plane.hlsl vs_main vs_6_0 depth_plane_vs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_steps_ps STEPS)
sludge_shader(sludgemu_tests ../src/gpu/shaders/depth_plane.hlsl ps_main ps_6_0 depth_plane_floats_ps)
sludge_shader(sludgemu_tests ../src/gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_steps_cs STEPS)
sludge_shader(sludgemu_tests ../src/gpu/shaders/depth_plane_take.hlsl cs_main cs_6_0 depth_plane_take_floats_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/rt_instances.hlsl cs_main cs_6_0 rt_instances_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/rt_vertices.hlsl cs_main cs_6_0 rt_vertices_cs)
sludge_shader(sludgemu_tests ../src/gpu/shaders/rt_nodes.hlsl cs_leaves cs_6_0 rt_leaves_cs)
sludge_shader(sludgemu_tests shaders/indirect_test.hlsl cs_main cs_6_0 indirect_test_cs)
sludge_shader(sludgemu_tests shaders/indirect_test.hlsl ms_main ms_6_5 indirect_test_ms)
sludge_shader(sludgemu_tests shaders/indirect_test.hlsl vs_main vs_6_0 indirect_test_vs)
target_include_directories(sludgemu_tests PRIVATE ${PROJECT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR} ${PROJECT_BINARY_DIR}/src)
target_sources(sludgemu_tests PRIVATE ${PROJECT_BINARY_DIR}/src/generated/shader_translator_hash.h)
add_dependencies(sludgemu_tests sludgemu) # generates shader_translator_hash.h for shader_programs.cpp
add_dependencies(sludgemu_tests stage_tls_donors) # stages the donor copies the TLS test loads
target_link_libraries(sludgemu_tests PRIVATE sludge_options sludge_shader opus addrlib agility dxc d3d12 dxgi synchronization
    hid cfgmgr32 ole32 runtimeobject xmllite shlwapi ws2_32 nlohmann_json::nlohmann_json crypt32 windowscodecs)
add_test(NAME memory COMMAND sludgemu_tests)

# Small guest PE, not a host unit test. Start it through two SludgeMu instances.
add_executable(sludgemu_lan_guest WIN32 EXCLUDE_FROM_ALL lan_guest.cpp)
target_compile_options(sludgemu_lan_guest PRIVATE /GS-)
target_link_options(sludgemu_lan_guest PRIVATE /ENTRY:lan_main)
target_link_libraries(sludgemu_lan_guest PRIVATE ws2_32)
# x86-64 instruction decoder: hand-checked encodings, then a sweep over every unwind-table function of
# this test executable and of sludgemu.exe (mapped as an image, nothing of it runs).
add_executable(sludgemu_x86_length_test x86_length_test.cpp ${PROJECT_SOURCE_DIR}/src/core/x86_length.cpp)
target_include_directories(sludgemu_x86_length_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sludgemu_x86_length_test PRIVATE sludge_options)
add_test(NAME x86_length COMMAND sludgemu_x86_length_test $<TARGET_FILE:sludgemu>)

add_executable(sludgemu_achievements_test achievements_test.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/achievement_art.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/achievements.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/xbl.cpp)
target_include_directories(sludgemu_achievements_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sludgemu_achievements_test PRIVATE sludge_options nlohmann_json::nlohmann_json crypt32 windowscodecs ole32)
add_test(NAME achievements COMMAND sludgemu_achievements_test)

# Integration tests: the production runtime's own sources (SLUDGE_RUNTIME_SOURCES, see
# src/CMakeLists.txt) compiled into the test executable, with no test doubles, so what they exercise is
# what the emulator runs. They need a D3D12 device (the Agility runtime, exported by gpu/agility.cpp)
# and skip themselves where there is none. Compiling the runtime a second time doubles the build, so the
# target is asked for: -DSLUDGE_RUNTIME_TESTS=ON.
option(SLUDGE_RUNTIME_TESTS "Build the integration tests that compile the runtime sources again" OFF)
if(NOT SLUDGE_RUNTIME_TESTS)
    return()
endif()
add_executable(sludgemu_on_taken_test on_taken_test.cpp ${SLUDGE_RUNTIME_SOURCES_ABS})
target_include_directories(sludgemu_on_taken_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR} ${PROJECT_BINARY_DIR}/src)
add_dependencies(sludgemu_on_taken_test sludgemu) # generated shader headers, and the DLLs next to the exe
# The same libraries and options sludgemu.exe links, so the runtime sources build as they do there.
get_target_property(sludge_runtime_libs sludgemu LINK_LIBRARIES)
target_link_libraries(sludgemu_on_taken_test PRIVATE ${sludge_runtime_libs})
target_link_options(sludgemu_on_taken_test PRIVATE /DELAYLOAD:dstorage.dll /DELAYLOAD:xaudio2_9.dll)
target_compile_options(sludgemu_on_taken_test PRIVATE /Zc:threadSafeInit-)
# The page tables' test hook (on_taken_test_boundary) is compiled in for this test's runtime sources, and
# defined below, so the test can drive the other queues while a CPU access waits for its writers.
target_compile_definitions(sludgemu_on_taken_test PRIVATE SLUDGE_ON_TAKEN_TEST)
# No D3D12 device on the machine: on_taken_test returns 77 and CTest reports the test as skipped.
add_test(NAME on_taken COMMAND sludgemu_on_taken_test)
set_tests_properties(on_taken PROPERTIES SKIP_RETURN_CODE 77)
# --tile-reclaim: completed 4 KiB slots' tiles return to the pool through the normal reclaim path, the
# pool drops from 192 to its 128 MiB spare floor and DXGI sees it after the retirement drain.
add_test(NAME tile_reclaim COMMAND sludgemu_on_taken_test --tile-reclaim)
set_tests_properties(tile_reclaim PROPERTIES SKIP_RETURN_CODE 77)
# --fail-page: the same runtime, with the page tables' next page table tile allocation made to fail. A real
# translation must stop at the gate with this message rather than map a zero page; the regex is the gate.
add_test(NAME fail_page COMMAND sludgemu_on_taken_test --fail-page)
set_tests_properties(fail_page PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of video memory mapping the page table page")
# The same runtime with one required allocation failing: a texture group's tiles, a pending-unmap record,
# its tile array, and a render target texture's tile. Each path must stop at its gate with this message
# rather than publish a texture or mapping it could not back; the regex is the gate, and a generic crash
# doesn't match it.
add_test(NAME fail_texture COMMAND sludgemu_on_taken_test --fail-texture)
set_tests_properties(fail_texture PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of video memory mapping 1 tiles for the texture")
add_test(NAME fail_defer COMMAND sludgemu_on_taken_test --fail-defer)
set_tests_properties(fail_defer PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of memory deferring the unmapping of texture tiles")
add_test(NAME fail_defer_tiles COMMAND sludgemu_on_taken_test --fail-defer-tiles)
set_tests_properties(fail_defer_tiles PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of memory deferring the unmapping of 1 texture tiles")
add_test(NAME fail_target COMMAND sludgemu_on_taken_test --fail-target)
set_tests_properties(fail_target PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of video memory resolving the tiles of a texture")
# --fail-snapshot: a page copied back as zeros shares one zero page until dwords go up into it; that
# materialization's buffer allocation is made to fail, and the process must stop at the gate with this
# message rather than stage against a snapshot it could not make.
add_test(NAME fail_snapshot COMMAND sludgemu_on_taken_test --fail-snapshot)
set_tests_properties(fail_snapshot PROPERTIES SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "out of memory for a page table snapshot")
