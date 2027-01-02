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
    replay_signature_cache_test.cpp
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
    shader_flow_test.cpp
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
    live_test.cpp
    message_dialog_test.cpp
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
    add_ons_test.cpp
    render_scale_profile_test.cpp
    local_datagram_test.cpp
    profile_test.cpp
    frame_pacing_test.cpp
    clzero_test.cpp
    tls_donor_test.cpp
    overlay_test.cpp
)
target_compile_definitions(sludgemu_tests PRIVATE SLUDGE_PIPELINE_STORE_TEST)
sludge_shader(test_headers shaders/indirect_test.hlsl cs_main cs_6_0 indirect_test_cs)
sludge_shader(test_headers shaders/indirect_test.hlsl ms_main ms_6_5 indirect_test_ms)
sludge_shader(test_headers shaders/indirect_test.hlsl vs_main vs_6_0 indirect_test_vs)
target_sources(sludgemu_tests PRIVATE ${test_headers})
target_include_directories(sludgemu_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>" "${PROJECT_BINARY_DIR}/src/$<CONFIG>")
add_dependencies(sludgemu_tests sludge_runtime_headers sludgemu-cli) # warm_pool_test starts the CLI
target_link_libraries(sludgemu_tests PRIVATE sludge_runtime_unit sludge_graphics_common sludge_achievement_common
    sludge_x86_length sludge_pipeline_store_test sludge_options sludge_shader opus addrlib agility dxc d3d12 dxgi
    synchronization hid cfgmgr32 ole32 runtimeobject xmllite shlwapi ws2_32 nlohmann_json::nlohmann_json crypt32 windowscodecs
    winhttp iphlpapi bcrypt comctl32)
add_test(NAME memory COMMAND sludgemu_tests)

# Small guest PE, not a host unit test. Start it through two sludgemu instances.
add_executable(sludgemu_lan_guest WIN32 EXCLUDE_FROM_ALL lan_guest.cpp)
target_compile_options(sludgemu_lan_guest PRIVATE /GS-)
target_link_options(sludgemu_lan_guest PRIVATE /ENTRY:lan_main)
target_link_libraries(sludgemu_lan_guest PRIVATE ws2_32)
# x86-64 instruction decoder: hand-checked encodings, then a sweep over every unwind-table function of
# this test executable and of sludgemu-cli.exe (mapped as an image, nothing of it runs).
add_executable(sludgemu_x86_length_test x86_length_test.cpp)
target_include_directories(sludgemu_x86_length_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sludgemu_x86_length_test PRIVATE sludge_x86_length sludge_options)
add_dependencies(sludgemu_x86_length_test sludgemu-cli)
add_test(NAME x86_length COMMAND sludgemu_x86_length_test $<TARGET_FILE:sludgemu-cli>)

add_executable(sludgemu_achievements_test achievements_test.cpp)
target_include_directories(sludgemu_achievements_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sludgemu_achievements_test PRIVATE
    sludge_achievement_common sludge_options nlohmann_json::nlohmann_json crypt32 windowscodecs ole32)
add_test(NAME achievements COMMAND sludgemu_achievements_test)

# Test the real shared INI load/save path without creating a title or using
# the user's own LOCALAPPDATA (the test redirects it into a unique temp root).
add_executable(sludgemu_user_settings_test user_settings_test.cpp
    "${PROJECT_SOURCE_DIR}/src/gpu/appearance_theme.cpp"
    "${PROJECT_SOURCE_DIR}/src/gpu/user_settings.cpp")
target_include_directories(sludgemu_user_settings_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sludgemu_user_settings_test PRIVATE sludge_options)
add_test(NAME user_settings COMMAND sludgemu_user_settings_test)

# Integration tests reuse the production objects except those containing SLUDGE_ON_TAKEN_TEST hooks.
# They skip themselves without a usable D3D12 device.
if(NOT SLUDGE_RUNTIME_TESTS)
    return()
endif()
sludge_shader(rt_test_headers shaders/rt_build_test.hlsl cs_main cs_6_5 rt_build_test_cs)
add_executable(sludgemu_on_taken_test on_taken_test.cpp ${rt_test_headers})
target_include_directories(sludgemu_on_taken_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
target_link_libraries(sludgemu_on_taken_test PRIVATE sludge_runtime sludge_runtime_on_taken_test
    sludge_pipeline_store sludge_runtime_unit sludge_graphics_common sludge_achievement_common
    sludge_x86_length sludge_runtime_link)
add_dependencies(sludgemu_on_taken_test stage_sludge_graphics stage_sludge_hle stage_tls_donors)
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
