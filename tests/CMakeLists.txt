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
    pad_script_test.cpp
    hid_pad_test.cpp
    sync_span_index_test.cpp
    depth_twins_test.cpp
    srgb_uav_test.cpp
    tile_compaction_test.cpp
    pipeline_admission_test.cpp
    static_samplers_test.cpp
    dlss_params_test.cpp
    command_fixups_test.cpp
    root_deserializer_test.cpp
    pixel_link_test.cpp
    game_save_test.cpp
    profile_test.cpp
    frame_pacing_test.cpp
    clzero_test.cpp
    overlay_test.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/overlay_telemetry.cpp
    ${PROJECT_SOURCE_DIR}/src/common/log.cpp
    ${PROJECT_SOURCE_DIR}/src/common/profile.cpp
    ${PROJECT_SOURCE_DIR}/src/common/str.cpp
    ${PROJECT_SOURCE_DIR}/src/core/memory.cpp
    ${PROJECT_SOURCE_DIR}/src/core/memory_tracking.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/console_layout.cpp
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
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/frame_pacing.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/shared_tiles.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/tile_classes.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/page_entries.cpp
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
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/console_object.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/root_deserializer.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/d3d12/pixel_link.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/input/hid_pad.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/input/pad_script.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xapu.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xdsp.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xma.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/audio/xma_decoder.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/agility.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/indirect_check.cpp
    ${PROJECT_SOURCE_DIR}/src/hle/xgameruntime/game_save_store.cpp
)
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
target_link_libraries(sludgemu_tests PRIVATE sludge_options sludge_shader opus addrlib agility dxc d3d12 dxgi synchronization
    hid cfgmgr32)
add_test(NAME memory COMMAND sludgemu_tests)

add_executable(gpu_submit_test gpu_submit_test.cpp)
target_include_directories(gpu_submit_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(gpu_submit_test PRIVATE sludge_options)
add_test(NAME gpu_submit COMMAND gpu_submit_test)
