# Developer tools.

# shader_tool: disassembles console shader code and reports statistics over shader dumps.
# The shader library logs through common/log (the IR reports builder errors there). dxil-all and ir-gpu
# validate with dxil.dll, dxil-all compiles the HLSL path with dxcompiler.dll, and both create pipelines on
# the Agility runtime: those are copied next to the tool as next to sludgemu.exe.
add_executable(shader_tool shader_tool.cpp shader_tool_dxil.cpp shader_tool_lanes.cpp ${PROJECT_SOURCE_DIR}/src/common/log.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/code_store.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu/agility.cpp)
target_include_directories(shader_tool PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(shader_tool PRIVATE sludge_shader sludge_options agility dxc d3d12 dxgi)
add_custom_command(TARGET shader_tool POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_DXC_DLLS} $<TARGET_FILE_DIR:shader_tool>
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:shader_tool>/D3D12
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SLUDGE_AGILITY_DLLS} $<TARGET_FILE_DIR:shader_tool>/D3D12)
