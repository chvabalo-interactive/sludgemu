# Developer tools.

# shader_tool: disassembles console shader code and reports statistics over shader dumps.
# The shader library logs through common/log (the IR reports builder errors there). dxil-all and ir-gpu
# validate with dxil.dll, dxil-all compiles the HLSL path with dxcompiler.dll, and both create pipelines on
# the Agility runtime: those are copied next to the tool as next to sludgemu.exe.
add_executable(shader_tool shader_tool.cpp shader_tool_dxil.cpp shader_tool_lanes.cpp shader_tool_irstats.cpp shader_tool_bench.cpp)
target_include_directories(shader_tool PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(shader_tool PRIVATE sludge_graphics_common sludge_shader sludge_options agility dxc d3d12 dxgi)
add_dependencies(shader_tool stage_sludge_graphics)
