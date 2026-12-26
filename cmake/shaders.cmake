# Build the embedded bytecode once per configuration. Extra arguments are HLSL definitions.
function(sludge_shader outputs hlsl entry profile name)
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shaders")
    set(out "${dir}/${name}.h")
    set(defines)
    foreach(d IN LISTS ARGN)
        list(APPEND defines -D "${d}")
    endforeach()
    add_custom_command(OUTPUT "${out}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${dir}"
        COMMAND "${SLUDGE_DXC_EXE}" -nologo -O3 -T ${profile} -E ${entry} ${defines} -Vn k_${name} -Fh "${out}"
            "${CMAKE_CURRENT_SOURCE_DIR}/${hlsl}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${hlsl}" "${SLUDGE_DXC_EXE}" ${SLUDGE_DXC_DLLS}
        COMMENT "Compiling ${hlsl} (${entry})"
        VERBATIM)
    set(${outputs} ${${outputs}} "${out}" PARENT_SCOPE)
endfunction()
