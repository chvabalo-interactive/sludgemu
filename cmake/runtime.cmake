# Keep the release allowlist and the copy dependencies in one place. A single OUTPUT per copy
# lets Ninja and MSBuild restore individual deleted files without relinking any executable.
function(sludge_stage_file group relative source)
    set(output "${SLUDGE_BIN_DIR}/${relative}")
    get_filename_component(directory "${output}" DIRECTORY)
    add_custom_command(OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${directory}"
        COMMAND ${CMAKE_COMMAND} -E copy "${source}" "${output}"
        DEPENDS "${source}" ${ARGN}
        COMMENT "Staging ${relative}"
        VERBATIM)
    set(${group} ${${group}} "${output}" PARENT_SCOPE)
    set(runtime_files ${runtime_files} "${relative}" PARENT_SCOPE)
endfunction()

set(runtime_files sludgemu-cli.exe)
if(SLUDGE_BUILD_LAUNCHER)
    list(APPEND runtime_files sludgemu-runtime.exe)
endif()
foreach(dll IN LISTS SLUDGE_DXC_DLLS)
    get_filename_component(name "${dll}" NAME)
    sludge_stage_file(graphics_files "${name}" "${dll}")
endforeach()
# Both Agility DLLs are named in the SDK's distributable files.txt.
foreach(dll IN LISTS SLUDGE_AGILITY_DLLS)
    get_filename_component(name "${dll}" NAME)
    sludge_stage_file(graphics_files "D3D12/${name}" "${dll}")
endforeach()
add_custom_target(stage_sludge_graphics DEPENDS ${graphics_files})

# The Windows loader keys modules by path: each numbered copy supplies its own static TLS slot.
set(last_small_donor 7)
foreach(slot RANGE ${last_small_donor})
    sludge_stage_file(donor_files "sludgemu_tls_donor_${slot}.dll" "$<TARGET_FILE:sludgemu_tls_donor>"
        sludgemu_tls_donor)
endforeach()
math(EXPR large_donor "${last_small_donor} + 1")
sludge_stage_file(donor_files "sludgemu_tls_donor_${large_donor}.dll" "$<TARGET_FILE:sludgemu_tls_donor_large>"
    sludgemu_tls_donor_large)
add_custom_target(stage_tls_donors DEPENDS ${donor_files})

foreach(dll IN LISTS SLUDGE_DSTORAGE_DLLS SLUDGE_FIDELITYFX_DLLS)
    get_filename_component(name "${dll}" NAME)
    sludge_stage_file(hle_files "${name}" "${dll}")
endforeach()
# FidelityFX imports the dynamic CRT even though the emulator itself uses /MT.
# Only deploy unmodified release DLLs from the selected VS installation's Redist tree.
set(vs_root "${SLUDGE_VS_PATH}")
if(CMAKE_GENERATOR_INSTANCE)
    string(REGEX REPLACE ",.*$" "" vs_root "${CMAKE_GENERATOR_INSTANCE}")
endif()
file(STRINGS "${vs_root}/VC/Auxiliary/Build/Microsoft.VCRedistVersion.default.txt" redist_version LIMIT_COUNT 1)
set(crt "${vs_root}/VC/Redist/MSVC/${redist_version}/x64/Microsoft.VC145.CRT")
foreach(dll IN ITEMS msvcp140.dll vcruntime140.dll vcruntime140_1.dll)
    sludge_stage_file(hle_files "${dll}" "${crt}/${dll}")
endforeach()
if(SLUDGE_PIX_EVENTS)
    sludge_stage_file(hle_files WinPixEventRuntime.dll "$<TARGET_FILE:winpix>")
    sludge_stage_file(payload_files assets/licenses/WinPixEventRuntime-LICENSE.txt "${pix_pkg_SOURCE_DIR}/license.txt")
    sludge_stage_file(payload_files assets/licenses/WinPixEventRuntime-NOTICES.txt "${pix_pkg_SOURCE_DIR}/ThirdPartyNotices.txt")
endif()
add_custom_target(stage_sludge_hle DEPENDS ${hle_files})
foreach(font IN LISTS SLUDGE_INTER_FONTS)
    get_filename_component(name "${font}" NAME)
    sludge_stage_file(payload_files "assets/fonts/${name}" "${font}")
endforeach()
sludge_stage_file(payload_files assets/fonts/LICENSE.txt "${SLUDGE_INTER_LICENSE}")
sludge_stage_file(payload_files LICENSE "${PROJECT_SOURCE_DIR}/LICENSE")
sludge_stage_file(payload_files THIRD_PARTY.md "${PROJECT_SOURCE_DIR}/THIRD_PARTY.md")
sludge_stage_file(payload_files assets/licenses/LGPL-2.1.txt "${CMAKE_CURRENT_LIST_DIR}/LGPL-2.1.txt")
sludge_stage_file(payload_files assets/licenses/addrlib-LICENSE.txt "${CMAKE_CURRENT_LIST_DIR}/addrlib-LICENSE.txt")
sludge_stage_file(payload_files assets/licenses/opus-LICENSE.txt "${opus_SOURCE_DIR}/COPYING")
sludge_stage_file(payload_files assets/licenses/libdeflate-LICENSE.txt "${libdeflate_SOURCE_DIR}/COPYING")
sludge_stage_file(payload_files assets/licenses/json-LICENSE.txt "${nlohmann_json_SOURCE_DIR}/LICENSE.MIT")
sludge_stage_file(payload_files assets/licenses/imgui-LICENSE.txt "${imgui_SOURCE_DIR}/LICENSE.txt")
sludge_stage_file(payload_files assets/licenses/implot-LICENSE.txt "${implot_SOURCE_DIR}/LICENSE")
sludge_stage_file(payload_files assets/licenses/streamline-LICENSE.txt "${streamline_sdk_SOURCE_DIR}/license.txt")
sludge_stage_file(payload_files assets/licenses/agility-LICENSE.txt "${agility_pkg_SOURCE_DIR}/LICENSE.txt")
sludge_stage_file(payload_files assets/licenses/agility-LICENSE-CODE.txt "${agility_pkg_SOURCE_DIR}/LICENSE-CODE.txt")
sludge_stage_file(payload_files assets/licenses/dstorage-LICENSE.txt "${dstorage_pkg_SOURCE_DIR}/LICENSE.txt")
sludge_stage_file(payload_files assets/licenses/dstorage-LICENSE-CODE.txt "${dstorage_pkg_SOURCE_DIR}/LICENSE-CODE.txt")
sludge_stage_file(payload_files assets/licenses/dstorage-NOTICES.txt "${dstorage_pkg_SOURCE_DIR}/NOTICES.txt")
sludge_stage_file(payload_files assets/licenses/dxc-LICENSE-MS.txt "${dxc_pkg_SOURCE_DIR}/LICENSE-MS.txt")
sludge_stage_file(payload_files assets/licenses/dxc-LICENSE-LLVM.txt "${dxc_pkg_SOURCE_DIR}/LICENSE-LLVM.txt")
sludge_stage_file(payload_files assets/licenses/dxc-LICENSE-MIT.txt "${dxc_pkg_SOURCE_DIR}/LICENCE-MIT.txt")
sludge_stage_file(payload_files assets/licenses/fidelityfx-LICENSE.txt "${fidelityfx_sdk_SOURCE_DIR}/docs/license.md")
sludge_stage_file(payload_files assets/licenses/fidelityfx-NOTICES.txt "${fidelityfx_sdk_SOURCE_DIR}/3rdpartynotice.md")

list(JOIN runtime_files "\n" manifest)
set(expected_manifest "${CMAKE_CURRENT_BINARY_DIR}/runtime-files.in")
if(SLUDGE_BUILD_LAUNCHER)
    string(APPEND manifest "\n# launcher")
endif()
string(SHA256 checksum "${manifest}")
file(CONFIGURE OUTPUT "${expected_manifest}" CONTENT "${manifest}\n# ${checksum}\n" @ONLY NEWLINE_STYLE LF)
add_custom_target(stage_sludgemu_runtime
    COMMAND ${CMAKE_COMMAND} "-DBIN_DIR=${SLUDGE_BIN_DIR}" "-DMANIFEST=${expected_manifest}"
        -P "${CMAKE_CURRENT_LIST_DIR}/runtime_manifest.cmake"
    DEPENDS ${payload_files} "${expected_manifest}"
    VERBATIM)
add_dependencies(stage_sludgemu_runtime stage_sludge_graphics stage_sludge_hle stage_tls_donors)
