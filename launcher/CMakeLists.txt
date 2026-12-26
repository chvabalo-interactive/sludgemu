# Keep the launcher independent of native source changes. Both Debug and Release
# runtimes use the same release launcher, which embeds the production frontend.
find_program(NPM_EXECUTABLE NAMES npm.cmd REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)
find_program(DOTNET_EXECUTABLE dotnet REQUIRED)
execute_process(COMMAND "${DOTNET_EXECUTABLE}" --version OUTPUT_VARIABLE dotnet_version
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(dotnet_version VERSION_LESS 10)
    message(FATAL_ERROR "The Xbox account helper requires .NET SDK 10 or later. For native-only builds set SLUDGE_BUILD_LAUNCHER=OFF.")
endif()
set(install_stamp "${CMAKE_CURRENT_SOURCE_DIR}/node_modules/.sludgemu-installed")
set(rust_target x86_64-pc-windows-msvc)
set(launcher_exe "${CMAKE_CURRENT_SOURCE_DIR}/src-tauri/target/${rust_target}/release/sludgemu-launcher.exe")
set(bin_dir "${SLUDGE_BIN_DIR}")

# Use call so the batch shims return to the generated build commands on Windows.
add_custom_command(OUTPUT "${install_stamp}"
    COMMAND cmd /C call "${NPM_EXECUTABLE}" ci --ignore-scripts
    COMMAND ${CMAKE_COMMAND} -E touch "${install_stamp}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS package.json package-lock.json
    COMMENT "Installing launcher dependencies"
    VERBATIM)

add_custom_target(launcher-dependencies DEPENDS "${install_stamp}")

file(GLOB_RECURSE sources CONFIGURE_DEPENDS LIST_DIRECTORIES false
    src/* src-tauri/src/* src-tauri/capabilities/* src-tauri/icons/* scripts/install-dlss.ps1)
# A removed file no longer appears in DEPENDS. Track the list itself as well.
file(CONFIGURE OUTPUT launcher-inputs.txt CONTENT "@sources@" @ONLY)
add_custom_command(OUTPUT "${launcher_exe}"
    # MSBuild exports clang's headers in INCLUDE. Cargo's native dependencies
    # must use the matching compiler, not cl.exe with those headers.
    COMMAND ${CMAKE_COMMAND} -E env "CC=${CMAKE_C_COMPILER}" "CXX=${CMAKE_CXX_COMPILER}"
        "CARGO_TARGET_DIR=${CMAKE_CURRENT_SOURCE_DIR}/src-tauri/target"
        cmd /C call "node_modules\\.bin\\tauri.cmd" build --no-bundle --target "${rust_target}" -- --locked
    COMMAND ${CMAKE_COMMAND} -E touch_nocreate "${launcher_exe}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS "${install_stamp}" "${CMAKE_CURRENT_BINARY_DIR}/launcher-inputs.txt" ${sources}
        index.html vite.config.ts tsconfig.json scripts/check-bundle.mjs
        src-tauri/Cargo.toml src-tauri/Cargo.lock src-tauri/build.rs src-tauri/tauri.conf.json
        ../assets/icons/sludgemu16.png ../assets/icons/sludgemu32.png ../assets/icons/sludgemu64.png ../assets/icons/sludgemu128.png
    COMMENT "Building sludgemu launcher"
    VERBATIM)

# An existing build may contain the old native sludgemu.exe. A new stamp
# ensures that file cannot make the first desktop deployment look up to date.
set(desktop_exe "${bin_dir}/sludgemu.exe")
set(desktop_stamp "${bin_dir}/.sludgemu-desktop-installed")
add_custom_command(OUTPUT "${desktop_stamp}" "${desktop_exe}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${bin_dir}"
    COMMAND ${CMAKE_COMMAND} -E copy "${launcher_exe}" "${desktop_exe}"
    COMMAND ${CMAKE_COMMAND} -E touch "${desktop_stamp}"
    DEPENDS "${launcher_exe}"
    COMMENT "Deploying sludgemu.exe desktop app"
    VERBATIM)
add_custom_target(sludgemu-launcher DEPENDS "${desktop_stamp}" "${desktop_exe}")

# Publish the broker once for both configurations. Its private runtime is embedded,
# so a release never depends on which Desktop Runtime a player has installed.
set(broker_dir "${PROJECT_SOURCE_DIR}/account")
set(broker_output "${CMAKE_CURRENT_BINARY_DIR}/published")
set(broker_files sludgemu.account.exe dotnet-LICENSE.txt dotnet-NOTICES.txt desktop-LICENSE.txt)
set(published ${broker_files})
list(TRANSFORM published PREPEND "${broker_output}/")
add_custom_command(OUTPUT ${published}
    COMMAND "${DOTNET_EXECUTABLE}" publish "${broker_dir}/broker.csproj"
        --configuration Release --runtime win-x64 --self-contained true
        --artifacts-path "${CMAKE_CURRENT_BINARY_DIR}/account" --output "${broker_output}"
        -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:DebugType=None
    DEPENDS "${broker_dir}/broker.csproj" "${broker_dir}/OAuth.cs" "${broker_dir}/Program.cs"
    COMMENT "Publishing self-contained Microsoft and Xbox account helper" VERBATIM)
list(TRANSFORM broker_files PREPEND "${bin_dir}/account/")
add_custom_command(OUTPUT ${broker_files}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${bin_dir}/account"
    COMMAND ${CMAKE_COMMAND} -E copy ${published} "${bin_dir}/account"
    DEPENDS ${published}
    COMMENT "Staging account helper and runtime notices" VERBATIM)
add_custom_target(launcher-account DEPENDS ${broker_files})
add_dependencies(sludgemu-launcher launcher-account)
