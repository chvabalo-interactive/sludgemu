# Fetches a NuGet package (a zip archive) at configure time and exposes its root directory as
# <name>_SOURCE_DIR. Pinned by version and SHA-256.
function(sludge_fetch_nuget name package version sha256)
    string(TOLOWER "${package}" id)
    FetchContent_Declare(${name}
        URL https://api.nuget.org/v3-flatcontainer/${id}/${version}/${id}.${version}.nupkg
            https://www.nuget.org/api/v2/package/${package}/${version}
        URL_HASH SHA256=${sha256}
        DOWNLOAD_NAME ${package}.${version}.zip
        SOURCE_SUBDIR sludgemu-no-subproject)
    FetchContent_MakeAvailable(${name})
    set(${name}_SOURCE_DIR ${${name}_SOURCE_DIR} PARENT_SCOPE)
endfunction()
