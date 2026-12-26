# AMD's GPU address library (addrlib), from Mesa: computes texture layouts and swizzle patterns
# for AMD GPUs. Console texture layouts are RDNA2 layouts, and the console's own layout library is
# built on addrlib, so using it is what reproduces console layouts exactly. Build only addrlib
# from the official Mesa release, not an on-demand GitLab archive behind bot protection.

FetchContent_Declare(addrlib
    URL https://archive.mesa3d.org/mesa-25.1.0.tar.xz
    URL_HASH SHA256=b1c45888969ee5df997e2542654f735ab1b772924b442f3016d2293414c99c14
    SOURCE_SUBDIR sludgemu-no-subproject)
FetchContent_MakeAvailable(addrlib)

set(ADDRLIB_DIR ${addrlib_SOURCE_DIR}/src/amd/addrlib)
file(GLOB ADDRLIB_SOURCES
    ${ADDRLIB_DIR}/src/*.cpp
    ${ADDRLIB_DIR}/src/core/*.cpp
    ${ADDRLIB_DIR}/src/gfx9/*.cpp
    ${ADDRLIB_DIR}/src/gfx10/*.cpp
    ${ADDRLIB_DIR}/src/gfx11/*.cpp
    ${ADDRLIB_DIR}/src/gfx12/*.cpp
    ${ADDRLIB_DIR}/src/r800/*.cpp)

add_library(addrlib STATIC ${ADDRLIB_SOURCES})
target_include_directories(addrlib
    PUBLIC ${ADDRLIB_DIR}/inc
    PRIVATE ${ADDRLIB_DIR}/src ${ADDRLIB_DIR}/src/core ${ADDRLIB_DIR}/src/chip/gfx9 ${ADDRLIB_DIR}/src/chip/r800
            ${ADDRLIB_DIR}/src/chip/gfx10 ${ADDRLIB_DIR}/src/chip/gfx11 ${ADDRLIB_DIR}/src/chip/gfx12)
# Same configuration as Mesa's build: no regparm calling convention, little endian, no asserts.
target_compile_definitions(addrlib PUBLIC ADDR_FASTCALL= LITTLEENDIAN_CPU PRIVATE DEBUG=0)
target_compile_options(addrlib PRIVATE /w ${SLUDGE_ARCH})
