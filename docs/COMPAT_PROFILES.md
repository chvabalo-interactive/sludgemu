# Compatibility Profiles

sludgemu supports optional, local, data-driven render-scale compatibility
profiles for titles that choose their internal 3D render scale once during
startup rather than querying FidelityFX. No title names, title IDs, or
executable offsets are compiled into the emulator.

Profiles are kept outside version control and are never shipped with sludgemu.

## Location

By default, the runtime looks for:

```text
%LOCALAPPDATA%\sludgemu\<TITLE_ID>\compat\render_scale.json
```

Set `SLUDGE_RENDER_SCALE_PROFILE=PATH` to load a profile from an explicit path
instead. When no profile file exists, startup continues silently with the
title's default render scale.

## Format

All addresses and sizes are `"0x..."` hexadecimal strings. Guard bytes are
space-separated two-digit hex bytes.

```json
{
  "format": 1,
  "builds": [
    {
      "console": "series_s",
      "image": {
        "size": "0x00100000",
        "entry_point": "0x00001000",
        "timestamp": "0x12345678",
        "checksum": "0x00000000"
      },
      "kind": "rip_relative_float",
      "guards": [
        { "rva": "0x00001100", "bytes": "c5 fa 10 05 00 00 00 00" }
      ],
      "operand": "0x00001104",
      "next": "0x00001108",
      "default": { "rva": "0x00002000", "value": 0.6666666865348816 },
      "modes": {
        "quality": { "rva": "0x00002000", "value": 0.6666666865348816 },
        "balanced": { "rva": "0x00002004", "value": 0.5882353186607361 },
        "performance": { "rva": "0x00002008", "value": 0.5 },
        "ultra_performance": { "rva": "0x0000200c", "value": 0.3333333432674408 }
      }
    }
  ]
}
```

`timestamp` and `checksum` are optional PE header checks; when present, they
must match the loaded executable. `console` must be one of `series_x`,
`series_s`, or `one_x`.

## Validation and fail-safe behavior

Installed executable files on disk are never opened for writing or modified.
Any change happens strictly in memory for the current launch after every check
passes:

1. The file parses as valid JSON with `format == 1` and a non-empty `builds`
   array.
2. The first matching build entry matches the active console model, image size,
   entry point, and any optional `timestamp` or `checksum`.
3. `kind` is `"rip_relative_float"`.
4. Every guard signature lies inside the image bounds and matches byte-for-byte.
5. `operand + 4 == next`, lies inside the image, and sits in an executable
   (`MEM_EXECUTE`) section.
6. The `default` float (and chosen mode's float) lies inside a read-only
   (`MEM_READ` and not `MEM_WRITE`) section and matches the declared value
   within a relative tolerance of `1e-6`. The operand's current signed 32-bit
   displacement must also point to `default.rva`.
7. `Automatic` leaves the instruction untouched and reports the default scale.
   Other modes must exist in `modes` and fit in a signed 32-bit RIP-relative
   displacement.

If any check fails, the runtime logs a warning, leaves the image untouched, and
keeps the title's own render scale.

## Live resolution switching

Changing the internal render scale while a title is already running is not
supported. Titles described by `rip_relative_float` profiles typically read
the scalar float once during initialization when allocating render targets;
rewriting the operand after startup would not resize existing targets, and
forcing dynamic target recreation is unsafe without title-specific hooks.
Restart the title to apply a new mode.
