#pragma once

// The session's one local user (user.cpp).

// Its Xbox user ID. It only has to be stable and non-zero, as the user has no Xbox network identity.
// The value is the one other compatibility layers use: titles keep saves per user ID (and may store it
// in them), so saves move between layers unchanged.
#define LOCAL_USER_XUID 0x0009000000000001ull
