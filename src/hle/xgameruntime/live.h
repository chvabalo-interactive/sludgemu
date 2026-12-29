#pragma once

#include <string>

#include "common/types.h"

// Xbox Live for the local profile (AccountProvider::local_live), answered inside this process. Titles
// reach every service over WinHTTP, whichever HTTP library they link, so requests for its hosts are sent
// to a loopback server instead. Nothing here issues credentials, and no such request reaches the real
// services.

// The service answers this URL (and is running). Its requests get a placeholder token.
bool live_url(const char* url);
bool live_url(const wchar_t* url);
// A WinHTTP request handle that goes to the local service.
bool live_is_local_request(void* request);

// Answers one request; `url` is absolute, as the title made it. Returns the HTTP status.
u32 live_request(const std::string& method, const std::string& url, const std::string& body,
                 std::string& response);
// Answers one message of the real-time activity connection; empty when there is nothing to say.
std::string live_activity_message(const std::string& message);
