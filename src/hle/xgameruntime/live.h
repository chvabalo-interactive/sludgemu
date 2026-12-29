#pragma once

#include <string>
#include <string_view>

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
// The pinned local profile signed out: end existing HTTP and activity connections.
void live_sign_out();

struct LiveRequest {
    std::string method;
    std::string url; // absolute, as the title made it
    std::string body;
    std::string if_match, if_none_match, range; // headers, empty if absent
};

struct LiveResponse {
    std::string body;
    std::string type = "application/json";
    std::string headers; // more of them, each with its line end
};

// Answers one request. Returns the HTTP status.
u32 live_request(const LiveRequest& request, LiveResponse& response);
// titlestorage.xboxlive.com's part of it (title_storage.cpp); `target` is the URL's path and query.
u32 title_storage_request(const LiveRequest& request, std::string_view target, LiveResponse& response);
// Answers one message of the real-time activity connection; empty when there is nothing to say.
std::string live_activity_message(const std::string& message);
