#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cctype>
#include <cassert>
#include <algorithm>
#define WINAPI
#define __cdecl
#define __declspec(x)
#define MAX_PATH 260
#define TRUE 1
#define FALSE 0
#undef CLK_TCK
#define CLK_TCK CLOCKS_PER_SEC
#define DLL_PROCESS_ATTACH 1
#define DLL_THREAD_ATTACH 2
#define DLL_THREAD_DETACH 3
#define DLL_PROCESS_DETACH 0
typedef int BOOL; typedef int INT; using std::min; using std::max; typedef unsigned DWORD; typedef void* HANDLE; typedef void* LPVOID; typedef void* HINSTANCE; typedef void* HWND;
#define _strdup strdup
static inline char* _strlwr(char* s) { for (char* p = s; *p; p++) *p = tolower(*p); return s; }
