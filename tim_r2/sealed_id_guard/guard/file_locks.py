"""Withhold files at the level of Windows, for code that no Python hook can see.

Each file is opened without sharing its contents. While the handle is held, every attempt to
read or write the file fails in Windows itself, from native libraries and other programs too.
The handle asks for the DELETE right only: that is the one right which other guarded processes
can hold at the same time. It is never used, no content is read, and nothing in the file, its
attributes or its times changes. Windows drops the handles when the process ends.
"""
import ctypes
import os
import time
from ctypes import wintypes

_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_create = _kernel.CreateFileW
_create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                    wintypes.DWORD, wintypes.HANDLE]
_create.restype = wintypes.HANDLE
_DELETE_RIGHT, _SHARE_DELETE, _OPEN_EXISTING = 0x00010000, 0x4, 3
_INVALID, _IN_USE, _ABSENT = ctypes.c_void_p(-1).value, 32, (2, 3)


def withhold(paths, patience=5.0):
    """Return (handles, absent paths). Raises if a file cannot be withheld, for example while it is open."""
    handles, absent, limit = [], [], time.monotonic() + patience
    for path in paths:
        while True:
            handle = _create(os.path.abspath(path), _DELETE_RIGHT, _SHARE_DELETE, None, _OPEN_EXISTING, 0, None)
            if handle != _INVALID:
                handles.append(handle)
                break
            error = ctypes.get_last_error()
            if error in _ABSENT:
                absent.append(path)
                break
            if error != _IN_USE or time.monotonic() > limit:
                raise OSError(f"cannot withhold {path}: Windows error {error}")
            time.sleep(0.05)
    return handles, absent
