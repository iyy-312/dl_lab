"""Manual Windows SendInput compatibility probe. Standard library only.

Input is injected only after binding a target and using an action hotkey,
or explicitly selecting a one-shot action with a countdown.
Run --check to validate the native structures without sending input.
"""

import argparse
import ctypes as C
from ctypes import wintypes as W
import os
import time


class MOUSEINPUT(C.Structure):
    _fields_ = [("dx", W.LONG), ("dy", W.LONG), ("mouseData", W.DWORD),
                ("dwFlags", W.DWORD), ("time", W.DWORD), ("dwExtraInfo", W.WPARAM)]


class KEYBDINPUT(C.Structure):
    _fields_ = [("wVk", W.WORD), ("wScan", W.WORD), ("dwFlags", W.DWORD),
                ("time", W.DWORD), ("dwExtraInfo", W.WPARAM)]


class HARDWAREINPUT(C.Structure):
    _fields_ = [("uMsg", W.DWORD), ("wParamL", W.WORD), ("wParamH", W.WORD)]


class INPUTUNION(C.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(C.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", W.DWORD), ("u", INPUTUNION)]


def setup_api():
    u = C.WinDLL("user32", use_last_error=True)
    signatures = {
        "SendInput": ([W.UINT, C.POINTER(INPUT), C.c_int], W.UINT),
        "GetForegroundWindow": ([], W.HWND),
        "GetWindowTextW": ([W.HWND, W.LPWSTR, C.c_int], C.c_int),
        "GetWindowThreadProcessId": ([W.HWND, C.POINTER(W.DWORD)], W.DWORD),
        "GetCursorPos": ([C.POINTER(W.POINT)], W.BOOL),
        "GetSystemMetrics": ([C.c_int], C.c_int),
        "MapVirtualKeyW": ([W.UINT, W.UINT], W.UINT),
        "RegisterHotKey": ([W.HWND, C.c_int, W.UINT, W.UINT], W.BOOL),
        "UnregisterHotKey": ([W.HWND, C.c_int], W.BOOL),
        "PeekMessageW": ([C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT], W.BOOL),
        "GetAsyncKeyState": ([C.c_int], W.SHORT),
    }
    for name, (args, result) in signatures.items():
        getattr(u, name).argtypes = args
        getattr(u, name).restype = result
    try:
        u.SetProcessDpiAwarenessContext.argtypes = [W.HANDLE]
        u.SetProcessDpiAwarenessContext.restype = W.BOOL
        u.SetProcessDpiAwarenessContext(C.c_void_p(-4))
    except AttributeError:
        u.SetProcessDPIAware()
    return u


def window_title(api, hwnd):
    title = C.create_unicode_buffer(512)
    api.GetWindowTextW(hwnd, title, len(title))
    return title.value


def find_windows(api, title_filter):
    results = []
    callback_type = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    api.EnumWindows.argtypes = [callback_type, W.LPARAM]
    api.EnumWindows.restype = W.BOOL
    api.IsWindowVisible.argtypes = [W.HWND]
    api.IsWindowVisible.restype = W.BOOL

    @callback_type
    def visit(hwnd, unused):
        title = window_title(api, hwnd)
        if api.IsWindowVisible(hwnd) and title and title_filter.casefold() in title.casefold():
            results.append((hwnd, title))
        return True

    if not api.EnumWindows(visit, 0):
        raise C.WinError(C.get_last_error())
    return results


def process_elevation(pid):
    """Read token elevation; access denial is not proof of elevation."""
    kernel = C.WinDLL("kernel32", use_last_error=True)
    security = C.WinDLL("advapi32", use_last_error=True)
    kernel.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    kernel.OpenProcess.restype = W.HANDLE
    kernel.CloseHandle.argtypes = [W.HANDLE]
    kernel.CloseHandle.restype = W.BOOL
    security.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)]
    security.OpenProcessToken.restype = W.BOOL
    security.GetTokenInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.POINTER(W.DWORD)]
    security.GetTokenInformation.restype = W.BOOL
    process = kernel.OpenProcess(0x1000, False, pid)
    if not process:
        return f"unknown (OpenProcess error={C.get_last_error()})"
    token = W.HANDLE()
    try:
        if not security.OpenProcessToken(process, 8, C.byref(token)):
            return f"unknown (OpenProcessToken error={C.get_last_error()}; access denial does not prove elevation)"
        elevated, needed = W.DWORD(), W.DWORD()
        if not security.GetTokenInformation(token, 20, C.byref(elevated), C.sizeof(elevated), C.byref(needed)):
            return f"unknown (GetTokenInformation error={C.get_last_error()})"
        return "yes" if elevated.value else "no"
    finally:
        if token:
            kernel.CloseHandle(token)
        kernel.CloseHandle(process)


class Probe:
    def __init__(self, api):
        self.u = api
        self.target = None
        self.start = None
        self.end = None
        self.mouse_held = False
        self.key_held = None
        self.hold_seconds = 0.08

    def send(self, event):
        C.set_last_error(0)
        if self.u.SendInput(1, C.byref(event), C.sizeof(INPUT)) != 1:
            raise RuntimeError(
                f"SendInput failed: error={C.get_last_error()}. "
                "Check target focus and process privilege levels."
            )

    def mouse(self, flags, x=0, y=0):
        self.send(INPUT(type=0, mi=MOUSEINPUT(dx=x, dy=y, dwFlags=flags)))

    def key(self, vk, up=False):
        scan = self.u.MapVirtualKeyW(vk, 0)
        if not scan:
            raise RuntimeError(f"No scan code for key {vk}")
        self.send(INPUT(type=1, ki=KEYBDINPUT(wScan=scan, dwFlags=0x0008 | (2 if up else 0))))

    def release(self):
        # Track only inputs created by this probe.
        if self.mouse_held:
            self.mouse(0x0004)
            self.mouse_held = False
        if self.key_held is not None:
            self.key(self.key_held, up=True)
            self.key_held = None

    def ensure_target(self):
        if not self.target or self.u.GetForegroundWindow() != self.target:
            raise InterruptedError("Game is not foreground. Focus it, then retry (F5 to bind).")
        if self.u.GetAsyncKeyState(0x79) & 0x8000:  # F10
            raise InterruptedError("Cancelled by F10.")

    def wait(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.ensure_target()
            time.sleep(0.005)

    def position(self):
        p = W.POINT()
        if not self.u.GetCursorPos(C.byref(p)):
            raise C.WinError(C.get_last_error())
        return p.x, p.y

    def move(self, x, y):
        self.ensure_target()
        left, top, width, height = [self.u.GetSystemMetrics(i) for i in (76, 77, 78, 79)]
        ax = max(0, min(65535, round((x - left) * 65535 / max(1, width - 1))))
        ay = max(0, min(65535, round((y - top) * 65535 / max(1, height - 1))))
        self.mouse(0x0001 | 0x8000 | 0x4000, ax, ay)

    def bind(self, hwnd):
        self.release()
        pid = W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd, C.byref(pid))
        if not hwnd or pid.value == os.getpid():
            raise InterruptedError("Focus the game window before pressing F5.")
        self.target = hwnd
        self.start = self.end = None
        print(f"Bound target: {window_title(self.u, hwnd)!r}, PID={pid.value}, "
              f"HWND=0x{hwnd:X}. Drag points cleared.", flush=True)

    def action(self, vk):
        if vk == 0x74:  # F5
            self.bind(self.u.GetForegroundWindow())
            return
        if vk == 0x79:  # F10
            self.release()
            print("Released probe inputs.", flush=True)
            return
        self.ensure_target()
        if vk in (0x72, 0x73):  # F3 / F4
            point = self.position()
            if vk == 0x72:
                self.start = point
            else:
                self.end = point
            print(f"{'Start' if vk == 0x72 else 'End'} point: {point}", flush=True)
        elif vk == 0x75:  # F6
            self.mouse_held = True
            self.mouse(0x0002)
            self.wait(self.hold_seconds)
            self.release()
            print("Sent left click.", flush=True)
        elif vk == 0x76:  # F7
            if self.start is None or self.end is None:
                raise InterruptedError("Record drag start with F3 and end with F4 first.")
            self.move(*self.start)
            self.wait(0.12)
            self.mouse_held = True
            self.mouse(0x0002)
            self.wait(0.12)
            for i in range(1, 61):
                t = i / 60
                self.move(*(round(a + (b - a) * t) for a, b in zip(self.start, self.end)))
                self.wait(0.012)
            self.wait(0.10)
            self.release()
            print("Sent drag (left down -> synthetic moves -> left up).", flush=True)
        elif vk in (0x77, 0x78):  # F8 / F9
            self.key_held = 0x45 if vk == 0x77 else 0x1B
            self.key(self.key_held)
            self.wait(self.hold_seconds)
            self.release()
            print(f"Sent {'E' if vk == 0x77 else 'ESC'} down/up using scan codes.", flush=True)


def countdown(seconds, instruction):
    print(instruction, flush=True)
    for remaining in range(seconds, 0, -1):
        print(f"  {remaining}...", flush=True)
        time.sleep(1)


def run_once(probe, action, delay):
    print("ONE-SHOT MODE: no global hotkeys registered. "
          "Focus the bound game before the countdown ends.\n"
          "Changing foreground window during the action cancels it.", flush=True)
    try:
        if action == "drag":
            countdown(delay, "Place cursor at drag START in the game; do not click.")
            probe.ensure_target()
            probe.start = probe.position()
            print(f"Start point: {probe.start}", flush=True)
            countdown(delay, "Now place cursor at drag END in the game; do not click.")
            probe.ensure_target()
            probe.end = probe.position()
            print(f"End point: {probe.end}. Replaying drag now; keep mouse still.", flush=True)
        else:
            countdown(delay, "Focus the game. For click, place cursor over the target button.")
        probe.ensure_target()
        print(f"Executing once: {action}; cursor={probe.position()}", flush=True)
        probe.action({"click": 0x75, "drag": 0x76, "e": 0x77, "esc": 0x78}[action])
        print("One-shot completed. Check the game response.", flush=True)
    except (InterruptedError, RuntimeError) as exc:
        print(f"Stopped: {exc}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("Cancelled by Ctrl+C.", flush=True)
        return 1
    finally:
        probe.release()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate ABI only; inject no input")
    parser.add_argument("--target-title", help="Bind a unique visible window by title substring")
    parser.add_argument("--list-windows", action="store_true", help="List matching windows and exit; inject no input")
    parser.add_argument("--once", choices=("click", "drag", "e", "esc"),
                        help="Send a single action after a countdown; uses no global hotkeys")
    parser.add_argument("--delay", type=int, default=5, help="Countdown seconds (1-60; default 5)")
    parser.add_argument("--hold-ms", type=int, default=80, help="Click/key hold time in ms (20-2000; default 80)")
    parser.add_argument("--diagnose", action="store_true", help="Read process elevation and matching windows; inject no input")
    args = parser.parse_args()
    if not 1 <= args.delay <= 60:
        parser.error("--delay must be between 1 and 60 seconds")
    if not 20 <= args.hold_ms <= 2000:
        parser.error("--hold-ms must be between 20 and 2000")
    if args.once and not args.target_title:
        parser.error("--once requires --target-title")
    if os.name != "nt":
        raise SystemExit("This probe requires Windows.")
    u = setup_api()
    expected = 40 if C.sizeof(C.c_void_p) == 8 else 28
    if C.sizeof(INPUT) != expected:
        raise SystemExit(f"Unexpected INPUT size: {C.sizeof(INPUT)} (expected {expected})")
    if args.check:
        print(f"PASS: INPUT size={expected}; E scan={u.MapVirtualKeyW(0x45, 0)}; "
              f"ESC scan={u.MapVirtualKeyW(0x1B, 0)}. No input injected.")
        return

    matches = find_windows(u, args.target_title or "") if args.list_windows or args.target_title or args.diagnose else []
    if args.diagnose:
        print(f"Probe PID={os.getpid()}, elevated={process_elevation(os.getpid())}")
        foreground = u.GetForegroundWindow()
        print(f"Foreground: {window_title(u, foreground)!r}")
        for hwnd, title in matches:
            pid = W.DWORD()
            u.GetWindowThreadProcessId(hwnd, C.byref(pid))
            print(f"Window: {title!r}, PID={pid.value}, HWND=0x{hwnd:X}, elevated={process_elevation(pid.value)}")
        if not matches:
            print("No matching visible windows.")
        print("Diagnostic only. No input injected.")
        return
    if args.list_windows:
        for hwnd, title in matches:
            print(f"HWND=0x{hwnd:X}  {title}")
        if not matches:
            print("No matching visible windows.")
        return

    keys = (0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A)
    registered = []
    probe = Probe(u)
    probe.hold_seconds = args.hold_ms / 1000
    if args.target_title:
        if len(matches) != 1:
            details = "; ".join(f"0x{hwnd:X} {title!r}" for hwnd, title in matches)
            raise SystemExit(f"Expected one matching window, found {len(matches)}: {details}. "
                             "Use a more specific --target-title.")
        probe.bind(matches[0][0])
    if args.once:
        return run_once(probe, args.once, args.delay)
    print("Starting input probe...\n"
          "F3: mark drag start | F4: mark drag end | F5: bind target\n"
          "F6: left click | F7: replay drag | F8: E | F9: ESC\n"
          "F10: cancel/release | F11: exit | Ctrl+C in console: exit\n"
          "Use a practice stage. For F7, keep the physical mouse still.\n"
          "Console logs show injection attempts; verify results visually in game.", flush=True)
    try:
        for vk in keys:
            if not u.RegisterHotKey(None, vk, 0x4000, vk):
                raise RuntimeError(f"Cannot register F{vk - 0x6F}: error={C.get_last_error()}. "
                                   "Close conflicting hotkey software and retry.")
            registered.append(vk)
        print("Hotkeys registered: F3-F11. READY. "
              + ("Target bound; focus the game to test." if probe.target
                 else "Focus game and press F5 to bind."), flush=True)
        msg = W.MSG()
        running = True
        while running:
            while u.PeekMessageW(C.byref(msg), None, 0, 0, 1):
                if msg.message != 0x0312:
                    continue
                vk = int(msg.wParam)
                print(f"Hotkey received: F{vk - 0x6F}", flush=True)
                if vk == 0x7A:
                    running = False
                    break
                try:
                    probe.action(vk)
                except (InterruptedError, RuntimeError) as exc:
                    print(f"Stopped: {exc}", flush=True)
                finally:
                    probe.release()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            probe.release()
        finally:
            for vk in registered:
                u.UnregisterHotKey(None, vk)
        print("Probe exited; hotkeys unregistered.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
