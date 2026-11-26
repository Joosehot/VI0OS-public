"""Drives the VO shell in a real Windows console (a pseudoconsole, ConPTY) the way a
person at the keyboard does: Tab, the arrow keys, Ctrl+C, a live screen, a chat.
A pipe cannot test these: with a pipe the shell does no line editing at all.

    python tools/console_test.py <folder with vi0os.toml and at least one model>

Needs Windows 10 1809 or later and a built target/release/vi0os.exe. Exit code 0 when
every step saw what it expected.
"""
import ctypes, ctypes.wintypes as wt, os, re, sys, threading, time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
                ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD),
                ("dwFlags", wt.DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", wt.HANDLE), ("hStdOutput", wt.HANDLE),
                ("hStdError", wt.HANDLE)]


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wt.HANDLE), ("hThread", wt.HANDLE), ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD)]


k32.CreatePseudoConsole.argtypes = [COORD, wt.HANDLE, wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
k32.CreatePseudoConsole.restype = ctypes.c_long
k32.ClosePseudoConsole.argtypes = [wt.HANDLE]
k32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_size_t)]
k32.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wt.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                          ctypes.c_void_p, ctypes.c_void_p]
k32.CreateProcessW.argtypes = [wt.LPCWSTR, wt.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wt.BOOL, wt.DWORD,
                               ctypes.c_void_p, wt.LPCWSTR, ctypes.POINTER(STARTUPINFOEXW),
                               ctypes.POINTER(PROCESS_INFORMATION)]
k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.WriteFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
k32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
k32.CloseHandle.argtypes = [wt.HANDLE]


def pipe():
    r, w = wt.HANDLE(), wt.HANDLE()
    if not k32.CreatePipe(ctypes.byref(r), ctypes.byref(w), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return r, w


class Console:
    """A process in its own pseudoconsole: keys go in, the screen's bytes come out."""

    def __init__(self, exe, cwd):
        in_r, self.keys = pipe()
        self.screen, out_w = pipe()
        self.con = wt.HANDLE()
        hr = k32.CreatePseudoConsole(COORD(140, 50), in_r, out_w, 0, ctypes.byref(self.con))
        if hr != 0:
            raise OSError(f"CreatePseudoConsole: {hr:#x}")
        size = ctypes.c_size_t()
        k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        self.attrs = ctypes.create_string_buffer(size.value)
        if not k32.InitializeProcThreadAttributeList(self.attrs, 1, 0, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        # PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE; its value is the console handle itself.
        if not k32.UpdateProcThreadAttribute(self.attrs, 0, 0x00020016, self.con, ctypes.sizeof(wt.HANDLE), None, None):
            raise ctypes.WinError(ctypes.get_last_error())
        si = STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(si)
        # Our own standard handles may be pipes: the child must not inherit them in place of its console.
        si.StartupInfo.dwFlags = 0x100  # STARTF_USESTDHANDLES, with no handles
        si.lpAttributeList = ctypes.cast(self.attrs, ctypes.c_void_p)
        self.pi = PROCESS_INFORMATION()
        cmd = ctypes.create_unicode_buffer(f'"{exe}"')
        if not k32.CreateProcessW(None, cmd, None, None, False, 0x00080000, None, cwd, ctypes.byref(si), ctypes.byref(self.pi)):
            raise ctypes.WinError(ctypes.get_last_error())
        k32.CloseHandle(in_r)
        k32.CloseHandle(out_w)
        self.raw = bytearray()
        self.seen = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        buf, n = ctypes.create_string_buffer(65536), wt.DWORD()
        while k32.ReadFile(self.screen, buf, len(buf), ctypes.byref(n), None) and n.value:
            self.raw += buf.raw[: n.value]

    def text(self):
        """What has been written to the screen, without the escape sequences."""
        t = self.raw.decode("utf-8", "replace")
        t = re.sub(r"\x1b\][^\x07]*\x07", "", t)
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", t)

    def type(self, keys):
        data = keys.encode()
        k32.WriteFile(self.keys, data, len(data), ctypes.byref(wt.DWORD()), None)

    def expect(self, what, within=30.0, step=""):
        """Waits until `what` (a regex) is on the screen after everything matched so far."""
        end = time.time() + within
        while time.time() < end:
            m = re.search(what, self.text()[self.seen:], re.S)
            if m:
                self.seen += m.end()
                print(f"ok    {step or what}")
                return True
            time.sleep(0.05)
        print(f"FAIL  {step or what}\n      the screen since the last step ends with: {self.text()[self.seen:][-300:]!r}")
        return False

    def wait(self, seconds):
        if k32.WaitForSingleObject(self.pi.hProcess, int(seconds * 1000)) != 0:
            return None
        code = wt.DWORD()
        k32.GetExitCodeProcess(self.pi.hProcess, ctypes.byref(code))
        return code.value

    def close(self):
        if self.wait(0) is None:
            k32.TerminateProcess(self.pi.hProcess, 1)
        k32.ClosePseudoConsole(self.con)


UP, CTRL_C, TAB, ENTER, HOME, DELETE = "\x1b[A", "\x03", "\t", "\r", "\x1b[H", "\x1b[3~"


def w(text):
    """A regex for these words. The console may send a run of spaces as a cursor move,
    which `text()` drops, so the spaces between words are optional."""
    return r"\s*".join(re.escape(part) for part in text.split())


def api_answers(folder, model):
    """Another program's view: the HTTP API answers while the shell has the console."""
    import json, urllib.request
    listen = re.search(r'listen = "([^"]+)"', open(os.path.join(folder, "vi0os.toml")).read())
    base = f"http://{listen.group(1) if listen else '127.0.0.1:6060'}/v1"
    try:
        names = [m["id"] for m in json.load(urllib.request.urlopen(base + "/models", timeout=10))["data"]]
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8}).encode()
        req = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
        text = json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]["content"]
        good = model in names and len(text) > 0
    except Exception as e:
        text, good = repr(e), False
    print(("ok    " if good else "FAIL  ") + f"the API answers another program while the shell runs ({text!r})")
    return good


def main():
    folder = os.path.abspath(sys.argv[1])
    exe = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target", "release", "vi0os.exe")
    model = re.search(r'name = "([^"]+)"', open(os.path.join(folder, "vi0os.toml")).read()).group(1)
    c = Console(exe, folder)
    ok = []
    try:
        say = lambda *a, **k: ok.append(c.expect(*a, **k))
        say(w("Always on the clock") + ".*vo>", step="the banner and a prompt")
        # "mod" alone is no command: the table can only come if Tab made it "models".
        c.type("mod" + TAB + ENTER)
        say(w("model size where state") + ".*" + re.escape(model), step="Tab completes a command (mod -> models)")
        c.type(UP + ENTER)
        say(w("model size where state") + ".*" + re.escape(model), step="the up arrow brings back the last line")
        c.type("lo" + TAB)
        say(w("load log"), step="Tab with two ways to go on shows both (load, log)")
        c.type("a" + TAB + model[:2] + TAB + ENTER)
        say(re.escape(model) + r"\s*is\s*(already\s*)?in\s*VRAM", within=60, step="Tab completes the model's name (load)")
        ok.append(api_answers(folder, model))
        c.type("garbage" + CTRL_C + "xhelp" + HOME + DELETE + ENTER)
        say(w("Commands:") + ".*" + w("stop VO"), step="Ctrl+C clears a typed line; Home and Delete edit in the middle")
        c.type("chat " + model[:3] + TAB + ENTER)
        say(w("Chatting with " + model) + ".*you>", step="chat opens")
        c.type("Count from 1 to 300, one number on each line." + ENTER)
        say(re.escape(model) + r">.*\b7\b", within=60, step="the answer streams")
        time.sleep(0.3)
        c.type(CTRL_C)
        say(r"\(stopped\).*you>", step="Ctrl+C stops the answer and the chat goes on")
        c.type("What number did you get to? Answer shortly." + ENTER)
        say(r"tokens/s.*you>", within=60, step="the next question is answered")
        c.type(CTRL_C)
        say(w("Left the chat") + ".*vo>", step="Ctrl+C on an empty line leaves the chat")
        c.type("status" + ENTER)
        say(r"VRAM\s*\[.*" + w("Any key returns to the prompt"), step="status is a live screen")
        before = len(c.raw)
        time.sleep(2.5)
        grew = len(c.raw) > before
        ok.append(grew)
        print(("ok    " if grew else "FAIL  ") + "... and it redraws while it is watched")
        c.type("q")
        say(r"vo>", step="a key returns to the prompt")
        c.type(CTRL_C)
        say(w("shutdown stops VO") + ".*vo>", step="Ctrl+C at the prompt does not stop VO")
        c.type("shutdown" + ENTER)
        say(w("VO is shutting down"), step="shutdown")
        code = c.wait(10)
        ok.append(code == 0)
        print(("ok    " if code == 0 else "FAIL  ") + f"VO ended with exit code {code}")
    finally:
        c.close()
    print(f"\n{sum(ok)} of {len(ok)} steps passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
