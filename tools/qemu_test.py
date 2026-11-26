"""Boots the bare-metal VO kernel in QEMU and uses its shell the way a person does:
keys typed on the (emulated) PS/2 keyboard, and the same over the serial line.

    python tools/qemu_test.py [--keep]

It builds the kernel, boots it with UEFI firmware, types through QEMU's monitor
(QMP send-key), reads what VO prints from the serial port, saves a picture of the
screen to logs/screen.png and ends with `shutdown`, which must turn the machine off.
Exit code 0 when every step saw what it expected. --keep leaves QEMU running.
"""
import json, os, re, socket, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QEMU_DIR = r"C:\Program Files\qemu"
QMP_PORT, SERIAL_PORT = 4445, 4446


class Machine:
    def __init__(self):
        esp = os.path.join(ROOT, "esp")
        os.makedirs(os.path.join(esp, "EFI", "BOOT"), exist_ok=True)
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        kernel = os.path.join(ROOT, "kernel", "target", "x86_64-unknown-uefi", "release", "vi0os-kernel.efi")
        with open(kernel, "rb") as src, open(os.path.join(esp, "EFI", "BOOT", "BOOTX64.EFI"), "wb") as dst:
            dst.write(src.read())
        self.qemu = subprocess.Popen([
            os.path.join(QEMU_DIR, "qemu-system-x86_64.exe"), "-machine", "q35", "-m", "512M", "-no-reboot",
            "-drive", f"if=pflash,format=raw,readonly=on,file={os.path.join(QEMU_DIR, 'share', 'edk2-x86_64-code.fd')}",
            "-drive", f"format=raw,file=fat:rw:{esp}", "-display", "none",
            "-serial", f"tcp:127.0.0.1:{SERIAL_PORT},server,nowait",
            "-qmp", f"tcp:127.0.0.1:{QMP_PORT},server,nowait",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.serial = self._connect(SERIAL_PORT)
        self.raw, self.seen = bytearray(), 0
        threading.Thread(target=self._read, daemon=True).start()
        self.qmp = self._connect(QMP_PORT)
        self.qmp_file = self.qmp.makefile("rw", encoding="utf-8")
        self.qmp_file.readline()
        self.monitor("qmp_capabilities")

    def _connect(self, port):
        for _ in range(100):
            try:
                return socket.create_connection(("127.0.0.1", port), timeout=1)
            except OSError:
                if self.qemu.poll() is not None:
                    raise RuntimeError("QEMU did not start: " + self.qemu.stderr.read().decode(errors="replace"))
                time.sleep(0.05)
        raise RuntimeError(f"nothing listens on port {port}")

    def _read(self):
        self.serial.settimeout(None)
        while True:
            try:
                data = self.serial.recv(65536)
            except OSError:
                return
            if not data:
                return
            self.raw += data

    def monitor(self, command, **arguments):
        self.qmp_file.write(json.dumps({"execute": command, "arguments": arguments}) + "\n")
        self.qmp_file.flush()
        while True:
            answer = json.loads(self.qmp_file.readline())
            if "return" in answer or "error" in answer:
                return answer

    def press(self, *keys):
        """Keys held down together on the PS/2 keyboard, by QEMU's names for them."""
        self.monitor("send-key", keys=[{"type": "qcode", "data": k} for k in keys], **{"hold-time": 30})
        time.sleep(0.08)

    def type(self, text):
        names = {" ": "spc", "\n": "ret", "\t": "tab", "-": "minus", ".": "dot", "/": "slash"}
        for c in text:
            self.press(names.get(c, c))

    def send(self, data):
        """Bytes down the serial line."""
        self.serial.sendall(data)

    def text(self):
        t = self.raw.decode("utf-8", "replace")
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", t)

    def expect(self, what, within=10.0, step=""):
        """Waits until `what` (a regex) has come from the serial port after everything matched so far."""
        end = time.time() + within
        while time.time() < end:
            m = re.search(what, self.text()[self.seen:], re.S)
            if m:
                self.seen += m.end()
                print(f"ok    {step or what}")
                return m
            time.sleep(0.05)
        print(f"FAIL  {step or what}\n      since the last step, the serial port gave: {self.text()[self.seen:][-400:]!r}")
        return None

    def picture(self):
        ppm = os.path.join(ROOT, "logs", "screen.ppm")
        self.monitor("screendump", filename=ppm.replace("\\", "/"))
        time.sleep(0.5)
        try:
            from PIL import Image
            png = os.path.join(ROOT, "logs", "screen.png")
            Image.open(ppm).save(png)
            return png
        except Exception:
            return ppm


def fault():
    """A second boot: a CPU fault must end in a message and a halted machine, not in a reset."""
    m, ok = Machine(), []
    try:
        ok.append(m.expect(r"vo> ", within=40, step="boots again") is not None)
        m.type("fault\n")
        named = m.expect(r"KERNEL STOPPED: Invalid Opcode \(vector 6, error code 0x0\).*at 0x[0-9a-f]+.*The machine is halted",
                         step="a CPU fault is named and stops the kernel")
        ok.append(named is not None)
        time.sleep(1.0)
        m.type("help\n")
        time.sleep(0.5)
        halted = m.qemu.poll() is None and "Commands:" not in m.text()[m.seen:]
        ok.append(halted)
        print(("ok    " if halted else "FAIL  ") + "after it the machine stays halted: no reset, no more commands")
    finally:
        if m.qemu.poll() is None:
            m.qemu.kill()
    return ok


def main():
    if subprocess.run(["cargo", "build", "--release"], cwd=os.path.join(ROOT, "kernel")).returncode != 0:
        sys.exit("the kernel did not build")
    m = Machine()
    ok = []
    try:
        say = lambda *a, **k: ok.append(m.expect(*a, **k) is not None)
        say(r"Always on the clock.*Type help.*vo> ", within=40, step="boots to the banner and a prompt")
        m.type("help\n")
        say(r"Commands:.*shutdown.*vo> ", step="keyboard: help")
        m.type("st\t\n")
        first = m.expect(r"VI0OS on bare metal, up (\d+) s.*?clock\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*?(\d+) timer ticks.*?(\d+) bytes from the keyboard.*vo> ", step="keyboard: Tab completes st -> status")
        ok.append(first is not None)
        at = time.time()
        m.press("up")
        m.type("\n")
        say(r"VI0OS on bare metal.*vo> ", step="keyboard: the up arrow brings back the last line")
        m.type("stauts\n")
        say(r'no command "stauts"\. Did you mean status\?.*vo> ', step="a mistyped command gets a suggestion")
        m.type("chat llama\n")
        say(r"chat needs the GPU.*vo> ", step="a command that needs the GPU says so")
        m.type("xmodels")
        for _ in range(6):
            m.press("left")
        m.press("backspace")
        m.type("\n")
        say(r"No models:.*vo> ", step="keyboard: left arrows and Backspace edit inside the line")
        m.type("junk")
        m.press("ctrl", "c")
        m.type("lo\t\n")
        say(r"load needs the GPU.*vo> ", step="keyboard: Ctrl+C clears the line; Tab completes lo -> load")
        m.press("shift", "h")
        m.type("\n")
        say(r'no command "H"', step="keyboard: Shift makes a capital")
        time.sleep(max(0.0, 3.0 - (time.time() - at)))
        m.send(b"status\r")
        second = m.expect(r"VI0OS on bare metal, up (\d+) s.*?(\d+) timer ticks.*?(\d+) bytes from the keyboard.*?(\d+) unexpected.*vo> ", step="serial line: status")
        ok.append(second is not None)
        if first and second:
            took = time.time() - at
            up = int(second.group(1)) - int(first.group(1))
            good = abs(up - took) <= 1.5
            ok.append(good)
            print(("ok    " if good else "FAIL  ") + f"uptime follows the real-time clock ({up} s on VO's clock, {took:.1f} s here; the clock said {first.group(2)})")
            # QEMU without hardware acceleration delivers fewer timer interrupts than were asked for, so the band is wide.
            rate = (int(second.group(2)) - int(first.group(3))) / took
            good = 40 <= rate <= 140
            ok.append(good)
            print(("ok    " if good else "FAIL  ") + f"the timer interrupt keeps coming ({rate:.0f} a second measured, 100 asked for)")
            good = int(second.group(3)) > int(first.group(4)) and int(second.group(4)) == 0
            ok.append(good)
            print(("ok    " if good else "FAIL  ") + f"keyboard interrupts are counted ({second.group(3)} bytes), no unexpected interrupt ({second.group(4)})")
        m.send(b"he\t\x7f\x7f\x7f\x7f\x7fmo\t\r")
        say(r"No models:.*vo> ", step="serial line: Tab and Backspace")
        m.send(b"devices\r")
        say(r"00:01\.0  1234:1111  QEMU VGA controller.*(\d+) devices on the PCI bus.*vo> ", step="devices: the PCI bus is read")
        m.send(b"gpu\r")
        say(r"BAR0  16 MiB at 0x[0-9a-f]+.*BAR2  4 KiB.*answers with id 0xb0c[0-5].*No GPU driver.*vo> ",
            step="gpu: the display card's windows are measured and one of its registers is read")
        print("      a picture of the screen: " + m.picture())
        if "--keep" in sys.argv:
            print("QEMU is left running.")
            return
        m.type("shutdown\n")
        say(r"VO is shutting down", step="shutdown")
        try:
            code = m.qemu.wait(15)
        except subprocess.TimeoutExpired:
            code = None
        ok.append(code == 0)
        print(("ok    " if code == 0 else "FAIL  ") + f"the machine turned itself off (QEMU exit code {code})")
    finally:
        if "--keep" not in sys.argv and m.qemu.poll() is None:
            m.qemu.kill()
    ok += fault()
    print(f"\n{sum(ok)} of {len(ok)} steps passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
