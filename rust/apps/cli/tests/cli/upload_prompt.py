import os
import pty
import select
import signal
import sys
import time

binary, folder, answer = sys.argv[1:]
confirm = answer == "confirm"
pid, fd = pty.fork()
if pid == 0:
    os.execv(binary, [binary, "photos", "upload", folder])
output = b""
cursor = 0
deadline = time.monotonic() + 60


def read_output():
    global output
    if select.select([fd], [], [], 0.1)[0]:
        try:
            output += os.read(fd, 65536)
        except OSError:
            pass


def expect(text):
    global cursor
    expected = text.encode()
    while expected not in output[cursor:]:
        assert time.monotonic() < deadline, output.decode(errors="replace")
        read_output()
    cursor = output.index(expected, cursor) + len(expected)


try:
    expect("Upload 1 file to 1 album?")
    os.write(fd, b"y\r" if confirm else b"\r")
    expect("1 uploaded, " if confirm else "cancelled")
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            assert os.waitstatus_to_exitcode(status) == (
                0 if confirm else 1
            ), output.decode(errors="replace")
            break
        read_output()
    else:
        raise AssertionError(output.decode(errors="replace"))
finally:
    os.close(fd)
    try:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    except ProcessLookupError:
        pass
