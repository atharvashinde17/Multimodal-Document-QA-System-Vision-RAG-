"""Runs model-written calculator code in a separate, restricted Python process.

Restrictions:
  * separate process in isolated mode (-I -S), empty working folder, minimal environment, time limit;
  * only these modules can be imported: math, cmath, statistics, fractions, decimal, itertools, functools,
    operator, random (imported before the restrictions are switched on);
  * an audit hook (which code cannot remove) blocks opening files, new imports, subprocesses, network
    access, deleting or renaming files and loading native libraries.

This stops accidental or naive misuse by the model. It is not a hardened security boundary: a public
multi-user deployment should additionally run it in a container without network access.
"""
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from . import config

ALLOWED_MODULES = ["math", "cmath", "statistics", "fractions", "decimal", "itertools", "functools",
                   "operator", "random"]

_BLOCKED_EVENTS = {"open", "os.system", "os.startfile", "os.remove", "os.rename", "os.rmdir", "os.mkdir",
                   "os.chdir", "os.listdir", "os.scandir", "os.putenv", "os.unsetenv", "os.kill", "os.fork",
                   "os.posix_spawn", "os.chmod", "os.truncate", "os.link", "os.symlink", "glob.glob",
                   "webbrowser.open", "urllib.Request"}
_BLOCKED_PREFIXES = ("socket.", "subprocess.", "ctypes.", "winreg.", "os.exec", "os.spawn", "shutil.",
                     "_winapi.", "msvcrt.", "sqlite3.", "http.", "ftplib.", "smtplib.")

_RUNNER = f"""
import sys
{chr(10).join('import ' + m for m in ALLOWED_MODULES)}
code = sys.stdin.read()
_allowed = set(sys.modules)
_blocked, _prefixes = {sorted(_BLOCKED_EVENTS)!r}, {_BLOCKED_PREFIXES!r}
def _guard(event, args):
    if event == "import" and args[0] not in _allowed:
        raise ImportError("only these modules can be used: {', '.join(ALLOWED_MODULES)}")
    if event in _blocked or event.startswith(_prefixes):
        raise PermissionError(event + " is not allowed in the calculator")
sys.addaudithook(_guard)
del _guard
try:
    exec(compile(code, "<calculator>", "exec"), {{"__name__": "__calculator__"}})
except BaseException as e:
    sys.stderr.write(type(e).__name__ + ": " + str(e))
    sys.stderr.flush()
    sys.exit(1)
"""


@dataclass
class RunResult:
    ok: bool
    output: str
    error: str = ""


def run_python(code: str, timeout: float = config.SANDBOX_TIMEOUT_S, max_output: int = 2000) -> RunResult:
    env = {"PATH": ""}
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", "-c", _RUNNER], input=code, text=True,
                                  capture_output=True, timeout=timeout, cwd=workdir, env=env)
        except subprocess.TimeoutExpired:
            return RunResult(False, "", f"TimeoutError: the calculation took longer than {timeout:g} s")
    output = proc.stdout.strip()[:max_output]
    if proc.returncode != 0:
        return RunResult(False, output, (proc.stderr.strip() or f"exit code {proc.returncode}")[:max_output])
    return RunResult(True, output)
