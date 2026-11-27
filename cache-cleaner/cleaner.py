"""Cache cleaner: moves known-safe caches to the Bin and runs package managers' own cleanup.

No AI on purpose: what is safe to delete is a fixed list below, never a guess.

    python3 cleaner.py           # report only
    python3 cleaner.py --apply   # clean
"""
import glob
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HOME = Path.home()
WECHAT = HOME / "Library/Containers/com.tencent.xinWeChat/Data"
# The only places ever touched. WeChat rebuilds all of these; chat files/photos/videos (msg/) are never listed.
WECHAT_SAFE = [
    WECHAT / "Library/Caches/*",
    WECHAT / "Documents/xwechat_files/*/cache/*",
    WECHAT / "Documents/xwechat_files/*/temp/*",
    WECHAT / "Documents/app_data/log/*",
]
# Each tool's own cleanup: it only removes what that tool no longer uses.
COMMANDS = [["brew", "cleanup", "-s"], ["pnpm", "store", "prune"]]


def size(p: str) -> int:
    if not os.path.isdir(p) or os.path.islink(p):
        return os.lstat(p).st_size
    return sum(os.lstat(os.path.join(d, f)).st_size for d, _, files in os.walk(p) for f in files)


def find(tool: str) -> str | None:
    # launchd's PATH lacks nvm's node bin, so also look there (most recently installed node first).
    return shutil.which(tool) or max(glob.glob(str(HOME / f".nvm/versions/node/*/bin/{tool}")),
                                     key=os.path.getmtime, default=None)


def clean_wechat(apply: bool) -> None:
    if subprocess.run(["pgrep", "-x", "WeChat"], capture_output=True).returncode == 0:
        print("  WeChat is open, skipping its cache (deleting under a running app can corrupt it)")
        return
    freed = 0
    for pattern in WECHAT_SAFE:
        for p in glob.glob(str(pattern)):
            try:
                n = size(p)
                if apply:
                    subprocess.run(["/usr/bin/trash", p], check=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as e:
                print(f"  skipped {p}: {e}")
                continue
            freed += n
    print(f"  WeChat cache: {freed / 1e6:.0f} MB {'moved to Bin' if apply else 'can be cleared'}")


def run_cleanups(apply: bool) -> None:
    for cmd in COMMANDS:
        exe = find(cmd[0])
        if not exe:
            print(f"  {cmd[0]}: not installed, skipping")
            continue
        if not apply:
            print(f"  would run: {' '.join(cmd)}")
            continue
        env = {**os.environ, "PATH": f"{Path(exe).parent}:{os.environ.get('PATH', '')}"}  # pnpm needs node beside it
        try:
            # cwd=HOME: under launchd the cwd is "/", which is read-only and pnpm writes temp files there.
            r = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, env=env, cwd=HOME, timeout=600)
            last = (r.stdout.strip() or r.stderr.strip() or "done").splitlines()[-1]
            print(f"  {' '.join(cmd)}: exit {r.returncode}, {last}")
        except subprocess.TimeoutExpired:
            print(f"  {' '.join(cmd)}: timed out")


def main():
    apply = "--apply" in sys.argv
    print(f"{datetime.now():%F %T} {'APPLY' if apply else 'REPORT'}", flush=True)
    clean_wechat(apply)
    run_cleanups(apply)


if __name__ == "__main__":
    main()
