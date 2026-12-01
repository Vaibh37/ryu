"""Create a development-only service token outside the repository; never print it."""
import argparse
import os
from pathlib import Path
import re
import secrets
import stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    folder = base / "Ryu"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "api-token.txt"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        parser.error("Unsafe token path")
    if not path.exists():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as handle:
                handle.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    if os.name != "nt" and stat.S_IMODE(path.stat().st_mode) & 0o077:
        parser.error("Token file must have mode 0600")
    if not re.fullmatch(r"[a-f0-9]{64}", path.read_text(encoding="ascii")):
        parser.error("Invalid existing token; not overwriting")
    print("Local development token ready at:", path)


if __name__ == "__main__":
    main()
