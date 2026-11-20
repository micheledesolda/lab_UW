"""Report pycodestyle findings on lines changed since a Git revision."""

import argparse
from pathlib import Path
import re
import subprocess
import sys


def changed_lines(base, path):
    """Return new-side line numbers for one tracked file."""
    diff = subprocess.check_output(
        [
            "git", "--literal-pathspecs", "diff", "--no-color",
            "--no-ext-diff", "--unified=0", base, "--", path,
        ],
        text=True,
    )
    lines = set()
    for start, count in re.findall(
        r"^@@ .* \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE
    ):
        first = int(start)
        lines.update(range(first, first + int(count or 1)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git revision to compare against")
    parser.add_argument("files", nargs="+", help="Tracked Python files")
    args = parser.parse_args()

    for name in args.files:
        path = Path(name)
        if path.suffix != ".py" or not path.is_file():
            parser.error(f"Not an available Python file: {name}")
        tracked = subprocess.run(
            [
                "git", "--literal-pathspecs", "ls-files", "--error-unmatch",
                "--", name,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if tracked.returncode:
            parser.error(f"Expected a tracked Python file: {name}\n"
                         f"{tracked.stderr.strip()}")

    try:
        scope = {path: changed_lines(args.base, path) for path in args.files}
    except subprocess.CalledProcessError:
        return 1
    result = subprocess.run(
        [sys.executable, "-m", "pycodestyle", "--config=setup.cfg", *scope],
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode not in (0, 1) or (
        result.returncode and not result.stdout
    ):
        print(result.stdout, end="")
        return result.returncode

    in_scope = outside = errors = 0
    for finding in result.stdout.splitlines():
        match = re.match(r"^(.+?):(\d+):\d+: ([EW]\d{3}) ", finding)
        if match is None or match[1] not in scope:
            print(finding, file=sys.stderr)
            return 2
        if match[3] == "E902":
            print(finding, file=sys.stderr)
            errors += 1
        elif int(match[2]) in scope[match[1]]:
            print(finding)
            in_scope += 1
        else:
            outside += 1
    print(f"Changed lines: {in_scope}; other lines in these files: {outside}")
    return 2 if errors else int(in_scope > 0)


if __name__ == "__main__":
    raise SystemExit(main())
