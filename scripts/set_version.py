#!/usr/bin/env python3
"""Set the single workspace version used by every crate and the Python wheel.

    scripts/set_version.py 0.2.0          # explicit version (a leading "v" is accepted)
    scripts/set_version.py minor          # next major/minor/patch after the highest of
                                          # PyPI, crates.io and the workspace version
    scripts/set_version.py --check        # print the current version and the published ones

The version lives in `[workspace.package]` of the root Cargo.toml; crates inherit it with
`version.workspace = true` and the wheel takes it from Cargo (pyproject `dynamic = ["version"]`).
Internal `redeem-*` dependency requirements are rewritten to match. A new version must be
greater than what PyPI (`redeem_properties`) and crates.io (`redeem-properties`) already
have (bumps) or at least equal to it (explicit versions, so a failed release can be re-run). `--no-registry` skips
that lookup (offline use).
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse(version):
    match = SEMVER.match(version)
    if not match:
        sys.exit(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return tuple(int(part) for part in match.groups())


def fmt(version):
    return ".".join(map(str, version))


def fetch(url, pick):
    request = urllib.request.Request(url, headers={"User-Agent": "redeem-set-version"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return pick(json.load(response))
    except urllib.error.HTTPError as error:
        if error.code == 404:  # never published
            return None
        raise


def published():
    pypi = fetch("https://pypi.org/pypi/redeem_properties/json", lambda d: d["info"]["version"])
    crates = fetch(
        "https://crates.io/api/v1/crates/redeem-properties", lambda d: d["crate"]["max_version"]
    )
    return {"pypi": pypi, "crates.io": crates}


def current():
    text = (ROOT / "Cargo.toml").read_text()
    match = re.search(r'\[workspace\.package\][^\[]*?^version = "([^"]+)"', text, re.M | re.S)
    if not match:
        sys.exit("root Cargo.toml has no [workspace.package] version")
    return match.group(1)


def write(version):
    root = ROOT / "Cargo.toml"
    text = re.sub(
        r'(\[workspace\.package\][^\[]*?^version = ")[^"]+(")',
        rf"\g<1>{version}\g<2>",
        root.read_text(),
        count=1,
        flags=re.M | re.S,
    )
    root.write_text(text)
    # Internal dependency requirements, in the root and in any crate manifest.
    for manifest in [root, *ROOT.glob("*/Cargo.toml")]:
        text = manifest.read_text()
        updated = re.sub(
            r'^(redeem-[\w-]+ = \{[^}\n]*\bversion = ")[^"]+(")',
            rf"\g<1>{version}\g<2>",
            text,
            flags=re.M,
        )
        if updated != text:
            manifest.write_text(updated)
    # Workspace members have no `source` line in Cargo.lock; rewrite their versions in place
    # so `--locked` builds keep working without touching any registry dependency.
    members = re.findall(r'^\s*"(redeem-[\w-]+)",$', root.read_text(), re.M)
    lock = ROOT / "Cargo.lock"
    text = lock.read_text()
    for member in members:
        text = re.sub(
            rf'(\[\[package\]\]\nname = "{member}"\nversion = ")[^"]+("\n(?!source))',
            rf"\g<1>{version}\g<2>",
            text,
        )
    lock.write_text(text)


def main(argv):
    args = [arg for arg in argv if not arg.startswith("--")]
    registry = "--no-registry" not in argv
    versions = published() if registry else {}
    now = current()
    if "--check" in argv or not args:
        print(json.dumps({"workspace": now, **versions}))
        return
    floor = max([parse(now)] + [parse(v) for v in versions.values() if v])
    target = args[0]
    if target in ("major", "minor", "patch"):
        major, minor, patch = floor
        new = {
            "major": (major + 1, 0, 0),
            "minor": (major, minor + 1, 0),
            "patch": (major, minor, patch + 1),
        }[target]
    else:
        new = parse(target)
        released = [parse(v) for v in versions.values() if v]
        # Equal is allowed so a failed release can be re-run; the registries reject re-uploads.
        if released and new < max(released):
            sys.exit(f"{fmt(new)} is below the published {fmt(max(released))} ({versions})")
    write(fmt(new))
    print(fmt(new))


if __name__ == "__main__":
    main(sys.argv[1:])
