"""Check that a rewritten results JSON only adds fields: every value of OLD is present and equal in NEW.
Usage: python inversion/scripts/json_additions_check.py OLD.json NEW.json   (exit 1 on any change or removal)"""
import json
import sys

old, new = (json.load(open(f)) for f in sys.argv[1:3])
bad, added = [], []


def walk(o, n, p):
    if isinstance(o, dict):
        if not isinstance(n, dict):
            bad.append(p)
            return
        for k in o:
            if k not in n:
                bad.append(f"{p}/{k} (removed)")
            else:
                walk(o[k], n[k], f"{p}/{k}")
        added.extend(f"{p}/{k}" for k in n if k not in o)
    elif o != n and not (o != o and n != n):  # NaN equals NaN
        bad.append(f"{p}: {o!r} -> {n!r}")


walk(old, new, "")
print(f"added {len(added)} fields:", *added, sep="\n  ")
print(f"changed or removed: {len(bad)}", *bad[:50], sep="\n  ")
sys.exit(1 if bad else 0)
