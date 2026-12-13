"""HyperSpy-style axis model: every axis is a navigation (nav), signal (sig) or time axis."""
import re

ROLES = ("nav", "sig", "time")
_ENERGY = re.compile(r"(^|\W)(ev|kev|mev|energy|loss|e-loss)(\W|$)", re.I)
_RECIP = re.compile(r"(mrad|rad|1/|/nm|/å|/a$|\bk\b|\bq\b|recip|diffraction)", re.I)
_TIME = re.compile(r"(^|\W)(s|ms|µs|us|ns|sec|time|t|frame)(\W|$)", re.I)


def normalize_axes(axes, shape):
    """Complete rsciio-style axes dicts (one per array axis, array order)."""
    out = []
    for k, n in enumerate(shape):
        a = axes[k] if k < len(axes) else {}
        out.append({"name": str(a.get("name") or f"axis{k}"), "size": int(n),
                    "scale": float(a.get("scale", 1) or 1), "offset": float(a.get("offset", 0) or 0),
                    "units": str(a.get("units", "") or ""), "navigate": a.get("navigate")})
    return out


def _kind(a):
    u, n = a["units"], a["name"]
    if _ENERGY.search(u) or _ENERGY.search(n):
        return "energy"
    if _RECIP.search(u) or _RECIP.search(n):
        return "recip"
    if _TIME.search(u) or _TIME.search(n):
        return "time"
    return None


def guess_roles(axes, shape):
    """Return a role per array axis. Conventions: stacks are (t, y, x); SI / 4D-STEM are (y, x, signal...)."""
    ax = normalize_axes(axes, shape)
    n = len(ax)
    kinds = [_kind(a) for a in ax]
    if n == 2:
        return ["nav", "nav"]
    if n == 3:
        if kinds[2] == "energy" or (kinds[0] != "time" and kinds[2] is not None and kinds[2] != "time"):
            return ["nav", "nav", "sig"]
        return ["time", "nav", "nav"]
    if n == 4:
        if kinds[0] == "time" and kinds[3] == "energy":
            return ["time", "nav", "nav", "sig"]
        return ["nav", "nav", "sig", "sig"]
    if n == 5:
        if kinds[0] != "time" and kinds[4] == "time":
            return ["nav", "nav", "sig", "sig", "time"]
        return ["time", "nav", "nav", "sig", "sig"]
    raise ValueError(f"{n}-D data is not supported (2 to 5 axes)")


def validate_roles(roles, shape):
    """Raise ValueError unless roles are an allowed combination (2 nav, 0-2 sig, 0-1 time)."""
    if len(roles) != len(shape):
        raise ValueError("one role per axis is required")
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ValueError(f"unknown role {bad[0]!r}; use nav, sig or time")
    c = {r: roles.count(r) for r in ROLES}
    if c["nav"] != 2:
        raise ValueError(f"exactly 2 navigation axes are required (found {c['nav']})")
    if c["sig"] > 2:
        raise ValueError("at most 2 signal axes are supported")
    if c["time"] > 1:
        raise ValueError("at most 1 time axis is supported")
    return roles


def canonical_order(roles):
    """Array-axis permutation to (time, nav_y, nav_x, *sig); keeps original relative order within a role."""
    t = [k for k, r in enumerate(roles) if r == "time"]
    nv = [k for k, r in enumerate(roles) if r == "nav"]
    sg = [k for k, r in enumerate(roles) if r == "sig"]
    return t, nv, sg
