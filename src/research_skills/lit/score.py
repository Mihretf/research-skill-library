"""Score citation flags against the answer key.

flags: {id: bool}  (True = the method calls the reference suspect)
truth: {id: label} or {id: {"label": label, ...}}
Labels: real, wrong_year, wrong_author, invented.
"""
FAKE_TYPES = ("wrong_year", "wrong_author", "invented")


def _label(v):
    return v["label"] if isinstance(v, dict) else v


def score(flags, truth):
    """Per fake type caught/total, real wrongly flagged/total, all fakes caught/total."""
    missing = set(flags) - set(truth)
    if missing:
        raise KeyError(f"flags for ids not in truth: {sorted(missing)[:5]}")
    unscored = set(truth) - set(flags)
    if unscored:
        raise KeyError(f"no flag for ids: {sorted(unscored)[:5]}")
    out = {}
    for t in FAKE_TYPES + ("real",):
        ids = [i for i, v in truth.items() if _label(v) == t]
        out[t] = {"flagged": sum(bool(flags[i]) for i in ids), "total": len(ids)}
    fakes = [i for i, v in truth.items() if _label(v) != "real"]
    out["all_fakes"] = {"flagged": sum(bool(flags[i]) for i in fakes), "total": len(fakes)}
    return out


def row(method, s):
    """One flat table row: counts and rates for a method."""
    r = {"method": method}
    for t in FAKE_TYPES + ("all_fakes",):
        r[f"{t}_caught"] = s[t]["flagged"]
        r[f"{t}_total"] = s[t]["total"]
        r[f"{t}_rate"] = round(s[t]["flagged"] / s[t]["total"], 3) if s[t]["total"] else None
    r["real_flagged"] = s["real"]["flagged"]
    r["real_total"] = s["real"]["total"]
    r["real_flag_rate"] = round(s["real"]["flagged"] / s["real"]["total"], 3) if s["real"]["total"] else None
    return r


def table(rows):
    """Markdown table: caught/total per fake type, real wrongly flagged/total."""
    head = "| method | wrong_year | wrong_author | invented | all fakes | real wrongly flagged |"
    lines = [head, "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{r[f'{t}_caught']}/{r[f'{t}_total']}" for t in FAKE_TYPES + ("all_fakes",)]
        cells.append(f"{r['real_flagged']}/{r['real_total']} ({100 * (r['real_flag_rate'] or 0):.0f}%)")
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
