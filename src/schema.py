"""Features available in the synthetic early-design scenario."""
FEATURES = [
    ("logic_depth", "Logic depth", "stages", 3, 30, 1, 18),
    ("fanout", "Peak fanout", "loads", 1, 30, 1, 12),
    ("wire_mm", "Estimated wire length", "mm", 0.1, 4.5, 0.05, 2.2),
    ("utilization", "Core utilization", "%", 35, 88, 1, 72),
    ("slew_ns", "Estimated input slew", "ns", 0.2, 3.0, 0.05, 1.4),
    ("cap_ff", "Estimated load capacitance", "fF", 15, 180, 1, 95),
    ("clock_ns", "Clock period", "ns", 15, 65, 0.5, 30),
    ("voltage", "Supply voltage", "V", 1.65, 2.10, 0.01, 1.8),
    ("temp_c", "Junction temperature", "°C", -20, 110, 1, 65),
    ("via_count", "Estimated via count", "vias", 2, 70, 1, 32),
    ("cross_macro", "Macro crossing", "", 0, 1, 1, 1),
    ("corner", "Process corner", "", -1, 1, 1, 0),
]
NAMES = [f[0] for f in FEATURES]
DEFAULTS = {f[0]:f[6] for f in FEATURES}
def vectorize(row):
    import math
    extra = set(row) - set(NAMES)
    missing = set(NAMES) - set(row)
    if missing or extra: raise ValueError(f"Missing: {sorted(missing)}; unexpected: {sorted(extra)}")
    arr=[]
    for name, _, _, lo, hi, step, _ in FEATURES:
        if isinstance(row[name], bool): raise ValueError(f"{name} must be a number")
        try: v=float(row[name])
        except (TypeError,ValueError): raise ValueError(f"{name} must be numeric") from None
        if not math.isfinite(v) or not lo <= v <= hi: raise ValueError(f"{name} must be between {lo} and {hi}")
        if name in {"logic_depth","fanout","via_count","cross_macro","corner"} and v != int(v): raise ValueError(f"{name} must be an integer")
        arr.append(v)
    return arr
