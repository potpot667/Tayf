"""The user's live FM inspections of 29 December: what the app answered and why (read from the running app)."""
import json, urllib.request as u
for i in range(1, 40):
    try: r = json.load(u.urlopen(f"http://127.0.0.1:8000/api/session/inspections/i{i}", timeout=20))
    except Exception: continue
    m = r.get("modulation") or {}; json.dump({k: v for k, v in r.items() if k != "views"}, open(f"data/ml/exp15/live_fm/i{i}.json", "w"), default=str)
    p = [(c.get("check"), c.get("status"), c.get("value")) for c in (m.get("checks") or []) if "pilot" in str(c.get("check"))]
    top = sorted((m.get("mean_proba") or {}).items(), key=lambda t: -t[1])[:4]
    print(f"i{i}", round((r.get('f_center_hz') or r.get('center_hz') or 0) / 1e6, 3), "SNR", r.get("snr_db"), "carrier", r.get("carrier_fraction"), m.get("status"), m.get("decision"), "|", (m.get("reason") or m.get("basis") or "")[:150], "|", [(a, round(b, 2)) for a, b in top], p)
