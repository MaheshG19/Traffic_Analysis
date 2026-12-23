import sqlite3
from pathlib import Path

db = sqlite3.connect(str(Path(__file__).resolve().parent / "traffic.db"))
rows = db.execute(
    "SELECT s.load FROM stats s JOIN sessions x ON x.id = s.session_id "
    "WHERE x.source_type != 'image'").fetchall()
loads = sorted(r[0] for r in rows)

if len(loads) < 20:
    raise SystemExit(f"Only {len(loads)} readings. Analyze a few more videos first (30+ readings).")


def pct(p):
    return loads[min(len(loads) - 1, int(p / 100 * len(loads)))]


print(f"Readings: {len(loads)} | min {loads[0]} | median {pct(50)} | max {loads[-1]}")
print(f"25th {pct(25)} | 50th {pct(50)} | 75th {pct(75)} | 90th {pct(90)}")
print(f"\nStarting suggestion:  LOW_MAX = {pct(35):.1f}   MEDIUM_MAX = {pct(80):.1f}")