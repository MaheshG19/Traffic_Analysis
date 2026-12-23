from core.db import TrafficDB
import csv
from pathlib import Path

db = TrafficDB()

print("\n=== LAST SESSIONS ===")
print(f"{'id':>3} {'started':19} {'source':14} {'sec':>5} {'down':>4} {'up':>3} {'seen':>4} {'avg':>5} {'peak':>5}")
for s in db.sessions(10):
    print(f"{s['id']:>3} {s['started_at']:19} {s['source_name'][:14]:14} "
          f"{s['duration_sec'] or 0:>5} {s['down_total'] or 0:>4} {s['up_total'] or 0:>3} "
          f"{s['seen_total'] or 0:>4} {s['avg_load'] or 0:>5} {s['peak_load'] or 0:>5}")

latest = db.sessions(1)
if latest:
    sid = latest[0]["id"]
    print(f"\n=== DENSITY TIMELINE, session #{sid} ===")
    for r in db.density_history(sid):
        print(f"  {r['video_sec']:>5.1f} s | on road {r['on_road']:>2} | load {r['load']:>4} | {r['density']}")

    print(f"\n=== VEHICLES THAT CROSSED THE LINE, session #{sid} ===")
    rows = db.conn.execute(
        "SELECT vehicle_type, direction, COUNT(*) AS n FROM crossings "
        "WHERE session_id=? GROUP BY vehicle_type, direction", (sid,)).fetchall()
    for r in rows:
        print(f"  {r['vehicle_type']:12s} {r['direction']:5s} {r['n']}")
    if not rows:
        print("  (none)")

    # export the timeline as a CSV you can open in Excel
    out = Path(__file__).resolve().parent / f"report_session_{sid}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_sec", "on_road", "load", "density"])
        for r in db.density_history(sid):
            w.writerow([r["video_sec"], r["on_road"], r["load"], r["density"]])
    print(f"\nExported: {out.name}")

db.close()