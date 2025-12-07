import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import defaultdict
import glob

def parse_time_string(s):
    if s.endswith("h"):
        return timedelta(hours=int(s[:-1]))
    elif s.endswith("d"):
        return timedelta(days=int(s[:-1]))
    elif s.endswith("m"):
        return timedelta(minutes=int(s[:-1]))
    else:
        return timedelta(hours=1)

def load_memory_records(base_dir, start_time):
    records = []
    # Optimization: Only look at date directories >= start_date
    start_date_str = start_time.date().isoformat()
    
    # Walk kind=*/date=*
    for kind_dir in glob.glob(os.path.join(base_dir, "kind=*")):
        kind = kind_dir.split("kind=")[1]
        for date_dir in glob.glob(os.path.join(kind_dir, "date=*")):
            date_str = date_dir.split("date=")[1]
            if date_str < start_date_str:
                continue
                
            # Read files
            for f in glob.glob(os.path.join(date_dir, "*.parquet")) + glob.glob(os.path.join(date_dir, "*.jsonl")):
                try:
                    # Quick hack: use file modification time as first filter
                    mtime = datetime.fromtimestamp(os.path.getmtime(f), tz=timezone.utc)
                    if mtime < start_time - timedelta(minutes=5): # Buffer
                        continue
                        
                    # Read content
                    # For parquet, we need pyarrow, but let's try to just use the file metadata if possible?
                    # No, we need the actual timestamp field in the record to be precise.
                    # But for a quick report, maybe file mtime is enough?
                    # The user asked for "last 1 hour". File mtime is creation time of the record usually.
                    # Let's use file mtime for speed, it's a good proxy for "when it was saved".
                    
                    records.append({
                        "kind": kind,
                        "file": f,
                        "mtime": mtime
                    })
                except Exception:
                    pass
    return records

def analyze_records(records):
    stats = defaultdict(int)
    details = defaultdict(list)
    
    for r in records:
        stats[r["kind"]] += 1
        # For details, we'd need to read the file. 
        # Let's read a few recent ones for "Highlights"
        
    return stats

def main():
    parser = argparse.ArgumentParser(description="Generate Thinker activity report.")
    parser.add_argument("--since", help="Time range (e.g., 1h, 1d)", default="1h")
    args = parser.parse_args()
    
    delta = parse_time_string(args.since)
    now = datetime.now(timezone.utc)
    start_time = now - delta
    
    print(f"# Thinker Activity Report")
    print(f"**Period**: Last {args.since} ({start_time.strftime('%Y-%m-%d %H:%M')} to {now.strftime('%H:%M')})\n")
    
    # 1. Memory Analysis
    mem_dir = "data/memory"
    if not os.path.exists(mem_dir):
        print("No memory data found.")
        return

    records = load_memory_records(mem_dir, start_time)
    stats = analyze_records(records)
    
    print("## Knowledge Growth")
    if not records:
        print("No new memory records found in this period.")
    else:
        print(f"Total New Records: **{len(records)}**")
        print("| Type | Count |")
        print("|---|---|")
        for k, v in sorted(stats.items()):
            print(f"| {k} | {v} |")
    
    print("\n## System Health")
    # Check loop.log for errors
    error_count = 0
    recent_logs = []
    try:
        with open("loop.log", "r") as f:
            # Read last 2000 lines
            lines = f.readlines()[-2000:]
            for line in lines:
                # Simple check: if line contains timestamp?
                # [HH:MM:SS]
                # We assume the log is roughly chronological.
                # We can't easily filter by time without date, but we can show the last few errors.
                if "[!]" in line or "Error" in line or "Exception" in line:
                    error_count += 1
                    recent_logs.append(line.strip())
    except FileNotFoundError:
        print("Log file not found.")
        
    print(f"Errors Detected (in recent logs): **{error_count}**")
    if recent_logs:
        print("\n### Recent Errors (Last 5)")
        for l in recent_logs[-5:]:
            print(f"- `{l}`")

if __name__ == "__main__":
    main()
