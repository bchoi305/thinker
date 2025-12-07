import sys
import os
import json
import uuid
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.config import PATHS

def fix_null_ids():
    print(f"Scanning for null IDs in: {PATHS.memory}")
    base = PATHS.memory
    
    # Find all JSONL files (Parquet is harder to edit in place, assuming JSONL fallback for now or we just fix JSONL)
    # The lake writes to JSONL if Parquet fails, or if we force it.
    # But wait, the lake writes Parquet by default.
    # If the records are in Parquet, we need to read them, fix them, and rewrite them.
    # This is risky.
    
    # Let's first check if they are JSONL or Parquet.
    # Based on debug_memory output, we saw them loaded.
    
    count_fixed = 0
    
    for kind_dir in base.glob("kind=*"):
        for date_dir in kind_dir.glob("date=*"):
            # Check JSONL files
            for jsonl_file in date_dir.glob("*.jsonl"):
                fixed_lines = []
                modified = False
                try:
                    with open(jsonl_file, "r", encoding="utf-8") as f:
                        for line in f:
                            try:
                                rec = json.loads(line)
                                if not rec.get("id"):
                                    rec["id"] = str(uuid.uuid4())
                                    modified = True
                                    count_fixed += 1
                                fixed_lines.append(json.dumps(rec, ensure_ascii=False))
                            except:
                                fixed_lines.append(line)
                    
                    if modified:
                        print(f"Fixing {modified} records in {jsonl_file}")
                        with open(jsonl_file, "w", encoding="utf-8") as f:
                            f.write("\n".join(fixed_lines) + "\n")
                except Exception as e:
                    print(f"Error processing {jsonl_file}: {e}")

            # Check Parquet files
            # Editing Parquet in place is complex. We'll read, fix, and overwrite.
            for parquet_file in date_dir.glob("*.parquet"):
                try:
                    import pyarrow.parquet as pq
                    import pyarrow as pa
                    
                    # Use ParquetFile.read() as it is more robust
                    table = pq.ParquetFile(parquet_file).read()
                    # Convert to list of dicts
                    rows = table.to_pylist()
                    modified = False
                    
                    new_rows = []
                    for row in rows:
                        if not row.get("id"):
                            row["id"] = str(uuid.uuid4())
                            modified = True
                            count_fixed += 1
                        new_rows.append(row)
                    
                    if modified:
                        print(f"Fixing {modified} records in {parquet_file}")
                        # Write back with explicit schema handling
                        # Convert all fields to compatible types if needed, but pyarrow usually handles it.
                        # The error "string vs dictionary" suggests some columns were inferred as categorical (dictionary).
                        # We can try to cast the table to a simpler schema or just write it back letting pyarrow infer.
                        # Or better, we can read the schema from the file and reuse it, but ensure 'kind' matches.
                        
                        # Let's try to convert to a new table and let pyarrow infer, 
                        # but if that fails, we might need to be more aggressive.
                        try:
                            new_table = pa.Table.from_pylist(new_rows)
                            pq.write_table(new_table, parquet_file, compression="zstd")
                        except Exception as e:
                            print(f"  Retry failed for {parquet_file}: {e}")
                        
                except Exception as e:
                    print(f"Error processing {parquet_file}: {e}")

    print(f"Total records fixed: {count_fixed}")

if __name__ == "__main__":
    fix_null_ids()
