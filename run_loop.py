from core.scheduler.runner import thinker_loop_local


import time
import traceback

if __name__ == "__main__":
    print("Starting Thinker continuous loop. Press Ctrl+C to stop.")
    while True:
        try:
            print(f"[{time.strftime('%X')}] Starting iteration...")
            thinker_loop_local()
            print(f"[{time.strftime('%X')}] Iteration complete. Sleeping for 60s...")
        except KeyboardInterrupt:
            print("\nStopping...")
            break
        except Exception:
            traceback.print_exc()
            print("Error in loop. Retrying in 60s...")
        
        time.sleep(60)
