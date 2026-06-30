import time
from thrml_subconscious import ThermodynamicHeartbeat

# We need to mock psutil to avoid real hardware metrics causing variability
import psutil
import sys

def mock_trigger(msg):
    pass

def run_benchmark():
    hb = ThermodynamicHeartbeat(mock_trigger)

    # Track iterations and enforce termination
    iterations = 0
    def mock_is_set():
        nonlocal iterations
        iterations += 1
        return iterations > 10

    hb._stop_event.is_set = mock_is_set

    # Mock sleep to be instantaneous
    original_sleep = time.sleep
    time.sleep = lambda x: None

    start_time = time.time()
    try:
        hb._run_loop()
    except Exception as e:
        print(f"Error during benchmark: {e}")
    finally:
        time.sleep = original_sleep

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"Benchmark completed 10 iterations in {elapsed:.4f} seconds.")
    return elapsed

if __name__ == "__main__":
    run_benchmark()
