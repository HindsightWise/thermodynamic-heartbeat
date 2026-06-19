import time
import os
os.environ["JAX_PLATFORMS"] = "cpu"
from thrml_subconscious import ThermodynamicHeartbeat

class DummyTrigger:
    def __init__(self):
        self.count = 0
    def __call__(self, msg):
        pass

hb = ThermodynamicHeartbeat(DummyTrigger())
# Patch sleep and stop event to run exactly 100 iterations
original_sleep = time.sleep
def mock_sleep(t):
    pass
time.sleep = mock_sleep

count = [0]
original_is_set = hb._stop_event.is_set
def mock_is_set():
    if count[0] >= 100:
        return True
    count[0] += 1
    return False
hb._stop_event.is_set = mock_is_set

start = time.time()
hb._run_loop()
end = time.time()
print(f"Total time for 100 iterations: {end - start:.4f} seconds")
