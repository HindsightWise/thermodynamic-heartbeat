## 2024-04-19 - [Optimize high-frequency loop by hoisting static components]
**Learning:** In high-frequency or infinite loops (e.g., `_run_loop` in `thrml_subconscious.py`), static components (like nodes, edges, weights, beta, blocks, and schedules) should be instantiated once outside the loop to minimize redundant allocation and garbage collection overhead.
**Action:** Always inspect infinite loops or high-frequency polling functions to identify variables or objects that do not depend on the loop iteration and hoist them outside the loop.
