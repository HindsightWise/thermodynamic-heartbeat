## 2026-04-04 - [Static EBM Component Allocation]
**Learning:** In `thrml_subconscious.py`, the loop that samples system states was repeatedly allocating static JAX array matrices, model definitions, and schedules. While the operations were tiny (5-node arrays), re-allocating them in an infinite loop wastes memory and CPU overhead.
**Action:** When working with EBM loops or any repeating JAX/numpy sampling programs, aggressively look for any objects/arrays that don't depend on environmental state variables (like edges, nodes, static hyperparameters, schedule) and hoist them out of the loop.
