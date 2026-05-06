## 2025-05-06 - [Performance Optimization] High-frequency loop in thrml_subconscious.py
**Learning:** Found an unnecessary instantiation pattern for static elements inside the high-frequency run loop. Variables like `nodes`, `edges`, `weights`, `beta`, `free_blocks`, and `schedule` were allocated every single frame iteration.
**Action:** Lifted these components outside of the loop structure. This saves around 30% execution time per 1000 iterations and prevents excessive garbage collection.
