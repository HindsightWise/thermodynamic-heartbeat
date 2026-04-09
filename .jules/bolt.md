## 2024-05-24 - [Hoisting Static Graph Components in Infinite Loops]
**Learning:** In high-frequency infinite daemon loops like the one in `thrml_subconscious.py`, instantiating static objects (nodes, edges, weights, schedule, blocks) inside the loop causes significant redundant memory allocation and garbage collection overhead.
**Action:** Always hoist static object instantiation outside of infinite loops to ensure efficiency.
