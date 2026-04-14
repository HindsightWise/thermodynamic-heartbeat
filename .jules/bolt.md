## 2024-05-24 - Extracted Static EBM Components in _run_loop
**Learning:** Found a performance bottleneck in `thrml_subconscious.py` where static EBM components (like SpinNodes, edge definitions, Weights, and Sampling Schedules) were being unnecessarily instantiated inside a high-frequency `while` loop, leading to redundant allocations and garbage collection overhead.
**Action:** Always inspect high-frequency loops (e.g. background daemons) to ensure static or invariant data structures are instantiated outside of the loop, reducing allocation and GC pauses.
