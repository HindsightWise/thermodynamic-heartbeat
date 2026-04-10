## 2024-05-24 - Static Component Allocation in High-Frequency Loops
**Learning:** Instantiating static machine learning or matrix components (like JAX arrays, nodes, edges, weights, betas, blocks, schedules) inside infinite or high-frequency loops (like the heartbeat daemon `_run_loop`) causes massive redundant allocation and garbage collection overhead.
**Action:** Always instantiate static graph/matrix components once outside the loop and reuse them across iterations to minimize memory overhead and execution time.
