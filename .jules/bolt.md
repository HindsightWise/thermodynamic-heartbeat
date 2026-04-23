## 2024-04-23 - Static Topology Allocation in EBM Loop
**Learning:** Instantiating static structural components (Nodes, Edges, Blocks, and Schedules) of the thermodynamic model inside the high-frequency `_run_loop` causes significant redundant allocation and garbage collection overhead, effectively doubling iteration time.
**Action:** Always extract static topological arrays and schedule definitions outside of inference loops in EBM/JAX applications to maximize iteration throughput.
