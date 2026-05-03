## 2024-05-03 - Static Object Allocation in Heartbeat Loop
**Learning:** Instantiating static graph components (nodes, edges, weights, schedule) inside the high-frequency `ThermodynamicHeartbeat._run_loop` introduces redundant JAX array allocation and Python object garbage collection overhead per iteration, degrading daemon performance.
**Action:** Extract all non-dynamic graph layout components (nodes, edges, weights, beta, free_blocks, schedule) outside the while loop, only re-instantiating the specific model elements that depend on dynamic inputs (like the environmental biases).
