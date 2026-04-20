## 2024-04-20 - Static Initialization in Hot Loops
**Learning:** The thermodynamic heartbeat EBM loop recreates identical SpinNode graphs, Blocks, and SamplingSchedules every 10 seconds. In high-frequency or infinite daemon loops, this causes massive redundant memory allocation and GC pressure, particularly when bridging to C/Rust extensions via `jax` or `thrml`.
**Action:** Always extract invariant structural topology (nodes, edges, weights, schedule objects) outside of the `while` loop, passing only dynamically generated input (like environmental biases and PRNG keys) into the loop body.
