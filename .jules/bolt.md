## 2024-05-24 - [Avoid Redundant Object Allocation in EBM Loop]
**Learning:** Instantiating static components like `SpinNode`, `Block`, and `SamplingSchedule` inside the infinite `_run_loop` causes redundant memory allocations and unnecessary garbage collection overhead, which compounds over long-running daemon lifecycles.
**Action:** Move static JAX matrices, `thrml` nodes, and configurations outside high-frequency sampling loops to persist instances and optimize loop performance.
