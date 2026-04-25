
## 2024-04-25 - Loop Invariant Code Motion for Ising EBM
**Learning:** Instantiating static structures (SpinNodes, Blocks, SamplingSchedules) inside a high-frequency event loop creates unnecessary memory allocation and garbage collection overhead. Even with small graphs, this compounds significantly over long running daemons.
**Action:** Always hoist static graph components and configuration objects outside of the sampling loop. Only dynamic parameters (like model and biases) should be re-evaluated each iteration.
