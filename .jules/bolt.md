## 2024-05-20 - [Optimizing Daemon Resource Allocation]
**Learning:** Moving static graph setup (SpinNodes, Blocks, Scheduling) outside of high-frequency loops in `thrml_subconscious.py` reduces object instantiation overhead and Garbage Collection strain, significantly improving daemon responsiveness without breaking the dynamic sampling requirements of IsingEBM.
**Action:** Always hoist static allocations out of continuously running daemon loops to conserve CPU cycles.
