## 2024-05-24 - Pre-allocating static structures in high-frequency loops
**Learning:** Instantiating static components like arrays, topologies (nodes/edges), and schedules inside high-frequency or infinite polling loops causes redundant memory allocation and garbage collection overhead.
**Action:** Always pre-allocate static variables and configuration objects outside of the loop structure, as long as their state does not need to change across iterations.
