## 2026-04-06 - Optimize Polling Loops
**Learning:** Instantiating static graph objects (nodes, edges, weights) inside a continuous polling loop causes unnecessary memory allocation and GC overhead.
**Action:** Move static definitions outside the loop and only update dynamic data inside the loop.
