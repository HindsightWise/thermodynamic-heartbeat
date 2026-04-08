## 2026-04-08 - [Static Component Re-instantiation in Heartbeat Daemons]
**Learning:** [In a high-frequency polling daemon (`thrml_subconscious.py`), instantiating invariant graph components (nodes, edges, weights, betas, blocks, schedules) inside the main `while` loop unnecessarily introduces constant garbage collection and memory reallocation overhead.]
**Action:** [Always audit high-frequency or infinite loops for static structures and hoist their instantiation outside the loop to minimize redundant memory operations and improve cyclic stability.]
