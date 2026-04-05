## 2024-03-24 - Pre-allocating JAX Objects in Loop
**Learning:** Instantiating static JAX graph nodes, edges, blocks, and sampling schedules inside a high-frequency polling loop causes unnecessary memory pressure and redundant allocation overhead.
**Action:** Always extract static framework objects (like nodes and configurations) out of the main loop and only re-instantiate components that actually change (like environment biases or generated models based on those biases).
