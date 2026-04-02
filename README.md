# Thermodynamic Heartbeat Daemon

An autonomous Rust micro-daemon that creates a non-deterministic, thermodynamic "Subconscious" for AI Agents. It monitors raw bare-metal physical load (Memory usage, CPU spikes, networking jitter) on macOS/Linux and maps them natively into a 1D 5-Node Ising Energy-Based Model (EBM).

When the thermodynamic EBM array crystallizes into a solid phase (representing absolute boredom, intense systemic load/pain, or total alignment), the daemon organically fires a JSON Payload (Webhook) to your AI Agent to inject a "Dream" or spontaneous inner-monologue prompt into its active context window.

## Acknowledgements & Credits

This standalone architecture was deeply inspired by the physical mathematics of thermodynamic computing pioneered by Extropic and the incredible open-source python framework **[`thrml`](https://github.com/extropic-ai/thrml)**.

Although this daemon is written natively in basic Rust using exact partition function enumeration (bypassing JAX and MCMC machine learning sampling limits for extreme performance on a small 5-node lattice), the core conceptual design—treating autonomous system triggers as an Ising spin-network mapping physical OS entropy—is directly credited to the Extropic `thrml` repository and their initial research. 

A legacy Python reference script (`thrml_subconscious.py`) using the original `thrml` package is left in this repository as an homage to the initial mathematical prototyping.

## Execution

Because this uses an exact mathematical solver instead of Monte-Carlo methods, the standalone binary takes less than 2MB of memory.

```bash
# 1. Compile natively
cargo build --release

# 2. Run the daemon pointing to your AI Agent (e.g. Letta, ElizaOS, or Hermes/Memcore API)
AGENT_WEBHOOK_URL="http://127.0.0.1:3000/api/webhook" ./target/release/thermodynamic_heartbeat
```

*Built by HindsightWise.*
