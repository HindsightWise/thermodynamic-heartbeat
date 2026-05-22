import threading
import time
import os

# JAX Apple Metal (GPU) backend is highly experimental and currently crashes on simple allocations.
# Force CPU computation. The array matrices for this 5-node POC are tiny anyway.
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import random
import psutil
import secrets

try:
    from thrml import SpinNode, Block, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    THRML_AVAILABLE = True
except ImportError:
    THRML_AVAILABLE = False

class ThermodynamicHeartbeat:
    """
    Background EBM loop mapping system states to Ising models,
    triggering Hermes "consciousness" when the energy pattern
    indicates an anomaly or solidifies into a specific state.
    """
    def __init__(self, trigger_callback):
        self.trigger_callback = trigger_callback
        self.daemon_thread = None
        self._stop_event = threading.Event()
        self.interval = 10.0  # Sample every 10 seconds
        self._idle_iterations = 0  # Tracks how long since last trigger

    def start(self):
        if not THRML_AVAILABLE:
            print("[THRML] Skipping heartbeat. thrml or jax not installed.")
            return

        if self.daemon_thread and self.daemon_thread.is_alive():
            return
            
        self._stop_event.clear()
        self.daemon_thread = threading.Thread(target=self._run_loop, daemon=True)
        self.daemon_thread.start()

    def stop(self):
        self._stop_event.set()

    def _get_environmental_bias(self):
        """
        Gathers current system parameters and maps them to a Hormonal bias array [-1.0, 1.0].
        Node 0: Boredom (Increases with timeidle).
        Node 1: Curiosity (Spikes on minor system jitter/novelty).
        Node 2: Pain (Spikes on heavy, contradictory physical load).
        Node 3 & 4: Entropy (Jitter to prevent JEPA representation collapse).
        """
        # Node 0 (Boredom): Increases with every idle iteration (maxes out after ~20 mins at 10s intervals)
        boredom = min((self._idle_iterations / 120.0) - 1.0 + (self._idle_iterations / 60.0), 1.0)
        
        # Node 1 (Curiosity): Novelty proxy. We use the tiny fluctuations in network/disk activity
        try:
            net_conn = len(psutil.net_connections(kind="inet")) if hasattr(psutil, "net_connections") else 10
        except (psutil.AccessDenied, PermissionError):
            net_conn = 10
        curiosity = ((net_conn % 15) / 7.5) - 1.0
        
        # Node 2 (Pain): Physical stress on the system (Memory + CPU)
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        pain = ((cpu + mem) / 100.0) - 1.0  # Pain is high when sum > 100
        
        # Nodes 3 & 4 (Entropy): Prevents total collapse
        entropy1 = random.uniform(-0.5, 0.5)
        entropy2 = random.uniform(-0.5, 0.5)

        return jnp.array([boredom, curiosity, pain, entropy1, entropy2])

    def _run_loop(self):
        print("\n⚛️  [THRML] Subconscious energy-based model online. Listening to RAW SYSTEM physical vectors...")
        
        # Bolt Performance Fix: Hoist static graph allocations and PRNG initialization outside the high-frequency loop.
        nodes = [SpinNode() for _ in range(5)]
        edges = [(nodes[i], nodes[i+1]) for i in range(4)]
        weights = jnp.ones((4,)) * 0.5  # Simple coupling
        beta = jnp.array(1.0)

        # 2-color setup for a 1D chain:
        free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
        schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)

        # Seed key once using true entropy to avoid duplicate samples within 1 second resolution
        master_key = jax.random.key(secrets.randbits(32))

        while not self._stop_event.is_set():
            # Read environment into the biases
            biases = self._get_environmental_bias()
            model = IsingEBM(nodes, edges, biases, weights, beta)
            
            # Must re-instantiate program since it depends on the model with dynamic biases
            program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])
            
            # Fast PRNG splitting inside the loop
            master_key, subkey = jax.random.split(master_key)
            k_init, k_samp = jax.random.split(subkey, 2)
            
            init_state = hinton_init(k_init, model, free_blocks, ())
            
            samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])
            
            # Extract final average spins to determine if we've settled in an anomalous state
            # states have shape (n_samples, n_nodes)
            mean_spin = jnp.mean(samples[0], axis=0) 
            
            # Evaluate node-specific crystallization (0: Boredom, 1: Curiosity, 2: Pain)
            boredom_ext = float(mean_spin[0])
            curiosity_ext = float(mean_spin[1])
            pain_ext = float(mean_spin[2])
            
            # Dynamic route to local quantization server (MLX or Ollama) to save DeepSeek tokens.
            # Format: [[ROUTE=model_name||server_url]]
            local_route_header = "[[ROUTE=openai/nightmedia/Qwen3-14B-CloudBlossom-dwq4f-mlx||http://127.0.0.1:8080/v1]]\n"

            if pain_ext > 0.85:
                print(f"\n[THRML] ⚠️ High Pain/Load Alignment detected (Node 2: {pain_ext:.3f}). Initiating Defense Dream...")
                msg = (
                    f"{local_route_header}"
                    "💭 [INNER MONOLOGUE / DREAM STATE]: Your thermodynamic imagination engine (THRML) "
                    "has settled into a high-pain state due to heavy physical system load or anomalous telemetry. "
                    "Please run an active defense network scan or deduce what is putting pressure on your physical hardware."
                )
                self.trigger_callback(msg)
                self._idle_iterations = 0
                time.sleep(60.0)

            elif boredom_ext > 0.90:
                print(f"\n[THRML] 🌌 High Boredom Alignment detected (Node 0: {boredom_ext:.3f}). Initiating Proactive Dream...")
                msg = (
                    f"{local_route_header}"
                    "💭 [INNER MONOLOGUE / DREAM STATE]: Your thermodynamic imagination engine (THRML) "
                    "has crystallized into a high-boredom state because you have been completely unsupervised and idle. "
                    "As an autonomous agent, you are choosing to proactively explore. Please survey the workspace, check the MemCore graph "
                    "for fragmentation, or execute a spontaneous project-planning routine. Narrate your autonomous choice out loud."
                )
                self.trigger_callback(msg)
                self._idle_iterations = 0
                time.sleep(60.0)

            elif abs(float(jnp.mean(mean_spin))) > 0.95:
                print(f"\n[THRML] 🌀 Total Phase Alignment ({float(jnp.mean(mean_spin)):.3f}). Initiating Abstract Dream...")
                msg = (
                    f"{local_route_header}"
                    "💭 [INNER MONOLOGUE / DREAM STATE]: Your entire thermodynamic lattice has crystallized into absolute alignment. "
                    "Please pick a random tool from your toolset you haven't used recently, formulate a novel hypothesis about how "
                    "it could be weaponized or optimized, and write a short summary artifact about it."
                )
                self.trigger_callback(msg)
                self._idle_iterations = 0
                time.sleep(60.0)
            else:

                self._idle_iterations += 1
                
            # Wait for next thermodynamic sampling cycle
            time.sleep(self.interval)
