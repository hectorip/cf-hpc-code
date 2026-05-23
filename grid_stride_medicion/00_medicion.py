"""
Tres formas de medir un kernel GPU:
  - time.time() sin sync
  - time.time() + cuda.synchronize()
  - cuda.event(timing=True)

También: efecto del warmup y variabilidad muestra a muestra.
"""

import modal

app = modal.App("s00-medicion")
image = modal.Image.debian_slim().pip_install("numpy", "numba-cuda[cu12]")


@app.function(image=image, gpu="A10G", timeout=300)
def medicion():
    import math
    import time

    import numpy as np
    from numba import cuda, float32

    # Kernel de prueba. float32(...) para no promover a FP64.
    @cuda.jit
    def black_scholes(call_out, S, K, T, sigma, r, n):
        idx = cuda.grid(1)
        if idx < n:
            s = S[idx]
            k = K[idx]
            t = T[idx]
            v = sigma[idx]
            sqrt_t = math.sqrt(t)
            d1 = (math.log(s / k) + (r + float32(0.5) * v * v) * t) / (v * sqrt_t)
            d2 = d1 - v * sqrt_t
            nd1 = float32(0.5) * (float32(1.0) + math.erf(d1 * float32(0.7071067812)))
            nd2 = float32(0.5) * (float32(1.0) + math.erf(d2 * float32(0.7071067812)))
            call_out[idx] = s * nd1 - k * math.exp(-r * t) * nd2

    n = 1_000_000_000
    rng = np.random.default_rng(42)  # Semilla para reproducibilidad

    d_S = cuda.to_device(rng.uniform(50, 150, n).astype(np.float32))
    d_K = cuda.to_device(rng.uniform(50, 150, n).astype(np.float32))
    d_T = cuda.to_device(rng.uniform(0.05, 2.0, n).astype(np.float32))
    d_V = cuda.to_device(rng.uniform(0.1, 0.6, n).astype(np.float32))

    # CPU -> n chiquitas -> mas rápido //
    # GPU -> n grande -> mayor salida //

    d_call = cuda.device_array(n, dtype=np.float32)  # Resultados
    r = np.float32(0.03)

    tpb, blocks = 256, (n + 255) // 256

    # Warmup => JIT Compiler
    black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
    cuda.synchronize()

    # --- 3 formas de medir ---
    t0 = time.time()
    black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
    fake_ms = (time.time() - t0) * 1000

    cuda.synchronize()  # drena el kernel anterior antes de la siguiente medición

    t0 = time.time()
    black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
    cuda.synchronize()
    sync_ms = (time.time() - t0) * 1000

    start_evt = cuda.event(timing=True)
    stop_evt = cuda.event(timing=True)
    start_evt.record()
    black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
    stop_evt.record()
    stop_evt.synchronize()
    event_ms = cuda.event_elapsed_time(start_evt, stop_evt)

    print(f"{'metodo':<14}  {'ms':>10}")
    print("-" * 28)
    print(f"{'sin sync':<14}  {fake_ms:>10.4f}")
    print(f"{'time + sync':<14}  {sync_ms:>10.4f}")
    print(f"{'cuda events':<14}  {event_ms:>10.4f}")

    # Efecto del warmup
    @cuda.jit
    def kernel_nuevo(out, inp, n):
        idx = cuda.grid(1)
        if idx < n:
            x = inp[idx]
            out[idx] = math.exp(-x * x) * math.sin(x)

    # free, total = cuda.current_context().get_memory_info()
    # print(f"VRAM libre: {free / 1e9:.2f} GB / {total / 1e9:.2f} GB")

    d_inp = cuda.to_device(
        rng.standard_normal(n).astype(np.float32)
    )  # Con n=1e9 aquí truena.
    d_out = cuda.device_array(n, dtype=np.float32)

    print()
    print(f"{'iter':>6}  {'ms':>10}")
    print("-" * 20)
    for i in range(1, 6):
        s = cuda.event(timing=True)
        e = cuda.event(timing=True)
        print(f"running iteration {i}")
        s.record()
        kernel_nuevo[blocks, tpb](d_out, d_inp, n)
        e.record()
        e.synchronize()
        print(f"{i:>6}  {cuda.event_elapsed_time(s, e):>10.3f}")

    # --- Variabilidad shot-by-shot ---
    samples = []
    for _ in range(20):
        s = cuda.event(timing=True)
        e = cuda.event(timing=True)
        s.record()
        black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
        e.record()
        e.synchronize()
        samples.append(cuda.event_elapsed_time(s, e))
    a = np.array(samples)

    print(
        f"{'n':>4}  {'media':>8}  {'mediana':>8}  {'min':>8}  {'max':>8}  {'std':>8}  {'cv%':>6}"
    )
    print("-" * 64)
    print(
        f"{len(a):>4}  {a.mean():>8.4f}  {np.median(a):>8.4f}  "
        f"{a.min():>8.4f}  {a.max():>8.4f}  {a.std():>8.4f}  {a.std() / a.mean() * 100:>5.1f}%"
    )


@app.local_entrypoint()
def main():
    medicion.remote()
