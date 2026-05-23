"""
Kernel naive Black-Scholes call (1 thread por opción), N=1M.

"""

import modal

app = modal.App("s04-gs-01-kernel")
image = modal.Image.debian_slim().pip_install("numpy", "scipy", "numba-cuda[cu12]")


@app.function(image=image, gpu="A10G", timeout=300)
def kernel_basico():
    import math

    import numpy as np
    from numba import cuda, float32
    from scipy.stats import norm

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

    n = 1_000_000
    rng = np.random.default_rng(42)
    S = rng.uniform(50, 150, n).astype(np.float32)
    K = rng.uniform(50, 150, n).astype(np.float32)
    T = rng.uniform(0.05, 2.0, n).astype(np.float32)
    sigma = rng.uniform(0.1, 0.6, n).astype(np.float32)
    r = np.float32(0.03)

    d_S = cuda.to_device(S)
    d_K = cuda.to_device(K)
    d_T = cuda.to_device(T)
    d_sigma = cuda.to_device(sigma)
    d_call = cuda.device_array(n, dtype=np.float32)

    tpb = 256
    blocks = (n + tpb - 1) // tpb

    # Warmup
    black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_sigma, r, n)
    cuda.synchronize()

    repeats = 50
    start_evt = cuda.event(timing=True)
    stop_evt = cuda.event(timing=True)
    start_evt.record()

    for _ in range(repeats):
        black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_sigma, r, n)
    stop_evt.record()
    stop_evt.synchronize()

    ms = cuda.event_elapsed_time(start_evt, stop_evt) / repeats  # average

    # GB/s efectivo: 4 reads + 1 write = 5 floats por opción.
    # BW - Memoria
    n_data = 5
    n_reads = 4
    bw_eff_raw = (n_data * n * n_reads) / ms
    bw_eff = (bw_eff_raw * 1000) / 1e9

    print(f"{'N':<14}  {n:>14,}")
    print(f"{'blocks':<14}  {blocks:>14,}")
    print(f"{'ms':<14}  {ms:>14.4f}")
    print(f"{'GB/s eff':<14}  {bw_eff:>14.1f}")


@app.local_entrypoint()
def main():
    kernel_basico.remote()
