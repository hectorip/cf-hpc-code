"""
Mismo kernel del demo 01 ejecutado en seis tamaños distintos de N.
Imprime una tabla con blocks, ms y GB/s efectivo.
"""

import modal

app = modal.App("s04-gs-02-sweep-n")
image = modal.Image.debian_slim().pip_install("numpy", "numba-cuda[cu12]")


@app.function(image=image, gpu="A10G", timeout=900, memory=49152)
def sweep_n():
    import math

    import numpy as np
    from numba import cuda, float32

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

    tpb = 256
    r = np.float32(0.03)
    rng = np.random.default_rng(42)
    sizes = [10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]

    # Warmup global (compila el kernel)
    nw = 100_000
    Sw = cuda.to_device(rng.uniform(50, 150, nw).astype(np.float32))
    Kw = cuda.to_device(rng.uniform(50, 150, nw).astype(np.float32))
    Tw = cuda.to_device(rng.uniform(0.05, 2, nw).astype(np.float32))
    Vw = cuda.to_device(rng.uniform(0.1, 0.6, nw).astype(np.float32))
    callw = cuda.device_array(nw, dtype=np.float32)
    black_scholes[(nw + tpb - 1) // tpb, tpb](callw, Sw, Kw, Tw, Vw, r, nw)
    cuda.synchronize()

    print(f"{'N':>14}  {'blocks':>10}  {'ms':>10}  {'GB/s eff':>10}")
    print("-" * 50)

    for n in sizes:
        S = rng.uniform(50, 150, n).astype(np.float32)
        K = rng.uniform(50, 150, n).astype(np.float32)
        T = rng.uniform(0.05, 2, n).astype(np.float32)
        V = rng.uniform(0.1, 0.6, n).astype(np.float32)
        d_S = cuda.to_device(S)
        d_K = cuda.to_device(K)
        d_T = cuda.to_device(T)
        d_V = cuda.to_device(V)
        d_call = cuda.device_array(n, dtype=np.float32)

        blocks = (n + tpb - 1) // tpb
        repeats = (
            200
            if n <= 100_000
            else 50
            if n <= 10_000_000
            else 10
            if n <= 100_000_000
            else 3
        )

        # Warmup por N (descarta primera muestra)
        black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
        cuda.synchronize()

        s_evt = cuda.event(timing=True)
        e_evt = cuda.event(timing=True)
        s_evt.record()
        for _ in range(repeats):
            black_scholes[blocks, tpb](d_call, d_S, d_K, d_T, d_V, r, n)
        e_evt.record()
        e_evt.synchronize()
        ms = cuda.event_elapsed_time(s_evt, e_evt) / repeats
        bw_eff = (5 * n * 4) / (ms / 1000) / 1e9

        print(f"{n:>14,}  {blocks:>10,}  {ms:>10.3f}  {bw_eff:>10.1f}")

        del d_S, d_K, d_T, d_V, d_call, S, K, T, V


@app.local_entrypoint()
def main():
    sweep_n.remote()
