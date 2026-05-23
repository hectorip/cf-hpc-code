"""
Specs y techos de la GPU activa: DRAM teórico, FP32, FP64 ratio, ocupancia.
Mide también el techo DRAM sostenido con un copy kernel.
"""

import modal

app = modal.App("s04-gs-04-techo")
image = modal.Image.debian_slim().pip_install("numpy", "numba-cuda[cu12]")


# FP32 cores por SM según compute capability.
CORES_POR_SM = {
    (6, 0): 64,
    (6, 1): 128,
    (6, 2): 128,  # Pascal
    (7, 0): 64,
    (7, 2): 64,
    (7, 5): 64,  # Volta, Turing
    (8, 0): 64,  # Ampere data center (A100)
    (8, 6): 128,
    (8, 7): 128,
    (8, 9): 128,  # Ampere consumer / Ada
    (9, 0): 128,  # Hopper
    (10, 0): 128,  # Blackwell (placeholder)
}

# Ratio FP32:FP64 por compute capability (1 / ratio = tput FP64 relativo a FP32).
RATIO_FP64 = {
    (7, 0): 2,
    (7, 2): 32,
    (7, 5): 32,
    (8, 0): 2,
    (8, 6): 64,
    (8, 7): 64,
    (8, 9): 64,
    (9, 0): 2,
}


@app.function(image=image, gpu="A10G", timeout=300)
def techo():
    import numpy as np
    from numba import cuda

    device = cuda.get_current_device()

    # --- Identidad ---
    name = device.name.decode() if isinstance(device.name, bytes) else device.name
    cc = device.compute_capability
    cc_key = (cc[0], cc[1])

    # --- Specs ---
    sm_count = device.MULTIPROCESSOR_COUNT
    threads_per_sm = device.MAX_THREADS_PER_MULTI_PROCESSOR
    core_clock_khz = device.CLOCK_RATE
    mem_clock_khz = device.MEMORY_CLOCK_RATE
    bus_bits = device.GLOBAL_MEMORY_BUS_WIDTH
    l2_bytes = device.L2_CACHE_SIZE
    warp_size = device.WARP_SIZE
    max_tpb = device.MAX_THREADS_PER_BLOCK
    max_shared = device.MAX_SHARED_MEMORY_PER_BLOCK
    max_regs = device.MAX_REGISTERS_PER_BLOCK

    free_bytes, total_bytes = cuda.current_context().get_memory_info()

    # --- Techos derivados ---
    bw_teorico = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8) / 1e9

    cores_per_sm = CORES_POR_SM.get(cc_key, 128)
    fp32_tflops = sm_count * cores_per_sm * (core_clock_khz * 1e3) * 2 / 1e12

    ratio_fp64 = RATIO_FP64.get(cc_key)
    fp64_tflops = fp32_tflops / ratio_fp64 if ratio_fp64 else None

    threads_total = sm_count * threads_per_sm
    blocks_para_llenar_256 = threads_total // 256

    # --- Imprimir specs ---
    print("=" * 56)
    print(f"  GPU            {name}")
    print(f"  Compute cap    {cc[0]}.{cc[1]}")
    print(f"  SMs            {sm_count}")
    print(f"  threads/SM     {threads_per_sm}")
    print(f"  warp size      {warp_size}")
    print(f"  max tpb        {max_tpb}")
    print(f"  clock SM       {core_clock_khz / 1e6:.3f} GHz")
    print(f"  DRAM bus       {bus_bits} bits @ {mem_clock_khz / 1e6:.2f} GHz")
    print(f"  L2 cache       {l2_bytes / 1024 / 1024:.1f} MB")
    print(f"  shared/block   {max_shared / 1024:.0f} KB")
    print(f"  regs/block     {max_regs:,}")
    print(
        f"  VRAM           {(total_bytes - free_bytes) / 1e9:.1f} / {total_bytes / 1e9:.1f} GB"
    )
    print()
    print(f"  DRAM teórico         {bw_teorico:>8.1f} GB/s")
    print(
        f"  FP32 teórico         {fp32_tflops:>8.1f} TFLOPS"
        f"   ({sm_count} SMs × {cores_per_sm} cores × {core_clock_khz / 1e6:.2f} GHz × 2)"
    )
    if fp64_tflops is not None:
        print(
            f"  FP64 teórico         {fp64_tflops:>8.2f} TFLOPS"
            f"   (ratio FP32:FP64 = {ratio_fp64}:1)"
        )
    else:
        print(f"  FP64 teórico         (CC {cc[0]}.{cc[1]} no en tabla)")
    print(f"  Llenar con tpb=256   {blocks_para_llenar_256:>8} blocks")
    print()

    # --- Medir techo DRAM sostenido con copy kernel ---
    from numba import cuda as cuda2  # alias por claridad

    @cuda2.jit
    def copy_kernel(out, inp, n):
        idx = cuda2.grid(1)
        stride = cuda2.gridsize(1)
        while idx < n:
            out[idx] = inp[idx]
            idx += stride

    # Usa el grid recomendado para esta GPU
    tpb = 256
    blocks = blocks_para_llenar_256

    print(f"  Midiendo DRAM sostenido (copy kernel, grid = {blocks}×{tpb}):")
    print(f"  {'tamaño':>14}  {'MB':>8}  {'ms':>8}  {'GB/s':>10}  {'% teórico':>10}")
    print("  " + "-" * 58)

    rng = np.random.default_rng(42)
    for n in [10_000_000, 50_000_000, 100_000_000, 250_000_000]:
        bytes_total = n * 4  # float32
        if bytes_total * 2 > total_bytes * 0.5:  # no comer toda la VRAM
            continue

        h_in = rng.standard_normal(n).astype(np.float32)
        d_in = cuda.to_device(h_in)
        d_out = cuda.device_array(n, dtype=np.float32)

        # Warmup
        copy_kernel[blocks, tpb](d_out, d_in, n)
        cuda.synchronize()

        # Medir
        repeats = 20
        start_evt = cuda.event(timing=True)
        stop_evt = cuda.event(timing=True)
        start_evt.record()
        for _ in range(repeats):
            copy_kernel[blocks, tpb](d_out, d_in, n)
        stop_evt.record()
        stop_evt.synchronize()
        ms = cuda.event_elapsed_time(start_evt, stop_evt) / repeats

        bw = (2 * n * 4) / (ms / 1000) / 1e9  # 1 read + 1 write
        pct = 100 * bw / bw_teorico

        print(
            f"  {n:>14,}  {bytes_total / 1e6:>8.1f}  {ms:>8.3f}  "
            f"{bw:>10.1f}  {pct:>9.1f}%"
        )

        del d_in, d_out, h_in

    print()
    print("  → El copy kernel da el techo DRAM sostenido.")
    print(f"  → Tu kernel en N=1M debería compararse contra este número,")
    print(f"    no contra los {bw_teorico:.0f} GB/s teóricos.")


@app.local_entrypoint()
def main():
    techo.remote()
