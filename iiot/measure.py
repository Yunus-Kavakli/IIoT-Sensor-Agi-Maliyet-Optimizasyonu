"""Deney ölçüm yardımcıları: çalışma süresi ve tepe bellek kullanımı.

Süre  : time.perf_counter ile `repeat` kez ölçülür, MEDYAN alınır
        (arka plan işlemlerinden kaynaklı sapmalara karşı dayanıklı).
        Ölçüm sırasında çöp toplayıcı (gc) kapatılır.
Bellek: tracemalloc, algoritmanın çalışırken AYIRDIĞI ek belleğin tepe
        değerini verir (girdi hariç). tracemalloc çalışmayı yavaşlattığı
        için bellek ayrı bir çalıştırmada ölçülür.
"""
from __future__ import annotations

import gc
import os
import platform
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable


def time_ms(fn: Callable, *args, repeat: int = 3, **kwargs) -> tuple[Any, float]:
    times = []
    result = None
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(max(1, repeat)):
            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    return result, statistics.median(times)


def peak_kb(fn: Callable, *args, **kwargs) -> float:
    gc.collect()
    tracemalloc.start()
    try:
        fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def measure(fn: Callable, *args, repeat: int = 3, memory: bool = True, **kwargs):
    """(sonuç, medyan_ms, tepe_kb) döndürür."""
    result, ms = time_ms(fn, *args, repeat=repeat, **kwargs)
    kb = peak_kb(fn, *args, **kwargs) if memory else float("nan")
    return result, ms, kb


def environment_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "uygulama": platform.python_implementation(),
        "isletim_sistemi": f"{platform.system()} {platform.release()}",
        "islemci": platform.processor() or platform.machine(),
        "cekirdek_sayisi": os.cpu_count(),
    }
    try:  # Linux'ta işlemci modelini oku
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    info["islemci"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info
