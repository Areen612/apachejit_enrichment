"""Sample process, system and allocator counters independently, in bytes."""

from threading import Event, Thread

import psutil
import torch


def snapshot(device):
    values = {"rss": None, "available": None, "mps_current": None, "mps_driver": None,
              "mps_recommended": None}
    readers = {
        "rss": lambda: psutil.Process().memory_info().rss,
        "available": lambda: psutil.virtual_memory().available,
    }
    if device == "mps":
        readers.update(mps_current=lambda: torch.mps.current_allocated_memory(),
                       mps_driver=lambda: torch.mps.driver_allocated_memory(),
                       mps_recommended=lambda: torch.mps.recommended_max_memory())
    for name, read in readers.items():
        try:
            values[name] = read()
        except (AttributeError, OSError, psutil.Error, RuntimeError, NotImplementedError):
            pass
    return values


class MemoryMonitor:
    """Include boundary readings and periodic samples, even on failed operations."""

    def __init__(self, device, interval):
        self.device = device
        self.interval = interval
        self.samples = []
        self.stop = Event()
        self.thread = Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stop.wait(self.interval):
            self.samples.append(snapshot(self.device))

    def __enter__(self):
        self.samples.append(snapshot(self.device))
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.samples.append(snapshot(self.device))

    def results(self):
        result = {"samples": len(self.samples), "interval_seconds": self.interval}
        for key, before in self.samples[0].items():
            after = self.samples[-1][key]
            readings = [sample[key] for sample in self.samples if sample[key] is not None]
            result[f"{key}_before_bytes"] = before
            result[f"{key}_after_bytes"] = after
            result[f"{key}_delta_bytes"] = after - before if before is not None and after is not None else None
            extreme = min if key == "available" else max
            prefix = "min" if key == "available" else "peak"
            result[f"sampled_{prefix}_{key}_bytes"] = extreme(readings, default=None)
        return result
