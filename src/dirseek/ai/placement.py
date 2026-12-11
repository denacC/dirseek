import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager

IDLE_SECONDS = 3.0

_placements: "weakref.WeakSet[GpuPlacement]" = weakref.WeakSet()


def uses_gpu(device: str) -> bool:
    return device.startswith("cuda")


def release_all() -> None:
    for placement in list(_placements):
        placement.release()


def _free_cached_memory() -> None:
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


class GpuPlacement:
    def __init__(self, module, device: str, idle_seconds: float = IDLE_SECONDS) -> None:
        self.device = device
        self.idle_seconds = idle_seconds
        self._lock = threading.RLock()
        self._users = 0
        self._timer: threading.Timer | None = None
        self._on_device = False
        self._parameters = [(parameter, parameter.data) for parameter in module.parameters()]
        self._buffers = [
            (owner, name, buffer)
            for _, owner in module.named_modules()
            for name, buffer in owner._buffers.items()
            if buffer is not None
        ]
        _placements.add(self)

    @property
    def on_device(self) -> bool:
        return self._on_device

    @contextmanager
    def use(self, upload: bool = True) -> Iterator[None]:
        with self._lock:
            self._cancel_timer()
            if upload and not self._on_device:
                self._upload()
            self._users += 1
        try:
            yield
        finally:
            with self._lock:
                self._users -= 1
                if self._users == 0 and self._on_device:
                    self._schedule_release()

    def release(self) -> None:
        with self._lock:
            self._cancel_timer()
            if self._users or not self._on_device:
                return
            for parameter, host in self._parameters:
                parameter.data = host
            for owner, name, host in self._buffers:
                owner._buffers[name] = host
            self._on_device = False
        _free_cached_memory()

    def _upload(self) -> None:
        for parameter, host in self._parameters:
            parameter.data = host.to(self.device, non_blocking=True)
        for owner, name, host in self._buffers:
            owner._buffers[name] = host.to(self.device, non_blocking=True)
        self._on_device = True

    def _schedule_release(self) -> None:
        self._timer = threading.Timer(self.idle_seconds, self.release)
        self._timer.daemon = True
        self._timer.start()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
