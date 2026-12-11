import time

import torch

from dirseek.ai.placement import GpuPlacement, release_all, uses_gpu


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)
        self.register_buffer("scale", torch.ones(2))


def host_tensors(module):
    return [parameter.data_ptr() for parameter in module.parameters()], module.scale


def test_uses_gpu():
    assert uses_gpu("cuda")
    assert uses_gpu("cuda:1")
    assert not uses_gpu("cpu")


def test_model_returns_to_host_memory_after_release():
    module = Tiny()
    parameters, scale = host_tensors(module)
    placement = GpuPlacement(module, "cpu", idle_seconds=60)

    with placement.use():
        assert placement.on_device

    assert placement.on_device
    placement.release()

    assert not placement.on_device
    assert [parameter.data_ptr() for parameter in module.parameters()] == parameters
    assert module.scale is scale


def test_model_in_use_is_not_released():
    module = Tiny()
    placement = GpuPlacement(module, "cpu", idle_seconds=60)

    with placement.use():
        placement.release()
        release_all()
        assert placement.on_device

    release_all()
    assert not placement.on_device


def test_idle_model_is_released_automatically():
    placement = GpuPlacement(Tiny(), "cpu", idle_seconds=0.01)

    with placement.use():
        pass

    deadline = time.monotonic() + 2
    while placement.on_device and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not placement.on_device


def test_new_use_cancels_pending_release():
    placement = GpuPlacement(Tiny(), "cpu", idle_seconds=0.05)

    with placement.use():
        pass
    with placement.use():
        time.sleep(0.1)
        assert placement.on_device


def test_use_without_upload_keeps_host_copy():
    placement = GpuPlacement(Tiny(), "cpu", idle_seconds=60)

    with placement.use(upload=False):
        assert not placement.on_device
