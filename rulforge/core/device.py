"""Resolve the device used by a RUL experiment."""
import torch


class DevicePolicy:
    @staticmethod
    def select_device(device=None):
        """Resolve an explicit device or auto-select CUDA for experiment scripts."""
        return torch.device(device if device is not None else
                            ("cuda" if torch.cuda.is_available() else "cpu"))


select_device = DevicePolicy.select_device
