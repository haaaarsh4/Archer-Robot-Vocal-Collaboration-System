import torch

infer_device = torch.device("cpu")
infer_dtype = torch.float32


def get_device_dtype_sm(device_index):
    return torch.device("cpu"), torch.float32, None, None
