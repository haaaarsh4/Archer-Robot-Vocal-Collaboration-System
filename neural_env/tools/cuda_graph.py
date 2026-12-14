def run_cuda_graph(module, key, fn, *args):
    return fn(*args)

def cuda_graph_enabled(device) -> bool:
    return False
