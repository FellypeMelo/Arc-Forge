import pickle

load = pickle.load


class Empty:
    pass


# Allow-list of (module, name) globals that legitimate checkpoint pickles
# (state dicts produced by torch.save / pytorch_lightning) are expected to
# reference. Anything not on this list is refused instead of being handed to
# the real, unrestricted pickle.Unpickler.find_class -- that unrestricted
# fallback previously allowed a crafted .ckpt/.pt to reference e.g.
# os.system / builtins.eval / subprocess.Popen and execute arbitrary code via
# a GLOBAL + REDUCE opcode pair at load time.
_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch", "FloatStorage"),
    ("torch", "HalfStorage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "ByteStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "float32"),
    ("torch", "float16"),
    ("torch", "float64"),
    ("torch", "bfloat16"),
    ("torch.nn.modules.container", "ParameterDict"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("_codecs", "encode"),
    ("__builtin__", "set"),
}


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pytorch_lightning"):
            return Empty
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"checkpoint_pickle: refusing to unpickle disallowed global "
            f"'{module}.{name}' (not on the checkpoint-loading allow-list)"
        )
