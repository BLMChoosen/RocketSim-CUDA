import importlib.util
import os
import sys
import pytest


def _add_cuda_dll_dirs():
    if sys.platform != "win32":
        return
    _cuda_candidates = [
        os.environ.get("CUDA_PATH", ""),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2",
    ]
    for _c in _cuda_candidates:
        if not _c:
            continue
        for _sub in (os.path.join("bin", "x64"), "bin"):
            _dir = os.path.join(_c, _sub)
            if os.path.isdir(_dir):
                try:
                    os.add_dll_directory(_dir)
                except OSError:
                    pass


def _try_import_installed():
    try:
        import rocketsim_cuda
        return hasattr(rocketsim_cuda, "SimContext")
    except Exception:
        return False


def _try_import_from_build():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    build_dir = os.path.join(repo_root, "build")
    python_dir = os.path.join(repo_root, "python")
    if not os.path.isdir(build_dir):
        return False

    _add_cuda_dll_dirs()
    if sys.platform == "win32":
        try:
            os.add_dll_directory(build_dir)
        except OSError:
            pass

    ext_path = None
    for fname in os.listdir(build_dir):
        if fname.startswith("_rocketsim_cuda") and (fname.endswith(".pyd") or fname.endswith(".so")):
            ext_path = os.path.join(build_dir, fname)
            break

    if ext_path is None:
        return False

    spec = importlib.util.spec_from_file_location("rocketsim_cuda._rocketsim_cuda", ext_path)
    if spec is None or spec.loader is None:
        return False
    native_mod = importlib.util.module_from_spec(spec)
    sys.modules["rocketsim_cuda._rocketsim_cuda"] = native_mod
    spec.loader.exec_module(native_mod)

    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)

    src_dir = os.path.join(repo_root, "src", "bindings")
    if src_dir not in sys.path:
        sys.path.append(src_dir)

    return _try_import_installed()


_NATIVE_AVAILABLE = _try_import_installed() or _try_import_from_build()


@pytest.fixture(autouse=True)
def require_native_extension(request):
    """
    Enforce that rocketsim_cuda native extension (_rocketsim_cuda) is compiled and importable.
    Tests must fail and abort with an explicit error if the binary is missing.
    No test skipping permitted.
    """
    if not _NATIVE_AVAILABLE:
        raise RuntimeError(
            "rocketsim_cuda native extension (_rocketsim_cuda) is NOT installed or importable. "
            "Run 'pip install .' or build via cmake."
        )
