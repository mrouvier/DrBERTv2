from drbert.env_check import foreign_python_paths, torch_import_hint


def test_foreign_python_paths():
    paths = ["/w/.local/lib/python3.11/site-packages", "/w/envs/x/lib/python3.12/site-packages", "/w/DrBERTv2"]
    assert foreign_python_paths(paths, version="3.12") == ["/w/.local/lib/python3.11/site-packages"]


def test_nccl_hint_for_jean_zay_error():
    message = "ImportError: /w/envs/x/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so: undefined symbol: ncclCommResume"
    assert "module purge" in torch_import_hint(message)
    assert torch_import_hint("No module named 'torch'") is None
