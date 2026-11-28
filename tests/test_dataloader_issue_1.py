import importlib
import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest


def _has_real_runtime_deps():
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "torchvision", "cv2")
    )


def _install_stub_deps(monkeypatch):
    """Install minimal torch/torchvision/cv2 stubs when absent in the test venv."""
    for mod_name in list(sys.modules):
        if mod_name == "datasets" or mod_name.startswith("datasets."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch.utils")
    data_mod = types.ModuleType("torch.utils.data")
    data_utils_mod = types.ModuleType("torch.utils.data._utils")
    collate_mod = types.ModuleType("torch.utils.data._utils.collate")
    sampler_mod = types.ModuleType("torch.utils.data.sampler")
    dist_mod = types.ModuleType("torch.distributed")

    class Tensor:
        pass

    class Dataset:
        pass

    class Sampler:
        pass

    class BatchSampler(Sampler):
        pass

    class DataLoader:
        def __init__(
            self,
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=None,
            batch_sampler=None,
        ):
            self.dataset = dataset
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.num_workers = num_workers
            self.collate_fn = collate_fn or default_collate
            self.batch_sampler = batch_sampler

        def __len__(self):
            return (len(self.dataset) + self.batch_size - 1) // self.batch_size

        def __iter__(self):
            for start in range(0, len(self.dataset), self.batch_size):
                end = min(start + self.batch_size, len(self.dataset))
                batch = [self.dataset[i] for i in range(start, end)]
                yield self.collate_fn(batch)

    def default_collate(batch):
        shapes = [np.asarray(x).shape for x in batch]
        if len(set(shapes)) > 1:
            raise RuntimeError(
                "stack expects each tensor to be equal size, "
                f"but got {list(shapes[0])} at entry 0 "
                f"and {list(shapes[1])} at entry 1"
            )
        return np.stack([np.asarray(x) for x in batch], axis=0)

    torch_mod.Tensor = Tensor
    torch_mod.utils = utils_mod
    utils_mod.data = data_mod
    data_mod.Dataset = Dataset
    data_mod.DataLoader = DataLoader
    data_mod.get_worker_info = lambda: None
    data_mod._utils = data_utils_mod
    data_mod.sampler = sampler_mod
    data_utils_mod.collate = collate_mod
    collate_mod.default_collate = default_collate
    sampler_mod.Sampler = Sampler
    sampler_mod.BatchSampler = BatchSampler
    torch_mod.distributed = dist_mod

    torchvision_mod = types.ModuleType("torchvision")
    transforms_mod = types.ModuleType("torchvision.transforms")
    functional_mod = types.ModuleType("torchvision.transforms.functional")
    torchvision_mod.transforms = transforms_mod
    transforms_mod.functional = functional_mod

    cv2_mod = types.ModuleType("cv2")

    stubs = {
        "torch": torch_mod,
        "torch.utils": utils_mod,
        "torch.utils.data": data_mod,
        "torch.utils.data._utils": data_utils_mod,
        "torch.utils.data._utils.collate": collate_mod,
        "torch.utils.data.sampler": sampler_mod,
        "torch.distributed": dist_mod,
        "torchvision": torchvision_mod,
        "torchvision.transforms": transforms_mod,
        "torchvision.transforms.functional": functional_mod,
        "cv2": cv2_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _import_datasets(monkeypatch):
    if not _has_real_runtime_deps():
        _install_stub_deps(monkeypatch)
    return importlib.import_module("datasets")


def _make_cfg(style="PIE", model_type="rnn", test_batch_size=128, train_batch_size=32):
    return SimpleNamespace(
        STYLE=style,
        MODEL=SimpleNamespace(TYPE=model_type),
        TEST=SimpleNamespace(BATCH_SIZE=test_batch_size),
        SOLVER=SimpleNamespace(BATCH_SIZE=train_batch_size, MAX_ITERS=100),
        DATALOADER=SimpleNamespace(
            NUM_WORKERS=0, ITERATION_BASED=False, WEIGHTED="none"
        ),
        DATASET=SimpleNamespace(NAME="PIE"),
    )


class _VariableLengthTestDataset:
    def __init__(self, lengths):
        self.lengths = lengths

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        length = self.lengths[index]
        return {
            "obs_bboxes": np.zeros((length, 4), dtype=np.float32),
            "pids": f"ped_{index}",
        }


def test_pie_rnn_test_dataloader_handles_variable_length_tracks(monkeypatch):
    datasets = _import_datasets(monkeypatch)
    fake_dataset = _VariableLengthTestDataset([76, 91])
    monkeypatch.setattr(datasets, "make_dataset", lambda cfg, split: fake_dataset)

    cfg = _make_cfg(style="PIE", model_type="rnn", test_batch_size=128)
    dataloader = datasets.make_dataloader(cfg, split="test")

    batches = list(dataloader)
    assert len(batches) == 2
    assert tuple(batches[0]["obs_bboxes"].shape) == (1, 76, 4)
    assert tuple(batches[1]["obs_bboxes"].shape) == (1, 91, 4)


@pytest.mark.parametrize(
    ("style", "model_type", "split", "expected_batch_size"),
    [
        ("SF-GRU", "rnn", "test", 128),
        ("PIE", "conv3d", "test", 128),
        ("PIE", "rnn", "val", 32),
    ],
)
def test_non_pie_rnn_test_dataloaders_preserve_batch_size(
    monkeypatch, style, model_type, split, expected_batch_size
):
    datasets = _import_datasets(monkeypatch)
    fake_dataset = _VariableLengthTestDataset([30, 30])
    monkeypatch.setattr(datasets, "make_dataset", lambda cfg, s: fake_dataset)

    cfg = _make_cfg(
        style=style, model_type=model_type, test_batch_size=128, train_batch_size=32
    )
    dataloader = datasets.make_dataloader(cfg, split=split)

    assert dataloader.batch_size == expected_batch_size


def test_readme_pie_style_commands_use_test_batch_size_1():
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    lines = readme_path.read_text(encoding="utf-8").splitlines()

    pie_commands = []
    in_block = False
    current_block = []
    for line in lines:
        if line.strip().startswith("```"):
            if in_block:
                block_text = "\n".join(current_block)
                if "STYLE PIE" in block_text:
                    pie_commands.append(block_text)
                current_block = []
                in_block = False
            else:
                in_block = True
        elif in_block:
            current_block.append(line)

    assert len(pie_commands) == 2
    for block in pie_commands:
        assert "TEST.BATCH_SIZE 1" in block
        assert "TEST.BATCH_SIZE 128" not in block
