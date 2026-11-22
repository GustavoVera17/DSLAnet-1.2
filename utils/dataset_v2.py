import glob
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.physics_v2 import get_cave_crf, get_standard_mask

CAVE_ROOT = r"C:\CODE2026\CASSIproy2026\CASSIproy2026\CAVE_Raw"
VAL_SCENES = ["feathers_ms", "flowers_ms", "oil_painting_ms", "superballs_ms"]


def load_cave_cube_safe(folder_path: str) -> np.ndarray:
    """Load 31 CAVE spectral PNG bands into a [31, H, W] float32 cube in [0, 1].

    Detects uint16 vs uint8 from the raw image dtype prior to float32 casting.
    """
    search_pattern = os.path.join(folder_path, "**", "*.png")
    all_pngs = sorted(glob.glob(search_pattern, recursive=True))

    band_files = []
    for f in all_pngs:
        name_no_ext = os.path.splitext(os.path.basename(f))[0]
        if name_no_ext[-2:].isdigit():
            band_files.append(f)

    band_files = sorted(band_files)[:31]
    if len(band_files) != 31:
        raise ValueError(f"Expected 31 spectral PNGs in {folder_path}, found {len(band_files)}")

    bands = []
    for file_path in band_files:
        with Image.open(file_path) as img:
            raw = np.array(img)
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        if raw.dtype == np.uint16:
            scale = 65535.0
        elif raw.dtype == np.uint8:
            scale = 255.0
        else:
            scale = 65535.0 if float(raw.max()) > 255.0 else 255.0
        bands.append(raw.astype(np.float32) / scale)

    cube = np.stack(bands, axis=0)
    return np.clip(cube, 0.0, 1.0).astype(np.float32)


class CASSIDualDatasetV2(Dataset):
    """Leakage-free CAVE dataset with dynamic augmentations for train and full quadrants for val/test."""

    def __init__(
        self,
        root_dir: str = CAVE_ROOT,
        split_mode: str = "train_16",
        patch_size: int = 256,
        num_patches_per_img: int = 5,
        eval_mode: str = "quadrants",
        augment: bool = True,
        return_measurements: bool = False,
        mask_seed: int = 42,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split_mode = split_mode
        self.patch_size = patch_size
        self.num_patches_per_img = num_patches_per_img
        self.eval_mode = eval_mode
        self.return_measurements = return_measurements

        if split_mode in ("train_16", "val_4", "train_20"):
            split_dir = os.path.join(root_dir, "fortrain")
        elif split_mode in ("test_12", "test_11"):
            split_dir = os.path.join(root_dir, "fortest")
        else:
            raise ValueError(f"Unsupported split_mode: {split_mode}")

        all_folders = sorted(
            [f.path for f in os.scandir(split_dir) if f.is_dir()],
            key=lambda p: os.path.basename(p),
        )

        val_set = set(VAL_SCENES)
        if split_mode == "train_16":
            self.image_folders = [p for p in all_folders if os.path.basename(p) not in val_set]
            self.is_train = True
        elif split_mode == "train_20":
            self.image_folders = all_folders
            self.is_train = True
        elif split_mode == "val_4":
            self.image_folders = [p for p in all_folders if os.path.basename(p) in val_set]
            self.is_train = False
        elif split_mode == "test_12":
            self.image_folders = all_folders
            self.is_train = False
        elif split_mode == "test_11":
            self.image_folders = [p for p in all_folders if os.path.basename(p) != "watercolors_ms"]
            self.is_train = False

        self.augment = augment and self.is_train
        self.scene_names = [os.path.basename(p) for p in self.image_folders]
        self.mask_tensor = get_standard_mask(patch_size=patch_size, seed=mask_seed)
        self.mask_np = self.mask_tensor.squeeze(0).squeeze(0).numpy()
        self.crf_np = get_cave_crf()

        self.cubes_cache = [load_cave_cube_safe(p) for p in self.image_folders]

        if not self.is_train:
            self.eval_patches = []
            for img_idx, (name, cube) in enumerate(zip(self.scene_names, self.cubes_cache)):
                _, h, w = cube.shape
                max_h = h - self.patch_size
                max_w = w - self.patch_size
                if self.eval_mode == "quadrants":
                    coords = [(0, 0), (0, max_w), (max_h, 0), (max_h, max_w)]
                    for q_idx, (sh, sw) in enumerate(coords):
                        self.eval_patches.append((img_idx, sh, sw, f"{name}_q{q_idx}"))
                elif self.eval_mode == "v1_patch":
                    rng = np.random.RandomState(img_idx)
                    sh = int(rng.randint(0, max_h))
                    sw = int(rng.randint(0, max_w))
                    self.eval_patches.append((img_idx, sh, sw, name))
                else:
                    raise ValueError(f"Unsupported eval_mode: {self.eval_mode}")

    def __len__(self) -> int:
        if self.is_train:
            return len(self.cubes_cache) * self.num_patches_per_img
        return len(self.eval_patches)

    def _simulate_measurements(self, cube_chw: np.ndarray):
        c, h, w = cube_chw.shape
        masked = cube_chw * self.mask_np[np.newaxis, :, :]
        cassi_meas = np.zeros((1, h, w + c - 1), dtype=np.float32)
        for i in range(c):
            cassi_meas[0, :, i : i + w] += masked[i]
        hsi_flat = cube_chw.reshape(c, h * w)
        rgb_flat = np.dot(self.crf_np, hsi_flat)
        rgb_meas = rgb_flat.reshape(3, h, w).astype(np.float32)
        return torch.from_numpy(cassi_meas), torch.from_numpy(rgb_meas)

    def __getitem__(self, idx: int):
        if self.is_train:
            img_idx = idx // self.num_patches_per_img
            full_cube = self.cubes_cache[img_idx]
            _, h, w = full_cube.shape
            max_h = h - self.patch_size
            max_w = w - self.patch_size
            sh = int(np.random.randint(0, max_h + 1))
            sw = int(np.random.randint(0, max_w + 1))
            patch = full_cube[:, sh : sh + self.patch_size, sw : sw + self.patch_size]

            if self.augment:
                if np.random.rand() < 0.5:
                    patch = patch[:, :, ::-1]
                if np.random.rand() < 0.5:
                    patch = patch[:, ::-1, :]
                k = int(np.random.randint(0, 4))
                if k > 0:
                    patch = np.rot90(patch, k, axes=(1, 2))
            patch = np.ascontiguousarray(patch, dtype=np.float32)
            label = self.scene_names[img_idx]
        else:
            img_idx, sh, sw, label = self.eval_patches[idx]
            full_cube = self.cubes_cache[img_idx]
            patch = np.ascontiguousarray(
                full_cube[:, sh : sh + self.patch_size, sw : sw + self.patch_size],
                dtype=np.float32,
            )

        tensor_cube = torch.from_numpy(patch)
        if not self.return_measurements:
            return tensor_cube, label

        tensor_cassi, tensor_rgb = self._simulate_measurements(patch)
        return tensor_cassi, tensor_rgb, tensor_cube, label

    def get_mask(self) -> torch.Tensor:
        return self.mask_tensor
