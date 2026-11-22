"""
CSV Training Logger for DSLAnet 1.2.
Logs exact per-epoch telemetry (including SAM in radians and rolling DD:HH:MM:SS ETA)
for remote experiment monitoring on GitHub.
"""

import csv
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np


def format_eta(seconds: Union[float, int]) -> str:
    """Format duration in seconds into DD:HH:MM:SS."""
    if seconds is None or np.isnan(seconds) or seconds <= 0:
        return "00:00:00:00"
    total_sec = int(round(seconds))
    days, rem = divmod(total_sec, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{days:02d}:{hours:02d}:{minutes:02d}:{secs:02d}"


class CSVLogger:
    """Records per-epoch training metrics to trainlog.csv every epoch."""

    COLUMNS: List[str] = [
        "Epoch",
        "Train_Loss",
        "Val_PSNR_dB",
        "Val_SSIM",
        "Val_SAM_rad",
        "Learning_Rate",
        "Epoch_Time_s",
        "Estimated_Time_Remaining",
    ]

    def __init__(
        self,
        log_path: Optional[str] = None,
        results_dir: Optional[str] = None,
        overwrite: bool = False,
    ):
        if log_path is not None:
            self.log_path = os.path.abspath(log_path)
        elif results_dir is not None:
            self.log_path = os.path.abspath(os.path.join(results_dir, "trainlog.csv"))
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.log_path = os.path.join(base_dir, "results", "trainlog.csv")

        parent_dir = os.path.dirname(self.log_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self.epoch_durations: List[float] = []
        self.history: Dict[str, List[Any]] = {
            "epoch": [],
            "train_loss": [],
            "val_psnr": [],
            "val_ssim": [],
            "val_sam": [],
            "lr": [],
            "epoch_time": [],
            "eta": [],
        }

        if overwrite or not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0:
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.COLUMNS)
        else:
            self._load_existing()

    def _load_existing(self) -> None:
        try:
            with open(self.log_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        dur = float(row.get("Epoch_Time_s", 0.0))
                        self.epoch_durations.append(dur)
                        self.history["epoch"].append(int(row.get("Epoch", 0)))
                        self.history["train_loss"].append(float(row.get("Train_Loss", 0.0)))
                        self.history["val_psnr"].append(float(row.get("Val_PSNR_dB", 0.0)))
                        self.history["val_ssim"].append(float(row.get("Val_SSIM", 0.0)))
                        self.history["val_sam"].append(float(row.get("Val_SAM_rad", 0.0)))
                        self.history["lr"].append(float(row.get("Learning_Rate", 0.0)))
                        self.history["epoch_time"].append(dur)
                        self.history["eta"].append(str(row.get("Estimated_Time_Remaining", "00:00:00:00")))
                    except (ValueError, TypeError):
                        continue
        except OSError:
            pass

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_psnr: float,
        val_ssim: float,
        val_sam_rad: float,
        lr: float,
        epoch_time: float,
        total_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        dur = float(epoch_time)
        self.epoch_durations.append(dur)

        recent = self.epoch_durations[-10:]
        avg_epoch_time = float(np.mean(recent)) if recent else dur
        if total_epochs is not None and total_epochs > epoch:
            eta_str = format_eta(avg_epoch_time * (total_epochs - epoch))
        else:
            eta_str = "00:00:00:00"

        row_dict = {
            "Epoch": int(epoch),
            "Train_Loss": f"{float(train_loss):.6f}",
            "Val_PSNR_dB": f"{float(val_psnr):.2f}",
            "Val_SSIM": f"{float(val_ssim):.4f}",
            "Val_SAM_rad": f"{float(val_sam_rad):.4f}",
            "Learning_Rate": f"{float(lr):.6f}",
            "Epoch_Time_s": f"{dur:.2f}",
            "Estimated_Time_Remaining": eta_str,
        }

        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row_dict[col] for col in self.COLUMNS])

        self.history["epoch"].append(int(epoch))
        self.history["train_loss"].append(float(train_loss))
        self.history["val_psnr"].append(float(val_psnr))
        self.history["val_ssim"].append(float(val_ssim))
        self.history["val_sam"].append(float(val_sam_rad))
        self.history["lr"].append(float(lr))
        self.history["epoch_time"].append(dur)
        self.history["eta"].append(eta_str)
        return row_dict

    def get_history(self) -> Dict[str, List[Any]]:
        return self.history

    def __len__(self) -> int:
        return len(self.history["epoch"])
