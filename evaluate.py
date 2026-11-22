import argparse
import csv
import json
import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from models.dslanet_universal import DSLAnet_Universal
except ImportError:
    DSLAnet_Universal = None
from models.dslanet_v2 import DSLAnetV1Fast, DSLAnetV2
from utils.dataset_v2 import CAVE_ROOT, CASSIDualDatasetV2
from utils.metrics_v2 import WAVELENGTHS_NM, compute_cube_metrics, measure_model_profile
from utils.physics_v2 import CASSiPhysicsV2


CSV_HEADER = [
    "exp_name",
    "split",
    "eval_mode",
    "params",
    "size_mb",
    "ms",
    "fps",
    "psnr",
    "psnr_clamped",
    "ssim",
    "sam",
    "psnr_400",
    "psnr_450",
    "psnr_550",
    "psnr_650",
    "psnr_680",
    "psnr_690",
    "psnr_700",
    "min_pred",
    "max_pred",
]


def build_model_from_args(args, device: torch.device):
    cfg = {}
    if args.config_json and os.path.exists(args.config_json):
        with open(args.config_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    model_type = args.model_type or cfg.get("arch", "v2")
    blocks = args.blocks if args.blocks is not None else cfg.get("blocks", 12)
    use_spatcab = args.use_spatcab if args.use_spatcab is not None else cfg.get("use_spatcab", False)
    use_speccab = args.use_speccab if args.use_speccab is not None else cfg.get("use_speccab", True)
    use_ste_clamp = args.use_ste_clamp if args.use_ste_clamp is not None else cfg.get("use_ste_clamp", True)
    use_mask_init = args.use_mask_init if args.use_mask_init is not None else cfg.get("use_mask_init", True)
    use_physics_feedback = (
        args.use_physics_feedback if args.use_physics_feedback is not None else cfg.get("use_physics_feedback", True)
    )
    use_prism_dilation = (
        args.use_prism_dilation if args.use_prism_dilation is not None else cfg.get("use_prism_dilation", True)
    )
    use_bn = args.use_bn if args.use_bn is not None else cfg.get("use_bn", False)
    use_cab_residual = (
        args.use_cab_residual if args.use_cab_residual is not None else cfg.get("use_cab_residual", False)
    )
    stage_mode = args.stage_mode if args.stage_mode is not None else cfg.get("stage_mode", "legacy")
    unfold_stride = cfg.get("unfold_stride", 1)

    if model_type == "v1":
        if DSLAnet_Universal is None:
            raise ImportError("models.dslanet_universal is not included in DSLAnet-1.2.")
        model = DSLAnet_Universal(
            num_blocks=blocks,
            use_spatcab=use_spatcab,
            use_speccab=use_speccab,
        )
    elif model_type == "v1_fast":
        model = DSLAnetV1Fast(
            num_blocks=blocks,
            use_spatcab=use_spatcab,
            use_speccab=use_speccab,
            use_ste_clamp=use_ste_clamp,
            use_checkpoint=False,
        )
    elif model_type == "v2":
        model = DSLAnetV2(
            num_blocks=blocks,
            use_spatcab=use_spatcab,
            use_speccab=use_speccab,
            use_mask_init=use_mask_init,
            use_physics_feedback=use_physics_feedback,
            use_prism_dilation=use_prism_dilation,
            use_bn=use_bn,
            use_ste_clamp=use_ste_clamp,
            use_checkpoint=False,
            unfold_stride=unfold_stride,
            use_cab_residual=use_cab_residual,
            stage_mode=stage_mode,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model, model_type


def evaluate_model(
    model,
    model_type: str,
    dataset: CASSIDualDatasetV2,
    physics: CASSiPhysicsV2,
    device: torch.device,
) -> dict:
    is_v1 = model_type == "v1"
    profile = measure_model_profile(model, physics, device, is_v1_universal=is_v1)

    patch_records = []
    band_matrix = []
    model.eval()

    with torch.no_grad():
        for idx in range(len(dataset)):
            gt_cube, label = dataset[idx]
            gt_b = gt_cube.unsqueeze(0).to(device=device, dtype=torch.float32)
            cassi_b = physics.shift_forward(gt_b)
            rgb_b = physics.project_rgb(gt_b)

            if is_v1:
                pred = model(physics.shift_back(cassi_b), rgb_b)
            else:
                pred = model(cassi_b, rgb_b, physics)

            m = compute_cube_metrics(pred, gt_b)
            m["label"] = label
            patch_records.append(m)
            band_matrix.append(m["band_psnr"])

    band_mean = np.mean(band_matrix, axis=0).tolist()
    psnr_mean = float(np.mean([r["psnr"] for r in patch_records]))
    psnr_clamped_mean = float(np.mean([r["psnr_clamped"] for r in patch_records]))
    ssim_mean = float(np.mean([r["ssim"] for r in patch_records]))
    sam_mean = float(np.mean([r["sam"] for r in patch_records]))
    min_pred = float(np.min([r["min_val"] for r in patch_records]))
    max_pred = float(np.max([r["max_val"] for r in patch_records]))

    scene_groups = {}
    for r in patch_records:
        scene_name = r["label"].rsplit("_q", 1)[0] if "_q" in r["label"] else r["label"]
        scene_groups.setdefault(scene_name, []).append(r)

    per_scene = {}
    for s_name, items in scene_groups.items():
        per_scene[s_name] = {
            "psnr": float(np.mean([x["psnr"] for x in items])),
            "psnr_clamped": float(np.mean([x["psnr_clamped"] for x in items])),
            "ssim": float(np.mean([x["ssim"] for x in items])),
            "sam": float(np.mean([x["sam"] for x in items])),
            "psnr_400": float(np.mean([x["band_psnr"][0] for x in items])),
            "psnr_550": float(np.mean([x["band_psnr"][15] for x in items])),
            "psnr_700": float(np.mean([x["band_psnr"][30] for x in items])),
            "min_val": float(np.min([x["min_val"] for x in items])),
            "max_val": float(np.max([x["max_val"] for x in items])),
        }

    return {
        "profile": profile,
        "summary": {
            "psnr": psnr_mean,
            "psnr_clamped": psnr_clamped_mean,
            "ssim": ssim_mean,
            "sam": sam_mean,
            "psnr_400": float(band_mean[0]),
            "psnr_450": float(band_mean[5]),
            "psnr_550": float(band_mean[15]),
            "psnr_650": float(band_mean[25]),
            "psnr_680": float(band_mean[28]),
            "psnr_690": float(band_mean[29]),
            "psnr_700": float(band_mean[30]),
            "min_pred": min_pred,
            "max_pred": max_pred,
        },
        "wavelengths_nm": WAVELENGTHS_NM,
        "band_psnr": band_mean,
        "per_scene": per_scene,
        "per_patch": patch_records,
    }


def append_csv_row(csv_path: str, row_dict: dict):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def parse_bool_arg(val: str):
    if val is None:
        return None
    low = val.lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {val}")


def main():
    parser = argparse.ArgumentParser(description="Clean FP32 benchmark evaluator for DSLAnet 1.2 (v2.0 architecture)")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model_type", type=str, default=None, choices=["v1", "v1_fast", "v2"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config_json", type=str, default=None)
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--use_spatcab", type=parse_bool_arg, default=None)
    parser.add_argument("--use_speccab", type=parse_bool_arg, default=None)
    parser.add_argument("--use_ste_clamp", type=parse_bool_arg, default=None)
    parser.add_argument("--use_mask_init", type=parse_bool_arg, default=None)
    parser.add_argument("--use_physics_feedback", type=parse_bool_arg, default=None)
    parser.add_argument("--use_prism_dilation", type=parse_bool_arg, default=None)
    parser.add_argument("--use_bn", type=parse_bool_arg, default=None)
    parser.add_argument("--use_cab_residual", type=parse_bool_arg, default=None)
    parser.add_argument("--stage_mode", type=str, default=None, choices=["per_4", "legacy"])
    parser.add_argument("--split", type=str, default="val_4", choices=["val_4", "test_12", "test_11"])
    parser.add_argument("--eval_mode", type=str, default="quadrants", choices=["quadrants", "v1_patch"])
    parser.add_argument(
        "--out_csv",
        type=str,
        default=os.path.join(REPO_ROOT, "results", "benchmarks", "eval_results.csv"),
    )
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CASSIDualDatasetV2(
        root_dir=CAVE_ROOT,
        split_mode=args.split,
        patch_size=256,
        eval_mode=args.eval_mode,
        return_measurements=False,
    )
    physics = CASSiPhysicsV2(dataset.get_mask(), dataset.crf_np).to(device).eval()
    model, resolved_type = build_model_from_args(args, device)
    results = evaluate_model(model, resolved_type, dataset, physics, device)

    prof = results["profile"]
    summ = results["summary"]
    row = {
        "exp_name": args.exp_name,
        "split": args.split,
        "eval_mode": args.eval_mode,
        "params": prof["params"],
        "size_mb": f"{prof['size_mb']:.4f}",
        "ms": f"{prof['latency_ms']:.2f}",
        "fps": f"{prof['fps']:.1f}",
        "psnr": f"{summ['psnr']:.4f}",
        "psnr_clamped": f"{summ['psnr_clamped']:.4f}",
        "ssim": f"{summ['ssim']:.4f}",
        "sam": f"{summ['sam']:.4f}",
        "psnr_400": f"{summ['psnr_400']:.4f}",
        "psnr_450": f"{summ['psnr_450']:.4f}",
        "psnr_550": f"{summ['psnr_550']:.4f}",
        "psnr_650": f"{summ['psnr_650']:.4f}",
        "psnr_680": f"{summ['psnr_680']:.4f}",
        "psnr_690": f"{summ['psnr_690']:.4f}",
        "psnr_700": f"{summ['psnr_700']:.4f}",
        "min_pred": f"{summ['min_pred']:.4f}",
        "max_pred": f"{summ['max_pred']:.4f}",
    }
    append_csv_row(args.out_csv, row)

    out_json = args.out_json or os.path.join(
        REPO_ROOT, "results", "benchmarks", f"{args.exp_name}_{args.split}_{args.eval_mode}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": args.exp_name,
                "model_type": resolved_type,
                "split": args.split,
                "eval_mode": args.eval_mode,
                **results,
            },
            f,
            indent=2,
        )

    print(
        f"[{args.exp_name}] {args.split}/{args.eval_mode} | "
        f"{prof['params']:,} params ({prof['size_mb']:.3f} MB) | "
        f"{prof['latency_ms']:.2f} ms ({prof['fps']:.1f} FPS) | "
        f"PSNR={summ['psnr']:.2f} dB | SSIM={summ['ssim']:.4f} | SAM={summ['sam']:.2f} deg | "
        f"400nm={summ['psnr_400']:.2f} | 550nm={summ['psnr_550']:.2f} | 700nm={summ['psnr_700']:.2f} | "
        f"range=[{summ['min_pred']:.4f}, {summ['max_pred']:.4f}]"
    )


if __name__ == "__main__":
    main()
