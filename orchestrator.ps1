# ==============================================================================
# DSLAnet 1.2 (v2.0 Architecture) - Future Depth Sweep & Telemetry Orchestrator
# Pre-flight verification -> Depth Sweep (4, 8, 12, 16, 20 blocks) -> Evaluate -> Git Push
# DO NOT RUN UNTIL EXPLICITLY APPROVED BY USER
# ==============================================================================
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot
$PythonExe = "C:\CODE2026\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DSLAnet 1.2 Orchestrator | Pre-flight Verification" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

& $PythonExe -B -m unittest tests/test_suite.py -v
if ($LASTEXITCODE -ne 0) { throw "Pre-flight unit tests failed!" }

& $PythonExe -B train.py --exp_name _dryrun --dry_run
if ($LASTEXITCODE -ne 0) { throw "Pre-flight dry-run failed!" }

$Depths = @(4, 8, 12, 16, 20)
foreach ($B in $Depths) {
    $ExpName = "dslanet_v2_${B}blocks_800ep"
    $CkptPath = "results\$ExpName\weights\best_model.pth"
    $CfgPath  = "results\$ExpName\config.json"

    Write-Host "`n[TRAIN] Launching $ExpName (100% Self-Supervised, <1.5 MB)..." -ForegroundColor Yellow
    $TrainArgs = @(
        "-B", "train.py",
        "--exp_name", $ExpName,
        "--arch", "v2",
        "--blocks", "$B",
        "--epochs", "800",
        "--batch_size", "8",
        "--patches_per_img", "5",
        "--lr", "1e-3",
        "--loss_mode", "v2_balanced",
        "--lambda_rgb", "2.0",
        "--lambda_smooth", "0.0",
        "--lambda_curv", "0.25",
        "--val_every", "1",
        "--dash_interval", "20",
        "--weight_interval", "50",
        "--git_push_interval", "20",
        "--auto_git_push"
    )
    if ($B -ge 16) {
        $TrainArgs += "--use_checkpoint"
    }

    & $PythonExe @TrainArgs
    if ($LASTEXITCODE -ne 0) { throw "Training failed on $ExpName" }

    Write-Host "[EVAL] Evaluating $ExpName on val_4, test_12, and strictly unseen test_11..." -ForegroundColor Green
    & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split val_4 --eval_mode quadrants
    & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split test_12 --eval_mode v1_patch
    & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split test_11 --eval_mode v1_patch
    & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split test_12 --eval_mode quadrants
    & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split test_11 --eval_mode quadrants

    git add results/
    git commit -m "results: add completed depth sweep run $ExpName and benchmarks"
    git push origin main
}

Write-Host "`nALL DEPTH SWEEP RUNS COMPLETED AND PUSHED TO GITHUB." -ForegroundColor Cyan
