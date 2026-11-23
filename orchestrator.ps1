# ==============================================================================
# DSLAnet 1.2 - Full 20-Model Self-Supervised Ablation Sweep Orchestrator
# 4 Variants (baseline, spatcab, speccab, fullcab) x 5 Depths (4, 8, 12, 16, 20)
# Resumable, WDDM-safe (--use_checkpoint for >=16 blocks), Auto-GitHub Telemetry
# ==============================================================================
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot
$PythonExe = "C:\CODE2026\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DSLAnet 1.2 | 20-Model Ablation Sweep Pre-Flight Check" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

& $PythonExe -B -m unittest tests/test_suite.py -v
if ($LASTEXITCODE -ne 0) { throw "Pre-flight unit tests failed!" }

& $PythonExe -B train.py --exp_name _dryrun --variant fullcab --blocks 12 --dry_run
if ($LASTEXITCODE -ne 0) { throw "Pre-flight dry-run failed!" }

$Variants = @("baseline", "spatcab", "speccab", "fullcab")
$Depths   = @(4, 8, 12, 16, 20)
$Epochs   = 400
$SweepCsv = "results\benchmarks\sweep_20models_fortest.csv"

function Sync-GitSafe {
    param([string]$Message)
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        git add results/ *>$null
        git diff --cached --quiet *>$null
        if ($LASTEXITCODE -ne 0) {
            git commit -m $Message *>&1 | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -eq 0) {
                git push origin main *>&1 | ForEach-Object { Write-Host $_ }
            }
        }
    } catch {
        Write-Warning "Non-fatal git sync issue: $_"
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

function Invoke-EvalWithRetry {
    param(
        [string]$ExpName,
        [string]$CkptPath,
        [string]$CfgPath,
        [string]$Split,
        [string]$EvalMode,
        [string]$OutCsv
    )
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        & $PythonExe -B evaluate.py --exp_name $ExpName --ckpt $CkptPath --config_json $CfgPath --split $Split --eval_mode $EvalMode --out_csv $OutCsv
        if ($LASTEXITCODE -eq 0) { return }
        if ($attempt -eq 1) {
            Write-Warning "Eval $Split/$EvalMode failed transiently on $ExpName (exit $LASTEXITCODE); retrying after 5s..."
            Start-Sleep -Seconds 5
        }
    }
    throw "Evaluation $Split/$EvalMode failed on $ExpName after retry"
}

$TotalModels = $Variants.Count * $Depths.Count
$Index = 0

foreach ($V in $Variants) {
    foreach ($B in $Depths) {
        $Index++
        $ExpName     = "${V}_${B}blocks"
        $SummaryPath = "results\${ExpName}\summary.json"
        $CkptPath    = "results\${ExpName}\weights\best_model.pth"
        $CfgPath     = "results\${ExpName}\config.json"

        if (Test-Path $SummaryPath) {
            Write-Host "[$Index/$TotalModels] Skipping $ExpName (already completed: $SummaryPath exists)" -ForegroundColor DarkGray
            continue
        }

        Write-Host "`n[$Index/$TotalModels] [TRAIN] Launching $ExpName (${Epochs}ep, 100% Self-Supervised)..." -ForegroundColor Yellow
        $TrainArgs = @(
            "-B", "train.py",
            "--exp_name", $ExpName,
            "--variant", $V,
            "--arch", "v2",
            "--blocks", "$B",
            "--epochs", "$Epochs",
            "--batch_size", "8",
            "--patches_per_img", "8",
            "--lr", "1e-3",
            "--min_lr", "1e-5",
            "--warmup_epochs", "10",
            "--loss_mode", "v2_balanced",
            "--lambda_rgb", "2.0",
            "--lambda_smooth", "0.0",
            "--lambda_curv", "0.25",
            "--aux_weight", "0.25",
            "--use_cab_residual",
            "--stage_mode", "per_4",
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
        if ($LASTEXITCODE -ne 0) { throw "Training failed on $ExpName (exit $LASTEXITCODE)" }

        Start-Sleep -Seconds 3
        Write-Host "[$Index/$TotalModels] [EVAL] Evaluating $ExpName on sealed fortest splits..." -ForegroundColor Green
        Invoke-EvalWithRetry -ExpName $ExpName -CkptPath $CkptPath -CfgPath $CfgPath -Split "test_12" -EvalMode "v1_patch" -OutCsv $SweepCsv
        Invoke-EvalWithRetry -ExpName $ExpName -CkptPath $CkptPath -CfgPath $CfgPath -Split "test_11" -EvalMode "v1_patch" -OutCsv $SweepCsv
        Invoke-EvalWithRetry -ExpName $ExpName -CkptPath $CkptPath -CfgPath $CfgPath -Split "test_12" -EvalMode "quadrants" -OutCsv $SweepCsv

        Sync-GitSafe -Message "results: completed $ExpName (${Epochs}ep + fortest eval)"

        Write-Host "[-] Cooling down GPU memory for 5 seconds..." -ForegroundColor Cyan
        Start-Sleep -Seconds 5
    }
}

Write-Host "`nALL 20 MODELS IN DSLAnet 1.2 SWEEP COMPLETED AND PUSHED TO GITHUB." -ForegroundColor Cyan
