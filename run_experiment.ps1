# Full pipeline on Windows PowerShell. Extra arguments go to prepare_data.py, e.g.
#   .\run_experiment.ps1 --tickers GOOG --no-portfolio      # quick check
#   .\run_experiment.ps1                                    # final run (8 stocks + Portfolio 1)
#   .\run_experiment.ps1 --mock                             # no API calls
$ErrorActionPreference = "Stop"
$Out = "outputs"
python prepare_data.py --out $Out @args;  if ($LASTEXITCODE) { exit $LASTEXITCODE }
python train.py --out $Out;               if ($LASTEXITCODE) { exit $LASTEXITCODE }
python evaluate.py --out $Out;            if ($LASTEXITCODE) { exit $LASTEXITCODE }
python summarize.py --out $Out;           if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host "Done. See $Out/results.md"
