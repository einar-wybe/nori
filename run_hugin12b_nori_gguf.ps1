$ErrorActionPreference = "Continue"
$py = "C:\Python313\python.exe"
$env:PYTHONPATH = "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\Lib\site-packages"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
Set-Location "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori"
Write-Output "########## Hugin-12b-best NORI via GGUF (ngl 99, full GPU) ##########"
& $py -u scripts\21_run_borealis_gguf.py --lang nb --gguf-file "Hugin-12b-best-Q4_K_M.gguf" --model-id "hugin-12b-best-gguf" --ngl 99
& $py -u scripts\21_run_borealis_gguf.py --lang nn --gguf-file "Hugin-12b-best-Q4_K_M.gguf" --model-id "hugin-12b-best-gguf" --ngl 99
& $py -u scripts\30_score.py --lang nb | Out-Null
& $py -u scripts\30_score.py --lang nn | Out-Null
Select-String -Path results\scorecard.md -Pattern "hugin-12b-best-gguf " | ForEach-Object { "NB " + $_.Line }
Select-String -Path results\scorecard_nn.md -Pattern "hugin-12b-best-gguf " | ForEach-Object { "NN " + $_.Line }
Write-Output "=== 12B GGUF NORI COMPLETE ==="
