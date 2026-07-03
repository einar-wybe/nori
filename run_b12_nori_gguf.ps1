$py = "C:\Python313\python.exe"
$env:PYTHONPATH = "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\Lib\site-packages"
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
Set-Location "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori"
& $py -u scripts\21_run_borealis_gguf.py --lang nb --gguf-file "borealis-12b-Q4_K_M.gguf" --model-id "borealis-12b-gguf" --ngl 99
& $py -u scripts\21_run_borealis_gguf.py --lang nn --gguf-file "borealis-12b-Q4_K_M.gguf" --model-id "borealis-12b-gguf" --ngl 99
& $py -u scripts\30_score.py --lang nb | Out-Null
& $py -u scripts\30_score.py --lang nn | Out-Null
Select-String -Path results\scorecard.md -Pattern "borealis-12b-gguf " | ForEach-Object { "NB " + $_.Line }
Select-String -Path results\scorecard_nn.md -Pattern "borealis-12b-gguf " | ForEach-Object { "NN " + $_.Line }
Write-Output "=== B12 GGUF NORI COMPLETE ==="
