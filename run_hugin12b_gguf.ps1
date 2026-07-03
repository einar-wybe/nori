$env:PYTHONPATH = "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\Lib\site-packages"
$env:PYTHONUTF8="1"; $env:PYTHONUNBUFFERED="1"
Set-Location "D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori"
Write-Output "########## Hugin-12b-best NORI via llama.cpp (nb) ##########"
& "C:\Python313\python.exe" -u scripts\21_run_borealis_gguf.py --lang nb --gguf-file Hugin-12b-best-Q4_K_M.gguf --model-id hugin-12b-best --ngl 99
Write-Output "########## (nn) ##########"
& "C:\Python313\python.exe" -u scripts\21_run_borealis_gguf.py --lang nn --gguf-file Hugin-12b-best-Q4_K_M.gguf --model-id hugin-12b-best --ngl 99
Write-Output "=== 12B GGUF NORI COMPLETE ==="
