$ErrorActionPreference = "Stop"
if (-not (Test-Path ".\.venv_cuda\Scripts\Activate.ps1")) {
    Write-Error "CUDA environment not found. Follow docs/INSTALLATION.md first."
}
. .\.venv_cuda\Scripts\Activate.ps1
python -m streamlit run app/main.py
