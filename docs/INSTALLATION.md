# Local installation (Windows 10/11)

## 1. Keep the existing project folder

This project is designed to live in your existing folder, for example D:\PaintByNumbers. Do not create another clone and do not delete the existing .venv, .venv_cuda, models or sam2 folders.

From CMD:

    cd /d D:\PaintByNumbers
    git switch feature/initial-local-app
    git pull --ff-only origin feature/initial-local-app

## 2. Activate the existing CUDA environment

    call .venv_cuda\Scripts\activate.bat

If PowerShell is preferred:

    .\.venv_cuda\Scripts\Activate.ps1

Install application dependencies:

    python -m pip install -r requirements.txt

Verify the CUDA-enabled PyTorch build:

    python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not detected')"

The local SLIC and colour-assignment stages are CPU-based. The optional SAM 3 global semantic stage uses CUDA when available and configured.

## 3. Run the Quality-first application

    streamlit run app\main.py

Streamlit prints a local URL (normally http://localhost:8501). Uploaded images are processed on your machine and are not sent to a remote service by this application.

Quality-first is the default. It preserves original image dimensions, builds one shared colour palette, processes overlapping crops and reconciles them into a single region map.

## 4. Optional: configure SAM 3 global semantic masks

SAM 3 is not required to run the application. Without its model source and authorised checkpoint, the app still runs the global face/texture priority stage and original-resolution tile pipeline. The interface reports that semantic masks were skipped.

Before installing or downloading SAM 3, review and accept its model access terms and Meta's SAM License. The official SAM 3 repository currently documents Python 3.12+, PyTorch 2.7+ and CUDA 12.6+ requirements. Model checkpoint access must be approved on Hugging Face.

From the project root in PowerShell:

    git clone https://github.com/facebookresearch/sam3.git models/sam3
    python -m pip install -e .\models\sam3
    hf auth login
    hf download facebook/sam3 sam3.pt --local-dir models

After download, the expected checkpoint path is models/sam3.pt. Restart Streamlit and leave “Use SAM 3 global semantic masks when configured” enabled.

Keep the SAM 3 source checkout and checkpoint out of Git. The repository .gitignore excludes the models folder.

## 5. Run tests

    python -m pip install -r requirements-dev.txt
    python -m pytest

## Notes

- Start with 48 palette colours, 768 px crops and 192 px overlap; tune these values against multiple image types.
- All crops share one global CIELAB palette. Do not run independent palette clustering per crop.
- SVG output uses vector paths and is resolution-independent. PDF export contains a numbered outline page and a separate colour-key page.
- The current tile stitch uses spatial/confidence weighting and global connected components. It reduces crop seams and colour drift, but still needs benchmarking on portraits, landscapes, animals and objects.
- DINOv3 is a later optional feature-affinity experiment; it is not currently required or loaded by the app.
