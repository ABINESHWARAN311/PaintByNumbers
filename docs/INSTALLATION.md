# Local installation (Windows 10/11)

## 1. Keep the existing project folder

This project is designed to live in your existing folder, for example D:\PaintByNumbers. Do not create another clone and do not delete the existing .venv, .venv_cuda, models or sam2 folders.

From CMD:

    cd /d D:\PaintByNumbers
    git switch feature/initial-local-app
    git pull --ff-only origin feature/initial-local-app

## 2. Activate the existing CUDA environment

    call .venv_cuda\Scripts\activate.bat

Install the SAM 3-compatible app stack:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

The pinned stack keeps NumPy at 1.26.4 to satisfy SAM 3's current NumPy <2 requirement. It also pins compatible SciPy, OpenCV, scikit-image, scikit-learn, pandas and tifffile versions. The OpenCV installation uses one headless wheel only; do not install multiple OpenCV Python distributions in the same environment.

Verify the CUDA-enabled PyTorch build:

    python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not detected')"

## 3. SAM 3 source and checkpoint

SAM 3 source should be at models/sam3/ and its authorised image checkpoint should be at models/sam3.pt.

The official SAM 3 repository currently documents Python 3.12+, PyTorch 2.7+ and CUDA 12.6+. Its checkpoint requires access approval on Hugging Face. Review the Meta SAM License before redistribution or commercial use.

If the source checkout is missing:

    git clone https://github.com/facebookresearch/sam3.git models/sam3
    python -m pip install -e .\models\sam3

After activating the CUDA environment and confirming Hugging Face access, download the checkpoint:

    hf auth whoami
    hf download facebook/sam3 sam3.pt --local-dir models

Install the consolidated Windows image-inference dependencies after installing the editable SAM 3 checkout:

    python -m pip install -r requirements-sam3-windows.txt

This optional set includes the image-path imports used by SAM 3 on Windows, including einops, pycocotools and the Windows Triton build. It is pinned for Python 3.12 with PyTorch 2.11.0+cu128; if you change the PyTorch build, verify the matching triton-windows version first.

The project setup bundle also includes an installer and smoke test. If the 3.2 GB checkpoint is already present, do not download it again. Run the smoke test with explicit local paths:

    python model_setup_bundle\smoke_test_sam3.py --repo .\models\sam3 --checkpoint .\models\sam3.pt

The app's semantic adapter uses CUDA BF16 autocast when the GPU supports it (otherwise FP16), and keeps the same autocast context active for image encoding and text prompting. It reuses the full-image visual features across prompts; tiles are processed only after global masks are restored to original-image coordinates.

## 4. Check package health and launch

    python -m pip check
    python -c "import torch, numpy, scipy, cv2, skimage, sklearn, pandas, tifffile, einops; print('imports OK'); print('NumPy:', numpy.__version__); print('SciPy:', scipy.__version__); print('OpenCV:', cv2.__version__); print('CUDA:', torch.cuda.is_available())"

Launch the app:

    streamlit run app\main.py

Streamlit prints a local URL (normally http://localhost:8501). Uploaded images are processed on your machine and are not sent to a remote service by this application.

## 5. Run tests

    python -m pip install -r requirements-dev.txt
    python -m pytest

## Notes

- Quality-first is the default. It preserves original image dimensions, builds one shared colour palette, processes overlapping crops and reconciles them into a single region map.
- All crops share one global CIELAB palette. Do not run independent palette clustering per crop.
- SVG output uses vector paths and is resolution-independent. PDF export contains a numbered outline page and a separate colour-key page.
- SAM 3 is optional at runtime. If source or weights are unavailable, the app reports that semantic masks were skipped and continues with face/texture-guided tiles.
- DINOv3 is a later optional feature-affinity experiment; it is not required or loaded by the app.
