# Local installation (Windows 10/11)

## 1. Clone the repository

Use a clean directory. The earlier setup folder at D:\PaintByNumbers may already contain virtual environments and a SAM 2 checkout, so clone this repository alongside it:

    cd D:\
    git clone https://github.com/ABINESHWARAN311/PaintByNumbers.git PaintByNumbersRepo
    cd PaintByNumbersRepo

## 2. Activate your CUDA environment

If you already created the CUDA environment in the earlier D:\PaintByNumbers folder, reuse it:

    & "D:\PaintByNumbers\.venv_cuda\Scripts\Activate.ps1"

If you prefer a self-contained environment inside this clone instead, create one:

    py -3.12 -m venv .venv_cuda
    .\.venv_cuda\Scripts\Activate.ps1
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Install the application dependencies in the activated environment:

    python -m pip install -r requirements.txt

The baseline currently runs its SLIC and colour-clustering steps on CPU. CUDA-enabled PyTorch is installed now to prepare the environment for the planned SAM 2.1 GPU integration.

## 3. Verify the GPU environment

    python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not detected')"

If this is the reused environment, it should still show the CUDA-enabled PyTorch build you installed earlier.

## 4. Launch the app

From the repository root:

    streamlit run app/main.py

Streamlit prints a local URL (normally http://localhost:8501). The application processes uploaded images on your machine; it does not send them to a remote service.

## 5. Run tests

    python -m pip install -r requirements-dev.txt
    python -m pytest

## Notes

- Start with palette sizes 36 or 48, then tune region detail and tiny-region merging for your image.
- SVG output uses vector paths and is resolution-independent. PDF export contains a numbered outline page and a separate colour-key page.
- The baseline is an initial implementation, not a claim of production-grade segmentation. Fine regions may be left unnumbered when there is insufficient space for a legible label.
- SAM 2.1 is intentionally optional at this stage. Its repository code and checkpoint are not bundled; model weights should be downloaded separately and kept out of Git.
