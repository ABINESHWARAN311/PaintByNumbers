# Local installation (Windows 10/11)

## 1. Clone the repository

Open PowerShell in the directory where you keep projects:

    cd D:\Projects
    git clone https://github.com/ABINESHWARAN311/PaintByNumbers.git
    cd PaintByNumbers

Use a clean clone directory. Do not clone over the earlier setup folder if it already contains a virtual environment or the SAM 2 checkout.

## 2. Create the CUDA environment

Python 3.12 is supported. Your NVIDIA driver must support the CUDA runtime bundled with the PyTorch wheel.

    py -3.12 -m venv .venv_cuda
    .\.venv_cuda\Scripts\Activate.ps1
    python -m pip install --upgrade pip setuptools wheel

Install the CUDA-enabled PyTorch build first, then the app dependencies:

    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt

Verify that PyTorch can see the GPU:

    python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not detected')"

The current image-processing baseline does not require PyTorch or CUDA, but the CUDA environment is prepared for the upcoming SAM 2.1 integration. The first milestone can also run on CPU.

## 3. Launch the app

    streamlit run app/main.py

Streamlit prints a local URL (normally http://localhost:8501). The application processes uploaded images on your machine; it does not send them to a remote service.

## 4. Run tests

    python -m pip install -r requirements-dev.txt
    python -m pytest

## Notes

- Start with palette sizes 36 or 48, then tune region detail and tiny-region merging for your image.
- SVG output uses vector paths and is resolution-independent. PDF export contains a numbered outline page and a separate colour-key page.
- The baseline is an initial working implementation, not a claim of production-grade segmentation. Fine regions may be left unnumbered when there is insufficient space for a legible label.
- SAM 2.1 is intentionally optional at this stage. Its repository code and checkpoint are not bundled; model weights should be downloaded separately and kept out of Git.
