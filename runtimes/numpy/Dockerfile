# Optional standalone NumPy-only lane. Build from this directory.
# This deliberately excludes PyTorch; operators must explicitly select it.
FROM python:3.11-slim

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --index-url https://pypi.org/simple numpy==2.4.6 \
    && python -m pip check

WORKDIR /tmp
USER 65534:65534

RUN python -I -B -c "import importlib.util, numpy as np; assert importlib.util.find_spec('torch') is None; assert np.__version__ == '2.4.6'; assert float(np.dot([1,2],[3,4])) == 11"
