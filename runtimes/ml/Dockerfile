# Local, trusted CPU-only ML runtime. Build using this directory as context.
# A tag is convenient for local development; pin the tested image ID for use.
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

# Direct package versions pinned. Transitive packages and base tag are not
# hash-locked; review/scan and pin the built image digest before any deployment.
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --index-url https://pypi.org/simple numpy==2.4.6 \
    && python -m pip install --no-cache-dir --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
    && python -m pip check

WORKDIR /tmp
USER 65534:65534

# Fail the build if imports or CPU wheel selection are incorrect.
RUN python -I -B -c "import numpy as np, torch; assert np.__version__ == '2.4.6'; assert torch.__version__ == '2.15.0+cpu'; assert torch.version.cuda is None; assert float(np.dot([1,2],[3,4])) == 11; assert torch.tensor([1,2]).sum().item() == 3"
