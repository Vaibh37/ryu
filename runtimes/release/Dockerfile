# Release-review candidate only. Keep existing development runtime defaults.
# Build on a local reviewed Python/NumPy/Torch image; scan and pin final ID.
ARG RYU_UPSTREAM_IMAGE
FROM ${RYU_UPSTREAM_IMAGE}
USER root

# Patch the currently fixable Debian findings from the initial audit.
# Do not suppress unpatched advisories or modify isolation to make scans pass.
RUN apt-get update \
    && apt-get install --no-install-recommends --only-upgrade -y \
        libssl3t64 openssl openssl-provider-legacy libzstd1 \
    && rm -rf /var/lib/apt/lists/*

# Torch declares setuptools as a runtime requirement. Keep it, but pin the
# reviewed PyPI wheel by hash; standalone wheel is not required.
RUN printf '%s\n' 'setuptools==84.2.1 --hash=sha256:ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2' >/tmp/ryu-release-requirements.txt \
    && python -m pip install --no-cache-dir --only-binary=:all: --require-hashes --no-deps --index-url https://pypi.org/simple -r /tmp/ryu-release-requirements.txt \
    && rm /tmp/ryu-release-requirements.txt \
    && python -m pip uninstall --yes wheel \
    && python -m pip check
USER 65534:65534
