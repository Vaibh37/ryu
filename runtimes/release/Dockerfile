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

# Packaging build tools are unnecessary for fixed-wheel execution. If a
# runtime requires one, pip check must reject the resulting candidate.
RUN python -m pip uninstall --yes setuptools wheel \
    && python -m pip check
USER 65534:65534
