ARG BASE
FROM ${BASE}
USER 0:0
ARG RYU_LANE
RUN apk upgrade --no-cache && apk add --no-cache python-3.11 py3.11-pip py3.11-setuptools libgcc libstdc++ libgomp ca-certificates
# Preserve APK metadata for scanning. Use a relative interpreter
# symlink so the checkpoint rootfs can resolve it on the host.
RUN mkdir -p /usr/local/bin /tmp && chmod 1777 /tmp && ln -s ../../bin/python3.11 /usr/local/bin/python
ENV PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp XDG_CACHE_HOME=/tmp/.cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN set -eu; \
    case "$RYU_LANE" in \
      python) ;; \
      numpy|ml) python -m pip install --break-system-packages --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple numpy==2.4.6 ;; \
      *) exit 1 ;; \
    esac; \
    if [ "$RYU_LANE" = ml ]; then python -m pip install --break-system-packages --no-cache-dir --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu; fi; \
    python -m pip check
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT []
CMD ["python"]
RUN python -I -B -c 'import sys, ssl; assert sys.version_info[:2] == (3, 11)'
