# Wolfi release candidate (trusted staging only)

The original successful candidate run was [47484002044](https://github.com/Vaibh37/ryu/actions/runs/47484002044) on commit `1bdc3ba579ee0b8e4ea9f881fc6d33efe70ac403`.
It preserved Python 3.11 and the NumPy/PyTorch CPU versions, found zero High/Critical findings in all three built images, passed the stable gVisor security suite and 160/160 checkpoint HTTP jobs. Full-cycle paired medians on the same host: 1934.61 ms fresh versus 182.71 ms restored (10.59x). This is not a general performance guarantee.

The successful Dockerfile has been extracted verbatim into `runtimes/wolfi/Dockerfile`. For **public synthetic fixtures on an isolated disposable Linux host only**, build all three lanes with a reviewed immutable base digest:

```bash
base='cgr.dev/chainguard/wolfi-base@sha256:cc7d4006ee760d035bbfb8475cabbed324d2ee400bfce8972742a318608d31fd'
docker pull "$base"
for lane in python numpy ml; do
  docker build --build-arg BASE="$base" --build-arg RYU_LANE="$lane" \
    -t "ryu-wolfi-$lane" runtimes/wolfi
done
```

The public repositories may have newer packages than the original build. This command is not a byte-reproducible lock of the APK repository or the Python wheel dependency graph. Re-scan and record the **exact local IDs** and SBOMs; verify APK/wheel inventory and lower-severity advisories. Run the full gVisor and checkpoint validation against these same immutable IDs. Do not copy a favorable scan result to a later mutable rebuild. Pin approved package/base artifacts at release time.

No production runtime default changed. Do not expose any execution endpoint or use real student submissions. Independent review, actual dedicated-host verification and private transport remain mandatory. See [release-gate checklist](target-host-release-gates.md) and [review request #5](https://github.com/Vaibh37/ryu/issues/5).
