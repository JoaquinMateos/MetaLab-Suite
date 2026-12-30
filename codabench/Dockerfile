# Optional custom Codabench image for the MetaLab Suite benchmarks.
#
# The generated bundles already run on the default Python 3.12 Codabench image
# (codalab/codalab-legacy:py312), which includes NumPy/SciPy/pandas/matplotlib,
# and the DDRP ingestion program vendors the pure-Python SimPy package.
# Build and push this image only if you want extra packages available to
# student submissions (or prefer a pinned environment):
#
#   docker build -t <dockerhub-user>/metalab-suite:latest codabench
#   docker push <dockerhub-user>/metalab-suite:latest
#   uv run python codabench/build_bundles.py \
#       --docker-image <dockerhub-user>/metalab-suite:latest

FROM codalab/codalab-legacy:py312

RUN python -m pip install --no-cache-dir "simpy>=4.1"
