# MultiQ artifact image: MultiQ, all baselines, and Atomique's separate Python 3.10 environment.
#
# Atomique needs Qiskit 0.38, which only installs on x86-64, so the image is always built for linux/amd64.
# On Apple Silicon it runs under emulation: this slows down compilation (absolute times in Figure 13),
# but does not change the fidelity and execution-time results.
FROM --platform=linux/amd64 python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Python installs that uv downloads go to /opt so that any user can run them (docker run --user).
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /MultiQ
COPY . .

# Same steps as installation steps 2 and 3 in the README. The experiments write generated configs and
# benchmarks inside the repository, so everything except the environments is made writable for any user.
RUN uv sync --frozen \
 && uv venv --python 3.10 compilers/atomique/.venv \
 && uv pip install --python compilers/atomique/.venv/bin/python -r compilers/atomique/requirements-runner.txt \
 && rm -rf /tmp/.cache /root/.cache \
 && mkdir -p results \
 && find /MultiQ \( -path /MultiQ/.venv -o -path /MultiQ/compilers/atomique/.venv \) -prune -o -exec chmod a+rwX {} +

ENV PATH=/MultiQ/.venv/bin:$PATH

# Without a command, the container runs the tests. Experiments are run with an explicit command and a mounted
# results/ folder (see the README), so that their results are not lost when the container exits.
CMD ["python", "-m", "unittest", "discover", "tests"]
