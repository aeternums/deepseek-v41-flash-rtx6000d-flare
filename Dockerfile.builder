FROM ghcr.io/local-inference-lab/vllm@sha256:376745af9ebffe0ecb3a9b7ee3d2040027834e58e3248898e52487255f33125a
USER root
ENV DEBIAN_FRONTEND=noninteractive CARGO_BUILD_JOBS=2 UV_CONCURRENT_BUILDS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential cmake ninja-build pkg-config \
    protobuf-compiler libssl-dev python3-dev liburing-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fLSs --retry 3 https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init \
    && curl -fLSs --retry 3 https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init.sha256 -o /tmp/rustup-init.sha256 \
    && echo "$(cut -d ' ' -f 1 /tmp/rustup-init.sha256)  /tmp/rustup-init" | sha256sum -c - \
    && chmod 700 /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.100.1 --no-modify-path
ENV PATH=/root/.cargo/bin:${PATH}
RUN python -m pip install --no-cache-dir uv==0.13.10
WORKDIR /work
ENTRYPOINT ["/bin/bash"]
