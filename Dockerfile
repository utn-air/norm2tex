# Chose the base image from https://hub.docker.com/
FROM nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

WORKDIR /workspace/norm2tex

RUN apt-get update && \
    apt-get install -y --no-install-recommends tzdata software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        curl liblz4-dev git libgl1-mesa-dev cmake build-essential \
        ffmpeg ca-certificates libgl1 libglib2.0-0 libglfw3-dev libpoco-dev \
        ninja-build liburdfdom-dev libgtk2.0-dev pkg-config && \
    rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /root/venv && \
    /root/venv/bin/pip install --upgrade pip setuptools wheel && \
    /root/venv/bin/pip install --no-cache-dir --upgrade \
        ninja \
        'setuptools>=45' \
        'scikit-build-core>=0.3.3' \
        'mujoco>=3.3.5' \
        pin==3.7.0 \
        pybind11 \
        cmake && \
    cd /workspace && git clone https://github.com/RobotControlStack/robot-control-stack && \
    cd robot-control-stack  && git checkout genius/lmu && \
    /root/venv/bin/pip install --no-build-isolation --no-cache-dir -ve . && \
    /root/venv/bin/pip install --no-build-isolation --no-cache-dir -e extensions/rcs_taxim

COPY ./mujoco-taxim /workspace/mujoco-taxim

RUN cd /workspace/mujoco-taxim && \
    /root/venv/bin/pip install --no-build-isolation --no-cache-dir -ve .

COPY . /workspace/norm2tex

RUN cd /workspace/norm2tex && \
    /root/venv/bin/pip install --no-build-isolation --no-cache-dir -ve . && \
    cd /workspace/norm2tex/rcs_sb3 && \
    /root/venv/bin/pip install --no-build-isolation --no-cache-dir -ve .

CMD ["sleep", "infinity"]
