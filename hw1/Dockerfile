FROM python:3.10-slim AS builder

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    setuptools \
    wheel \
    scikit-build \
    cmake \
    pybind11==2.10.4 \
    numpy

WORKDIR /app

COPY . .

RUN mkdir build && cd build && \
    cmake .. && \
    make

RUN pip wheel . --no-deps --wheel-dir /wheels

FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /wheels /wheels

RUN pip install --no-cache-dir /wheels/*.whl

RUN python -c "import mac_op; print('mac_op успешно установлен')"

WORKDIR /app

CMD ["python"]