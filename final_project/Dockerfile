# Базовый образ — НЕ slim, потому что в полном python:3.11:
#   - уже есть libgomp.so.1 (нужен implicit'у в runtime),
#   - уже есть ca-certificates, gcc и пр.
# Это даёт два больших плюса по сравнению с -slim вариантом:
#   1) не нужен `apt-get install` внутри Dockerfile — а значит сборка не падает
#      в сетях, где BuildKit не может достучаться до зеркал Debian (типичная
#      проблема при сборке через Docker Desktop / corp VPN).
#   2) implicit/scipy/numpy ставятся готовыми manylinux-wheel'ами с PyPI,
#      поэтому образ не нужно пересобирать при апгрейдах.
FROM python:3.11 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/app/data/.hf_cache

WORKDIR /app

# Сначала зависимости — кешируется отдельным слоем, не пересобирается на каждое
# изменение кода. --only-binary=:all: запрещает локальную компиляцию (нам не
# нужен компилятор, потому что implicit/scipy/numpy опубликованы как wheels).
# На ARM-платформах, где wheel'ов нет, уберите этот флаг.
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install --only-binary=:all: -r /app/requirements.txt

# Код проекта.
COPY src /app/src
COPY configs /app/configs
COPY README.md /app/README.md

# Артефакты будут лежать в смонтированных volume'ах.
RUN mkdir -p /app/data /app/results/plots

# По умолчанию падаем в bash — так удобно вызывать любой шаг руками.
# Все полезные команды есть в Makefile.
CMD ["bash"]
