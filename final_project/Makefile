# Удобные шорткаты для локального запуска и через Docker.
#
# Локально:
#   make install    — поставить зависимости в текущее python-окружение
#   make download   — скачать сабсэмпл VK-LSVD
#   make preprocess — построить mappings, sparse, эмбеддинги
#   make tune        — подобрать alpha для late fusion (один α)
#   make tune-adaptive — подобрать α_cold_item / α_warm_item для adaptive fusion
#   make run        — прогнать всю сетку экспериментов
#   make plots      — построить графики по results/*.csv
#   make all        — download → preprocess → tune → tune-adaptive → run → plots

#
# В Docker (всё то же, но через docker compose):
#   make docker-build
#   make docker-download
#   make docker-preprocess
#   make docker-tune
#   make docker-tune-adaptive
#   make docker-run
#   make docker-plots
#   make docker-all
#   make docker-shell    — bash внутри контейнера
#
# Параметры можно переопределить:
#   make run CONFIG=configs/my.yaml MODELS="als content"
#   make docker-run SEEDS="42"

CONFIG     ?= configs/base.yaml
SUBSET     ?= ur0.01_ir0.01
MODELS     ?=
SEEDS      ?=
EMB_DIMS   ?=
PYTHON     ?= python

# Опциональные флаги — добавляются только если переменная задана.
MODELS_FLAG := $(if $(MODELS),--models $(MODELS),)
SEEDS_FLAG  := $(if $(SEEDS),--seeds $(SEEDS),)
EMBS_FLAG   := $(if $(EMB_DIMS),--emb-dims $(EMB_DIMS),)

DC := docker compose
RUN := $(DC) run --rm app

.PHONY: help install download preprocess tune tune-adaptive run plots all clean \
        docker-build docker-shell docker-download docker-preprocess \
        docker-tune docker-tune-adaptive docker-run docker-plots docker-all docker-clean

help:
	@echo "Targets:"
	@echo "  install / download / preprocess / tune / tune-adaptive / run / plots / all"
	@echo "  docker-build / docker-shell"
	@echo "  docker-download / docker-preprocess / docker-tune / docker-tune-adaptive / docker-run / docker-plots / docker-all"
	@echo ""
	@echo "Override vars: CONFIG=$(CONFIG) SUBSET=$(SUBSET) MODELS=... SEEDS=... EMB_DIMS=..."

# ---------------------------------------------------------------------------- #
#                                   локально                                    #
# ---------------------------------------------------------------------------- #

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

download:
	$(PYTHON) -m src.download_data --subset $(SUBSET)

preprocess:
	$(PYTHON) -m src.preprocess --config $(CONFIG)

tune:
	$(PYTHON) -m src.experiments.tune_alpha --config $(CONFIG)

tune-adaptive:
	$(PYTHON) -m src.experiments.tune_adaptive_fusion --config $(CONFIG)

run:
	$(PYTHON) -m src.experiments.run_experiments --config $(CONFIG) $(MODELS_FLAG) $(SEEDS_FLAG) $(EMBS_FLAG)

plots:
	$(PYTHON) -m src.reporting.plots --config $(CONFIG)

all: download preprocess tune tune-adaptive run plots

clean:
	rm -rf results/metrics.csv results/metrics_by_group.csv \
	       results/fusion_alpha_tuning.csv results/fusion_adaptive_alpha_tuning.csv \
	       results/plots/*.png

# ---------------------------------------------------------------------------- #
#                                    Docker                                     #
# ---------------------------------------------------------------------------- #

docker-build:
	$(DC) build

docker-shell:
	$(RUN) bash

docker-download:
	$(RUN) python -m src.download_data --subset $(SUBSET)

docker-preprocess:
	$(RUN) python -m src.preprocess --config $(CONFIG)

docker-tune:
	$(RUN) python -m src.experiments.tune_alpha --config $(CONFIG)

docker-tune-adaptive:
	$(RUN) python -m src.experiments.tune_adaptive_fusion --config $(CONFIG)

docker-run:
	$(RUN) python -m src.experiments.run_experiments --config $(CONFIG) $(MODELS_FLAG) $(SEEDS_FLAG) $(EMBS_FLAG)

docker-plots:
	$(RUN) python -m src.reporting.plots --config $(CONFIG)

docker-all: docker-build docker-download docker-preprocess docker-tune docker-tune-adaptive docker-run docker-plots

docker-clean:
	$(DC) down -v --remove-orphans
