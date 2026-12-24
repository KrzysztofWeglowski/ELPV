# ELPV – klasyfikacja wad ogniw fotowoltaicznych (projekt AiPO)

Pipeline: transfer learning (ResNet18) -> ONNX -> INT8 -> API w Dockerze.
Kategoria A (klasyfikacja obrazów), zbiór ELPV (2624 obrazy EL ogniw PV,
klasyfikacja binarna: wada / brak wady).

## Struktura repozytorium

```
src/            kod: trening, eksport, kwantyzacja, benchmark, API
tests/          pytest: zgodnosc ONNX, /predict, zgodnosc preprocessingu
data/processed/ podzialy train/val/test (CSV, ziarno 42)
data/samples/   3 przykladowe obrazy do testow /predict
checkpoints/    wagi PyTorch (frozen, layer4, scratch)
models/         ONNX: fp32, int8 (statyczna), dynamiczna
results/        metryki, krzywe uczenia, benchmark, analiza bledow, log eksperymentow
reports/        raport projektowy
```

## Uruchomienie od zera na czystej maszynie

### 1. API w Dockerze 

```
docker compose up --build
```

Obraz zawiera tylko onnxruntime + FastAPI (bez PyTorch i CUDA).
Model ladowany raz przy starcie; wariant wybierany zmienna srodowiskowa
`MODEL_VARIANT` (`fp32` domyslnie, `int8` dla kwantyzowanej wersji):

```
MODEL_VARIANT=int8 docker compose up --build
```

Testy:

```
curl localhost:8000/health
curl localhost:8000/model-info
curl -F "file=@data/samples/cell1478.png" localhost:8000/predict
```

### 2. Pelny pipeline treningowy (wymaga PyTorch)

```
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.baselines                 # baseline bez DL
.venv/bin/python -m src.train --strategy frozen   # zamrozone backbone + fc
.venv/bin/python -m src.train --strategy layer4   # fine-tuning layer4 + fc
.venv/bin/python -m src.train --strategy scratch  # bez pretrenowania
.venv/bin/python -m src.export_onnx layer4        # ONNX + onnx.checker
.venv/bin/python -m src.consistency layer4        # PyTorch vs ORT na calym teście
.venv/bin/python -m src.quantize layer4           # INT8 statyczna + dynamiczna
.venv/bin/python -m src.benchmark layer4          # 3 warianty, batch 1 i 8
.venv/bin/python -m src.error_analysis            # 10 najgorszych bledow
.venv/bin/python -m pytest tests/ -v              # testy
```

Uwaga: zbiór obrazów pochodzi z pakietu `elpv-dataset` (pip),
podzialy train/val/test sa w `data/processed/`.

## Wyniki (skrot)

Patrz `reports/RAPORT.md` i `results/` – metryki testowe, tabela benchmarku,
analiza kwantyzacji, krzywe uczenia, analiza bledow.
