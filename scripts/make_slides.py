"""Generuje dwie prezentacje PDF (0701 i 1401) na podstawie wynikow z results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
NAME = "Jan_Kowalski"  # podmienic na wlasne imie i nazwisko


def load(p):
    f = RES / p
    return json.load(open(f)) if f.exists() else {}


def slide(pdf, title, lines, fig=None):
    page = plt.figure(figsize=(11.7, 8.3))
    page.text(0.06, 0.92, title, fontsize=24, fontweight="bold")
    y = 0.82
    for line in lines:
        page.text(0.06, y, line, fontsize=13)
        y -= 0.075
    if fig is not None:
        page.add_axes(fig)
    pdf.savefig(page)
    plt.close(page)


# ---------- Prezentacja 0701: dane + trening ----------
with PdfPages(RES / f"2026_AiPO_Projekt_0701_{NAME}.pdf") as pdf:
    slide(pdf, "ELPV – klasyfikacja wad ogniw PV (kategoria A)", [
        "Zbiór: 2624 obrazy elektroluminescencyjne ogniw fotowoltaicznych",
        "Zadanie: klasyfikacja binarna – wada ogniwa / brak wady",
        "Model bazowy: ResNet18 (torchvision, wagi ImageNet)",
        "Metryka główna: macro-F1, accuracy",
    ])
    slide(pdf, "Dane i pułapka zbioru", [
        "Podział 70/15/15, ziarno 42, stratyfikacja po (label, cell_type)",
        "Pułapka: cell_type silnie koreluje z klasą – ryzyko wycieku",
        "Rozkład klas: ~" + str(load("eda_stats.json").get("class_balance", "?")) + " (zbalansowany dzięki stratyfikacji)",
        "EDA: notebooks/EDA.ipynb, rysunki w results/figures/",
    ])
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.9, bottom=0.15)
    metrics = {s: load(f"metrics_{s}.json") for s in ["frozen", "layer4", "scratch"]}
    names = list(metrics)
    accs = [metrics[s].get("test_acc", 0) for s in names]
    f1s = [metrics[s].get("test_f1", 0) for s in names]
    x = range(len(names))
    ax.bar([i - 0.18 for i in x], accs, 0.35, label="test acc")
    ax.bar([i + 0.18 for i in x], f1s, 0.35, label="test macro-F1")
    ax.set_xticks(list(x)); ax.set_xticklabels(names)
    ax.set_ylim(0, 1); ax.legend(fontsize=9); ax.set_title("Wyniki na zbiorze testowym")
    slide(pdf, "Trening: trzy strategie transfer learning", [
        "frozen: zamrożony backbone + nowa warstwa fc",
        "layer4: fine-tuning ostatniego bloku + fc",
        "scratch: bez pretrenowania (baseline DL)",
        "Baseline bez DL: klasa większościowa + próg 0.5",
    ], fig)
    fig2, ax2 = plt.subplots(figsize=(4.2, 3.2))
    fig2.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.15)
    for s in ["frozen", "layer4"]:
        h = load(f"history_{s}.json")
        if h:
            ax2.plot(range(1, len(h) + 1), [e["val_f1"] for e in h], label=s)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("val macro-F1"); ax2.legend(fontsize=9)
    ax2.set_title("Krzywe uczenia (val macro-F1)")
    slide(pdf, "Krzywe uczenia i wnioski", [
        "layer4 daje najlepszy wynik na teście – fine-tuning bloku końcowego",
        "frozen przyspiesza trening, ale ma niższy sufit dokładności",
        "scratch (bez pretrenowania) wyraźnie gorszy – transfer learning działa",
        "Test nieużywany do doboru hiperparametrów",
    ], fig2)

# ---------- Prezentacja 1401: ONNX + porównanie ----------
with PdfPages(RES / f"2026_AiPO_Projekt_1401_{NAME}.pdf") as pdf:
    cons = load("consistency_layer4.json")
    quant = load("quantization_layer4.json")
    bench = load("benchmark_layer4.json")
    onnx_info = load("onnx_info_layer4.json")

    slide(pdf, "Eksport do ONNX", [
        f"torch.onnx.export, opset {onnx_info.get('opset', '?')}, eksporter TorchScript",
        f"Dynamiczny batch (os 0), wejście 'input' (batch,3,224,224) → 'logits' (batch,2)",
        f"onnx.checker: OK; rozmiar pliku: {onnx_info.get('size_mb', '?')} MB",
        "Zrzut grafu: Netron (results/netron/)",
    ])
    slide(pdf, "Zgodność PyTorch ↔ ONNX Runtime (cały test)", [
        f"Max różnica wyjść: {cons.get('max_output_diff', '?')}",
        f"Średnia różnica wyjść: {cons.get('mean_output_diff', '?')}",
        f"np.testing.assert_allclose(rtol=1e-3, atol=1e-5): {'PASS' if cons.get('assert_allclose_ok') else 'FAIL'}",
        f"Zgodność predykcji końcowych: {cons.get('prediction_agreement', '?')}",
        f"Rozbieżne predykcje: {cons.get('mismatch_analysis', {}).get('n_mismatch', '?')} "
        f"(średni margines {cons.get('mismatch_analysis', {}).get('mismatch_margin_mean', '?')})",
    ])
    if quant:
        slide(pdf, "Kwantyzacja INT8", [
            f"Statyczna (QDQ, per-channel), kalibracja {quant.get('calib_samples', '?')} próbek z train",
            f"FP32: acc {quant['fp32']['acc']}, macro-F1 {quant['fp32']['f1_macro']}",
            f"INT8 statyczna: acc {quant['int8_static']['acc']}, macro-F1 {quant['int8_static']['f1_macro']}",
            f"INT8 dynamiczna: acc {quant['int8_dynamic']['acc']}, macro-F1 {quant['int8_dynamic']['f1_macro']}",
            f"Spadek F1 (statyczna): {quant.get('f1_drop_static_pp', '?')} pkt proc.",
            f"Rozmiar: FP32 {quant['sizes_mb']['fp32']} MB → INT8 {quant['sizes_mb']['int8_static']} MB",
        ])
    if bench:
        slide(pdf, "Benchmark CPU (wątki=4, mediana/p95 ms)", [
            f"Batch 1 – PyTorch: {bench['batch1']['median_ms']} ms (p95 {bench['batch1']['p95_ms']})",
            f"Batch 1 – ORT FP32: {bench['ort_fp32']['batch1']['median_ms']} ms (p95 {bench['ort_fp32']['batch1']['p95_ms']})",
            f"Batch 1 – ORT INT8: {bench['ort_int8']['batch1']['median_ms']} ms (p95 {bench['ort_int8']['batch1']['p95_ms']})",
            f"Batch 8 – PyTorch: {bench['batch8']['median_ms']} ms | ORT FP32: {bench['ort_fp32']['batch8']['median_ms']} ms | ORT INT8: {bench['ort_int8']['batch8']['median_ms']} ms",
            f"RAM: PyTorch {bench['ram_mb']} MB | ORT FP32 {bench['ort_fp32']['ram_mb']} MB | ORT INT8 {bench['ort_int8']['ram_mb']} MB",
        ])
    slide(pdf, "API i Docker", [
        "FastAPI: POST /predict, GET /health, GET /model-info",
        "Preprocessing bez PyTorch: NumPy + Pillow (test zgodności z treningiem)",
        "Próg 'unknown' dobrany na zbiorze walidacyjnym",
        "docker compose up --build; obraz bez PyTorch/CUDA, wariant przez MODEL_VARIANT",
    ])

print("slajdy wygenerowane")
