# Deep Learning final project, group 12

Code for the final report `docs/report/DL_Final_Group12_Report.pdf`. It covers two tasks.

- **Task 2.** Five-step forecasting of the hourly load of client `MT_235` in the UCI
  ElectricityLoadDiagrams20112014 dataset. Our model is **SR-LSTM**, a seasonal-residual LSTM
  encoder-decoder. It is compared with persistence, seasonal naive and two ridge baselines.
- **Task 3.** Image-to-sequence recognition of full house numbers in SVHN. Four baselines
  (Attentive VGG-GRU, VGG-GRU with mean pooling, Multi-head CNN, CRNN-CTC) run in two settings,
  the oracle crop (Setting A) and the whole image (Setting B). Our model is **RSTA-GRU**
  (residual spatial-transformer attentive GRU), run in Setting B.

Every neural model is trained three times. The report shows the run with the best validation
score. The test set is only used for the final evaluation.

## Main results (test set)

| Task | Model | Result |
| --- | --- | --- |
| 2 | Window ridge regression | RMSE 70.76 kW, R² 0.9083 |
| 2 | SR-LSTM (ours) | RMSE 73.00 kW, R² 0.9024 (best on validation, 82.30 kW) |
| 3, Setting A | CRNN-CTC | exact match 96.15 % |
| 3, Setting B | best baseline (CRNN-CTC) | exact match 72.10 % |
| 3, Setting B | RSTA-GRU (ours) | exact match 82.05 % |

## Layout

```
configs/                 one YAML file per experiment group
  task2.yaml             SR-LSTM, its attention, direct-head and scheduled-sampling variants
  task3_setting_a.yaml   Task 3 baselines on the oracle crop (and the example-figure model)
  task3_setting_b.yaml   Task 3 baselines on the whole image (and the example-figure model)
  task3_setting_*_r2l.yaml  right-to-left decoders for the rescoring analysis
  task3_rsta_gru.yaml    RSTA-GRU (ours)
src/dl_final_prj/        library code
  electricity.py         data audit, hourly aggregation, windows, features, splits
  svhn.py                SVHN parsing, splits, image caches, augmentation
  ts_models.py           SR-LSTM and its decoder variants
  ocr_models.py          Task 3 recognizers, beam search, CTC decoding, rescoring
  baselines.py           persistence, seasonal naive and ridge baselines
  metrics.py             R², NSE, MAE, RMSE, sequence and digit-regression metrics
  engine.py              resumable training loop with early stopping
  fast.py                wrappers over the Rust extension, each with a NumPy reference
rust/dlfast/             Rust extension for the CPU hot paths (table parsing, image letterbox,
                         edit distance)
scripts/                 command-line entry points (below)
tests/                   unit and smoke tests
docs/report/             report sources (Markdown subset) and the built .docx and .pdf
docs/figures/            report figures and draw.io sources
```

## Setup

```bash
uv sync --dev        # Python 3.12, builds the Rust extension (needs cargo)
uv run pytest        # about 5 minutes on CPU
```

Put the raw data in `data/raw/uci_electricity/LD2011_2014.txt` and
`data/raw/svhn/{train,extra,test}/` (the SVHN Format 1 archives with `digitStruct.mat`).

## Reproduce the report

```bash
# 1. data caches and manifests (results/manifests)
uv run python scripts/prepare_data.py
uv run python scripts/prepare_svhn_whole.py --config configs/task3_setting_b.yaml
uv run python scripts/prepare_svhn_whole.py --config configs/task3_rsta_gru.yaml

# 2. Task 2, baselines and the neural models, seeds 0 1 2
uv run python scripts/run_baselines.py
for m in seq2seq seq2seq_attention direct_heads sched_sampling; do
  for s in 0 1 2; do uv run python scripts/run_ts.py --model $m --seed $s; done
done

# 3. Task 3, for every model of a config and seeds 0 1 2
uv run python scripts/run_ocr.py --config configs/task3_setting_a.yaml --model cnn_attention_gru --seed 0 --nbest
uv run python scripts/run_ocr.py --config configs/task3_setting_b.yaml --model crnn_ctc_whole --seed 0
uv run python scripts/run_ocr.py --config configs/task3_rsta_gru.yaml --model rsta_gru --seed 0
#    decoding analysis (needs the right-to-left runs of task3_setting_*_r2l.yaml)
uv run python scripts/rescore_task3.py --root results --model cnn_attention_gru \
    --r2l-model cnn_attention_gru_r2l --seeds 0 1 2

# 4. tables, figures and the report
uv run python scripts/export_metrics.py          # results/metrics/*.csv
uv run python scripts/best_run_report.py         # fills the result tables of docs/report
uv run python scripts/make_report_figures.py     # data figures in docs/figures
uv run python scripts/make_examples_figure.py    # attention examples
uv run python scripts/make_drawio.py             # Figure 1 (the two model diagrams are draw.io files)
uv run python scripts/build_report.py            # docs/report/DL_Final_Group12_Report.docx
```

Each run writes `results/runs/task{2,3}/<model>/seed<k>/` with `metrics.json`, `spec.json`,
`history.json`, the predictions and the checkpoint. A finished run is skipped unless `--force`
is given, and an interrupted run resumes from its checkpoint. `--smoke` trains two epochs on a
small subset for a quick check.

The baselines of Task 3 ran on an NVIDIA A100 and the other runs on an RTX 4090. One Task 3
run takes about 20 to 40 minutes on these GPUs, and one Task 2 run a few minutes.
