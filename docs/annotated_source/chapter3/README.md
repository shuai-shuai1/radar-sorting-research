# Chapter 3 isolated ModernTCN experiment

This package implements the Chapter 3 single-variable comparison without changing
`baseline/` or `twostage/`.

## Model variants

- `baseline`: archived single-scale ModernTCN (`51 + 5`).
- `block_ms`: per-block depthwise kernels `(9, 21, 51)` with learnable softmax fusion.

Both variants keep the original WVEmbs and random value masking code from
`baseline/my_datastes.py`. Stage1 priors, RCVG, attention, and late fusion are not
imported into this package.

## Isolation boundary

- Do not edit `baseline/` or `twostage/` for Chapter 3 experiments.
- `source_lock.json` fails fast if any protected Baseline or Chapter 4 source changes.
- The archived Baseline commit/blob IDs are stored as portable provenance metadata. The
  optional local bare Git archive is not required on the server.
- `targetmini` is evaluated only after checkpoint selection; it is not used for training
  or model selection.

## Server preflight

Upload the complete project directory, including `baseline/`, `twostage/`, `chapter3/`,
`训练数据集/`, and `验证数据集/`. Generated `chapter3/artifacts/` files are not required.
Do not rebuild `release_lock.json` on the server: it is the immutable identity of the
locally accepted upload package.

Install the CUDA-compatible PyTorch build required by the server first, then install the
remaining pinned dependencies if needed:

```bash
python3 -m pip install -r chapter3/requirements.txt
```

From the project root on Linux:

```bash
python3 -m chapter3.preflight --data-root "$PWD" --device cuda:0
python3 -m unittest discover -s chapter3/tests -v
```

Preflight verifies the Chapter 3 release lock, protected Baseline/Chapter 4 hashes,
full-content SHA256 for all 15 data files, dependencies, CUDA, both complete
24-block models, the `[1,1024,5,128] -> [1,1024,12]` contract, and structural
reparameterization.

`release_lock.json` also stores the expected full-data fingerprint. Training, evaluation,
result collection, and preflight all fail if an uploaded Chapter 3 file or source data file
does not match the accepted local release. Source identities normalize CRLF/LF line endings,
so an otherwise identical Windows-to-Linux transfer does not create a false mismatch.

## Official paired experiment

Run from the project root:

```powershell
py -3.11 -m chapter3.run_pair --device cuda:0
```

Linux:

```bash
python3 -m chapter3.run_pair --data-root "$PWD" --device cuda:0 --num-workers 4
```

Or run the complete preflight + tests + official pair workflow:

```bash
DATA_ROOT="$PWD" DEVICE=cuda:0 NUM_WORKERS=4 bash chapter3/run_server.sh
```

The official runner fixes seed `3407`, batch size `32`, learning rate `0.00256`,
100 epochs, and `MultiStepLR(45, 75, gamma=0.5)`. It creates separate output
directories and refuses to reuse an existing run id.

Window generation is deliberately fixed to one process. This is slower than unrestricted
Joblib parallelism but ensures that M0 and M1 receive identical random windows under seed
3407. DataLoader workers may still be increased because each worker is explicitly seeded.
The Chapter 3 adapter replaces Baseline's unpickleable local helper with an exactly
equivalent top-level function, so spawn-based workers work without modifying `baseline/`.
On Windows, `--num-workers 0` is usually faster for a small smoke run because worker startup
dominates; the Linux server command keeps `4` as its default.

## Resume an interrupted official run

After every completed epoch, training atomically replaces `<variant>/last.pth`. It contains
the model, optimizer, scheduler, AMP scaler, history, best-epoch state, data/source/code
fingerprints, and cumulative runtime. An interruption inside an epoch restarts that epoch;
completed epochs are not repeated.

Resume with the exact same run id and configuration:

```bash
RUN_ID=<original-run-id> DATA_ROOT="$PWD" DEVICE=cuda:0 NUM_WORKERS=4 \
  RESUME=1 bash chapter3/run_server.sh
```

The paired runner skips a variant that already has `final_report.json`, resumes an incomplete
variant from `last.pth`, and appends to the existing server log. Resume fails rather than
silently continuing if the experiment configuration, data fingerprint, protected-source
lock, Chapter 3 code fingerprint, model type, or convolution configuration changed.

For a non-claimable pipeline smoke run:

```powershell
py -3.11 -m chapter3.run_pair --device cpu --smoke
```

To validate the complete server shell workflow without launching the 100-epoch experiment:

```bash
RUN_ID=c3_server_smoke DATA_ROOT="$PWD" DEVICE=cuda:0 NUM_WORKERS=0 \
  SMOKE=1 bash chapter3/run_server.sh
```

`SMOKE` defaults to `0`; never set it to `1` for the official thesis experiment.

## Evaluate a checkpoint

```powershell
py -3.11 -m chapter3.evaluate --checkpoint chapter3/artifacts/runs/<run-id>/<variant>/best.pth
```

`source_lock.json` protects the Baseline and Chapter 4 files that existed before
this package was added. Any hash mismatch causes training and evaluation to stop.

## Thesis-ready outputs

Each variant produces:

- `best.pth`: checkpoint selected only by `testing_loader_mini_loss`.
- `last.pth`: epoch-boundary recovery checkpoint; it is not used for final model selection.
- `final_report.json`: Accuracy, Macro-F1, Weighted-F1, per-class precision/recall/F1,
  runtime, peak GPU memory, parameter counts, checkpoint size, and reparameterized latency.
- `training_curves.png`: train/valid/testing-mini loss and accuracy curves.
- `confusion_<split>.png`: normalized confusion matrices for all three final splits.
- `branch_weights.png`: learned `(9,21,51)` weights across all 24 blocks for Block-MS.
- `data_file_manifest.json`: portable data identity based on file size and full-content
  SHA256 for all 15 source files.

The paired directory additionally contains:

- `pair_report.json`: configuration audit, aggregate/per-class deltas, complexity comparison,
  predeclared acceptance gates, per-epoch full raw-window hashes, all-batch masked-WVEmb
  trace hashes, and the final `chapter3_claim_allowed` decision.
- `pair_comparison.png`: Accuracy, Macro-F1, parameter, and post-reparameterization latency
  comparison.

The lightweight result bundle automatically includes `support/release_lock.json`, allowing
returned reports to be tied to the exact locally validated source and data release.

Only a non-smoke 100-epoch report with `decision.chapter3_claim_allowed=true` may be used
to claim that Block-MS is independently superior to the Baseline.

## Return results for thesis analysis

After the server run, create a small result bundle without the large checkpoints:

```bash
python3 -m chapter3.collect_results --run-id <run-id> \
  --server-log chapter3/artifacts/server_logs/<run-id>.log \
  --preflight-report chapter3/artifacts/preflight_<timestamp>.json
```

Upload the generated `chapter3/artifacts/<run-id>_results.zip` for the Chapter 3 result
audit and thesis writing. Keep both `best.pth` checkpoints on the server for later
reevaluation; they are intentionally excluded from the lightweight bundle.
