# ChibiGPT

ChibiGPT is an educational decoder-only Transformer language model built from scratch with PyTorch.

The initial goal is English text continuation through next-token prediction. A later instruction-tuning stage can teach the model to respond to prompts and behave more like an assistant.

## Principles

- Train from random initialization; do not load pretrained model weights.
- Keep the architecture and training code understandable.
- Track validation loss and inspect generated samples.
- Keep datasets, tokenizer artifacts, and checkpoints out of Git.
- Start small and scale only after measuring VRAM use.
- Track provenance and licensing separately for every training source.

## Hardware target

Windows 11, NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM, and 16 GB system RAM.

## Setup

In PowerShell, from this project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build using the official selector:
[PyTorch installation selector](https://pytorch.org/get-started/locally/) (Windows / Pip / Python / CUDA).

Then install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify CUDA:

```powershell
python -m src.check_gpu
```

## Corpus and source policy

No training corpus is bundled. Add legally reusable English `.txt` files to `data/raw/`.
The project accepts eligible works from **Project Gutenberg, Wikisource, and other clearly
licensed or public-domain sources**. A platform's presence of a work is not, by itself,
proof that the particular text, edition, translation, notes, or illustrations may be reused.

Before adding a work:

1. Verify the underlying work's copyright status in the jurisdictions relevant to your use.
2. Inspect the exact source page and any work-specific license or rights notice.
3. Record author, title, source URL or identifier, edition/translator, access date, license or
   public-domain basis, and any cleaning performed in [Sources.md](Sources.md).
4. Keep attribution and ShareAlike obligations where the specific source requires them.
5. Exclude modern introductions, annotations, translations, illustrations, and editorial
   contributions unless their rights are independently clear.

See [DATA_LICENSES.md](DATA_LICENSES.md) for the project's data policy and source-specific notes.
This is project documentation, not legal advice. When uncertain, do not add the text until
its reuse status has been checked.

### Importing modern English from Common Voice

ChibiGPT includes an importer for Mozilla's text-only Common Voice Text Language
Identification dataset (CC0-1.0). Download the dataset from the
[Mozilla Data Collective dataset page](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882),
extract `mcv_text_lid.tsv`, then run:

```powershell
python -m src.import_common_voice --input "C:/path/to/mcv_text_lid.tsv"
```

You can also preserve the TSV's exact `source` labels instead of flattening them:

```powershell
python -m src.import_common_voice --input "C:/path/to/mcv_text_lid.tsv" --split-by-source
```

This writes one UTF-8 text file per source label under
`data/experiments/common_voice_by_source`, plus a `manifest.json` containing the
exact labels, filenames, sentence counts, dataset provenance, and recorded dataset
license. Existing source-separated files in that output directory are overwritten
when the same labels are imported again; use a clean directory if you want to retain
an earlier snapshot.

For the first curated pass, use an explicit allowlist of the three book files whose
cleaning was already recorded in `Sources.md`:

```powershell
python -m src.prepare_data --input-dir data/raw --include-input-file "Alice's Adventures in Wonderland.txt" --include-input-file "The Adventures of Sherlock Holmes.txt" --include-input-file "The Wonderful Wizard of Oz.txt" --vocab-size 4096 --output-dir data/experiments/processed-literary --tokenizer tokenizer/literary-tokenizer.json
```

This creates a small literary-only baseline, not a modern conversational corpus.
The other four book files still need their cleaning reviewed. All seven exact
Project Gutenberg edition notices also need to be checked before redistributing
the source texts or model artifacts. The allowlist only controls which local files
are selected; it does not certify their legal status.

The source-separated Common Voice files should remain excluded for now. In the
current English import, the source analysis found that about 91.6% of rows were
labelled `wiki`; source labels such as `sentence-collector` are provenance hints,
not evidence that the underlying works are cleared for reuse. Do not add a
Common Voice label until its upstream sources and applicable rights have been
reviewed. After review, add exact labels using repeatable
`--include-common-voice-source` arguments alongside the local file allowlist.

The explicit file allowlist also prevents the flattened
`Common Voice English.txt` file from being included accidentally. Without
`--include-input-file`, the legacy default still includes every `.txt` file
under `data/raw`; the preparation command prints a warning when it detects the
flattened Common Voice file.

The importer keeps rows with `lang=en`, writes
`data/raw/Common Voice English.txt`, and records source/license/count metadata in a
sidecar JSON file. It does not download the dataset automatically. Inspect the resulting
English text before training; this dataset was designed for language identification and
currently contains only scripted English rows according to the source analysis.

For a deliberately broad experiment, you can still process every raw text file:

```powershell
python -m src.prepare_data --input-dir data/raw --vocab-size 4096
```

This legacy all-files mode includes every `.txt` file in `data/raw`, including
the flattened Common Voice import if it is present. It prints a warning in that
case. Prefer the explicit `--include-input-file` allowlist above for curated
experiments; do not use all-files mode unless you have reviewed every included
source and intentionally want its weighting.

The splitter holds out a tail segment from **each source file independently**, preferring
paragraph boundaries. This makes validation represent all source books rather than only the
last alphabetically sorted file. The tokenizer is trained only on the combined training
portions.

This creates `tokenizer/tokenizer.json` and
`data/processed/{train.bin,val.bin,metadata.json}`.

## Model configurations

The repository keeps multiple model sizes as separate JSON configurations:

- `configs/small.json`: the original 12.3M-parameter baseline.
- `configs/medium.json`: 8 layers, 8 attention heads, 512 embedding dimensions,
  and a 512-token context window (about 27.6M parameters with the current
  tied-embedding architecture).

Both configurations use the same 4,096-token vocabulary. The medium model can
therefore use the existing processed dataset and tokenizer **provided they are
still the matching 4,096-token pair**. It does not need to retrain the tokenizer.
Its weights and checkpoints are not compatible with the small model, so always
use a separate output directory and start it from random initialization.

The project includes an automated hardware benchmark. It tests micro-batch sizes
with a fixed effective batch size, measures training throughput and peak VRAM,
caps the PyTorch CUDA allocator at 90% of device memory, skips out-of-memory
candidates, and recommends the fastest candidate within that budget. It does not
tune learning rate, model size, or data quality, and its short-run result is a
starting point rather than a guarantee.

Run it from PowerShell:

```powershell
.\scripts\benchmark.ps1
```

Choose a model configuration explicitly when needed:

```powershell
.\scripts\benchmark.ps1 -ModelConfig "configs/medium.json"
```

The default tests micro-batches 1, 2, 4, 8, 16, 32, and 64 (where they divide the
effective batch size of 64), with 3 warmup steps and 10 measured steps per
candidate. Results are saved to `benchmark-results/latest.json`, which is
ignored by Git. Adjust `-EffectiveBatchSize`, `-WarmupSteps`, and
`-BenchmarkSteps` for different experiments. If a candidate runs out of
memory, it is skipped; the script does not change your training configuration
or touch checkpoints.

The earlier RTX 5060 Laptop GPU measurements found micro-batch 16 with
accumulation 4 fastest for the small model. Re-run the benchmark for each model
configuration and hardware setup.

Example medium-model smoke test:

```powershell
python -m src.train --model-config configs/medium.json --batch-size 16 --gradient-accumulation-steps 4 --max-steps 100 --eval-interval 50 --eval-batches 10 --sample-tokens 0 --out-dir checkpoints-medium-smoke
```

If CUDA runs out of memory, retry with batch size 8 and accumulation 8, keeping
the effective batch size at 64. Do not resume a small-model checkpoint into the
medium model.

## Training

Start with a short GPU smoke test before attempting longer training:

```powershell
python -m src.train --max-steps 50 --eval-interval 25 --eval-batches 10
```

The training script automatically selects CUDA when available and chooses BF16
when the GPU supports it, otherwise FP16. CPU runs use FP32. On CUDA, the token
arrays are preloaded onto the GPU by default so random batches do not require a
NumPy/memory-map read and a host-to-device copy every microstep. Use
`--no-preload-data` to disable this if device memory is constrained, or
`--preload-data` to force it on another device. The script reports training
tokens/second and peak CUDA memory at evaluation intervals.

It uses AdamW (fused on CUDA), linear learning-rate warmup, cosine decay,
gradient accumulation, gradient clipping, and periodic train/validation loss
estimates. Increase the micro-batch size only after checking peak VRAM; a larger
micro-batch can improve GPU utilization, while gradient accumulation controls
the effective batch size.

Checkpoints are written to `checkpoints/latest.pt` and `checkpoints/best.pt`.
To resume an interrupted run, use the same `--max-steps` value and the same
output directory:

```powershell
python -m src.train --max-steps 500 --eval-interval 100 --eval-batches 20 --out-dir checkpoints-500 --resume
```

The step limit is the total target step, not an additional number of steps.
**Do not increase `--max-steps` when resuming yet:** the current learning-rate
schedule is tied to the original target and does not safely extend itself.
For a longer experiment, start a fresh run in a separate output directory.
Use `--device cpu` or `--precision fp32` to override automatic selection.
Generated samples are printed at each evaluation; use `--sample-tokens 0` to
disable sample generation.

### Evaluation

Evaluate a saved checkpoint independently of the training loop:

```powershell
python -m src.evaluate --checkpoint checkpoints-500/best.pt --eval-batches 100
```

The evaluator reports sampled train and validation loss plus perplexity, and
generates a sample from the checkpoint. The example selects the best checkpoint
from the 500-step experiment. The default checkpoint path is `checkpoints/best.pt`.
Use `--checkpoint` to select another checkpoint,
`--batch-size` to change the evaluation batch size, or
`--sample-tokens 0` to disable generation.

Loss and perplexity are estimated from randomly sampled batches, not a
full deterministic pass over every token. Use the same evaluation settings
when comparing checkpoints.

The default training configuration is intentionally longer than the initial
smoke test. The current corpus is small relative to the model, so monitor
validation loss and generated text for signs of overfitting. A falling training
loss alone does not mean the model is improving on unseen text.

## Licensing

- [LICENSE](LICENSE) covers the original ChibiGPT source code only.
- Training texts retain their own copyright status and license; they are not relicensed by
  this repository's software license.
- Do not assume that tokenizer files, checkpoints, or model weights automatically inherit
  the source-code license. Their distribution policy must be assessed against the training
  corpus provenance and applicable licenses. See [DATA_LICENSES.md](DATA_LICENSES.md).

## Security and contributions

Please read [SECURITY.md](SECURITY.md) before reporting a vulnerability and
[CONTRIBUTING.md](CONTRIBUTING.md) before submitting a change. Be respectful and follow
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Current implementation

- Custom causal Transformer with multi-head self-attention and MLP blocks
- PyTorch scaled-dot-product attention
- Tied token embedding and language-model output weights
- BPE tokenizer training and loading
- Explicit source-file allowlists, per-source corpus splitting, tokenization, and next-token batch sampling
- Common Voice TSV importer with English filtering and local provenance metadata
- GPU diagnostics and automated micro-batch/VRAM benchmark
- Training loop with mixed precision, AdamW, evaluation, sampling, and resumable checkpoints
- Unit tests for model, tokenizer, dataset, corpus splitting, Common Voice import, evaluation, and training utilities

## Commands

```powershell
pytest -q
python -m src.check_gpu
```

## Useful references

- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Hugging Face Tokenizers documentation](https://huggingface.co/docs/tokenizers/)
- [Project Gutenberg license](https://www.gutenberg.org/policy/license)
- [Project Gutenberg permissions and attribution](https://www.gutenberg.org/policy/permission.html)
- [Wikisource reuse policy](https://en.wikisource.org/wiki/Wikisource:REUSE)
- [Wikisource licensing policy](https://en.wikisource.org/wiki/Wikisource:Licensing)
- [German Copyright Act (UrhG)](https://www.gesetze-im-internet.de/urhg/)
- [Choose an open-source license](https://choosealicense.com/)

## Planned milestones

1. Verify CUDA and the GPU.
2. Prepare a clean, documented English corpus and train the tokenizer.
3. Implement a stable training loop with mixed precision and checkpoints.
4. Evaluate checkpoints with held-out loss, perplexity, and generated samples.
5. Expand and audit the corpus, then improve tokenizer coverage.
6. Build instruction examples and perform a separate instruction-tuning stage.
