# Isolated VLM smoke run

This folder is a disposable trial copy. It contains a copy of the matcher, a single 27-frame clip copied from the dataset, a small Object/Relation candidate JSON, and a separate output directory. Run the copied code here; the original source and Results folder are not inputs or outputs of the trial.

The isolated Python environment is `.venv`; it has PyTorch CPU 2.13.0, Transformers 5.22.2, and Pillow 13.0.0. The `openai/clip-vit-base-patch32` checkpoint is cached under `hf_cache`, inside this sandbox.

Command after dependencies and the CLIP checkpoint are available:

```powershell
.venv\Scripts\python.exe Scripts\vlm_concept_matcher.py `
  --dataset Dataset `
  --candidates Concepts\smoke_candidates.json `
  --output Results\smoke_output.json `
  --max-frames-per-clip 8 `
  --max-clips 1 `
  --local-files-only
```

The first run used four candidates and wrote `Results\smoke_output.json`.

## Expanded run with PyTorch output

The current copy of the matcher also supports a training data export. The expanded candidate list keeps the original four concepts and adds eight Object and Relation concepts.

```powershell
Set-Location 'D:\AI\Research\Sandbox\VLM_smoke'
$env:HF_HOME = (Resolve-Path 'hf_cache').Path
.\.venv\Scripts\python.exe -B Scripts\vlm_concept_matcher.py `
  --dataset Dataset `
  --candidates Concepts\expanded_candidates.json `
  --output Results\expanded_smoke.json `
  --training-output Results\expanded_smoke.pt `
  --device cpu `
  --max-frames-per-clip 8 `
  --threshold 0.25 `
  --local-files-only `
  --no-embedding-cache
```

The JSON records all 12 concept scores and the matches at threshold 0.25. The PT stores a tensor with a row per scored clip and a column per candidate. A single clip checks execution and output format. Measuring detection accuracy requires labeled clips.
