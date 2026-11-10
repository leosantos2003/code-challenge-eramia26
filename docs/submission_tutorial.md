# Generating the submission

Step-by-step for the event day: Bruno's entry (`eramia-II`), fixed threshold 0.168 by default, `--cura 6` only if the organisers allow it. Rehearsed end to end on Nov 9, 2026 (about 4 s per run, both versions passed the format checks).

## What you submit

1. `submissao.csv` with exactly `id,prob,desfecho`, one row per test record.
2. `dist/eramia-II.zip` with the source code and `docs/solucao.md` (rules, section 7).

## Which machine

Use **Bruno's Linux machine**, the one his reference fits and rehearsals came from. If it isn't available, any Linux machine with `uv` works, after the machine check below.

| Machine | Status |
| --- | --- |
| Bruno's Linux machine | Reproduces his saved fits exactly. **Preferred.** |
| Another Linux machine with `uv` | Expected to match; confirm with the machine check |
| Augusto's Windows machine | Rehearsed and working, but probabilities differ by up to ~0.027 from Linux, which moved one patient across the threshold in one check. No `zip` in Git Bash. **Fallback only.** |

Decide the machine before the event and don't switch on the day. One patient decides LR−, so the machine is part of the model.

## Before the event

From inside the `eramia-II` folder:

```bash
git pull
uv sync
uv run python experiments/09_rehearsal.py
```

The rehearsal runs five holdouts of 1,605 labelled rows through `predict.py` and `score.py`. Each line should show AUC around 0.72–0.76, 1–17 predicted cura and `single threshold: True`. It takes about 30 s.

### Machine check

Run this on the chosen machine and on Bruno's, then compare the printed lines. They should be identical. If they differ, use Bruno's machine.

```bash
uv run python -c "import pandas as pd; d=pd.read_csv('data/final_treino_val.csv'); d.head(1605).assign(DESFECHO=float('nan')).rename(columns={'ID':'id','DESFECHO':'desfecho'}).to_csv('check_teste.csv', index=False)"
uv run python predict.py check_teste.csv check_sub.csv
uv run python -c "import pandas as pd, hashlib; s=pd.read_csv('check_sub.csv'); print(int((s.desfecho==0).sum()), 'cura |', hashlib.sha256(s.to_csv(index=False).encode()).hexdigest()[:16])"
```

This check file uses training rows, so the cura count is not meaningful; only whether the two machines agree. Delete `check_teste.csv` and `check_sub.csv` afterwards.

## At the event

1. **Save the organisers' file** as `data/teste.csv`.

2. **Generate the submission.** Use exactly one of these:

   ```bash
   # Default: fixed threshold 0.168
   uv run python predict.py data/teste.csv submissao.csv

   # Only if the organisers said yes to the count rule (exactly 6 cura)
   uv run python predict.py data/teste.csv submissao.csv --cura 6
   ```

   It prints how many rows got desfecho 0. Around 5–8 is expected with 0.168, and exactly 6 with `--cura 6`. It stops with an error if the file breaks a format rule (columns, ids, prob in [0, 1], labels not reproducible from prob with one threshold).

3. **Build the zip:**

   ```bash
   ./make_zip.sh
   ```

   If it says `zip: command not found` (for example in Git Bash on Windows), run this instead from the same folder:

   ```bash
   mkdir -p dist
   git ls-files -- README.md requirements.txt src experiments predict.py pyproject.toml uv.lock docs/solucao.md docs/design docs/journal.md results/runs.csv score.py .python-version data/final_treino_val.csv | uv run python -c "import sys,zipfile; z=zipfile.ZipFile('dist/eramia-II.zip','w',zipfile.ZIP_DEFLATED); [z.write(l.strip()) for l in sys.stdin if l.strip()]; z.close(); print('dist/eramia-II.zip')"
   ```

4. **Submit** `submissao.csv` and `dist/eramia-II.zip`.

## Rules for the day

- **Submit what `predict.py` wrote,** even if the count looks surprising, including 0. Changing the threshold after seeing `teste.csv` would mean choosing it on the test file, which section 3 of the rules reserves for the training set.
- **Choose between 0.168 and `--cura 6` only by the organisers' answer.** No answer means 0.168.
- **Don't edit `predict.py`, `src/eramia/final.py` or the data file on the day.**
- **If `predict.py` warns about library versions,** run `uv sync` again rather than installing packages by hand.

## If something goes wrong

| Problem | Fix |
| --- | --- |
| `uv: command not found` | Install uv (`pip install uv` or the installer at docs.astral.sh/uv), then `uv sync` |
| Version warning from `predict.py` | `uv sync`, then run again |
| `FileNotFoundError` for the test file | Check the path; save it as `data/teste.csv` |
| Format error from `predict.py` | Don't patch the output. Check the test file has an `id` column and the same 26 predictors as training |
| `zip: command not found` | Use the Python zip command in step 3 |
| Odd characters (`�`) in the console | Display only (Windows encoding); the file is fine |
| Nobody from the team can run it | Send `dist/eramia-II.zip`. Its `README.md` tells the organisers how to run it with pip or uv |
