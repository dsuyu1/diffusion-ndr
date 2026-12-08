# Diffusion imputation for intrusion detection under telemetry loss

CSCI 6379 (Intro to Deep Learning, Fall 2026, UTRGV) final project, Team 01: Damian Villarreal, Edwin Serna.

Code version `run9`, the version that produced the sealed test results in the report. No data or results are included: CTU-13 is downloaded from the Stratosphere Laboratory (see below), and every run writes to `results/` and `work/`, which are git-ignored.

Report reproduction:

- Sealed test (seed 0): `python -m src.run_cv --root . --config configs/final.yaml --conditions neural --neural saits,csdi --final --unseal_test --run_id final_nn`, the same with `--label activity --run_id final_nn_act`, then `python -m src.final_report --root . --period final_nn --activity final_nn_act`.
- Training seeds 1 and 2: `notebooks/01_paper_extras_seeds.ipynb` copies the code, applies `tools/patch_seed.py` (adds `--model_seed`, which changes only training randomness; every edit is an asserted string replacement) and reruns the sealed test with `--neural saits`. Part A of the notebook also writes the per-capture tables used in the report.

---

# diffusion_ndr: pilot pipeline

Pilot code for "Diffusion Imputation for Intrusion Detection Under Telemetry Loss" (plan v2).

This stage covers the data audit, the episode gate, the feature grid, chronological splits, telemetry loss masks, tree baselines and the metrics. GRU-D, SAITS and CSDI come next and plug into the same grid, masks and metrics (see "Next step" at the end).

Everything was tested end to end on synthetic TON_IoT-like data (`src/synth.py`). **Synthetic results are only a plumbing check, not findings.**

---

## Layout

| Path | What it does |
| --- | --- |
| `configs/pilot.yaml` | Every setting in one place. Explained below. |
| `src/io_ton.py` | Reads TON_IoT CSVs and shrinks each one to compact numeric columns. |
| `src/audit.py` | Week 1 audit: file hashes, schema, label checks, segments, episodes, split cuts, gate. |
| `src/splits.py` | Episodes, collection segments, chronological cuts, window validity. |
| `src/aggregate.py` | Builds the per (victim host, minute) feature grid. Defines the feature groups. |
| `src/prepare.py` | Runs aggregation and attaches split labels. Writes `work/grid.pkl`. |
| `src/masking.py` | Random, log stream (M1), sensor (M2) and attack correlated (M3, evaluator only) masks. |
| `src/summaries.py` | Window summaries for tree models, median and forward fill, tensor windows for neural models. |
| `src/models.py` | Gradient boosted trees with native missing value handling. |
| `src/metrics.py` | Threshold at target FPR, recall, false benign, episode detection and delay, episode bootstrap. |
| `src/run_pilot.py` | Runs the pilot experiment and writes all results. |
| `src/synth.py` | Synthetic TON_IoT-like data for dry runs. |
| `src/ctu13.py` | CTU-13 loader, audit, gate and per host grid (primary dataset). |
| `src/synth_ctu13.py` | Synthetic CTU-13-like captures for dry runs. |
| `configs/ctu13.yaml` | CTU-13 scenarios, families, splits, folds and experiment settings. |
| `src/run_cv.py` | Rotating fold evaluation with cross fitted thresholds (main CTU-13 runner). |
| `hpc/cv.sbatch` | Slurm job template for `run_cv`. |
| `tests/test_checks.py` | Minimum correctness checks from the plan. |
| `hpc/pilot.sbatch` | Slurm job template. |
| `notebooks/00_pilot_colab.ipynb` | Thin Colab driver that calls the same modules. |

Folders created at run time (keep them out of git): `data_raw/`, `work/`, `manifests/`, `results/`.

---

## Setup

### Colab

Unzip the project into Drive, for example `MyDrive/diffusion_ndr`, then open `notebooks/00_pilot_colab.ipynb`. It runs the same commands listed below.

### HPC cluster

```bash
cd /path/to/diffusion_ndr
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- `python -m venv .venv` creates an isolated Python environment inside the project, so nothing touches the system Python or other projects.
- `source .venv/bin/activate` switches the current shell to that environment. You need to do this again in every new shell and in the job script.
- `pip install -r requirements.txt` installs the pinned minimum versions listed in that file.
- If your site expects `module load python/3.x` first, run that before creating the venv so the venv uses the supported interpreter.

The pilot needs only CPU. Tree models do not use the GPU. Request a GPU only for the next step (neural models).

To submit the pilot as a job, edit the REPLACE values in `hpc/pilot.sbatch`, then from the project folder:

```bash
mkdir -p logs
sbatch hpc/pilot.sbatch
squeue --me
```

- `mkdir -p logs` has to come first because Slurm opens the `--output` and `--error` files before the script runs; a missing folder makes the job fail silently.
- `sbatch` queues the job and prints its job ID. `squeue --me` shows your queued and running jobs.
- The job runs the correctness checks first, so a broken environment fails fast instead of after an hour.

Tested in a sandbox with Python 3.13, pandas 3.0, numpy 2.5 and scikit-learn 1.9. Colab and most clusters ship pandas 2.x; run Step 0 first to confirm everything passes there too.

---

## Step 0: run the correctness checks

```bash
python -m tests.test_checks
```

- `python -m tests.test_checks` runs the file as a module from the project root, which is what makes `from src... import` work. Running `python tests/test_checks.py` directly would fail to find `src`.
- It builds tiny grids in memory and checks: masks never change observed values and hit their target fraction, outages hide whole log groups or whole rows, masks reload exactly from disk, cuts never split an episode, windows never cross a block, summaries ignore anything after t+L, forward fill never crosses hosts, the threshold respects the target FPR, and a hand labeled toy example gives the expected recall, false benign, FPR, episode detection and delay.
- Expected output: `25/25 passed`. Rerun after any change to `src/`.

## Optional dry run on synthetic data

```bash
python -m src.synth --out data_raw --days 8
```

- Writes three files named like the real ones (`Network_dataset_1..3.csv`) with the TON_IoT columns, '-' tokens, attacker IPs 192.168.159.30 to .39, a 3 hour collection gap and four attack families.
- Use a separate copy of the project folder for this, or delete `data_raw/`, `work/`, `manifests/` and `results/` before switching to the real data, so files never mix.

## Step 1: get the real data

- Download the **processed network CSVs** from the official TON_IoT page (not the `Train_Test_datasets` folder; that sample has no usable timeline).
- Put them in `data_raw/`. Check the real file names; if they differ from `Network_dataset_*.csv`, change `data.raw_glob` in the config.
- Keep the downloaded archive and never edit the CSVs.

## Step 2: audit and episode gate

```bash
python -m src.audit --root . --config configs/pilot.yaml
```

- `--root .` means "the project folder is the current folder". All relative paths in the config resolve against it.
- `--config` points to the settings file. Copy it (for example `configs/pilot_gap60.yaml`) when you want to try other settings, so each result stays traceable to the exact config.
- `--no_hash` skips the sha256 step for a quick first look. Run once without it before any real experiment so the hashes land in the manifest.

What it prints and writes (in `manifests/`):

- **Episodes per type and split** with a `passes` column. A family passes with at least `min_episodes_per_family` episodes and at least one each in train, val and test.
- **Gate overall pass**: true only if at least one family passes and the passing families have at least `min_test_episodes` test episodes.
- **Sensitivity** table: episode counts at 10, 30 and 60 minute gaps. If counts change a lot between gaps, look at `episodes_timeline.png` before choosing the gap.
- **Attacker IP shares**: if both are close to 1.0, IP identity alone predicts the label. That is expected here and is why IPs are never model inputs.
- `split_cuts.json`: the cut times every later step uses. Cuts are moved so they never fall inside an episode.
- `files.csv`, `raw_schema.csv` (look at `dash_tokens` per column), `segments.csv`, `episodes.csv`, `audit_summary.json`.

If the gate fails: try the sensitivity gaps, drop failing families, or move to the backup dataset (plan v2, Section 2). Record the decision in your notes before training anything.

The audit also caches the compact records to `work/records.pkl` so the next step does not reread the CSVs.

## Step 3: build the grid

```bash
python -m src.prepare --root . --config configs/pilot.yaml
```

- Builds one row per (victim host, minute) for every minute of every collection segment, 16 features in 4 log groups, the interval label, attack type and episode ID, and the split name.
- Prints rows and attack intervals per split and per type. If an attack family has very few intervals in val, its pilot numbers will be noisy.
- Writes `work/grid.pkl` and `manifests/grid_info.json` (hosts, features, groups, counts).

## Step 4: run the pilot

```bash
python -m src.run_pilot --root . --config configs/pilot.yaml --quick
python -m src.run_pilot --root . --config configs/pilot.yaml
```

- `--quick` runs L=0 with one mask realization. Use it to check that the run completes on the real grid and to time it.
- Without `--quick` it runs every delay in `windows.delays` and `masks.realizations` realizations per condition.
- `--unseal_test` evaluates on the test block instead of val. Do not use it until the design is frozen. The pilot reports val only.
- `--run_id NAME` names the output folder; by default it is `pilot-<UTC time>`.
- On the 136k row synthetic grid the full run took about 2.5 minutes on 2 CPUs. Expect several times that on the real grid.

### Methods

| Name | Training data | Input at evaluation | Threshold |
| --- | --- | --- | --- |
| `ref_complete` | complete train windows | complete data | cal, complete data |
| `fixed_median` | same detector as above | gaps filled with training medians | same as `ref_complete` |
| `fixed_ffill` | same detector | gaps forward filled within host block, then median | same as `ref_complete` |
| `fixed_interp` | same detector | gaps linearly interpolated inside the window t-29 .. t+L (anchor: last value before the window, same block); trailing gaps carried forward | same as `ref_complete` |
| `fixed_native` | same detector | NaN passed straight in | same as `ref_complete` |
| `practical_gbdt` | complete + label independent corrupted train windows (outages up to 15 min, 15%) | NaN, missing fractions, observation age | cross fitted on its own corrupted copy |
| `practical_long` | same, with outages of 5 to 60 min at 25% to 30% (`masks.extra_practical`) | same | cross fitted on its own corrupted copy |
| `practical_long_carry` | same masks as `practical_long` | same, plus last value and age carried up to `windows.carry_max` (240) minutes | cross fitted on its own corrupted copy |

- The three `fixed_*` methods are the controlled comparison: detector and threshold stay fixed and only the gap filling changes. CSDI and SAITS will join this group. Set `eval.fixed_calibration: corrupted` to recalibrate each fill method instead.
- `practical_gbdt` is the direct missing data predictor, the baseline that diffusion has to beat. `practical_long` (run_cv only) is the same model trained on the long outages it is tested on, so a win over the practical baseline cannot be blamed on a training mismatch.
- `practical_long_carry` (run_cv only) differs from `practical_long` only in two extra columns per feature, `__last_long` and `__age_long`. The history summaries stop at 30 minutes, so in a longer outage the practical model sees no value at all while forward fill keeps one. If `practical_long_carry` closes the gap to forward fill, that cap was the reason. The fixed detector never sees these columns, so fixed method numbers are unchanged.
- `fixed_interp` (run_cv only) is the cheap two sided fill. At L=0 it equals forward fill at the decision minute and only differs on gaps that closed inside the history. At L>0 it can see the far side of a gap, which is the same advantage CSDI has, so it is the fair comparator for CSDI at L>0. It reads nothing after t+L.

### Diagnostics

- `identity_auc`: a model that sees only host ID and time of day. Well above 0.5 means hosts or schedules alone carry label information in this testbed. That is a warning to report, and a reason to check results per host.
- `mask_only_auc`: a model that sees only the missingness pattern under each condition. For label independent masks it should scatter around 0.5 across realizations. For M3 (attack correlated) it will rise, which is the point of reporting it.

### Outputs in `results/<run_id>/`

- `summary.csv`: mean and std across realizations of recall, FPR, false benign fraction, episode detection rate and AUC, per delay, condition and method.
- `metrics.csv`: one row per (L, condition, realization, method) with the threshold, all metrics and episode bootstrap intervals for recall and FPR.
- `per_type_recall.csv`: recall per attack family. Use the `complete` rows for the **detectability gate** (families with recall above 0.95 or below 0.2 are boundary cases).
- `mask_stats.csv`: realized hidden fraction overall and by class on the evaluation block.
- `diagnostics.csv`, `masks/*.npz` (exact test masks, reused by the neural models), `predictions_L*.npz` plus `predictions_L*_meta.csv.gz` (per window scores), `run_record.json` (config, environment, cuts, audit summary, code commit).

---

## CTU-13 (primary dataset)

TON_IoT failed the episode gate (each attack family runs once, in sequence), so CTU-13 is now the primary dataset. TON_IoT stays as a secondary stress test. The CTU-13 path reuses the masks, summaries, models, metrics and `run_pilot`; only the loader and splits are new.

### Get the data

The Colab notebook has a download cell. To do it by hand: for each capture ID 42 to 54, open `https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-<ID>/detailed-bidirectional-flow-labels/` and save the `.binetflow` file into `data_raw/ctu13/<ID>/`. The PCAPs and `.biargus` files are not needed.

### Build the grid

```bash
python -m src.ctu13 --root . --config configs/ctu13.yaml --no_hash
```

- Reads each capture twice in chunks: first only the label and address columns, to find the hosts the labels describe (infected and normal), then the flows that touch those hosts. Chunked reading (`data.chunksize`) keeps memory low; lower it if Colab runs out of RAM.
- Prints one row per scenario: minutes, infected and normal hosts, botnet and normal flows, and whether it is usable (long enough for one window, both host roles present).
- Gate: every family in val and test must have a usable train scenario, and every split must have at least one usable scenario.
- Writes `work/grid.pkl`, `manifests/grid_info.json` (with the CTU-13 feature groups), `manifests/ctu13_scenarios.csv`, `manifests/episodes.csv` and `manifests/audit_summary.json`. This replaces the TON_IoT grid; rerun `src.prepare` with `configs/pilot.yaml` to switch back.

### Run the pilot

```bash
python -m src.run_pilot --root . --config configs/ctu13.yaml --quick --run_id ctu_quick
python -m src.run_pilot --root . --config configs/ctu13.yaml --run_id ctu_full
```

Same outputs as before. `run_pilot` reads the feature groups from `grid_info.json`, so M1 now hides one traffic direction at a time.

### Rotating folds with cross fitted thresholds (main CTU-13 evaluation)

```bash
pip install lightgbm            # optional, much faster; used automatically by backend: auto
python -m src.run_cv --root . --config configs/ctu13.yaml --quick --run_id cv_quick
python -m src.run_cv --root . --config configs/ctu13.yaml --run_id cv_full
```

- `--quick` runs L=0, one mask realization and only the dev folds. Use it to check timing.
- Without `--quick` it runs every delay, every realization, the dev folds and the novel family folds.
- `--final --unseal_test` trains on all non sealed scenarios and evaluates the sealed ones (2 and 4). Run it once, after every design choice is frozen.
- On the cluster: `hpc/cv.sbatch` (same pattern as `hpc/pilot.sbatch`; create `logs/` first).

How it works (config section `cv` in `configs/ctu13.yaml`):

- **Dev folds** hold out one scenario whose family also appears in training (Neris 1 and 9, Rbot 3 and 10) and train on every other non sealed scenario.
- **Novel family folds** hold out a family never seen in training (6, 8, 12, 13). They answer a different question (unseen botnets), so they are summarized separately.
- **Sealed test**: scenarios 2 and 4 are never touched by dev or novel folds.
- **Cross fitted thresholds**: inside each fold the training scenarios are split into `cal_inner_groups` groups; models are refit without each group and score its benign windows; the pooled scores set the threshold at the target FPR. The held out scenario never affects its own threshold. Fill methods share the detector's threshold (controlled comparison); `practical_gbdt` is calibrated on corrupted data.
- **recall_oracle**: recall at a threshold set on the evaluated scenario's own benign scores. Not deployable; it shows how much of a recall gap is ranking and how much is calibration.
- **Medians for filling** are recomputed from each fold's training rows.

Outputs in `results/<run_id>/`:

- `cv_summary.csv`: per fold type, delay, condition and method, the mean across folds of AUC, recall, FPR, oracle recall and host detection rate, plus `auc_min`, `fpr_max` and `n_folds`. Realizations are averaged within a fold first, so each scenario counts once.
- `fold_metrics.csv`: one row per fold, delay, condition, realization and method.
- `diagnostics.csv`: identity AUC (IP and time of day) and mask only AUC per fold.
- `mask_stats.csv`, `masks/*.npz`, `run_record.json` (includes which model backend ran).

### Stress conditions, loss sweep and the delay fix

```bash
python -m src.run_cv --root . --config configs/ctu13.yaml --conditions stress --run_id cv_stress
python -m src.run_cv --root . --config configs/ctu13.yaml --conditions sweep --run_id cv_sweep
```

- `--conditions NAME` picks `masks.condition_sets.NAME` from `configs/ctu13.yaml` instead of the default `masks.conditions`. `complete` is always added. Everything else (folds, cross fitted thresholds, sealed test) is unchanged.
- **stress**: sensor outages of 15, 30 and 60 minutes at 30% and 50% target loss; a 30 minute direction (M1) outage at 50%; and two M3 conditions where infected hosts lose more telemetry than normal hosts (`frac_attack` 0.5 or 0.7 against `frac_benign` 0.2 or 0.15). `M2_s15_f30` is the control for M3: same outage length, similar overall loss, no link to attacks.
- **sweep**: 15 minute sensor outages at 10%, 30%, 50% and 70%, for a degradation curve.
- `practical_gbdt` is trained on outages of at most 15 minutes at 15%, so 30 and 60 minute outages are unseen durations for it. `practical_long` has seen them. Report both: the gap between them measures how much the practical baseline depends on matching the training loss.
- Long outages overshoot their target fraction (an outage cannot be cut short). Read the realized fraction, overall and by class, in `mask_stats.csv`; the plot's x axis is the target.
- M3 uses labels and is evaluator only (`masking.stress_attack_correlated`). Its mask only AUC will be well above 0.5 by design; that is the shortcut warning the plan asks for.
- Extra outputs: `stress_curves.csv` (means across folds for each loss setting) and `stress_curves.png` (recall at matched FPR against target loss, dev folds, one panel per outage length and delay; M1 and M3 rows are in the CSV only).

**Delay fix (`windows.summary_mode`)**: with `split` (default), history features always describe the 30 minutes before the decision, exactly as at L=0, and the L minutes after it become separate `__post_mean`, `__post_max`, `__post_end` and `miss_<group>__post` features. Waiting can only add information. `joint` reproduces runs 1 to 3 (one window from t-29 to t+L). The two are identical at L=0.

### Matched rows and the activity label

- **Matched rows** (`eval.matched_rows: true`, default): every delay is scored on the decisions that are valid at the largest configured delay. Before this, L=15 dropped the last 15 minutes of each block and L=0 did not, so the two were scored on different minutes. `--quick` also uses the matched rows, so its L=0 numbers equal the L=0 numbers of a full run.
- **Activity label** (`--label activity`, or `eval.label`): an infected host is attack only in minutes with botnet flows, instead of from its first to its last botnet flow. Needs the `bot_flows` column, so rebuild the grid once with `src.ctu13`.
  - Why: under the period label an infected host is attack for hours, so carrying the last value forward is close to the right guess. The activity label removes that advantage and tests whether forward fill wins for the right reason.
  - `eval.activity_quiet: benign` (default) counts an infected host's quiet minutes as benign, so a detector that keeps alerting during quiet minutes pays in FPR. `exclude` leaves them out of training and evaluation.
  - M3 masks still follow the infection period: the attacker blinds the hosts it controls, whether or not they are sending at that minute.

### Neural imputers (SAITS, CSDI) and the hidden or observed split

```bash
pip install pypots          # Colab with a T4 GPU; not needed for anything else
python -m src.run_cv --root . --config configs/ctu13.yaml --conditions neural --neural saits --eval_stride 2 --run_id nn_saits
python -m src.run_cv --root . --config configs/ctu13.yaml --conditions neural --neural saits,csdi --eval_stride 2 --run_id nn_main
python -m src.run_cv --root . --config configs/ctu13.yaml --conditions neural --neural saits,csdi --eval_stride 2 --label activity --run_id nn_act
```

- `--neural saits,csdi` adds `fixed_saits` and `fixed_csdi`. Each imputer fills a window of `neural.context` (120) minutes before the decision plus the post window, then the fixed detector scores the filled window with its own threshold, the same path as `fixed_interp` (`summaries.filled_window_summaries`). At delay L, cells after t+L are hidden from the imputer.
- Imputers are trained once per fold on the training scenarios only, on windows corrupted with the `practical_long` masks (`neural.train_masks_from`). They never see labels.
- `--conditions neural`: M2 30 and 60 min at 50%, M1 30 min at 50%, M2 15 min at 70%. Neural runs use `neural.realizations` (1) for every method and `neural.fold_types` (dev) for the imputers.
- `--eval_stride k` scores every k-th decision minute for all methods alike.
- Imputations are cached in `work/imputed/<method>/`, keyed by everything that determines them (model settings, fold, condition, realization, delay, rows). A rerun after a disconnect, or a run with another label, reuses them.
- `test_mean` is a CPU stand in used by the tests, not a method for the paper.
- New columns in `fold_metrics.csv` for every run: `recall_hid_t`, `recall_obs_t`, `recall_oracle_hid_t`, `recall_oracle_obs_t` and their attack counts. `hid_t` means at least one feature of the decision minute t was hidden. Imputation can only matter much in those rows.
- PyPOTS is checked against its current API; arguments the installed version does not know are dropped with a warning, and the version is saved in `run_record.json`.

### Run 8 additions: imputation error, impute then train, records

- `imputation_errors.csv` (neural runs): error on the hidden cells of the scored window against the true values, in training standard deviations, for median fill, forward fill, interpolation and each imputer. Columns: `mae`, `rmse`, `mae_t` (decision minute only), `mae_attack`, `mae_benign`, `bias_attack` (mean signed error on attack rows; negative means the fill makes attack windows look quieter than they were). Per row sums are cached with the imputations, so the activity run reuses them with its own labels.
- `retrained_<method>` (`neural.retrain_on`, default SAITS): detector trained on clean plus imputed training windows, threshold cross fitted on imputed calibration windows. Same scoring input as `fixed_<method>`.
- `neural.realizations` (3) applies to every non neural method in a neural run; `neural.realizations_nn` (1) to the imputers. Compare methods on realization 0.
- `neural.<method>.folds`: run that imputer on the listed folds only (CSDI defaults to dev_s01 and dev_s10).
- Trained imputers are saved under `work/models/<method>/` and reloaded on the next run.
- `run_record.json` now stores `code_version` (from `src/VERSION`) and the exact `command`.
- `python -m src.archive --root .`: copies each finished, not yet archived run to `archive/<run_id>/` with a snapshot of `src/`, `configs/`, `tests/` and the notebook, and appends `archive/INDEX.csv`. Run it before unzipping newer code. Runs without a recorded code version are marked "not recorded".
- `python -m src.notebook_record executed.ipynb --out records/runNN.md --include <run ids>`: markdown record of an executed notebook (commands, cleaned output, tables; no images).

### Sealed test (run 9)

```bash
python -m src.run_cv --root . --config configs/final.yaml --conditions stress --final --unseal_test --run_id final_stress
python -m src.run_cv --root . --config configs/final.yaml --conditions stress --final --unseal_test --label activity --run_id final_stress_act
python -m src.run_cv --root . --config configs/final.yaml --conditions neural --neural saits,csdi --final --unseal_test --run_id final_nn
python -m src.run_cv --root . --config configs/final.yaml --conditions neural --neural saits,csdi --final --unseal_test --label activity --run_id final_nn_act
python -m src.archive --root .
python -m src.final_report --root . --period final_nn --activity final_nn_act
```

- Run once, after the protocol (`claude/final_protocol.md` in the project) is approved. It fixes methods, conditions, margin and decision rules before any sealed result exists.
- `configs/final.yaml` is frozen; every run stores its SHA-256 (`config_sha256`) and the notebook checks it against the protocol before running.
- `--final` scores scenarios 2 and 4 as separate folds (`final_s02`, `final_s04`) with the same training set (the eight dev scenarios); imputers trained once are shared by both.
- `src.final_report` applies rules R1 to R7 exactly as the protocol states and writes `results/final_nn/final_report.md`.
- Per method imputer realizations: `neural.<method>.realizations` overrides `neural.realizations_nn`.

### CTU-13 design choices (`src/ctu13.py`)

- **Unit:** one monitored host per minute within one capture. Host keys look like `s01:147.32.84.165` because CTU-13 reuses addresses across captures; `host_ip` keeps the raw address for the identity diagnostic, which now tests whether an IP alone predicts the label across captures.
- **Monitored hosts:** the hosts named by the labels (`From-Botnet`/`From-Normal` name the source, `To-...` the destination). Background hosts are never evaluated, but their flows with monitored hosts count toward features.
- **Features:** outbound (host is the source: counts, bytes, packets, distinct destinations and ports, share of TCP flows with no payload, duration, DNS, SMTP and ICMP counts) and inbound (counts, bytes, packets, distinct sources, no payload share). These two directions are the M1 groups, standing in for separate egress and ingress exporters.
- **Label:** an infected host's minutes between its first and last botnet flow. This is host compromise detection per minute.
- **Episodes:** one per infected host (detection and delay per bot); the `cluster` column holds the scenario, and bootstrap intervals resample scenarios.
- **Splits:** set per scenario in `configs/ctu13.yaml`. Neris: 1 train, 9 val, 2 test. Rbot: 3 train, 4 cal, 10 val. Virut: 5 train, 13 test. Singletons 6, 8, 12 in train. Scenarios 7 and 11 are shorter than one window and excluded. Verify the family table against Garcia et al. 2014 before reporting.
- **Synthetic dry run:** `python -m src.synth_ctu13 --out data_raw/ctu13` writes 13 fake captures with the real header and label strings.

---

## Config reference (`configs/pilot.yaml`)

- `data.min_active_minutes`, `data.max_hosts`: which victim hosts enter the grid. Hosts with little traffic add mostly zero rows.
- `data.segment_gap_minutes`: if no record exists anywhere for this long, it is a collection gap and windows never cross it.
- `audit.episode_gap_minutes`: the episode definition. Check the sensitivity table before changing it.
- `audit.gate`: pass criteria. Confirm the numbers with your advisor.
- `split.fractions`: train, cal, val, test shares of collection time before cuts move to episode boundaries.
- `windows.history`, `windows.delays`: T and the delays L.
- `masks.conditions`: test time loss conditions. `frac` is the target fraction of cells hidden; `duration` is outage length in minutes (a list means each outage picks one); `scope: global` means a log stream fails for every host at once.
- `masks.train_corruption`: label independent outages used to train and calibrate `practical_gbdt`.
- `masks.extra_practical` (ctu13.yaml): more practical models. `name: [mask specs]`, or `name: {corruption: [...], carry: true, masks_from: other_name}`. Each gets its own cross fitted threshold; `masks_from` reuses another variant's masks. `{}` turns them off.
- `windows.carry_max` (ctu13.yaml): reach in minutes of the carry features.
- `eval.matched_rows`, `eval.label`, `eval.activity_quiet` (ctu13.yaml): see "Matched rows and the activity label".
- `model.backend`: `sklearn` by default. If LightGBM is installed, `lightgbm` uses the same settings.
- `eval.target_fpr`, `eval.bootstrap`: threshold target and bootstrap draws.

---

## Design decisions and where they live

- **Aggregation by victim host** (`aggregate.py`): avoids attacker identity leaking through features.
- **Completion time binning** (`io_ton.py`): `end = start + duration`, so totals are not known before a connection ends.
- **Observed zeros versus missing** (`aggregate.py`): no traffic in a minute is a zero. Only masks create missing values. '-' in TON_IoT means "field not applicable" and becomes False or 0.
- **Snapped outages** (`masking.py`): outages cover whole minutes, so no interval is partially observed.
- **Purging** (`splits.py`): a window is valid only if all T+L minutes sit inside one host, segment and split block.
- **Causality** (`summaries.py`): a decision at t sees rows up to t+L only. Tested in `test_summaries_are_causal`.
- **Labels never reach inference** (`masking.py`): only `stress_attack_correlated` takes labels, and only the evaluator should call it.
- **Sealed test** (`run_pilot.py`): val by default; test only with `--unseal_test`.

## Check on the real data

- Timestamp unit: the audit guesses seconds or milliseconds from the magnitude. Confirm `time_range_utc` in `audit_summary.json` looks right.
- Column names: `io_ton.WANTED` lists what is used. Missing columns are logged as warnings and their features become zero.
- `dns_rcode` and `ssl_established` encodings: look at `raw_schema.csv` examples and adjust `io_ton.py` if they differ from numeric codes and T/F.
- Memory: the compact table keeps about 20 columns. If Colab runs out of RAM, use a High RAM runtime or run the audit on the cluster.
- Host selection: look at `grid_info.json` hosts. Exclude any address that is not a monitored victim (broadcast, gateway) by adding it to `attacker_ips` or filtering in `select_hosts`.

## Next step: neural models

- `summaries.extract_windows(values, rows, history, delay)` returns `X` (n, T+L, F) with NaN for hidden cells, the observed mask and observation age, which is the input format GRU-D, SAITS and CSDI expect in PyPOTS.
- Load the exact test masks from `results/<run_id>/masks/*.npz` with `masking.load_mask` so neural models see the same corrupted evidence as the trees.
- For the controlled comparison, impute the grid with SAITS or CSDI, then score with the same fixed detector and threshold as the `fixed_*` methods.
- Fit any scaling for neural models on train rows only.
