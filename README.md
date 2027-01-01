# distill-ensembles

Can several small teachers, or an ensemble of the students trained from them, beat a single distilled student at math problems?

I trained Qwen3-1.7B-Base with LoRA on solutions written by three open teachers: Qwen3-4B, Phi-4-mini-instruct and SmolLM3-3B. Each teacher gave one student (S1, S2, S3). I also trained a student on three solutions per question from the best teacher (BEST) and one on a single solution from each teacher (MIX). MIX was then improved with on-policy distillation (OPD), where Qwen3-4B and the assistants S1, S2 and S3 form the target. MV_S is a majority vote of S1, S2 and S3.

## Results

Accuracy (%) on 500 test questions that I held out from NuminaMath-1.5:

| Model | Test | 95% CI | cn_k12 | orca_math |
|---|---|---|---|---|
| base (4-shot) | 50.2 | 45.8 to 54.6 | 40.1 | 61.9 |
| S1 (Qwen3-4B) | 58.6 | 54.2 to 62.8 | 53.2 | 64.9 |
| S2 (Phi-4-mini) | 60.8 | 56.4 to 65.0 | 53.9 | 68.8 |
| S3 (SmolLM3) | 58.6 | 54.2 to 62.8 | 50.9 | 67.5 |
| BEST | 60.4 | 56.0 to 64.6 | 56.5 | 64.9 |
| MIX | 61.6 | 57.2 to 66.0 | 56.9 | 67.1 |
| OPD (step 100) | 62.6 | 58.4 to 66.8 | 58.4 | 67.5 |
| MV_S | 62.8 | 58.6 to 67.0 | 56.9 | 69.7 |

![Test accuracy](results/test_accuracy.png)

I had three hypotheses:

1. Every model beats the base model. Supported: the gains are 8.4 to 12.4 points and stay significant after Holm's correction.
2. The majority vote beats every single student. Partly supported: it is significantly better than S1 and S3 (+4.2), but the difference to S2 (+2.0) is not significant.
3. OPD beats the best student. Not supported: OPD is the most accurate single model, but it is only 1.8 points above S2 and that is not significant.

BEST and MIX do not differ significantly, so I could not show a benefit from mixing teachers over sampling the best one three times.

The first OPD configuration (only the assistants in the target, learning rate 1e-4) stopped at 61.0%. The notebook keeps both: Section 8 runs the first configuration and Section 11 the one in the table.

The full report is in [`report/Distill_Ensembles_IEEE.pdf`](report/Distill_Ensembles_IEEE.pdf) (in Turkish).

## Repository

| Path | Contents |
|---|---|
| `distill_ensembles.ipynb` | All the code, saved with its outputs |
| `gen_worker.py` | Generation script; the notebook writes this file again |
| `config.yaml` | Settings of the final run |
| `results/main_table.csv` | Accuracy of every model |
| `results/claims.csv` | Hypothesis tests: difference, 95% CI, McNemar, Holm |
| `results/opd_log.csv`, `results/opd2_log.csv` | Training logs of the two OPD configurations |
| `results/opd2_choice.json`, `results/opd2_compare.csv` | Checkpoint choice and comparisons of the final OPD model |
| `results/timings.json` | Time per stage |
| `results/graded/` | Graded predictions of every model |

The notebook also creates `data/`, `generations/` and `models/`. They are large, so they are not in the repo.

## Setup

I ran everything on one laptop: NVIDIA RTX 5080 Laptop GPU (16 GB), Windows, Python environment managed with uv.

```powershell
git clone https://github.com/Sena-Kilinc/distill-ensembles.git
cd distill-ensembles
uv venv
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

The datasets and models are public, so no Hugging Face login is needed.

## Running

Open `distill_ensembles.ipynb`, pick the `.venv` kernel and run it from top to bottom. All settings are in the `CFG` dictionary in Section 1.

| Section | What it does | Time in the final run |
|---|---|---|
| 4. Data | Selects and splits the questions | a few minutes |
| 5. Pilot | Tries the teachers and SFT with a 0.6B model on a small scale, then picks the number of questions for the time budget | 0.7 h |
| 6. Teacher solutions | Two-stage generation and the shared pool | 9.3 h |
| 7. SFT | S1, S2, S3, BEST, MIX | 10.0 h |
| 8. OPD, first configuration | The assistants solve the pool, 100 training steps, checkpoint choice | 11.8 h |
| 9. Evaluation | 7 models on 500 test questions | 3.2 h |
| 10. Analysis | Tables, tests, figure | a few minutes |
| 11. OPD, final configuration | Qwen3-4B (4-bit) and the assistants as the target, 378 hard questions, 120 steps; rewrites the main table, the tests and the figure | 4.0 h |

With the validation runs in Sections 8 to 10 (1.6 h), the whole run took about 41 hours. Each section saves its results. If the notebook is interrupted, run it again from the start: it skips finished steps and continues a half-finished generation. OPD training is the exception and starts over.

## Limitations

The test set has 500 questions, so differences of two points are within the noise. Each model was trained once, with one seed.

## Data and models

| Role | Source | Licence |
|---|---|---|
| Data | [AI-MO/NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5) (cn_k12 and orca_math) | Apache-2.0 |
| Leakage check | [MathArena/smallmath](https://huggingface.co/datasets/MathArena/smallmath) | CC BY-NC-SA 4.0 |
| Student | [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Apache-2.0 |
| Teacher | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Apache-2.0 |
| Teacher | [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | MIT |
| Teacher | [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Apache-2.0 |

I did this as the final project of the Ensemble Learning course at Yıldız Technical University. The code is under the [MIT licence](LICENSE).
