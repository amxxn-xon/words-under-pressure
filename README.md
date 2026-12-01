# Words under pressure

**Can machine learning spot a crisis in what people say?**

My end-semester project for MACLINGE 583, Introduction to Machine Learning (Dr. Iram Ali Ahmad), EFLU Hyderabad.
Muhammed Ameen KP · December 2026

The project takes cockpit voice recorder transcripts from 172 accident flights (1962 to 2018), labels each crew turn as NORMAL or CRISIS, and tests whether course models can tell the two apart on flights they have never seen. Everything comes from one script, `crisis_talk_classifier.py`.

## What's in the folder

| Path | What it is |
| --- | --- |
| `crisis_talk_classifier.py` | The whole project, from loading the data to the figures. Each section starts with a short note from me. |
| `data_raw/` | The published dataset (Noort et al., 2021a, CC BY). The script reads `mmc2.csv`. |
| `data/onset_check.csv` | My hand check of the onset rule on 15 random flights (`0` = rule right, `2` = two turns later, `-5` = five turns earlier, `x` = couldn't tell). |
| `data/blocks.csv` | The final dataset of 808 blocks, written by the script. |
| `outputs/` | Every table, figure and number in the slides and report (`summary.json`, `model_results.csv`, `figures/`, `run_log.txt`). |
| `outputs_handcheck/` | The same results rerun with my hand-moved onsets, as a robustness check. |
| `tools/onset_check_page/` | The small web page I used for the hand check. Open `index.html` in a browser. |
| `.vscode/` | Settings, so the folder runs straight away in VS Code. |

## Running it in VS Code

1. Install **Python 3.11 or newer** from python.org. On Windows, tick "Add python.exe to PATH" during the install.
2. In VS Code, use **File › Open Folder** and pick this folder. Install the Python extension if VS Code asks.
3. Open a terminal with **Terminal › New Terminal** and type these lines one by one:

```bash
python -m venv .venv
```
This makes a private Python environment in a `.venv` folder, so the project's libraries don't mix with anything else on the computer.

```bash
# Windows
.venv\Scripts\activate
# Mac or Linux
source .venv/bin/activate
```
This switches the terminal into that environment. You'll see `(.venv)` at the start of the line.

```bash
pip install -r requirements.txt
```
This installs pandas, numpy, scikit-learn, scipy, matplotlib and wordfreq.

```bash
python crisis_talk_classifier.py
```
This runs the whole project. It takes about 15 seconds and prints every result as it goes. The same output is saved in `outputs/run_log.txt`.

You can also press **F5** and pick **Run the whole project**. If VS Code asks for an interpreter, choose the one in `.venv`.

## Rerunning with my hand-checked onsets

In VS Code, press **F5** and pick **Rerun with my hand-checked onsets**. To do it from the terminal instead:

```bash
# Windows (PowerShell)
$env:APPLY_HAND_CHECK="1"; python crisis_talk_classifier.py
# Mac or Linux
APPLY_HAND_CHECK=1 python crisis_talk_classifier.py
```
This moves the 5 onsets I marked differently and writes everything to `outputs_handcheck/`. The best model's PR-AUC goes from 0.74 to 0.75, so the results don't depend on those few labels.

## Main results

| Model (tested on unseen flights) | PR-AUC |
| --- | --- |
| Random guess | 0.49 |
| Logistic regression on my 11 FRILLS features (baseline) | 0.53 |
| Random forest on the same features | 0.59 |
| TF-IDF words + logistic regression | 0.74 |
| TF-IDF words + logistic regression, no hazard talk or emergency words | 0.65 |

Lexical diversity drops in 67% of flights once the crisis starts (Wilcoxon p = 0.017).

## Data credit

Noort, M. C., Reader, T. W., & Gillespie, A. (2021a). Cockpit voice recorder transcript data: Capturing safety voice and safety listening during historic aviation accidents. *Data in Brief, 39*, 107602. https://doi.org/10.1016/j.dib.2021.107602
