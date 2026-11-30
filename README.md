<div align="center">

# 🕵️ Label Detective

### Find the wrong labels hiding in your data — automatically.

Confident learning built **from scratch**, validated against real human disagreement,<br/>
with an honest answer to *"does cleaning actually help?"*

[![Live App](https://img.shields.io/badge/🚀_Live_App-Open_in_Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://label-detective-027.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Data-centric AI](https://img.shields.io/badge/Data--centric-AI-7C5CFF)
![License](https://img.shields.io/badge/License-MIT-30A46C)

**[🚀 Try the live app](https://label-detective-027.streamlit.app/)** · [📓 Notebook](notebooks/label_detective.ipynb) · [📊 Results](#-key-results) · [🧠 Method](#-how-it-works)

</div>

---

![Evidence](assets/evidence.png)

## ✨ At a glance

| 🔎 Flagged | 👥 Agrees with humans | 🎯 Catches broken labels | 🧪 Honest finding |
|:---:|:---:|:---:|:---:|
| **1,096** of 11,420 tweets (**9.6%**) | **4.7×** more flags when annotators disagreed (AUROC **0.77**) | **81%** recall at 10% injected noise | Cleaning helps at **20–30%** noise, **not** on this already-clean data |

## 🎮 Try it in 60 seconds

1. Open the **[live app](https://label-detective-027.streamlit.app/)** → **🗂️ Case Files** and open the most suspicious tweet.
2. Go to **🧪 Try it yourself → Break the labels**, flip 20% of the labels and press the button — watch the detective find them.
3. Upload your own CSV (any text + label columns, 2–10 classes) under **Your own CSV**.
4. Read the **📊 Evidence** tab, including the result that did *not* go the way I hoped.

<!--
📸 Add screenshots after deploying: save them in assets/ and uncomment.
<p align="center">
  <img src="assets/case_files.png" width="48%"/> <img src="assets/evidence_tab.png" width="48%"/>
</p>
-->

## 📊 Key results

**Dataset:** [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) — negative / neutral / positive tweets with crowd-worker agreement. 14,275 unique tweets → 11,420 train, 2,855 test (2,022 *trusted*: unanimous annotators).

| Question | Result |
|---|---|
| How many training labels look wrong? | **1,096 (9.6%)** flagged |
| Does the detector agree with humans? | Flag rate **22.0%** where annotators disagreed vs **4.7%** where they were unanimous (AUROC **0.767**) — without ever seeing the agreement column |
| Can it find deliberately broken labels? | Recall **81%** / precision 0.44 at 10% noise · recall 72% / precision 0.53 at 30% *(precision is a lower bound)* |
| Does cleaning help when labels are noisy? | ✅ 20% noise **81.8% → 85.8%** · 30% noise **77.0% → 82.5%** (oracle 87.6%); random removal does not help |
| Does cleaning help on the real labels? | ❌ **−0.64 pts** on the trusted test (95% CI −1.43 … +0.10) · relabelling −0.99 · random removal ≈ −0.4 |

<details>
<summary><b>💡 What I learned (the honest part)</b></summary>

- On this dataset, **removing flagged labels did not improve accuracy**: there is little noise to remove (72% of tweets are unanimous), deleting data costs a little even when random, and many flags are *hard* rather than *wrong* ("neutral" vs "negative" complaints).
- Most suspicious tweets are still **genuine annotation mistakes** (e.g. *"@united thank you !"* labelled neutral), so the detector is best used to **prioritise human review**, not to delete data blindly.
- The detector pays off **clearly when noise is higher (20–30%)** — typical of scraped or weakly-labelled datasets.

</details>

## 🧠 How it works

```mermaid
flowchart LR
    A["📝 Texts + given labels"] --> B["🤖 Two models<br/>word + character TF-IDF<br/>5-fold out-of-fold probabilities"]
    B --> C["🎚️ Per-class<br/>confidence thresholds"]
    C --> D["🧮 Confident joint<br/>who is confidently in another class?"]
    D --> E["⚖️ Calibrate to class counts<br/>prune by noise rate"]
    E --> F["🕵️ Suspicious labels<br/>ranked by margin"]
```

1. **Score honestly** — every tweet is scored by models that never saw it (out-of-fold), otherwise the model just memorises the wrong labels.
2. **Confident joint** — count tweets labelled *i* that the model confidently places in class *j* (≥ that class's average confidence).
3. **Calibrate and prune** — scale the joint to the true class counts, then flag the largest-margin tweets in each off-diagonal cell (Northcutt et al., 2021).
4. **Validate** — (a) synthetic noise with known flips, (b) agreement with annotator confidence on the real labels, (c) paired bootstrap for the cleaning effect.

## 🧩 What's inside the app

| Tab | What you can do |
|---|---|
| 🗂️ **Case Files** | Filter and open suspicious tweets with the model's probabilities |
| 🧪 **Try it yourself** | *Break the labels* (corrupt clean data, score the detective) · *Your own CSV* |
| 📊 **Evidence** | Agreement validation, controlled noise experiment, real-data cleaning with confidence intervals |
| 🧠 **How it works** | Confident joint, thresholds, calibration, limitations |

## 🗂️ Project structure

```
label-detective/
├── app.py                           # Streamlit app
├── labdet/core.py                   # confident learning, out-of-fold scoring, noise injection
├── notebooks/label_detective.ipynb  # Kaggle notebook with all experiments
├── artifacts/                       # notebook outputs (CSV / JSON) used by the app
├── assets/evidence.png
└── requirements.txt
```

## ⚙️ Run it locally

```bash
git clone https://github.com/D0027/label-detective.git
cd label-detective
python -m venv .venv && .venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 🔁 Reproduce the experiments

Open `notebooks/label_detective.ipynb` on Kaggle, add the dataset above (CPU is enough), **Run All** (~6–10 min), then unzip `label_detective_artifacts.zip` into `artifacts/`.

## ⚠️ Limitations

One dataset, three classes, simple TF-IDF models. Injected noise is random-ish; real annotator mistakes are more systematic. Flags are **review candidates, not verdicts**.

## 📚 References

- Northcutt, Jiang, Chuang (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.*
- Twitter US Airline Sentiment (Figure Eight / CrowdFlower), CC BY-NC-SA 4.0.

## 📄 License

MIT for the code. Dataset content is under CC BY-NC-SA 4.0 (non-commercial, attribution).

---

<div align="center">

Built by **[Deepak](https://github.com/D0027)** · If this was useful, a ⭐ helps!

</div>
