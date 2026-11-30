# 🕵️ Label Detective

> Real datasets contain wrong labels that quietly hurt every model. This project finds them automatically, validates the detector, and reports honestly when cleaning helps and when it doesn't.

![Evidence](assets/evidence.png)

**Data-centric AI project:** confident learning implemented **from scratch** (NumPy + scikit-learn) on 14,275 airline tweets, plus a Streamlit app where you can browse suspicious labels, corrupt a dataset and watch the detective catch it, or run it on your own CSV.

## Key results

Dataset: [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (negative / neutral / positive, with crowd-worker agreement). 11,420 training tweets, 2,855 test tweets (2,022 "trusted": unanimous annotators).

| Question | Result |
|---|---|
| How many training labels look wrong? | **1,096 (9.6%)** flagged |
| Does the detector agree with humans? | Flag rate **22.0%** on tweets annotators disagreed about vs **4.7%** on unanimous ones (AUROC **0.767**), without ever seeing the agreement column |
| Can it find deliberately broken labels? | Recall **81%** / precision 0.44 at 10% noise; recall 72% / precision 0.53 at 30% (precision is a lower bound) |
| Does cleaning help when labels are noisy? | Yes: 20% noise **81.8% → 85.8%**, 30% noise **77.0% → 82.5%** (oracle 87.6%); random removal does not help |
| Does cleaning help on the real labels? | **No**: −0.64 pts on the trusted test (95% CI −1.43 … +0.10). Relabelling −0.99; random removal ≈ −0.4 |

### What I learned (the honest part)
- On this dataset **removing flagged labels did not improve accuracy**. There is little noise to remove (72% of tweets are unanimous), deleting data costs a little even when random, and many flags are *hard* rather than *wrong* ("neutral" vs "negative" complaints).
- Most suspicious tweets are still genuine annotation mistakes (e.g. "@united thank you !" labelled neutral), so the detector is best used to **prioritise human review**, not to delete data blindly.
- The detector works clearly better when noise is higher (20–30%), which is typical of scraped or weakly-labelled datasets.

## What's inside
- 🗂️ **Case Files**: filter and open the most suspicious tweets, with the model's probabilities.
- 🧪 **Try it yourself**: *Break the labels* (corrupt clean data, score the detective) and *Your own CSV* (any text + label file, 2–10 classes).
- 📊 **Evidence**: agreement validation, controlled noise experiment, real-data cleaning with bootstrap confidence intervals.
- 🧠 **How it works**: confident joint, thresholds, calibration, prune-by-noise-rate.

## Project structure
```
label-detective/
├── app.py                         # Streamlit app
├── labdet/core.py                 # confident learning, out-of-fold scoring, noise injection
├── notebooks/label_detective.ipynb  # Kaggle notebook with all experiments
├── artifacts/                     # outputs of the notebook (CSV / JSON)
├── assets/evidence.png
└── requirements.txt
```

## Run it locally
```bash
git clone https://github.com/D0027/label-detective.git
cd label-detective
python -m venv .venv && .venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the experiments
Open `notebooks/label_detective.ipynb` on Kaggle, add the dataset above (CPU is enough), *Run All* (~6–10 min), then unzip `label_detective_artifacts.zip` into `artifacts/`.

## Method
1. Two text models (word 1–2-gram TF-IDF and character 2–5-gram TF-IDF, logistic regression); 5-fold **out-of-fold** probabilities averaged.
2. Per-class thresholds, **confident joint**, calibration to class counts, **prune by noise rate** (Northcutt et al., 2021).
3. Validation: synthetic noise with known flips, and agreement with annotator confidence on real labels.
4. Cleaning effect: remove / relabel / random-removal control / drop-low-agreement, paired bootstrap on the trusted test set.

## Limitations
One dataset, three classes, simple TF-IDF models. Injected noise is random-ish; real annotator mistakes are systematic. Flags are review candidates, not verdicts.

## References
Northcutt, Jiang, Chuang (2021), *Confident Learning: Estimating Uncertainty in Dataset Labels*. Twitter US Airline Sentiment (Figure Eight / CrowdFlower), CC BY-NC-SA 4.0.

## License
MIT for the code. Dataset content is under CC BY-NC-SA 4.0 (non-commercial, attribution).
