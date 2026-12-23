# Does a readiness score mean the same thing on every test?

Calibrating assessment scores and catching weak AI-generated questions with item response theory (IRT), on simulated data.

> All data in this project is simulated with known true parameters, so every method can be checked against the truth.

## The questions
1. If two learners take different versions of a test, can their scores be compared?
2. Are the model's predicted probabilities of a correct answer actually right?
3. Can we automatically catch weak or wrongly keyed AI-generated questions?
4. How much data does that check need before it can be trusted?

## Key findings
| Question | Result |
|---|---|
| Percent correct across two test forms | Learners of the same ability scored **19 points higher** on the easier form (0.88 SD) |
| IRT score across the same forms | Gap reduced to **0.03 SD** using 10 shared anchor questions |
| Calibration on 13,542 held-out responses (Brier, lower is better) | **2PL 0.181**, 1PL 0.187, per-question average 0.220 |
| Flagging questions with discrimination below 0.5 (3,000 learners) | Caught **all 8** deliberately flawed questions, **0** false flags |
| Same rule with 100 / 200 / 800 learners | About **7 / 3 / 0.2** good questions wrongly flagged |

**What didn't work:** a simpler one-parameter (Rasch-style) model fitted worse and, because it forces every question to have the same discrimination, can never flag a bad question.

## Method
- **Data:** 3,000 simulated learners, an 80-question bank (50 hand-written, 30 AI-generated, 8 of them deliberately flawed), and two test forms sharing 10 anchor questions.
- **Model:** two-parameter logistic IRT, `P(correct) = sigmoid(a·θ + d)`, fitted by marginal maximum likelihood with EM over a 41-point quadrature grid. Written from scratch in NumPy and SciPy, with no IRT library.
- **Scores:** expected a posteriori (EAP) ability estimates.
- **Evaluation:** 10% of responses held out before fitting, then used for Brier scores and a calibration curve.
- **Robustness:** refitting on random subsets of 100 to 1,600 learners, five times each.

## How to run
Open `readiness_score_irt_study.ipynb` in Jupyter or [Google Colab](https://colab.research.google.com/) and run all cells. It needs only `numpy`, `scipy`, `pandas` and `matplotlib`, and takes under a minute.

## Limits and next steps
The data is simulated from a 2PL model, so the model is correct by construction. Real responses include guessing, time pressure and questions that test several skills. Next steps on real data: a 3PL or multidimensional model with one dimension per readiness pillar, item-fit statistics, bootstrap intervals on each question's discrimination, and checks for parameter drift over time.

## Author
Aryamaan Upadhyay, B.Tech Computer Science, Manipal Institute of Technology, Bengaluru
[LinkedIn](https://www.linkedin.com/in/aryamaan-upadhyay-ishie) · [GitHub](https://github.com/thearyamaan)
