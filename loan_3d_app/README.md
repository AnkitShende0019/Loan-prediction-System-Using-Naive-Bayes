# AurumRisk 3D — Loan Approval Intelligence (Streamlit Frontend)

A creative, deployment-ready **3D Streamlit frontend** built specifically for the `GaussianNB` model trained in `Loan_pridetion_using_Naive_Bayes.ipynb` (`Loan_pridetion_using_Naive_Bayes.pkl`).

## Color Palette
- **Canvas**: Deep Midnight Teal (`#06131A` → `#0A212C`)
- **Primary Accent**: Champagne Gold (`#E8C170`)
- **Secondary Accent**: Glacier Aqua (`#2EE6C5`)
- **Approved (Class 1)**: Emerald Mint (`#1CE8A0`)
- **Not Approved (Class 0)**: Warm Terracotta Coral (`#FF6B6B`)

## Plugging in Your `.pkl` File
1. Run Step 10 of `Loan_pridetion_using_Naive_Bayes.ipynb` to export `Loan_pridetion_using_Naive_Bayes.pkl`.
2. Either:
   - Place `Loan_pridetion_using_Naive_Bayes.pkl` directly in this folder next to `app.py`, **or**
   - Upload it live from the Streamlit sidebar under **Model Source**.

If `Loan_pridetion_using_Naive_Bayes.pkl` is not present yet, the app automatically boots in **Preview Demo Mode** using a synthetic `GaussianNB` calibrated to the notebook's printed class priors (`[0.78, 0.22]`), feature means (`theta_`), and variances (`var_`) so the UI can be explored immediately.

## Exact Feature Order & `LabelEncoder` Mappings
1. `person_age` (float)
2. `person_income` (float)
3. `person_emp_exp` (int)
4. `person_home_ownership`: `MORTGAGE=0`, `OTHER=1`, `OWN=2`, `RENT=3`
5. `loan_amnt` (float)
6. `loan_intent`: `DEBTCONSOLIDATION=0`, `EDUCATION=1`, `HOMEIMPROVEMENT=2`, `MEDICAL=3`, `PERSONAL=4`, `VENTURE=5`
7. `loan_int_rate` (float)
8. `loan_percent_income` (float)
9. `cb_person_cred_hist_length` (float)
10. `credit_score` (int)
11. `previous_loan_defaults_on_file`: `No=0`, `Yes=1`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this folder (including `app.py`, `model_utils.py`, `scene_3d.py`, `requirements.txt`, `.streamlit/config.toml`, and optionally your `Loan_pridetion_using_Naive_Bayes.pkl`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select the repository, branch, and main file path `app.py`.
3. Click **Deploy**.

## Deploy with Docker
```bash
docker build -t aurumrisk-loan-3d .
docker run -p 8501:8501 aurumrisk-loan-3d
```
