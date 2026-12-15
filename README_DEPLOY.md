# SmogKal Mark 8 - deploy checklist

## Files in this folder
app.py, build_app.py, SmogKal_Mark8_template.html, requirements.txt, make_requirements.py  (the app)
smogkal_city_ml.py, build_city_panel.py  (Stage 2 pipeline, keep them in the repo as your code)

## 1. Add your real results (not included on purpose)
Copy YOUR smogkal_city_out folder (made by smogkal_city_ml.py) into this folder. It must contain:
model_city.joblib, meta_city.json, latest_features.csv, results_models.csv, ablation.csv, per_city.csv
(the three .png plots are optional)

## 2. Pin versions, add names
- python make_requirements.py          (writes your exact scikit-learn / streamlit versions)
- optional: open build_app.py and fill TEAM = "Name (reg no.), Name (reg no.)"

## 3. Test locally
python -m streamlit run app.py        -> check all tabs, Export JSON, the 2-City Map

## 4. GitHub
New public repository -> "uploading an existing file" -> drag in everything in this folder, including smogkal_city_out. Commit.
(browser upload limit is 25 MB per file; model_city.joblib is normally far below that)

## 5. Streamlit Community Cloud
share.streamlit.io -> sign in with GitHub -> Create app -> pick the repo, branch main, main file: app.py
Advanced settings -> Python version = the same as your computer -> Deploy. First load can take a minute or two.

## 6. Check the live link
Open it in a private window and on your phone: Atlas tab, 2-City Map (needs internet for map tiles), Export JSON, Live forecast tab.
Submit the URL. If Export JSON is blocked in the Streamlit tab, run python build_app.py and host the single file SmogKal_Mark8.html on Netlify as a backup link.
