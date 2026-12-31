# Local Weather Forecasting

Application Streamlit pour consulter l’historique météo de Tunis et une estimation saisonnière pour une date choisie. Le fond affiche des étoiles animées.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Lancer l’application

Double-cliquer sur `run_app.bat`, ou lancer cette commande depuis le dossier du projet :

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

L’application contient uniquement la page **Prévisions**.

## Reproduire la préparation et l’entraînement

```powershell
.venv\Scripts\python.exe 01_prepare_data.py
.venv\Scripts\python.exe 02_train_optimize.py
```

Les données sont enregistrées dans `data/`, les graphiques dans `figures/` et les modèles et résultats dans `results/`.
