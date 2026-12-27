"""Met à jour journal.csv : prévisions avant l'annonce, puis verdict."""
import os
import pandas as pd
import app  # exécute l'application pour récupérer données et modèle

COLONNES = ["annonce", "date", "hausse_pct", "fiable", "mise_a_jour",
            "resultat", "verdict"]
jour = pd.Timestamp.today().normalize()
if os.path.exists("journal.csv"):
    j = pd.read_csv("journal.csv", dtype=str, keep_default_na=False)
else:
    j = pd.DataFrame(columns=COLONNES)

# 1. Noter le résultat des annonces passées
for i, ligne in j[j.resultat == ""].iterrows():
    d = pd.Timestamp(ligne.date)
    if d in app.dollar.index:
        hausse = app.dollar[d] > app.dollar[app.dollar.index < d].iloc[-1]
        j.loc[i, "resultat"] = "HAUSSE" if hausse else "BAISSE"
        juste = hausse == (int(ligne.hausse_pct) >= 50)
        j.loc[i, "verdict"] = "GAGNÉ" if juste else "PERDU"

# 2. Actualiser les prévisions, seulement AVANT le jour de l'annonce
for nom, dates, d in [("NFP", app.nfp, app.prochaine_fred(50)),
                      ("CPI", app.cpi, app.prochaine_fred(10)),
                      ("PPI", app.ppi, app.prochaine_fred(46)),
                      ("FOMC", app.fomc, app.prochaine_fomc())]:
    if d is None or d <= jour:
        continue
    r = app.calculer(dates)
    if r is None:
        continue
    p, reussite, seuil, _ = r
    fiable = "oui" if reussite >= seuil and not 0.45 < p < 0.55 else "non"
    cle = (j.annonce == nom) & (j.date == f"{d:%Y-%m-%d}")
    j = j[~cle]
    j.loc[len(j) + 1000] = [nom, f"{d:%Y-%m-%d}", str(round(p * 100)), fiable,
                            f"{jour:%Y-%m-%d}", "", ""]
    j = j.reset_index(drop=True)

j.sort_values("date").to_csv("journal.csv", index=False)
