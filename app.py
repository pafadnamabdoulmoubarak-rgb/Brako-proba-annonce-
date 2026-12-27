"""Application : probabilités pour le dollar avant NFP, CPI, PPI et FOMC."""
import re
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import LogisticRegression

BASE = "https://api.stlouisfed.org/fred/"
CLE = st.secrets["FRED_API_KEY"]


def fred(chemin, **params):
    params.update(api_key=CLE, file_type="json")
    r = requests.get(BASE + chemin, params=params, timeout=30)
    if not r.ok:  # message sans l'adresse, qui contient la clé
        raise RuntimeError(f"Erreur FRED {r.status_code}")
    return r.json()


def serie(code):
    obs = fred("series/observations", series_id=code,
               observation_start="2010-01-01")["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
    return pd.to_numeric(s, errors="coerce").dropna()


dollar = serie("DTWEXBGS")
taux = serie("DGS2")
def variables(jour):
    """Uniquement les données d'AVANT le jour indiqué."""
    d, t = dollar[dollar.index < jour], taux[taux.index < jour]
    if len(d) < 21 or len(t) < 21:
        return None
    return [d.iloc[-1] - d.iloc[-6], d.iloc[-1] - d.iloc[-21],
            t.iloc[-1] - t.iloc[-6], t.iloc[-1] - t.iloc[-21]]


def dates_fred(numero):
    r = fred("release/dates", release_id=numero, limit=1000, sort_order="desc")
    return [pd.Timestamp(d["date"]) for d in r["release_dates"]]


def dates_fomc():
    """Dates des communiqués, lues sur le site de la Réserve fédérale."""
    site = "https://www.federalreserve.gov/monetarypolicy/"
    pages = ["fomccalendars.htm"]
    pages += [f"fomchistorical{a}.htm" for a in range(2010, 2022)]
    trouvees = set()
    for page in pages:
        r = requests.get(site + page, timeout=30)
        if r.ok:
            trouvees.update(re.findall(r"monetary(\d{8})a\.htm", r.text))
    return [pd.Timestamp(d) for d in trouvees]


# Calendrier 2027 (BLS et Fed, relevé le 21/12/2026) : jours de janvier à décembre
CALENDRIER = {
    50: [8, 5, 5, 2, 7, 4, 2, 6, 3, 8, 5, 3],            # NFP
    10: [13, 11, 10, 13, 12, 10, 14, 11, 14, 14, 10, 10],  # CPI
    46: [14, 12, 12, 14, 13, 11, 15, 10, 10, 15, 12, 15],  # PPI
    "FOMC": [27, 0, 17, 28, 0, 9, 28, 0, 15, 27, 17, 0],   # 0 = pas de réunion
}


def date_prevue(numero):
    jour = pd.Timestamp.today().normalize()
    dates = (pd.Timestamp(2027, mois, j)
             for mois, j in enumerate(CALENDRIER[numero], 1) if j)
    return next((d for d in dates if d >= jour), None)


def prochaine_fred(numero):
    """Date en direct de FRED ; sinon, celle du calendrier inscrit."""
    jour = pd.Timestamp.today().normalize()
    try:
        r = fred("release/dates", release_id=numero, sort_order="asc",
                 include_release_dates_with_no_data="true",
                 realtime_start=f"{jour:%Y-%m-%d}", realtime_end="9999-12-31")
        futures = [pd.Timestamp(d["date"]) for d in r["release_dates"]]
        directe = min((d for d in futures if d >= jour), default=None)
    except (RuntimeError, requests.RequestException):
        directe = None
    return directe if directe is not None else date_prevue(numero)


def prochaine_fomc():
    return date_prevue("FOMC")


def calculer(dates):
    """Réapprend sur toutes les annonces connues, à chaque exécution."""
    X, y = [], []
    for jour in sorted(dates):
        v = variables(jour)
        if v is None or jour not in dollar.index:
            continue
        X.append(v)
        y.append(int(dollar[jour] > dollar[dollar.index < jour].iloc[-1]))
    if len(y) < 80:
        return None
    justes = []
    for i in range(60, len(y)):
        m = LogisticRegression(max_iter=1000).fit(X[:i], y[:i])
        justes.append(int(m.predict([X[i]])[0] == y[i]))
    modele = LogisticRegression(max_iter=1000).fit(X, y)
    demain = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    p = modele.predict_proba([variables(demain)])[0][1]
    # Il faut dépasser nettement 50 % pour écarter le hasard
    seuil = 0.5 + 2 * (0.25 / len(justes)) ** 0.5
    return p, sum(justes) / len(justes), seuil, len(justes)


def analyser(nom, dates, prochaine):
    st.subheader(nom)
    if prochaine is None:
        st.write("Prochaine annonce : date non disponible")
    else:
        st.write(f"Prochaine annonce : **{prochaine:%d/%m/%Y}**")
    r = calculer(dates)
    if r is None:
        st.warning("Pas assez de données : pas de signal")
        return
    p, reussite, seuil, nombre = r
    gauche, droite = st.columns(2)
    gauche.metric("Dollar en hausse", f"{p:.0%}")
    droite.metric("Dollar en baisse", f"{1 - p:.0%}")
    st.caption(f"Réussite au test : {reussite:.0%} sur {nombre} annonces")
    if reussite < seuil or 0.45 < p < 0.55:
        st.error("Pas de signal fiable")
    else:
        st.info("Signal expérimental, à confirmer en démo")


@st.cache_data(ttl=3600)
def charger():
    return (serie("DTWEXBGS"), serie("DGS2"), dates_fred(50),
            dates_fred(10), dates_fred(46), dates_fomc())


st.title("Mes annonces")
if st.button("Actualiser"):
    st.cache_data.clear()
with st.spinner("Analyse en cours..."):
    dollar, taux, nfp, cpi, ppi, fomc = charger()
    st.caption(f"Dernière donnée dollar : {dollar.index[-1]:%d/%m/%Y}")
    for nom, dates, prochaine in [
            ("NFP", nfp, prochaine_fred(50)), ("CPI", cpi, prochaine_fred(10)),
            ("PPI", ppi, prochaine_fred(46)), ("FOMC", fomc, prochaine_fomc())]:
        analyser(nom, dates, prochaine)

st.header("Journal")
try:
    j = pd.read_csv("journal.csv", dtype=str, keep_default_na=False)
    notes = j[j.verdict != ""]
    if len(notes):
        gagnes = (notes.verdict == "GAGNÉ").sum()
        st.write(f"Gagnées : {gagnes} sur {len(notes)}")
    st.dataframe(j.iloc[::-1], hide_index=True)
except FileNotFoundError:
    st.write("Le journal est encore vide.")
