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


def analyser(nom, dates):
    X, y = [], []
    for jour in sorted(dates):
        v = variables(jour)
        if v is None or jour not in dollar.index:
            continue
        X.append(v)
        y.append(int(dollar[jour] > dollar[dollar.index < jour].iloc[-1]))
    st.subheader(nom)
    if len(y) < 80:
        st.warning("Pas assez de données : pas de signal")
        return
    justes = []
    for i in range(60, len(y)):
        m = LogisticRegression(max_iter=1000).fit(X[:i], y[:i])
        justes.append(int(m.predict([X[i]])[0] == y[i]))
    modele = LogisticRegression(max_iter=1000).fit(X, y)
    demain = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    p = modele.predict_proba([variables(demain)])[0][1]
    reussite = sum(justes) / len(justes)
    # Il faut dépasser nettement 50 % pour écarter le hasard
    seuil = 0.5 + 2 * (0.25 / len(justes)) ** 0.5
    gauche, droite = st.columns(2)
    gauche.metric("Dollar en hausse", f"{p:.0%}")
    droite.metric("Dollar en baisse", f"{1 - p:.0%}")
    st.caption(f"Réussite au test : {reussite:.0%} sur {len(justes)} annonces")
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
    for nom, dates in [("NFP", nfp), ("CPI", cpi), ("PPI", ppi), ("FOMC", fomc)]:
        analyser(nom, dates)
