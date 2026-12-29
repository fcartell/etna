
import json
import logging
import os
from datetime import datetime, timezone

import numpy as np
import requests
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

DATI = os.getenv("TOPIC_DATI", "")
ALLARME = os.getenv("TOPIC_ALLARME", "")

STAZIONE, RETE, CANALI = "ESLN", "IV", "HHZ,EHZ"

# SOGLIE RMS in nm/s
SOGLIA_ORDINARIO = float(os.getenv("SOGLIA_ORDINARIO", "300"))
SOGLIA_MODERATO = float(os.getenv("SOGLIA_MODERATO", "1000"))
SOGLIA_ELEVATO = float(os.getenv("SOGLIA_ELEVATO", "2100"))

FRESCHEZZA_MAX = 15 * 60
FINESTRA_DATI = 30 * 60
MARGINE = 60

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger("ETNA")


def storico_ntfy():
    """Misure valide delle ultime 12 ore, lette da ntfy."""
    misure = []

    try:
        r = requests.get(
            f"https://ntfy.sh/{DATI}/json?poll=1&since=12h",
            timeout=20
        )
        r.raise_for_status()

        for riga in r.text.splitlines():
            try:
                m = json.loads(json.loads(riga)["message"])

                if (
                    m.get("stazione") == STAZIONE
                    and m.get("stato_dato") == "ok"
                ):
                    misure.append((
                        float(m["timestamp"]),
                        float(m["rms"]),
                        m.get("livello")
                    ))

            except (KeyError, ValueError, TypeError):
                continue

    except requests.RequestException as e:
        log.warning("Storico non disponibile: %s", e)

    return sorted(misure, key=lambda x: x[0])


def classifica(rms):
    """Classificazione in quattro livelli."""

    if rms > SOGLIA_ELEVATO:
        return "eruzione"

    if rms >= SOGLIA_MODERATO:
        return "elevato"

    if rms >= SOGLIA_ORDINARIO:
        return "moderato"

    return "verde"


def colore_livello(livello):
    """Colore grafico del livello."""

    return {
        "verde": "verde",
        "moderato": "giallo",
        "elevato": "giallo",
        "eruzione": "rosso"
    }.get(livello, "grigio")


def calcola_trend(rms, storico, ts):
    """Confronta RMS attuale con le misure precedenti."""

    prima = [
        v for t, v, _ in storico
        if ts - 5400 <= t <= ts - 1800
    ]

    if not prima:
        prima = [
            v for t, v, _ in storico
            if ts - 1800 < t <= ts - 600
        ]

    if not prima or np.median(prima) <= 0:
        return "nd", None

    delta = (
        rms / float(np.median(prima)) - 1
    ) * 100

    if delta >= 15:
        return "sale", delta

    if delta <= -15:
        return "scende", delta

    return "stabile", delta


def tremore():
    """Restituisce RMS in nm/s e ora della misura oppure None."""

    adesso = UTCDateTime()

    try:
        stream = Client(
            "INGV",
            timeout=60
        ).get_waveforms(
            RETE,
            STAZIONE,
            "*",
            CANALI,
            adesso - FINESTRA_DATI,
            adesso,
            attach_response=True
        )

        stream.merge(fill_value="interpolate")
        stream.detrend("linear")
        stream.taper(0.02)

        stream.remove_response(
            output="VEL",
            pre_filt=(0.1, 0.3, 8, 10)
        )

        stream.filter(
            "bandpass",
            freqmin=0.5,
            freqmax=2.5,
            zerophase=True
        )

    except Exception as e:
        log.warning(
            "%s: dati non disponibili: %s",
            STAZIONE,
            e
        )
        return None

    candidati = []

    for tr in stream:

        fine = tr.stats.endtime

        log.info(
            "%s: ritardo %.1f minuti",
            tr.id,
            (adesso - fine) / 60
        )

        if not -60 <= adesso - fine <= FRESCHEZZA_MAX:
            continue

        minuto = int(round(60 * tr.stats.sampling_rate))

        dati = np.asarray(
            np.ma.filled(tr.data, np.nan),
            dtype=np.float64
        )[minuto:-minuto]

        if len(dati) < 10 * minuto:
            continue

        ultimi = dati[-10 * minuto:]

        if not np.all(np.isfinite(ultimi)):
            continue

        rms = float(
            np.median(
                np.sqrt(
                    np.mean(
                        ultimi.reshape(10, minuto) ** 2,
                        axis=1
                    )
                )
            ) * 1e9
        )

        candidati.append((rms, fine - MARGINE))

    return max(
        candidati,
        key=lambda c: c[1]
    ) if candidati else None


def pubblica(topic, testo, titolo, priorita="default", tags="volcano"):

    r = requests.post(
        f"https://ntfy.sh/{topic}",
        data=testo.encode("utf-8"),
        headers={
            "Title": titolo,
            "Priority": priorita,
            "Tags": tags
        },
        timeout=30
    )

    r.raise_for_status()


def campi_ora(ts):

    d = datetime.fromtimestamp(
        ts,
        tz=timezone.utc
    )

    return {
        "timestamp": int(ts),
        "ora": d.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "ora_utc": d.strftime("%Y-%m-%dT%H:%M:%SZ")
    }


def main():

    if not DATI or not ALLARME:
        raise RuntimeError(
            "TOPIC_DATI o TOPIC_ALLARME non configurato"
        )

    risultato = tremore()

    # DATO ASSENTE
    if risultato is None:

        payload = {
            "stazione": STAZIONE,
            "stato_dato": "assente",
            **campi_ora(
                datetime.now(timezone.utc).timestamp()
            )
        }

        pubblica(
            DATI,
            json.dumps(payload),
            f"Etna {STAZIONE} - DATO ASSENTE",
            tags="warning"
        )

        return

    rms, ora = risultato
    ts = float(ora.timestamp)

    storico = storico_ntfy()

    precedente = storico[-1][2] if storico else None

    livello = classifica(rms)
    colore = colore_livello(livello)

    trend, delta = calcola_trend(
        rms,
        storico,
        ts
    )

    # DATI COMPLETI
    payload = {
        "rms": int(round(rms)),
        "stazione": STAZIONE,
        "unita": "nm/s",
        **campi_ora(ts),

        "livello": livello,
        "colore": colore,
        "trend": trend,

        "delta_pct": (
            None if delta is None
            else round(delta, 1)
        ),

        "soglia_ordinario": SOGLIA_ORDINARIO,
        "soglia_moderato": SOGLIA_MODERATO,
        "soglia_elevato": SOGLIA_ELEVATO,

        "stato_dato": "ok"
    }

    # PUBBLICAZIONE DATI
    pubblica(
        DATI,
        json.dumps(payload),
        f"Etna {STAZIONE} - {livello.upper()}"
    )

    # ALLARME SOLO AL PASSAGGIO IN ERUZIONE
    if livello == "eruzione" and precedente != "eruzione":

        pubblica(
            ALLARME,

            f"ATTENZIONE: LIVELLO RMS SUPERIORE ALLA SOGLIA\n"
            f"Stazione: {STAZIONE}\n"
            f"RMS: {rms:.0f} nm/s\n"
            f"Livello: ERUZIONE\n"
            f"Colore: ROSSO\n"
            f"Trend: {trend}\n"
            f"Ora: {payload['ora']}\n"
            f"Verificare immediatamente i dati INGV.",

            "ALLARME ETNA - LIVELLO ERUZIONE",
            "urgent",
            "volcano,warning"
        )

    log.info(
        "Pubblicato: %.0f nm/s, livello %s, colore %s, trend %s",
        rms,
        livello,
        colore,
        trend
    )


if __name__ == "__main__":
    main()
