
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client


STAZIONE, RETE, CANALI = "ESLN", "IV", "HHZ,EHZ"

# SOGLIE RMS in nm/s
SOGLIA_ORDINARIO = float(os.getenv("SOGLIA_ORDINARIO", "400"))
SOGLIA_MODERATO = float(os.getenv("SOGLIA_MODERATO", "1000"))
SOGLIA_ELEVATO = float(os.getenv("SOGLIA_ELEVATO", "2100"))

FRESCHEZZA_MAX = 15 * 60
FINESTRA_DATI = 30 * 60
MARGINE = 60

FILE_JSON = Path("dati_etna.json")
FILE_CSV = Path("storico_etna.csv")

CAMPI_CSV = [
    "timestamp",
    "ora_utc",
    "rms",
    "livello",
    "colore",
    "trend",
    "delta_pct"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger("ETNA")


def leggi_storico():
    """Legge lo storico RMS dal CSV."""

    misure = []

    if not FILE_CSV.exists():
        return misure

    try:
        with FILE_CSV.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for riga in reader:
                try:
                    misure.append((
                        float(riga["timestamp"]),
                        float(riga["rms"]),
                        riga.get("livello")
                    ))
                except (KeyError, ValueError, TypeError):
                    continue

    except OSError as e:
        log.warning("Impossibile leggere lo storico: %s", e)

    return sorted(misure, key=lambda x: x[0])


def salva_storico(payload):
    """Aggiunge la nuova misura allo storico CSV."""

    esistente = FILE_CSV.exists()

    try:
        with FILE_CSV.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=CAMPI_CSV
            )

            if not esistente or FILE_CSV.stat().st_size == 0:
                writer.writeheader()

            writer.writerow({
                "timestamp": payload["timestamp"],
                "ora_utc": payload["ora_utc"],
                "rms": payload["rms"],
                "livello": payload["livello"],
                "colore": payload["colore"],
                "trend": payload["trend"],
                "delta_pct": payload["delta_pct"]
            })

        log.info("Storico CSV aggiornato.")

    except OSError as e:
        log.error("Errore salvataggio CSV: %s", e)
        raise


def salva_json(payload):
    """Scrive il JSON in modo atomico."""

    temporaneo = FILE_JSON.with_suffix(".tmp")

    try:
        with temporaneo.open("w", encoding="utf-8") as f:
            json.dump(
                payload,
                f,
                ensure_ascii=False,
                indent=2
            )

        temporaneo.replace(FILE_JSON)

        log.info("JSON aggiornato.")

    except OSError as e:
        log.error("Errore salvataggio JSON: %s", e)
        raise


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

    risultato = tremore()

    # DATO ASSENTE
    if risultato is None:

        payload = {
            "rms": None,
            "stazione": STAZIONE,
            "unita": "nm/s",
            **campi_ora(
                datetime.now(timezone.utc).timestamp()
            ),
            "livello": "assente",
            "colore": "grigio",
            "trend": "nd",
            "delta_pct": None,
            "stato_dato": "assente"
        }

        salva_json(payload)

        log.warning("Dati INGV assenti: JSON aggiornato.")

        return

    rms, ora = risultato
    ts = float(ora.timestamp)

    storico = leggi_storico()

    livello = classifica(rms)
    colore = colore_livello(livello)

    trend, delta = calcola_trend(
        rms,
        storico,
        ts
    )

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

    salva_json(payload)
    salva_storico(payload)

    log.info(
        "RMS: %.0f nm/s | livello: %s | colore: %s | trend: %s",
        rms,
        livello,
        colore,
        trend
    )


if __name__ == "__main__":
    main()
