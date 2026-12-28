import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

# --------------------------------------------------
# CONFIGURAZIONE
# --------------------------------------------------

DATI = os.getenv("TOPIC_DATI", "")
ALLARME = os.getenv("TOPIC_ALLARME", "")

STAZIONE = "ECPN"
RETE = "IV"
CANALE = "HHZ"

# Soglie ECPN (nm/s): <=1000 Ordinario (Verde), 1001-31000 Moderato, >31000 Molto elevato
SOGLIA_ORDINARIO = float(os.getenv("SOGLIA_ORDINARIO", "1000"))
SOGLIA_MODERATO = float(os.getenv("SOGLIA_MODERATO", "31000"))

BANDA_MIN = 0.5
BANDA_MAX = 2.5

FRESCHEZZA_MAX = 15 * 60  # 15 minuti
FINESTRA_DATI = 30 * 60   # 30 minuti
MARGINE = 60              # 1 minuto per gli effetti di bordo

STORICO_CSV = Path(os.getenv("STORICO_CSV", "storico_ecpn.csv"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s UTC - %(levelname)s - %(message)s"
)

log = logging.getLogger("ETNA")


# --------------------------------------------------
# STORICO E CLASSIFICAZIONE (ECPN)
# --------------------------------------------------

def carica_storico() -> list[tuple[float, float]]:
    if not STORICO_CSV.exists():
        return []

    righe: list[tuple[float, float]] = []
    with STORICO_CSV.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if row.get("stazione") != STAZIONE:
                    continue
                ts = float(row["ts"])
                rms = float(row["rms"])
                if np.isfinite(ts) and np.isfinite(rms):
                    righe.append((ts, rms))
            except (KeyError, ValueError):
                continue

    righe.sort(key=lambda item: item[0])
    return righe


def salva_campione(ts: float, rms: float) -> None:
    STORICO_CSV.parent.mkdir(parents=True, exist_ok=True)
    nuovo = not STORICO_CSV.exists()

    with STORICO_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ts", "ora_utc", "stazione", "rms"])
        if nuovo:
            writer.writeheader()
        ora_utc = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        writer.writerow({
            "ts": f"{ts:.0f}",
            "ora_utc": ora_utc,
            "stazione": STAZIONE,
            "rms": f"{rms:.2f}"
        })


def classifica_livello(rms: float) -> str:
    if rms > SOGLIA_MODERATO:
        return "rosso"
    if rms > SOGLIA_ORDINARIO:
        return "giallo"
    return "verde"


def calcola_trend(
    rms_attuale: float,
    storico: list[tuple[float, float]],
    ts_attuale: float
) -> tuple[str, float | None]:
    finestra_prec = [
        v for ts, v in storico
        if (ts_attuale - 5400) <= ts <= (ts_attuale - 1800)
    ]
    if not finestra_prec:
        return "nd", None

    base = float(np.median(finestra_prec))
    if base <= 0:
        return "nd", None

    delta_pct = ((rms_attuale - base) / base) * 100.0
    if delta_pct >= 15.0:
        return "sale", delta_pct
    if delta_pct <= -15.0:
        return "scende", delta_pct
    return "stabile", delta_pct


# --------------------------------------------------
# CALCOLO DEL TREMORE (SOLO ECPN)
# --------------------------------------------------

def tremore():
    client = Client("INGV", timeout=60)
    adesso = UTCDateTime()

    log.info("Scaricamento dati stazione %s", STAZIONE)

    stream = client.get_waveforms(
        network=RETE,
        station=STAZIONE,
        location="*",
        channel=CANALE,
        starttime=adesso - FINESTRA_DATI,
        endtime=adesso,
        attach_response=True
    )

    if len(stream) == 0:
        log.warning("%s: nessun dato ricevuto", STAZIONE)
        return None

    stream.merge(fill_value="interpolate")
    stream.detrend("linear")
    stream.taper(0.05)

    stream.remove_response(
        output="VEL",
        pre_filt=(0.1, 0.3, 8, 10)
    )

    stream.filter(
        "bandpass",
        freqmin=BANDA_MIN,
        freqmax=BANDA_MAX,
        zerophase=True
    )

    candidati = []

    for tr in stream:
        fine_traccia = tr.stats.endtime
        eta = adesso - fine_traccia

        log.info(
            "%s: ultimo campione %s, ritardo %.1f minuti",
            STAZIONE,
            fine_traccia,
            eta / 60
        )

        if eta > FRESCHEZZA_MAX:
            log.warning("%s: dati troppo vecchi, ignorati", STAZIONE)
            continue

        if eta < -60:
            log.warning("%s: timestamp futuro non valido", STAZIONE)
            continue

        fs = float(tr.stats.sampling_rate)
        campioni_minuto = int(round(60 * fs))
        campioni_10min = campioni_minuto * 10

        dati = np.asarray(
            np.ma.filled(tr.data, np.nan),
            dtype=np.float64
        )

        if len(dati) <= 2 * campioni_minuto:
            continue

        dati = dati[campioni_minuto:-campioni_minuto]

        if len(dati) < campioni_10min:
            log.warning("%s: dati insufficienti", STAZIONE)
            continue

        ultimi_10m = dati[-campioni_10min:]

        if not np.all(np.isfinite(ultimi_10m)):
            log.warning("%s: dati non validi", STAZIONE)
            continue

        blocchi = ultimi_10m.reshape(10, campioni_minuto)
        rms_minuti = np.sqrt(np.mean(blocchi ** 2, axis=1)) * 1e9
        rms = float(np.median(rms_minuti))

        if not np.isfinite(rms):
            continue

        ora_misura = fine_traccia - MARGINE
        candidati.append({
            "stazione": STAZIONE,
            "rms": rms,
            "ora": ora_misura
        })

        log.info("%s: RMS %.2f nm/s", STAZIONE, rms)

    if not candidati:
        return None

    return max(candidati, key=lambda item: item["ora"])


# --------------------------------------------------
# PUBBLICAZIONE NTFY
# --------------------------------------------------

def pubblica(topic, messaggio, titolo, priorita="default", tags=None):
    if not topic:
        raise RuntimeError("Topic ntfy non configurato")

    headers = {
        "Title": titolo,
        "Priority": priorita
    }

    if tags:
        headers["Tags"] = tags

    risposta = requests.post(
        f"https://ntfy.sh/{topic}",
        data=messaggio.encode("utf-8"),
        headers=headers,
        timeout=30
    )

    risposta.raise_for_status()
    log.info("Pubblicazione completata su ntfy: %s", topic)


# --------------------------------------------------
# PROGRAMMA PRINCIPALE
# --------------------------------------------------

def main():
    if not DATI:
        raise RuntimeError("TOPIC_DATI non configurato")

    if not ALLARME:
        raise RuntimeError("TOPIC_ALLARME non configurato")

    risultato = tremore()
    ora_adesso = datetime.now(timezone.utc)

    if risultato is None:
        payload_assente = {
            "stazione": STAZIONE,
            "stato_dato": "assente",
            "ora": ora_adesso.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "ora_utc": ora_adesso.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp": int(ora_adesso.timestamp())
        }
        pubblica(
            DATI,
            json.dumps(payload_assente),
            f"Etna {STAZIONE} - DATO ASSENTE",
            tags="warning"
        )
        log.warning("Nessun dato valido per %s; pubblicato stato_dato=assente", STAZIONE)
        return

    rms = risultato["rms"]
    ora = risultato["ora"]
    ts = float(ora.timestamp)

    storico = carica_storico()
    livello = classifica_livello(rms)
    trend, delta_pct = calcola_trend(rms, storico, ts)
    salva_campione(ts, rms)

    ora_str = ora.strftime("%Y-%m-%d %H:%M:%S UTC")
    ora_iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "rms": int(round(rms)),
        "stazione": STAZIONE,
        "unita": "nm/s",
        "ora": ora_str,
        "ora_utc": ora_iso,
        "timestamp": int(ts),
        "livello": livello,
        "trend": trend,
        "delta_pct": round(delta_pct, 1) if delta_pct is not None else None,
        "soglia_ordinario": SOGLIA_ORDINARIO,
        "soglia_moderato": SOGLIA_MODERATO,
        "stato_dato": "ok"
    }

    tags_livello = {
        "verde": "green_circle",
        "giallo": "yellow_circle",
        "rosso": "red_circle"
    }.get(livello, "volcano")

    pubblica(
        DATI,
        json.dumps(payload),
        f"Etna {STAZIONE} - {livello.upper()}",
        priorita="high" if livello == "rosso" else "default",
        tags=tags_livello
    )

    log.info(
        "DATI PUBBLICATI: %s | %.2f nm/s | %s | trend=%s | %s",
        STAZIONE,
        rms,
        livello,
        trend,
        ora_str
    )

    if livello == "rosso":
        testo_allarme = (
            "ATTENZIONE: TREMORE MOLTO ELEVATO ETNA\n"
            f"Stazione: {STAZIONE}\n"
            f"RMS: {rms:.2f} nm/s\n"
            f"Soglia moderato/rosso: {SOGLIA_MODERATO:.2f} nm/s\n"
            f"Trend: {trend}\n"
            f"Misurazione: {ora_str}"
        )

        pubblica(
            ALLARME,
            testo_allarme,
            "ALLARME TREMORE ETNA",
            priorita="high",
            tags="volcano,warning"
        )

        log.warning("SOGLIA MOLTO ELEVATO SUPERATA")

    log.info("Elaborazione terminata correttamente")


if __name__ == "__main__":
    try:
        main()
    except Exception as errore:
        log.exception("ERRORE ELABORAZIONE ETNA: %s", errore)
        raise
