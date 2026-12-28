
import os
import json
import logging
import requests
import numpy as np

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

# --------------------------------------------------
# CONFIGURAZIONE
# --------------------------------------------------

DATI = os.getenv("TOPIC_DATI", "")
ALLARME = os.getenv("TOPIC_ALLARME", "")
SOGLIA = float(os.getenv("SOGLIA", "1000"))

STAZIONI = ["ECPN", "EBCN", "ECNE", "EMFS"]

BANDA_MIN = 0.5
BANDA_MAX = 2.5

FRESCHEZZA_MAX = 15 * 60  # 15 minuti
FINESTRA_DATI = 30 * 60   # 30 minuti
MARGINE = 60              # 1 minuto per gli effetti di bordo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s UTC - %(levelname)s - %(message)s"
)

log = logging.getLogger("ETNA")


# --------------------------------------------------
# CALCOLO DEL TREMORE
# --------------------------------------------------

def tremore():

    client = Client("INGV", timeout=60)
    adesso = UTCDateTime()

    risultati = []

    for stazione in STAZIONI:

        try:
            log.info("Scaricamento dati stazione %s", stazione)

            stream = client.get_waveforms(
                network="IV",
                station=stazione,
                location="*",
                channel="HHZ",
                starttime=adesso - FINESTRA_DATI,
                endtime=adesso,
                attach_response=True
            )

            if len(stream) == 0:
                log.warning("%s: nessun dato ricevuto", stazione)
                continue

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

            for tr in stream:

                fine_traccia = tr.stats.endtime
                eta = adesso - fine_traccia

                log.info(
                    "%s: ultimo campione %s, ritardo %.1f minuti",
                    stazione,
                    fine_traccia,
                    eta / 60
                )

                # Non utilizzare registrazioni vecchie.
                if eta > FRESCHEZZA_MAX:
                    log.warning(
                        "%s: dati troppo vecchi, ignorati",
                        stazione
                    )
                    continue

                if eta < -60:
                    log.warning(
                        "%s: timestamp futuro non valido",
                        stazione
                    )
                    continue

                fs = float(tr.stats.sampling_rate)

                campioni_minuto = int(round(60 * fs))
                campioni_10min = campioni_minuto * 10

                dati = np.asarray(
                    np.ma.filled(tr.data, np.nan),
                    dtype=np.float64
                )

                # Esclude il primo e l'ultimo minuto.
                if len(dati) <= 2 * campioni_minuto:
                    continue

                dati = dati[
                    campioni_minuto:-campioni_minuto
                ]

                if len(dati) < campioni_10min:
                    log.warning(
                        "%s: dati insufficienti",
                        stazione
                    )
                    continue

                ultimi_10m = dati[-campioni_10min:]

                if not np.all(np.isfinite(ultimi_10m)):
                    log.warning(
                        "%s: dati non validi",
                        stazione
                    )
                    continue

                blocchi = ultimi_10m.reshape(
                    10,
                    campioni_minuto
                )

                rms_minuti = (
                    np.sqrt(
                        np.mean(blocchi ** 2, axis=1)
                    ) * 1e9
                )

                rms = float(np.median(rms_minuti))

                if not np.isfinite(rms):
                    continue

                # Fine effettiva della finestra analizzata.
                ora_misura = fine_traccia - MARGINE

                risultati.append({
                    "stazione": stazione,
                    "rms": rms,
                    "ora": ora_misura
                })

                log.info(
                    "%s: RMS %.2f nm/s",
                    stazione,
                    rms
                )

        except Exception as errore:
            log.exception(
                "Stazione %s non disponibile: %s",
                stazione,
                errore
            )

    if not risultati:
        raise RuntimeError(
            "Nessuna stazione con dati recenti e validi"
        )

    # Preferisce la registrazione più recente.
    migliore = max(
        risultati,
        key=lambda risultato: risultato["ora"]
    )

    return migliore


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

    stazione = risultato["stazione"]
    rms = risultato["rms"]
    ora = risultato["ora"]

    dati = {
        "rms": int(round(rms)),
        "stazione": stazione,
        "ora": ora.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "timestamp": int(ora.timestamp)
    }

    messaggio = json.dumps(dati)

    pubblica(
        DATI,
        messaggio,
        "Tremore Etna"
    )

    log.info(
        "DATI PUBBLICATI: %s | %.2f nm/s | %s",
        stazione,
        rms,
        dati["ora"]
    )

    # Allarme al superamento della soglia.
    if rms >= SOGLIA:

        testo_allarme = (
            "ATTENZIONE: TREMORE ELEVATO ETNA\n"
            f"Stazione: {stazione}\n"
            f"RMS: {rms:.2f} nm/s\n"
            f"Soglia: {SOGLIA:.2f} nm/s\n"
            f"Misurazione: {dati['ora']}"
        )

        pubblica(
            ALLARME,
            testo_allarme,
            "ALLARME TREMORE ETNA",
            priorita="high",
            tags="volcano,warning"
        )

        log.warning("SOGLIA DI ALLARME SUPERATA")

    log.info("Elaborazione terminata correttamente")


if __name__ == "__main__":

    try:
        main()

    except Exception as errore:
        log.exception("ERRORE ELABORAZIONE ETNA: %s", errore)
        raise
