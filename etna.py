
import csv
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client


# ============================================================
# CONFIGURAZIONE
# ============================================================

STAZIONE = "ESLN"
RETE = "IV"

# Si acquisisce la componente verticale
CANALI = ["HHZ"]

SOGLIA_ORDINARIO = float(os.getenv("SOGLIA_ORDINARIO", "410"))
SOGLIA_MODERATO = float(os.getenv("SOGLIA_MODERATO", "1000"))
SOGLIA_ELEVATO = float(os.getenv("SOGLIA_ELEVATO", "2100"))

SOGLIA_ANDAMENTO = 1.0

FINESTRA_DATI = 30 * 60
FRESCHEZZA_MAX = 15 * 60
MARGINE = 60

# Intervallo tra l'inizio di due acquisizioni consecutive
INTERVALLO_AGGIORNAMENTO = 60

ORE_STORICO = 12

FILE_JSON = Path("dati_etna.json")
FILE_CSV = Path("storico_etna.csv")

COLONNE_CSV = [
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
    format="%(asctime)s %(levelname)s: %(message)s"
)


# ============================================================
# SCRITTURA ATOMICA DEI FILE
# ============================================================

def scrivi_file_atomico(percorso, contenuto):
    percorso.parent.mkdir(parents=True, exist_ok=True)

    fd, temporaneo = tempfile.mkstemp(
        prefix=percorso.stem + "_",
        suffix=".tmp",
        dir=str(percorso.parent)
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
            newline=""
        ) as file:
            file.write(contenuto)

        os.replace(temporaneo, percorso)

    finally:
        if os.path.exists(temporaneo):
            os.remove(temporaneo)


# ============================================================
# CLASSIFICAZIONE RMS
# ============================================================

def classifica(rms):

    if rms > SOGLIA_ELEVATO:
        return "eruzione"

    if rms >= SOGLIA_MODERATO:
        return "elevato"

    if rms >= SOGLIA_ORDINARIO:
        return "moderato"

    return "verde"


def colore_livello(livello):

    colori = {
        "verde": "verde",
        "moderato": "giallo",
        "elevato": "giallo",
        "eruzione": "rosso"
    }

    return colori.get(livello, "grigio")


# ============================================================
# LETTURA CSV
# ============================================================

def leggi_righe_csv():

    if not FILE_CSV.exists():
        return []

    try:
        with FILE_CSV.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            righe = []

            for riga in reader:

                try:
                    timestamp = float(riga["timestamp"])
                    rms = float(riga["rms"])

                    if not np.isfinite(timestamp):
                        continue

                    if not np.isfinite(rms) or rms < 0:
                        continue

                    righe.append({
                        "timestamp": timestamp,
                        "ora_utc": riga.get("ora_utc", ""),
                        "rms": rms,
                        "livello": riga.get("livello", ""),
                        "colore": riga.get("colore", ""),
                        "trend": riga.get("trend", "nd"),
                        "delta_pct": riga.get("delta_pct", "")
                    })

                except (ValueError, KeyError, TypeError):
                    continue

            return righe

    except Exception:
        logging.exception("Errore lettura CSV")
        return []


def leggi_storico():

    righe = leggi_righe_csv()

    storico = []

    for riga in righe:

        storico.append({
            "timestamp": riga["timestamp"],
            "rms": riga["rms"],
            "livello": riga["livello"]
        })

    storico.sort(key=lambda x: x["timestamp"])

    return storico


# ============================================================
# CALCOLO ANDAMENTO
# ============================================================

def calcola_delta(attuale, precedente):

    if precedente is None or precedente <= 0:
        return None

    return (
        (attuale - precedente) / precedente
    ) * 100.0


def direzione(delta):

    if delta is None:
        return "nd"

    if delta >= SOGLIA_ANDAMENTO:
        return "in aumento"

    if delta <= -SOGLIA_ANDAMENTO:
        return "in calo"

    return "stabile"


def calcola_ultima(rms, storico):

    if not storico:
        return None, "nd"

    precedente = storico[-1]["rms"]

    delta = calcola_delta(
        rms,
        precedente
    )

    return delta, direzione(delta)


def calcola_tendenza(rms, storico, timestamp):

    # Finestra principale: da 90 a 30 minuti prima
    inizio = timestamp - 90 * 60
    fine = timestamp - 30 * 60

    valori = [
        elemento["rms"]
        for elemento in storico
        if inizio <= elemento["timestamp"] <= fine
    ]

    # Finestra alternativa: da 30 a 10 minuti prima
    # Si utilizza se la finestra principale ha meno di 2 valori.
    if len(valori) < 2:

        inizio = timestamp - 30 * 60
        fine = timestamp - 10 * 60

        valori = [
            elemento["rms"]
            for elemento in storico
            if inizio <= elemento["timestamp"] <= fine
        ]

    # Sono sufficienti almeno 2 misurazioni storiche
    if len(valori) < 2:
        return None, "nd"

    riferimento = float(np.median(valori))

    delta = calcola_delta(
        rms,
        riferimento
    )

    return delta, direzione(delta)


# ============================================================
# SCRITTURA JSON
# ============================================================

def scrivi_json(dati):

    contenuto = json.dumps(
        dati,
        ensure_ascii=False,
        indent=2
    ) + "\n"

    scrivi_file_atomico(
        FILE_JSON,
        contenuto
    )

    logging.info("JSON aggiornato")


# ============================================================
# AGGIORNAMENTO CSV
# ============================================================

def aggiorna_csv(
    timestamp,
    rms,
    livello,
    colore,
    trend,
    delta_pct
):

    righe = leggi_righe_csv()

    # Evita duplicati
    for riga in righe:

        if abs(riga["timestamp"] - timestamp) < 0.001:
            logging.warning("Misurazione già presente nel CSV")
            return False

    data_ora = datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    )

    ora_utc = data_ora.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    righe.append({
        "timestamp": timestamp,
        "ora_utc": ora_utc,
        "rms": round(rms, 2),
        "livello": livello,
        "colore": colore,
        "trend": trend,
        "delta_pct": (
            round(delta_pct, 2)
            if delta_pct is not None
            else ""
        )
    })

    # Ordina cronologicamente
    righe.sort(
        key=lambda x: x["timestamp"]
    )

    # Conserva le ultime 12 ore
    limite = timestamp - ORE_STORICO * 3600

    righe = [
        riga
        for riga in righe
        if riga["timestamp"] >= limite
    ]

    # Scrittura temporanea
    from io import StringIO

    buffer = StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=COLONNE_CSV
    )

    writer.writeheader()

    for riga in righe:

        writer.writerow({
            "timestamp": riga["timestamp"],
            "ora_utc": riga["ora_utc"],
            "rms": riga["rms"],
            "livello": riga["livello"],
            "colore": riga["colore"],
            "trend": riga["trend"],
            "delta_pct": riga["delta_pct"]
        })

    scrivi_file_atomico(
        FILE_CSV,
        buffer.getvalue()
    )

    logging.info(
        "CSV aggiornato: %s misurazioni",
        len(righe)
    )

    return True


# ============================================================
# ACQUISIZIONE INGV E CALCOLO RMS
# ============================================================

def tremore():

    client = Client("INGV")

    fine = UTCDateTime.now()
    inizio = fine - FINESTRA_DATI

    logging.info(
        "Richiesta dati %s.%s canale %s",
        RETE,
        STAZIONE,
        ",".join(CANALI)
    )

    stream = client.get_waveforms(
        network=RETE,
        station=STAZIONE,
        location="*",
        channel=",".join(CANALI),
        starttime=inizio,
        endtime=fine,
        attach_response=True
    )

    if len(stream) == 0:
        raise RuntimeError(
            "INGV non ha restituito tracce"
        )

    logging.info(
        "Tracce ricevute: %s",
        len(stream)
    )

    for traccia in stream:

        logging.info(
            "Traccia %s: inizio=%s fine=%s campioni=%s",
            traccia.id,
            traccia.stats.starttime,
            traccia.stats.endtime,
            len(traccia.data)
        )

    stream.merge(
        method=1,
        fill_value="interpolate"
    )

    stream.detrend("linear")
    stream.taper(max_percentage=0.02)

    stream.remove_response(
        output="VEL",
        pre_filt=(0.1, 0.3, 8.0, 10.0)
    )

    stream.filter(
        "bandpass",
        freqmin=0.5,
        freqmax=2.5,
        corners=4,
        zerophase=True
    )

    candidati = []

    for traccia in stream:

        try:

            dati = np.asarray(
                traccia.data,
                dtype=np.float64
            )

            if len(dati) == 0:
                logging.warning("Traccia vuota")
                continue

            if not np.all(np.isfinite(dati)):
                logging.warning("Traccia con dati non finiti")
                continue

            # ObsPy timestamp è una proprietà numerica.
            # Non deve avere parentesi.

            ritardo = (
                fine.timestamp -
                traccia.stats.endtime.timestamp
            )

            logging.info(
                "Ritardo %s: %.1f secondi",
                traccia.id,
                ritardo
            )

            if ritardo < -MARGINE or ritardo > FRESCHEZZA_MAX:

                logging.warning(
                    "Traccia scartata per ritardo: %s",
                    traccia.id
                )

                continue

            # Esclude il primo e l'ultimo minuto
            inizio_valido = (
                traccia.stats.starttime + 60
            )

            fine_valida = (
                traccia.stats.endtime - 60
            )

            if fine_valida <= inizio_valido:
                continue

            traccia_valida = traccia.copy()

            traccia_valida.trim(
                starttime=inizio_valido,
                endtime=fine_valida
            )

            # Ultimi 10 minuti disponibili
            fine_analisi = traccia_valida.stats.endtime

            inizio_analisi = fine_analisi - 600

            traccia_valida.trim(
                starttime=inizio_analisi,
                endtime=fine_analisi
            )

            dati_validi = np.asarray(
                traccia_valida.data,
                dtype=np.float64
            )

            frequenza = float(
                traccia_valida.stats.sampling_rate
            )

            if frequenza <= 0 or len(dati_validi) == 0:
                continue

            durata = len(dati_validi) / frequenza

            logging.info(
                "Durata analizzata: %.1f secondi",
                durata
            )

            if durata < 540:
                logging.warning(
                    "Durata insufficiente: %.1f secondi",
                    durata
                )
                continue

            # Dieci finestre di un minuto
            rms_finestre = []

            for indice in range(10):

                posizione_inizio = int(
                    indice * 60 * frequenza
                )

                posizione_fine = int(
                    (indice + 1) * 60 * frequenza
                )

                blocco = dati_validi[
                    posizione_inizio:posizione_fine
                ]

                if len(blocco) == 0:
                    continue

                rms_blocco = float(
                    np.sqrt(
                        np.mean(
                            np.square(blocco)
                        )
                    )
                )

                if np.isfinite(rms_blocco):
                    rms_finestre.append(rms_blocco)

            if len(rms_finestre) < 8:

                logging.warning(
                    "Finestre RMS valide insufficienti: %s",
                    len(rms_finestre)
                )

                continue

            rms = float(
                np.median(rms_finestre) * 1e9
            )

            if not np.isfinite(rms) or rms < 0:
                continue

            # Proprietà ObsPy senza parentesi
            timestamp = (
                traccia_valida.stats.endtime.timestamp
            )

            candidati.append({
                "rms": rms,
                "timestamp": timestamp,
                "canale": traccia.stats.channel
            })

            logging.info(
                "RMS valido %s: %.2f nm/s",
                traccia.stats.channel,
                rms
            )

        except Exception:

            logging.exception(
                "Errore elaborazione canale %s",
                traccia.stats.channel
            )

    if not candidati:

        raise RuntimeError(
            "Nessun canale ha prodotto una misurazione RMS valida"
        )

    risultato = max(
        candidati,
        key=lambda x: x["timestamp"]
    )

    logging.info(
        "Canale selezionato: %s",
        risultato["canale"]
    )

    return risultato


# ============================================================
# PUBBLICAZIONE DATI ASSENTI
# ============================================================

def pubblica_assente(messaggio):

    adesso = datetime.now(timezone.utc)

    dati = {
        "stazione": STAZIONE,
        "stato_dato": "assente",
        "messaggio": str(messaggio),

        "timestamp": adesso.timestamp(),

        "ora": adesso.strftime(
            "%d/%m %H:%M UTC"
        ),

        "ora_utc": adesso.strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),

        "rms": None,
        "unita": "nm/s",

        "livello": "nd",
        "colore": "grigio",

        "trend_ultima": "nd",
        "delta_ultima": None,

        "trend": "nd",
        "delta_pct": None,

        "soglia_andamento": SOGLIA_ANDAMENTO,

        "soglie": {
            "ordinario": SOGLIA_ORDINARIO,
            "moderato": SOGLIA_MODERATO,
            "elevato": SOGLIA_ELEVATO
        }
    }

    scrivi_json(dati)

    logging.warning(
        "Dato assente: %s",
        messaggio
    )


# ============================================================
# PROGRAMMA PRINCIPALE
# ============================================================

def main():

    logging.info("====================================")
    logging.info("AVVIO MONITORAGGIO ETNA")
    logging.info("====================================")

    try:

        risultato = tremore()

    except Exception as errore:

        logging.exception(
            "Acquisizione RMS non riuscita"
        )

        pubblica_assente(str(errore))

        return

    rms = risultato["rms"]
    timestamp = risultato["timestamp"]

    storico = leggi_storico()

    # Confronto con l'ultima misurazione
    delta_ultima, trend_ultima = calcola_ultima(
        rms,
        storico
    )

    # Confronto con la finestra storica
    delta_pct, trend = calcola_tendenza(
        rms,
        storico,
        timestamp
    )

    livello = classifica(rms)
    colore = colore_livello(livello)

    data_ora = datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    )

    dati = {
        "stazione": STAZIONE,
        "stato_dato": "ok",

        "rms": round(rms, 2),
        "unita": "nm/s",

        "timestamp": timestamp,

        "ora": data_ora.strftime(
            "%d/%m %H:%M UTC"
        ),

        "ora_utc": data_ora.strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),

        "livello": livello,
        "colore": colore,

        "trend_ultima": trend_ultima,

        "delta_ultima": (
            round(delta_ultima, 2)
            if delta_ultima is not None
            else None
        ),

        "trend": trend,

        "delta_pct": (
            round(delta_pct, 2)
            if delta_pct is not None
            else None
        ),

        "soglia_andamento": SOGLIA_ANDAMENTO,

        "soglie": {
            "ordinario": SOGLIA_ORDINARIO,
            "moderato": SOGLIA_MODERATO,
            "elevato": SOGLIA_ELEVATO
        }
    }

    # Aggiorna il CSV mantenendo tutte e sette le colonne
    aggiorna_csv(
        timestamp=timestamp,
        rms=round(rms, 2),
        livello=livello,
        colore=colore,
        trend=trend,
        delta_pct=delta_pct
    )

    # Pubblica il JSON che legge il widget Android
    scrivi_json(dati)

    logging.info("------------------------------------")

    logging.info(
        "RMS: %.2f nm/s",
        rms
    )

    logging.info(
        "LIVELLO: %s",
        livello
    )

    logging.info(
        "ULTIMA: %s (%s%%)",
        trend_ultima,
        (
            round(delta_ultima, 2)
            if delta_ultima is not None
            else "nd"
        )
    )

    logging.info(
        "TENDENZA: %s (%s%%)",
        trend,
        (
            round(delta_pct, 2)
            if delta_pct is not None
            else "nd"
        )
    )

    logging.info("------------------------------------")
    logging.info("ELABORAZIONE COMPLETATA")


if __name__ == "__main__":

    logging.info("====================================")
    logging.info(
        "MONITORAGGIO CONTINUO AVVIATO - AGGIORNAMENTO OGNI %s SECONDI",
        INTERVALLO_AGGIORNAMENTO
    )
    logging.info("Per interrompere il programma premi CTRL+C")
    logging.info("====================================")

    while True:

        inizio_ciclo = time.monotonic()

        try:
            main()

        except KeyboardInterrupt:
            logging.info("Monitoraggio interrotto dall'utente")
            break

        except Exception:
            logging.exception("Errore imprevisto nel ciclo di acquisizione")

        durata_ciclo = time.monotonic() - inizio_ciclo
        attesa = max(0.0, INTERVALLO_AGGIORNAMENTO - durata_ciclo)

        logging.info(
            "Ciclo terminato in %.1f secondi. Prossima acquisizione tra %.1f secondi.",
            durata_ciclo,
            attesa
        )

        try:
            time.sleep(attesa)
        except KeyboardInterrupt:
            logging.info("Monitoraggio interrotto dall'utente")
            break
