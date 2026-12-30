
import csv
import json
import logging
import os
import tempfile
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
CANALI = ["HHZ", "EHZ"]

SOGLIA_ORDINARIO = float(os.getenv("SOGLIA_ORDINARIO", "400"))
SOGLIA_MODERATO = float(os.getenv("SOGLIA_MODERATO", "1000"))
SOGLIA_ELEVATO = float(os.getenv("SOGLIA_ELEVATO", "2100"))

SOGLIA_ANDAMENTO = 1.0

FINESTRA_DATI = 30 * 60
FRESCHEZZA_MAX = 15 * 60
MARGINE = 60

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
# CREAZIONE CSV
# ============================================================

def crea_csv_se_necessario():

    FILE_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if FILE_CSV.exists() and FILE_CSV.stat().st_size > 0:
        return

    logging.info("CSV assente o vuoto: creazione intestazione")

    with FILE_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLONNE_CSV
        )

        writer.writeheader()


# ============================================================
# LETTURA STORICO CSV
# ============================================================

def leggi_storico():

    storico = []

    if not FILE_CSV.exists():
        return storico

    try:

        with FILE_CSV.open(
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                logging.warning("CSV senza intestazione")
                return storico

            if (
                "timestamp" not in reader.fieldnames
                or "rms" not in reader.fieldnames
            ):
                logging.error(
                    "CSV non valido: mancano le colonne timestamp o rms"
                )
                return storico

            for riga in reader:

                try:

                    timestamp = float(riga["timestamp"])
                    rms = float(riga["rms"])

                    if not np.isfinite(timestamp):
                        continue

                    if not np.isfinite(rms) or rms < 0:
                        continue

                    storico.append({
                        "timestamp": timestamp,
                        "ora_utc": riga.get("ora_utc", ""),
                        "rms": rms,
                        "livello": riga.get("livello", ""),
                        "colore": riga.get("colore", ""),
                        "trend": riga.get("trend", ""),
                        "delta_pct": riga.get("delta_pct", "")
                    })

                except (ValueError, KeyError, TypeError):
                    continue

    except Exception:

        logging.exception(
            "Errore durante la lettura dello storico CSV"
        )

    storico.sort(
        key=lambda x: x["timestamp"]
    )

    logging.info(
        "Storico CSV letto: %d misurazioni",
        len(storico)
    )

    return storico


# ============================================================
# SCRITTURA CSV ATOMICA
# ============================================================

def scrivi_csv(storico):

    FILE_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fd, percorso_temp = tempfile.mkstemp(
        prefix="storico_etna_",
        suffix=".tmp",
        dir=str(FILE_CSV.parent)
    )

    try:

        with os.fdopen(
            fd,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=COLONNE_CSV
            )

            writer.writeheader()

            for elemento in storico:

                writer.writerow({
                    "timestamp": elemento["timestamp"],
                    "ora_utc": elemento.get("ora_utc", ""),
                    "rms": elemento["rms"],
                    "livello": elemento.get("livello", ""),
                    "colore": elemento.get("colore", ""),
                    "trend": elemento.get("trend", ""),
                    "delta_pct": elemento.get("delta_pct", "")
                })

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            percorso_temp,
            FILE_CSV
        )

    finally:

        if os.path.exists(percorso_temp):
            os.remove(percorso_temp)


# ============================================================
# CALCOLO DELLE PERCENTUALI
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


# ============================================================
# CONFRONTO CON ULTIMA MISURAZIONE
# ============================================================

def calcola_ultima(rms, storico):

    if not storico:
        return None, "nd"

    precedente = storico[-1]["rms"]

    delta = calcola_delta(
        rms,
        precedente
    )

    return delta, direzione(delta)


# ============================================================
# CALCOLO TENDENZA STORICA
# ============================================================

def calcola_tendenza(rms, storico, timestamp):

    # Finestra principale: 90-30 minuti prima.

    inizio = timestamp - 90 * 60
    fine = timestamp - 30 * 60

    valori = [
        elemento["rms"]
        for elemento in storico
        if inizio <= elemento["timestamp"] <= fine
    ]

    # Finestra alternativa: 30-10 minuti prima.

    if len(valori) < 3:

        inizio = timestamp - 30 * 60
        fine = timestamp - 10 * 60

        valori = [
            elemento["rms"]
            for elemento in storico
            if inizio <= elemento["timestamp"] <= fine
        ]

    if len(valori) < 3:
        return None, "nd"

    riferimento = float(
        np.median(valori)
    )

    delta = calcola_delta(
        rms,
        riferimento
    )

    return delta, direzione(delta)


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

    crea_csv_se_necessario()

    storico = leggi_storico()

    # Evita duplicati dello stesso campione.

    duplicato = any(
        abs(elemento["timestamp"] - timestamp) < 0.001
        for elemento in storico
    )

    if duplicato:

        logging.warning(
            "CSV non aggiornato: misurazione già presente. "
            "Timestamp: %.3f",
            timestamp
        )

        logging.info(
            "Numero misurazioni già presenti: %d",
            len(storico)
        )

        return False

    data_ora = datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    )

    nuova_riga = {
        "timestamp": timestamp,
        "ora_utc": data_ora.strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "rms": round(rms, 2),
        "livello": livello,
        "colore": colore,
        "trend": trend,
        "delta_pct": (
            round(delta_pct, 2)
            if delta_pct is not None
            else ""
        )
    }

    storico.append(nuova_riga)

    # Ordina cronologicamente.

    storico.sort(
        key=lambda x: x["timestamp"]
    )

    # Mantiene le ultime 12 ore.

    limite = timestamp - ORE_STORICO * 60 * 60

    storico = [
        elemento
        for elemento in storico
        if elemento["timestamp"] >= limite
    ]

    # Scrittura atomica del CSV.

    scrivi_csv(storico)

    # Verifica effettiva del file scritto.

    if not FILE_CSV.exists():
        raise RuntimeError("CSV non creato")

    if FILE_CSV.stat().st_size == 0:
        raise RuntimeError("CSV creato ma vuoto")

    # Rilegge il CSV per verificare la nuova misurazione.

    verifica = leggi_storico()

    presente = any(
        abs(elemento["timestamp"] - timestamp) < 0.001
        for elemento in verifica
    )

    if not presente:
        raise RuntimeError(
            "Verifica CSV fallita: nuova misurazione non trovata"
        )

    logging.info("CSV AGGIORNATO CORRETTAMENTE")

    logging.info(
        "Misurazioni salvate: %d",
        len(verifica)
    )

    logging.info(
        "Ultima misurazione: %.2f nm/s",
        rms
    )

    logging.info(
        "Dimensione CSV: %d byte",
        FILE_CSV.stat().st_size
    )

    return True


# ============================================================
# SCRITTURA JSON
# ============================================================

def scrivi_json(dati):

    FILE_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    contenuto = json.dumps(
        dati,
        ensure_ascii=False,
        indent=2
    )

    fd, percorso_temp = tempfile.mkstemp(
        prefix="dati_etna_",
        suffix=".tmp",
        dir=str(FILE_JSON.parent)
    )

    try:

        with os.fdopen(
            fd,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(contenuto)
            file.write("\n")

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            percorso_temp,
            FILE_JSON
        )

    finally:

        if os.path.exists(percorso_temp):
            os.remove(percorso_temp)


# ============================================================
# ACQUISIZIONE E CALCOLO RMS INGV
# ============================================================

def tremore():

    client = Client("INGV")

    fine = UTCDateTime.now()
    inizio = fine - FINESTRA_DATI

    logging.info(
        "Acquisizione INGV: %s.%s %s",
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
            "Nessun segnale ricevuto da INGV"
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
                continue

            if not np.all(np.isfinite(dati)):
                continue

            ritardo = (
                fine.timestamp -
                traccia.stats.endtime.timestamp
            )

            if ritardo < -MARGINE or ritardo > FRESCHEZZA_MAX:

                logging.warning(
                    "Canale %s escluso: dati non aggiornati (%.1f secondi)",
                    traccia.stats.channel,
                    ritardo
                )

                continue

            # Esclude il primo e l'ultimo minuto.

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

            # Ultimi 10 minuti disponibili.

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

            durata = (
                len(dati_validi) / frequenza
            )

            if durata < 540:
                continue

            # Dieci finestre consecutive di un minuto.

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
                continue

            rms = float(
                np.median(rms_finestre) * 1e9
            )

            if not np.isfinite(rms) or rms < 0:
                continue

            candidati.append({
                "rms": rms,

                # IMPORTANTE:
                # ObsPy UTCDateTime.timestamp è una proprietà,
                # non una funzione. Non aggiungere parentesi.

                "timestamp": traccia_valida.stats.endtime.timestamp,

                "canale": traccia.stats.channel
            })

            logging.info(
                "Canale %s: RMS %.2f nm/s",
                traccia.stats.channel,
                rms
            )

        except Exception:

            logging.exception(
                "Errore nell'elaborazione del canale %s",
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
# DATI NON DISPONIBILI
# ============================================================

def pubblica_assente(messaggio):

    adesso = datetime.now(timezone.utc)
    timestamp = adesso.timestamp()

    dati = {
        "stazione": STAZIONE,
        "stato_dato": "assente",
        "messaggio": str(messaggio),

        "timestamp": timestamp,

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

    # Crea almeno l'intestazione CSV.

    crea_csv_se_necessario()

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

    # Calcola i confronti prima di aggiungere
    # la misurazione attuale allo storico.

    delta_ultima, trend_ultima = calcola_ultima(
        rms,
        storico
    )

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

    # Aggiorna il JSON.

    scrivi_json(dati)

    logging.info(
        "JSON aggiornato correttamente"
    )

    # Aggiorna il CSV.

    aggiornato = aggiorna_csv(
        timestamp=timestamp,
        rms=round(rms, 2),
        livello=livello,
        colore=colore,
        trend=trend,
        delta_pct=delta_pct
    )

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

    if aggiornato:
        logging.info("ELABORAZIONE COMPLETATA: CSV aggiornato")
    else:
        logging.warning(
            "ELABORAZIONE COMPLETATA: CSV invariato, campione duplicato"
        )

    logging.info("====================================")


# ============================================================
# AVVIO
# ============================================================

if __name__ == "__main__":
    main()
