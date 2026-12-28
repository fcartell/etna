
import json
import os
import requests
import numpy as np

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

DATI = os.getenv("TOPIC_DATI", "")
ALLARME = os.getenv("TOPIC_ALLARME", "")
SOGLIA = float(os.getenv("SOGLIA", "1000"))

STAZIONI = ["ECPN", "EBCN", "ECNE", "EMFS"]
NTFY = "https://ntfy.sh"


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
        f"{NTFY}/{topic}",
        data=messaggio.encode("utf-8"),
        headers=headers,
        timeout=30
    )
    risposta.raise_for_status()


def tremore():
    client = Client("INGV")
    fine = UTCDateTime()

    for sta in STAZIONI:
        try:
            st = client.get_waveforms(
                "IV", sta, "*", "HHZ",
                fine - 1800, fine,
                attach_response=True
            )

            if len(st) == 0:
                continue

            st.merge(fill_value="interpolate")
            st.detrend("linear")
            st.taper(0.05)

            st.remove_response(
                output="VEL",
                pre_filt=(0.1, 0.3, 8, 10)
            )

            st.filter(
                "bandpass",
                freqmin=0.5,
                freqmax=2.5,
                zerophase=True
            )

            tr = st[0]
            fs = float(tr.stats.sampling_rate)
            campioni_minuto = int(round(60 * fs))

            dati = np.asarray(tr.data, dtype=np.float64)

            # Esclude il primo e l'ultimo minuto.
            dati = dati[campioni_minuto:-campioni_minuto]

            campioni_10m = 10 * campioni_minuto

            if len(dati) < campioni_10m:
                continue

            # Ultimi 10 minuti validi, divisi in 10 blocchi.
            ultimi_10m = dati[-campioni_10m:]

            if not np.all(np.isfinite(ultimi_10m)):
                continue

            blocchi = ultimi_10m.reshape(
                10, campioni_minuto
            )

            rms_minuti = (
                np.sqrt(np.mean(blocchi ** 2, axis=1))
                * 1e9
            )

            rms_robusto = float(np.median(rms_minuti))

            # Fine effettiva della finestra analizzata.
            ora_finestra = tr.stats.endtime - 60

            return sta, rms_robusto, ora_finestra

        except Exception as e:
            print(f"{sta} saltata: {e}")

    raise RuntimeError("Nessuna stazione disponibile")


def main():
    stazione, rms, ora = tremore()

    # Il widget Android legge rms come intero.
    dati = {
        "rms": int(round(rms)),
        "ora": ora.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "stazione": stazione
    }

    pubblica(
        DATI,
        json.dumps(dati),
        "Tremore Etna"
    )

    print(
        f"Pubblicato: {stazione} - "
        f"{dati['rms']} nm/s - {dati['ora']}"
    )

    if rms >= SOGLIA:
        messaggio = (
            f"ATTENZIONE: tremore elevato sull'Etna.\n"
            f"Stazione: {stazione}\n"
            f"RMS: {rms:.1f} nm/s\n"
            f"Soglia: {SOGLIA:.1f} nm/s\n"
            f"Ora: {dati['ora']}"
        )

        pubblica(
            ALLARME,
            messaggio,
            "ALLARME TREMORE ETNA",
            priorita="high",
            tags="volcano,warning"
        )

        print("ALLARME pubblicato")


if __name__ == "__main__":
    main()
