"""Calcola il tremore dell'Etna (RMS) e lo invia a ntfy. pip install obspy requests"""
import json, os, requests
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

# Scegli nomi lunghi e difficili da indovinare: i topic di ntfy.sh sono pubblici
DATI = os.getenv("TOPIC_DATI", "etna-dati-CrtFba77")
ALLARME = os.getenv("TOPIC_ALLARME", "etna-allarme-CrtFba77")
SOGLIA = float(os.getenv("SOGLIA", "1000"))  # nm/s, indicativa: non è una soglia INGV
STAZIONI = ["ECPN", "EBCN", "ECNE", "EMFS"]

def tremore():
    client, fine = Client("INGV"), UTCDateTime()
    for sta in STAZIONI:
        try:
            st = client.get_waveforms("IV", sta, "*", "HHZ", fine - 1800, fine,
                                      attach_response=True)
            st.merge(fill_value=0)
            st.detrend("linear").taper(0.05)
            st.remove_response(output="VEL", pre_filt=(0.1, 0.3, 8, 10))
            st.filter("bandpass", freqmin=0.5, freqmax=2.5, zerophase=True)
            tr = st[0]
            x = tr.data[int(60 * tr.stats.sampling_rate):-int(60 * tr.stats.sampling_rate)]
            if len(x) < 300 * tr.stats.sampling_rate:
                continue
            rms = float(np.sqrt(np.mean(x[-int(600 * tr.stats.sampling_rate):] ** 2)) * 1e9)
            return sta, rms, tr.stats.endtime
        except Exception as e:
            print(sta, "non disponibile:", e)
    raise SystemExit("Nessuna stazione disponibile")

def precedente():
    try:
        r = requests.get(f"https://ntfy.sh/{DATI}/json?poll=1&since=12h", timeout=20)
        return json.loads(json.loads(r.text.strip().splitlines()[-1])["message"])["rms"]
    except Exception:
        return 0

sta, rms, ora = tremore()
prima = precedente()
dati = {"rms": round(rms), "stazione": sta, "ora": ora.strftime("%d/%m %H:%M UTC")}
requests.post(f"https://ntfy.sh/{DATI}", data=json.dumps(dati), timeout=20).raise_for_status()
# Avvisa solo quando la soglia viene superata, non a ogni esecuzione
if rms >= SOGLIA > prima:
    requests.post(f"https://ntfy.sh/{ALLARME}", timeout=20,
                  data=f"Tremore Etna {rms:.0f} nm/s ({sta}, {dati['ora']})".encode(),
                  headers={"Title": "Tremore Etna alto", "Priority": "high"}).raise_for_status()
print(dati)
