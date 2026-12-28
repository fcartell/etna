import json, os, requests
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

DATI = os.getenv("TOPIC_DATI", "inserisci-topic-segreto-dati")
ALLARME = os.getenv("TOPIC_ALLARME", "inserisci-topic-segreto-allarme")
SOGLIA = float(os.getenv("SOGLIA", "1000"))
STAZIONI = ["ECPN", "EBCN", "ECNE", "EMFS"]

def tremore():
    client, fine = Client("INGV"), UTCDateTime()
    for sta in STAZIONI:
        try:
            st = client.get_waveforms("IV", sta, "*", "HHZ", fine - 1800, fine, attach_response=True)
            st.merge(fill_value="interpolate") # Evita gradini artificiali a zero
            st.detrend("linear").taper(0.05)
            st.remove_response(output="VEL", pre_filt=(0.1, 0.3, 8, 10))
            st.filter("bandpass", freqmin=0.5, freqmax=2.5, zerophase=True)
            
            tr = st[0]
            fs = int(tr.stats.sampling_rate)
            x = tr.data[60 * fs : -60 * fs]
            if len(x) < 600 * fs:
                continue
            
            # Prende gli ultimi 10 minuti e li divide in 10 blocchi da 1 minuto
            ultimi_10m = x[-600 * fs:].reshape(10, 60 * fs)
            rms_minuti = np.sqrt(np.mean(ultimi_10m ** 2, axis=1)) * 1e9
            
            # La mediana ignora eventuali picchi brevi (es. frane o micro-sismi)
            rms_robusto = float(np.median(rms_minuti))
            return sta, rms_robusto, tr.stats.endtime
        except Exception as e:
            print(f"{sta} saltata: {e}")
    raise SystemExit("Nessuna stazione disponibile")
