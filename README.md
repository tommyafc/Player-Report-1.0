# Player Report · web app

App Streamlit che genera il **report 1 (profilo)** e il **report 2 (archetipo)** di un giocatore.

## Contenuto
| File | A cosa serve |
|---|---|
| `app.py` | interfaccia (scelta giocatore, anteprima, download PNG / zip) |
| `report_service.py` | prepara i dati e genera i report (stessi passaggi di `player_report.py`) |
| `player_report.py` | il codice dei report (identico a quello che usi in locale) |
| `requirements.txt` | librerie da installare |
| `data/` | i dati dell'app: `dataset_finale.csv`, `touches.csv.gz` e `update_label.txt` (data mostrata nel footer dei report) |
| `fonts/` | (opzionale) font `.ttf/.otf` (es. Montserrat) usati nei report |

## Provarla in locale
```bash
pip install -r requirements.txt
streamlit run app.py
```
I dati sono gia' nella cartella `data/`: l'app non chiede nessun upload.

## Pubblicarla (GitHub + Streamlit Community Cloud)
1. Crea un repository GitHub **privato** (i dati vengono da WhoScored e sono dentro `data/`) e carica tutti questi file.
2. Vai su https://share.streamlit.io, accedi con GitHub, scegli **New app**, seleziona il repository, branch `main` e file principale `app.py`.
3. Deploy. Al primo avvio installa le librerie (qualche minuto). Il repository privato va autorizzato quando Streamlit lo chiede.

## Aggiornare i dati o i report
- **Nuovi dati:** rigenera `dataset_finale.csv` e `touches.csv.gz` con `build_dataset.py`, sostituisci i file in `data/`, aggiorna la data in `data/update_label.txt` e fai commit: l'app si aggiorna da sola.
- **Modifiche ai report:** sostituisci `player_report.py` con la versione nuova e fai commit: l'app si aggiorna da sola.
- Gli archetipi dipendono dai dati: se cambiano i cluster, aggiorna i nomi in `ARCHETYPES` dentro `player_report.py`.


## Struttura (multipagina)
- `app.py` – router (`st.navigation`): Presentazione, Report giocatore, Esplora giocatori.
- `views/home.py` – pagina di presentazione (profilo X https://x.com/Onesto_analyst, descrizione, link alle altre pagine).
- `views/report.py` – generatore dei report 1 e 2 con filtri a cascata campionato → squadra → ruolo → giocatore.
- `views/explorer.py` + `explorer_service.py` – tabella con filtri (campionato, squadra, ruolo, archetipo, minuti, età) e criteri su score globali / metriche singole (percentile minimo, AND/OR, sul campione o sul ruolo); i giocatori che rispettano i criteri sono evidenziati.
- `common.py` – ricerca dati e cache. Servono sempre `data/dataset_finale.csv` e `data/touches.csv.gz`.
- Streamlit minimo consigliato: 1.40.
