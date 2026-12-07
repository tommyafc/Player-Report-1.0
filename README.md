# Player Report · web app

App Streamlit che genera il **report 1 (profilo)** e il **report 2 (archetipo)** di un giocatore.

## Contenuto
| File | A cosa serve |
|---|---|
| `app.py` | interfaccia (scelta giocatore, anteprima, download PNG / zip) |
| `report_service.py` | prepara i dati e genera i report (stessi passaggi di `player_report.py`) |
| `player_report.py` | il codice dei report (identico a quello che usi in locale) |
| `requirements.txt` | librerie da installare |
| `data/` | (opzionale) `dataset_finale.csv` e `touches.csv.gz` da usare senza caricarli ogni volta |
| `fonts/` | (opzionale) font `.ttf/.otf` (es. Montserrat) usati nei report |

## Provarla in locale
```bash
pip install -r requirements.txt
streamlit run app.py
```
Poi carica `dataset_finale.csv` e `touches.csv.gz` dalla barra laterale (oppure mettili in `data/`).

## Pubblicarla (GitHub + Streamlit Community Cloud)
1. Crea un repository GitHub (meglio **privato**, i dati vengono da WhoScored) e carica tutti questi file.
2. Vai su https://share.streamlit.io, accedi con GitHub, scegli **New app**, seleziona il repository, branch `main` e file principale `app.py`.
3. Deploy. Al primo avvio installa le librerie (qualche minuto).

## Aggiornare i dati o i report
- **Nuovi dati:** rigenera `dataset_finale.csv` e `touches.csv.gz` con `build_dataset.py` e caricali nell'app (o sostituisci quelli in `data/` e fai commit).
- **Modifiche ai report:** sostituisci `player_report.py` con la versione nuova e fai commit: l'app si aggiorna da sola.
- Gli archetipi dipendono dai dati: se cambiano i cluster, aggiorna i nomi in `ARCHETYPES` dentro `player_report.py`.
