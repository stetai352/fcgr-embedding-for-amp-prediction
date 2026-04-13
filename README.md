This is a copy repository for archiving purposes. The original repo can be found at  
https://zivgitlab.uni-muenster.de/ag-pria/projektseminare/ws-2025-2026-luna/bachelor-2.git

---

# Gruppe 2: Labeling Unsicherheiten

Die alte Readme ist jetzt in README_old.md zu finden.

## Informationen zur Installation bzw. zum Ausführen des Codes: 

1. Repository klonen: 

zum Klonen des Repositories einfach folgenden Befehl in der Kommandozeile ausführen: 

```bash
git clone https://zivgitlab.uni-muenster.de/ag-pria/projektseminare/ws-2025-2026-luna/bachelor-2.git
```
Falls ihr wie ich dann einen Fehler kommt logt euch statt mit Passwort mit einem Personal Access Token ein, welches ihr unter Profile Settings -> Access Tokens erstellen könnt.

2. Abhängigkeiten installieren:
Um die benötigten Pyhton Dependencies  zu installieren: 

Um konflikte zu verhindern evtl. venv
nutzen: 
```bash
python -m venv venv 
```
venv aktivieren: 

Windows:    

```bash 
.\venv\Scripts\activate
```

Mac, Linux: 

```bash
source venv/bin/activate
```
Dann die requirements.txt installieren:

```bash
pip install -r requirements.txt
```

3. Konfigurationsdatei anpassen: 

Damit nicht jeder ausversehen seine config pusht, würde ich für jedes neue feature einfach die `sample_config.yaml` eintragen. Diese kann man sich dann kopieren und in `config.yaml` umbenennen. Dort können wir dann eigene Parameter setzen, da diese in der `.gitignore` Datei eingetragen ist, wird die `config.yaml` nicht synchronisiert.

```bash
 cp sample_config.yaml config.yaml
```
## Vorgehen Kollaboration

Um änderungen am Code zu machen, am besten eigenen branch erstellen und diese kennzeichnen
(z.B. feature/sampling-strategy oder bugfix/model-train etc.) 
dazu würde ich die folgenden Kategorien vorschlagen: 
- feature/
- docs/
- bugfix/
- .... 

Einen branch erstellen: 
```bash
git checkout -b feature/<Name>
```

- Stellen die man im Code für andere Makieren möchte oder an dennen man Anmerkungen hat gerne mit `# TODO: <Anmerkung>` kennzeichnen 
- Für Anpassungen an den Docs oder Komentaren brauchen wir jetzt nicht unbeding Reviews würde ich sagen 
- Find auch Generell Reviews bei kleineren Sachen nervig aber gerne eure Meinung dazu Sagen.
- Für große Sachen einfach gucken, dass man nichts zerstört, wo sich wer anderes bei gedacht hat. 
- !!!! Beim Mergen Gucken, was ihr überschreibt !!!
- Einheitliche Schreibweise sprich snake_case für Variablen und Funktionen
  
## Umsetzungsschritte

Ich (Alex) hab jetzt einfach mal niedergeschrieben wie ich das Angehen würde, gerne Anmerkungen, Korrekturen, Ergänzungen oder Änderungen etc. hinzufügen, bzw. können Dienstag auch mal drüber sprechen, was ihr davon haltet. 

1. Konfigurierbares Script, dass sich Argumente bei Start aus der Konfigurationsdatei holt (z.B. config.yaml o.ä.). (schon angefangen)

2. Daten aus verschiedenen Quellen vereinheitlichen und in eine gemeinsame Repräsentation bringen 
3. Modular und auswählbare Samplingstrategien implementieren bzw. erstmal Konzepte für Modularen Aufbau sammeln ( schon angefangen)
4. Einfaches Modell (Feed Forward Neural Network) auf FCGR trainieren
5. Benchmarking schreiben und evtl. Speichern, damit man schöne Graphen machen kann, wie die Sampling Strattegien sich auf das Modell in einzelnen Epochen auswirken etc. 


## Aufgaben: 

Aufgabenbereiche die in dem Vortreffen festgelegt wruden:

### 1. Generierung negativer Samples mit verschieden Samplingstrategien

Liste Potentieller Samplingstrategien (gerne erweitern:)) gerne auch mit links zu Papern o.ä.

- Random Negative Sampling: Zufällige Auswahl von Sequenzen aus dem Genom, die nicht mit bekannten positiven Beispielen übereinstimmen.
-

| Samplingstrategie | Beschreibung | Vorteile| Nachteile |
|-|--|---|---|
|-|--|---|---|

### 2. Start mit Training von FNN auf FCGR
- FCGR repräsentation durch scripts/data_to_fcgr.R 
### 3. Einfluss auf andere Encodings (z.B. One Hot Encoding) und Modelle (z.B. CNN oder auch Random Forests) testen
### 4. ausführliche Evaluation und Vergleich der Samplingstrategien


## Wiki für weitere Informationen zu Features und Implementationen


### Configuration
In der Konfigurationsdatei (z.B. config.yaml) können verschiedene Parameter für das Training und die Datenvorverarbeitung festgelegt werden.
Dazu gehören z.B.:
- Auswahl des Ursprungs Datensatzes ( Ich würde alle Datensätze erst einmal zu FCGR umwandeln, und dann nur die Bilddateien verwenden, die in dem jeweiligen Datensatz sind)
- Auswahl des Attributs für das Labeling ( Antibiotisch, Antifungal, Antibiotisch + Antifungal)
- Auswahl der negativen Samplestrategie
- Verbosity Level
- Trainieren vs. Trainiertes Modell weiter verwenden
- .... (weitere Ideen gerne ergänzen)
