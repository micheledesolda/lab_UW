Riproduzione dei confronti S10938
=================================

Dalla radice del repository, con Python 3.11 o successivo e Poetry,
eseguire ``poetry install``. Gli ingressi sono distribuiti nel repository.
Usare Bash e una directory di destinazione nuova o vuota. I comandi
usano un solo thread per le operazioni BLAS (algebra lineare) e il
backend non interattivo Agg per le figure.

Percorso S10938
---------------

Il blocco seguente parte dagli ingressi distribuiti. Le tre campagne
sono sequenziali. Il primo passaggio risolve gli ingressi operativi e
calcola il riferimento continuo. Il secondo riusa la parte operativa e
calcola le tracce estese per il confronto fra i due campionamenti.
Il terzo riusa queste tracce e calcola la diagnostica stratificata.
Il manifest generato accanto a ciascun archivio registra le impronte
SHA-256 dei file. Il manifest del secondo passaggio registra anche
l'impronta del primo. Conservare manifest e archivi con gli ingressi e
il checkout di origine. Rigenerare il manifest soltanto dopo una
produzione verificata, mai per aggirare un controllo di integrità.
Il passo di campionamento verifica la coincidenza del prefisso
ordinale con la traccia originale, escludendo il campione finale
che usa una derivata diversa. La diagnostica verifica i digest
degli ingressi e dei livelli riusati. Alla griglia operativa
ricalcola A e B con entrambe le durate e richiede l'identità
delle tracce con quelle archiviate.

.. code-block:: bash

   set -e
   export OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg
   mkdir -p validation_output
   out=$(mktemp -d "$PWD/validation_output/s10938.XXXXXXXX")

   write_manifest() {
       poetry run python - "$@" <<'PY'
   import hashlib
   import json
   from pathlib import Path
   import sys

   root = Path(sys.argv[1]).resolve()
   target = Path(sys.argv[2]).resolve()

   def fingerprint(path):
       with path.open("rb") as stream:
           digest = hashlib.file_digest(stream, "sha256").hexdigest()
       return {"path": str(path), "sha256": digest}

   provenance = json.loads((root / "summary.json").read_text())["provenance"]
   keys = ("control", "acquisition", "mechanics", "block_metadata", "source")
   inputs = {key: provenance[key] for key in keys}
   for entry in inputs.values():
       if fingerprint(Path(entry["path"]).resolve())["sha256"] != entry["sha256"]:
           raise ValueError(f"Input changed: {entry['path']}")
   manifest = {
       "inputs": inputs,
       "artifacts": {
           str(path): fingerprint(path)["sha256"]
           for path in sorted(root.rglob("*"))
           if path.is_file() and path.suffix in {".npz", ".json", ".csv"}
       },
   }
   if len(sys.argv) == 4:
       manifest["archive_manifest"] = fingerprint(Path(sys.argv[3]).resolve())
   target.write_text(json.dumps(manifest, indent=2) + "\n")
   PY
   }

   poetry run python -m lab_uw.validation.elastic \
       --operational configs/synthetic_validation/v0_s10938.json \
       --output-root "$out/operational"
   write_manifest "$out/operational" "$out/operational-manifest.json"

   poetry run python -m lab_uw.validation.elastic \
       --ramp-sampling "$out/operational" \
       --archive-manifest "$out/operational-manifest.json" \
       --output-root "$out/sampling"
   write_manifest "$out/sampling" "$out/sampling-manifest.json" \
       "$out/operational-manifest.json"

   poetry run python -m lab_uw.validation.elastic \
       --face-diagnostic "$out/sampling" \
       --archive-manifest "$out/sampling-manifest.json" \
       --output-root "$out/face"

   for stage in operational sampling face; do
       poetry run python -m lab_uw.validation.elastic \
           --render-campaign "$out/$stage"
   done
   printf '%s\n' "$out"

Per rigenerare le figure basta l'ultimo ciclo con ``out`` impostato
alla directory prodotta. La modalità ``--render-campaign`` legge
``summary.json`` e gli archivi numerici e scrive figure PNG (Portable
Network Graphics). I passaggi numerici possono essere eseguiti senza
grafica omettendo il ciclo. Un archivio già verificato e il suo
manifest possono sostituire il passaggio che li ha prodotti.
Mantenere i percorsi degli ingressi registrati nei manifest o
ripartire dagli ingressi distribuiti nel nuovo checkout.

Prodotti e configurazioni
-------------------------

Ogni campagna salva il riepilogo ``summary.json``, le metriche
tabellari ``metrics.csv`` (valori separati da virgole) e array NumPy
compressi ``traces.npz``. La campagna operativa raccoglie livelli per
finestra e tipo di raffinamento. Quella di campionamento conserva
cinque livelli, due tracce FD, il riferimento e i residui per livello.
La diagnostica analizza i livelli 1, 3, 4 e 5, salvando otto
sottodirectory ``level-N-A`` e ``level-N-B``, con profili,
masse, coefficienti, tracce e spettri. Il suo riepilogo registra
gli strati accorpati, le finestre e i controlli di sensibilità.
Gli archivi di riferimento estesi e originali sono prodotti
a monte. Il riferimento C operativo prova 16, 32, 64, 128
e 256 sottostrati per rampa. Per C esteso si ripetono gli
ultimi tre livelli. C e D confrontano i passi di ricostruzione
2 e 1 ns e un raddoppio del periodo della trasformata. I confronti estesi riusano la stessa griglia di acquisizione
dei confronti operativi e conservano l'ultima velocità FD originale.

Per variare una prova operativa copiare ``v0_s10938.json`` nella
stessa directory ``configs/synthetic_validation/``, usare il nuovo file
con ``--operational`` e scegliere un'altra destinazione. Il campo
``control`` si risolve rispetto al file di validazione. Si possono
variare le proprietà prescritte entro i limiti della ricerca materiale
e i controlli di convergenza del riferimento. Le due campagne a valle
sono specifiche per S10938, per la sequenza 4, 8, 16 punti per
lunghezza d'onda e per i livelli e gli operatori descritti nella guida.
Usare la configurazione distribuita per riprodurre i valori pubblicati.
Un diverso caso può richiedere una campagna dedicata.

Controlli brevi e campagne complementari
----------------------------------------

Il benchmark elastico breve verifica il riferimento stratificato e
la diagnostica elastica. La campagna di convergenza rapida è
facoltativa per la catena S10938. Dalla radice del repository:

.. code-block:: bash

   export OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg
   mkdir -p validation_output
   quick=$(mktemp -d "$PWD/validation_output/v0-quick.XXXXXXXX")
   poetry run python -m lab_uw.validation.elastic \
       --config configs/synthetic_validation/v0_elastic_layers.json \
       --output-root "$quick/elastic"
   poetry run python -m lab_uw.validation.elastic --render "$quick/elastic/p"
   poetry run python -m lab_uw.validation.elastic \
       --campaign configs/synthetic_validation/v0_convergence_quick.json \
       --output-root "$quick/convergence"
   poetry run python -m lab_uw.validation.elastic \
       --render-campaign "$quick/convergence"

Le campagne più costose usano ``--campaign`` con
``configs/synthetic_validation/v0_convergence.json`` per il
raffinamento elastico e l'autoconsistenza dissipativa, oppure
``--ramps`` con ``configs/synthetic_validation/v0_ramps.json`` per
i confronti con il riferimento continuo a rampe. Impostare
``--output-root`` su directory distinte. Queste campagne trattano
geometrie di prova proprie e la catena S10938 parte direttamente
dal proprio file di validazione.
