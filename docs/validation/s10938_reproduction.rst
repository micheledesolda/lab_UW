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

Selezione della griglia per le prove d'inversione
----------------------------------------------------

Questa campagna riusa l'archivio ``sampling`` e il suo manifest,
prodotti dal percorso S10938. Usa la sola famiglia A, con
campionamento ordinale, e il riferimento continuo C esteso
da 0 a 40 µs. La finestra di confronto è 20–28 µs. Dalla
radice del repository, con ``out`` impostato alla directory
della catena S10938:

.. code-block:: bash

   export OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg
   poetry run python -m lab_uw.validation.elastic \
       --reference-grid "$out/sampling" \
       --archive-manifest "$out/sampling-manifest.json" \
       --grid-plan-only --output-root "$out/reference-grid"
   poetry run python -m lab_uw.validation.elastic \
       --reference-grid "$out/sampling" \
       --archive-manifest "$out/sampling-manifest.json" \
       --output-root "$out/reference-grid"
   poetry run python -m lab_uw.validation.elastic \
       --render-campaign "$out/reference-grid"

La prima invocazione calcola costi e indicatore di stabilità
senza propagare. La seconda usa il propagatore DDS in modalità
solo ricevitore, senza grafica. Il riepilogo distingue il
confronto verso C dalla differenza verso la griglia più fine
con lo stesso orologio. I livelli riusati da 4, 8 e 16 PPW
hanno il passo temporale precedente e costituiscono un gruppo
separato. Il flag ``--grid-replay-32`` riproduce soltanto
il nuovo livello a 32 PPW, in una destinazione distinta.
Gli archivi dei livelli nuovi includono il profilo nodale,
i pesi degli operatori, la STF campionata, l'asse, la finestra,
le tracce, il residuo e gli spettri. ``summary.json`` registra
la geometria fisica e la provenienza degli ingressi.

La soglia di lavoro è l'1% in norma L2 relativa verso C.
Si richiedono inoltre una variazione al dimezzamento del passo
temporale al massimo dello 0,1%, una somma delle sensibilità
di C al massimo dello 0,1% e una conferma più fine con lo
stesso passo temporale entro l'1%. L'indicatore per C è
empirico. La griglia di propagazione campiona l'equazione,
mentre la parametrizzazione dell'inversione stabilisce
quali proprietà si possano aggiornare e su quali scale.
Le soglie riguardano la sola traccia di questo modello
prescritto e lasciano aperte risoluzione, accuratezza dei
parametri e identificabilità.

A 32 e 64 PPW, il passo comune di 0,148148 ns è un
sottomultiplo del passo di acquisizione di 40 ns. Nella
simulazione estesa produce 270.001 passi. Le due griglie
hanno rispettivamente 15.333 e 30.665 nodi. Le quattro
rampe contengono ciascuna 120 e 240 nodi. Lo scarto in
norma L2 relativa è rispettivamente 1,888% e 0,761%.
La sola soglia spaziale rende 64 PPW una candidata.
Le due risoluzioni differiscono dell'1,188% rispetto alla
norma della traccia a 64 PPW. Quella differenza è distinta
dall'errore verso C.

Nessuna griglia risulta qualificata. A 64 PPW, dimezzando
il passo a 0,074074 ns, lo scarto verso C è 0,609% ma le
due tracce differiscono dello 0,227%, oltre lo 0,1%
richiesto. La somma delle sensibilità misurate di C è
0,0172%. I forward eseguiti nella copia ricostruita hanno
richiesto circa 38, 67 e 173 s per 32 PPW, 64 PPW e
64 PPW con passo dimezzato, con picco del processo di
circa 190–198 MiB. La conferma a 128 PPW rimane da fare.
Al passo di prova stimato di 0,037037 ns richiederebbe
61.328 nodi e 1.080.001 passi. Il confronto a passo comune
richiederebbe anche ricalcolare 64 PPW. Sulla base del
tempo misurato a 64 PPW, i due forward richiederebbero
circa 12–14 minuti complessivi, prima di un ulteriore
controllo temporale. V0 resta aperto.

Conservazione e risoluzione dei percorsi
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

La campagna storica è sospesa con esito ``selected: null``. Le copie
verificate sono in ``../validation_output/S10938_reference_archive``.
La sede è configurabile tramite i percorsi della CLI. Nella radice
dell'archivio, ``sampling/`` contiene gli ingressi numerici riusati e
``reference-grid/`` contiene la campagna conclusa, incluso il PNG.
``sampling-manifest.json`` e ``reference-grid-manifest.json`` sono
i manifest storici, copiati integralmente. ``evidence/`` conserva i
log e le patch storiche. I percorsi storici all'interno dei manifest
documentano l'origine dei file.

Per consultare l'esito senza calcoli, leggere
``reference-grid/summary.json`` e ``reference-grid/metrics.csv``.
La figura già salvata è ``reference-grid/reference_grid.png``.
Il renderer può lavorare su una copia di quella directory.

Il runner di griglia trova gli artefatti relativi sotto il percorso
passato a ``--reference-grid`` e li verifica con il digest della
corrispondente voce storica. Gli ingressi originali del manifest
sono verificati separatamente. Se sono stati trasferiti, passare
``--grid-input-map percorso/al/mapping.json``. Il mapping è un oggetto
JSON con chiavi di ``inputs`` del manifest e valori di percorso.
Per esempio, con un mapping accanto a questo clone e il clone
chiamato ``lab_UW``, la voce del metadato può essere
``{"block_metadata": "lab_UW/lab_uw/examples/dds_s/blocks.json"}``.
I percorsi relativi sono risolti dalla directory del mapping. Le
voci omesse conservano il percorso storico. Tutti i digest restano
obbligatori. Il mapping è un ingresso separato e i nuovi report
registrano gli ingressi effettivamente verificati.

I flag ``--grid-plan-only``, ``--grid-replay-32`` e ``--grid-input-map``
sono ammessi con ``--reference-grid``. Se in futuro si usa la CLI,
specificare ``--archive-manifest`` con il manifest di campionamento
e una destinazione distinta dagli archivi conservati. La stima del
piano e la verifica dei digest non propagano. La campagna a passo
e griglia più fini rimane sospesa.
