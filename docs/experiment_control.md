# Control file per esperimenti DDS

Dalla radice del checkout, dopo `poetry install`:

```bash
poetry run python local_optimization_FWI_velocity_1D.py --validate-config
poetry run python local_optimization_FWI_velocity_1D.py
poetry run python local_optimization_FWI_velocity_1D.py --config ~/run/dds.json --validate-config
poetry run python local_optimization_FWI_velocity_1D.py --config ~/run/dds.json
```

Il default è [configs/experiments/dds.json](../configs/experiments/dds.json),
un esempio completo e modificabile. Copiare il file per un nuovo esperimento.
Per esempio, sostituire i campi corrispondenti nella copia con:

```json
{
  "experiment": {
    "wave_type": "_p",
    "base_directory": "../laboratorio",
    "uw_files": ["005_reload_ss_1_P", "011_reload_ss_1_P"]
  },
  "record_selection": {
    "mechanical": {
      "mode": "fixed",
      "interval_s": [30.0, 120.0]
    }
  },
  "output": {
    "outfolder_name": "prova_p"
  }
}
```

Il frammento va applicato ai campi della copia completa. Aggiornare anche
i percorsi espliciti dei dati UW, della meccanica, dei blocchi, della STF
e dell’output, che nel file distribuito puntano all’esempio incluso.
La validazione risolve percorsi e griglie e controlla il contratto senza leggere forme
d’onda, metadati sperimentali, matrici P2 o checkpoint, avviare solver,
aprire finestre o creare cartelle dei risultati. Compatibilità con il
contenuto dei file, geometria effettiva, Nyquist e copertura della finestra
sono verificati dai consumatori quando i dati sono disponibili.
Il filtro DDS richiede `0 < frequency_min_mhz < frequency_cutoff_mhz`.

## Formati 2 e 1

Il control file distribuito usa il formato 2. I file personali in
formato 1 restano leggibili con i nomi e il comportamento precedenti.
Il lettore accetta JSON con commenti su righe separate che iniziano
con `//`. Le chiavi sconosciute e duplicate sono errori. I valori vengono copiati e convertiti
in ingressi runtime. Il documento originale resta separato dai dati,
dagli handler e dallo stato di continuazione.

### Impostazioni per scegliere i record e proseguire

Nel formato 2 queste opzioni si trovano tutte in `record_selection`.

| Gruppo | Modalità |
|---|---|
| `mechanical.mode` | `choose` apre il selettore, `reuse` richiede un intervallo salvato, `fixed` usa `interval_s`, `all` salta la selezione meccanica. |
| `inspection.mode` | `off`, `save` per salvare le figure e proseguire, `save_only` per fermarsi dopo l’ispezione. |
| `preselection.mode` | `off`, `save_only` per salvare l’NPZ e fermarsi, `run` per proseguire in memoria, `from_npz` per partire dall’NPZ. |
| `consecutive_comparison.mode` | `off`, `report` per calcolare il confronto e proseguire, `report_only` per fermarsi dopo il confronto. |

Con `mechanical.mode: reuse`, se il file dell’intervallo salvato manca, la CLI
segnala un errore esplicito. Per riusare l’intervallo e avviare
l’inversione scegliere `mechanical.mode: reuse`,
`preselection.mode: run` e `inspection.mode: off` oppure `save`.
`preselection.save_figures` e `consecutive_comparison.save_figures`
controllano separatamente le figure. `adaptive_runner` conserva le
impostazioni scientifiche e di esecuzione del runner adattivo.

### Regole comuni

- Con densità attiva, ogni blocco deve dichiarare `density_g_cm3`
  nel file `experiment.blocks_metadata`. Il forward legge le densità
  dei blocchi da lì e usa la densità del candidato per il gouge.
  Per P2, la densità dichiarata deve coincidere con quella delle
  matrici. `use_bank_metal_properties` agisce solo sulle velocità.
- `experiment.wave_type` sceglie `_p` o `_s`. I valori espliciti di quel
  profilo prevalgono su `profiles.common`, campo per campo anche dentro
  `source`. Le griglie vengono sostituite interamente. Un campo assente
  eredita il corrispondente valore comune o, per un’opzione facoltativa
  senza valore comune, lascia la scelta al consumatore. I campi necessari
  devono esistere dopo la fusione. `null` è accettato solo per campi che lo
  supportano e prevale sul valore comune.
- `experiment.uw_files` assente usa `profiles.*.uw_basename`, `null`
  seleziona tutti i file e una lista seleziona i basename richiesti.
  Il basename storico è la parte del nome precedente al primo punto.
  L’indice di sincronizzazione si calcola sull’elenco completo dei file
  della cartella pertinente alla polarizzazione, ordinato come prima.
  Un sottoinsieme conserva indici e ordine. I numeri nel nome non sono
  indici. Se si cambia `uw_directory`, indicare la **cartella completa**
  corrispondente ai picchi meccanici, non una copia dei soli file scelti.
- Solo i campi dichiarati come griglie, ad esempio
  `velocity_values_cm_us`, accettano una lista numerica non vuota o
  `{"start": 0.16, "stop": 0.26, "count": 10}`. La seconda forma usa
  `np.linspace(start, stop, count)` con estremi inclusi e dtype float
  come nella base. Intervalli e altre liste restano liste.
- Le unità sono riportate nei nomi ove possibile. Il forward usa cm,
  µs, MHz, cm/µs, cm²/µs e g/cm³. Gli intervalli di acquisizione meccanica
  sono in secondi, gli offset dei diagnostici geometrici in mm e il
  limite adattivo con suffisso `_m_s` in m/s. Punti per lunghezza d’onda,
  passi conteggiati, gamma, taper e fattori di scala sono adimensionali.
- Le stringhe nei campi percorso sono relative alla directory del control
  file, oppure assolute, con `~` espanso. Per `experiment.base_directory`
  assente o `null`, vale la precedenza storica `LAB_UW_BASE` e poi la
  directory padre del cwd. I nomi logici dei file e delle sottocartelle
  automatiche restano nomi, non percorsi relativi al documento.

### Mappatura agli ingressi esistenti

| Sezione | Destinazione runtime |
| --- | --- |
| `experiment` | macchina, esperimento, polarizzazione, area dati, lista UW, basename meccanico, chiavi dei tre blocchi |
| `profiles.*` e `source` | profilo effettivo, STF HDF5 o sorgente calibrata e `source_receiver_config.source_amplitude` |
| `profiles.*` scientifico | `velocity_initial_list`, `damping_initial_list`, griglie di impedenza, `min_velocity2simulate`, `max_velocity2simulate`, `maxtime2simulate`, `frequency_min`, `frequency_cutoff`, `misfit_duration_us`, `local_misfit_duration_us` |
| `preprocessing`, `forward`, `global_search`, `local_inversion`, `diagnostics`, `restart`, `parallelism` | chiavi preesistenti di `params`, inclusi i dizionari annidati |
| `record_selection` (formato 2) | Impostazioni di selezione, ispezione, preselezione, confronto consecutivo e runner adattivo |
| `mechanical_selection` (formato 1) | `params.mechanical_selection` con `experiment_key` derivato da macchina ed esperimento |
| `output` | politica di salvataggio e percorsi `outdir_path_l2norm` e `outdir_path_image` |

Le convenzioni automatiche partono da
`experiments_<machine_name>/<experiment_name>`: sottocartella
`uw_data/data_tsv_files_p` o `_s`, `mechanical_data` con basename
`<experiment_name>_data_rp`, metadati in `<base>/metadata/blocks_metadata.json`,
intervallo in `data_analysis/inversion_mechanical_interval.json` e output
in `data_analysis/<outfolder_name>` e `<outfolder_name>_images_and_movie`.
Con `stf_h5_path: null`, la STF ordinaria viene cercata nell’analisi
dell’esperimento STF, in `source_time_functions_p/stf.h5` o
`source_time_functions_s/stf.h5`. Path espliciti prevalgono sulle
convenzioni.

`calibrated_source_path: null` mantiene la STF ordinaria. Un percorso
esplicito seleziona il riferimento calibrato e richiede guadagno unitario
nel profilo. Il filtro calibrato conserva ordine e frequenze del riferimento,
con la verifica dei metadati al caricamento. Troncamento STF, misfit
globale e finestra locale restano indipendenti. Per la finestra locale
`"stf"` usa la durata effettiva della STF, come prima.
`diagnostics.source_gain_scan` abilita una diagnostica DDS separata in
`lab_uw.workflows.source_gain_scan` che
usa il backend FD con `source_amplitude: 1`. Con una STF HDF5
ordinaria, il guadagno dello scan è espresso rispetto alla sua
ampiezza nominale. Con una sorgente calibrata, è un moltiplicatore
rispetto al guadagno già incorporato dal riferimento in acciaio.
Le risposte di sorgente e ricevitore sono identificabili qui come
risposta effettiva complessiva.

### Ingressi di calibrazione

| Ingresso | Dati richiesti | Prodotti e uso nel DDS | Scelte dell’utente |
| --- | --- | --- | --- |
| `identify_effective_source_wavelet.py` | Tracce B-scan del riferimento e metadati del blocco | Wavelet efficace in `stf.h5`, finestre e misure dei pacchetti in `*_reference_calibration.json`, figure. La preparazione è in `lab_uw.workflows.wavelet`. L’HDF5 può alimentare il percorso STF ordinario del DDS. | Esperimento, polarizzazione, filtro e impostazioni dei pacchetti nello script. Finestra iniziale del diretto con picking. |
| `poetry run python -m lab_uw.validation.reference` | Traccia in acciaio, wavelet, JSON dei pacchetti e geometria del riferimento | Fit della scala sul diretto e verifica sulle riflessioni. Con `--source-duration-us` esporta il prodotto `*.source.npz` per `calibrated_source_path` del DDS. | Ingressi, polarizzazione, filtro, geometria e durata della sorgente tramite CLI. |
| `poetry run python -m lab_uw.validation.reference pzt-block` | Profilo PZT e configurazione del blocco S da 50 mm | Rigenerazione del Green, tensione accoppiata e confronto numerico con le fixture. Calibrazione fisica e trasferimento al DDS restano aperti. | Caso e modalità di confronto nella [guida PZT](validation/pzt_instrumentation.rst). |
| `run_local_stf_inversion` e `run_local_source_receiver_inversion` in `inversion/instrument_response.py` | Modello inizializzato, traccia osservata e finestra per il confronto | Calibrazione iterativa della forma della STF oppure dei pesi spaziali. Aggiornano il modello in memoria. | Iterazioni, vincoli e diagnostica tramite argomenti dell’API. |

Per scegliere un prodotto HDF5 come STF ordinaria, imposta `stf_h5_path`
e lo `stf_name` del profilo. Il percorso `calibrated_source_path` usa
il prodotto NPZ con guadagno incorporato e identità verificabile.

La scansione seleziona `record_numbers` (`null` usa il primo record valido),
propaga una volta per tripla velocità–damping–densità e valuta ogni
`gain_values` sulla risposta unitaria scalata. Il minimo è diagnostico e
non viene applicato alle inversioni successive. `window_us` prevale se
esplicita. Da R026, `null` usa la finestra globale con
`misfit_duration_us`, indipendente dalla durata della STF.
`velocity_points` e `damping_points` sottocampionano le rispettive griglie
di impedenza. Le griglie esplicite `velocity_values_cm_us`,
`damping_values_cm2_us` e `density_values_g_cm3` possono sostituirle.
`points_per_wavelength` prevale sulla risoluzione della ricerca di
impedenza. `export_only` salva gli ingressi senza propagare.
`plot_maps: false` conserva NPZ e tabelle e disattiva i grafici.
Con più record, la cartella `common_gain_*` contiene
`ranked_minima.csv`, ordinato per misfit medio a guadagno comune. Per
ogni onda riporta velocità, damping e densità del vincitore e i flag
di bordo. La colonna `all_interior_rank` classifica i guadagni che
danno un vincitore interno su ogni onda. Con le mappe attive,
`common_gain_minima.png` mostra misfit e materiali vincitori.
Nella stessa cartella, `best_fits.csv` e i PNG per record confrontano
i vincitori indipendenti di L2, Hellinger quadratica e della loro somma.
Per Hellinger, il grafico temporale uguaglia gli RMS nella finestra.
L’esempio run-in si riproduce con `--config configs/experiments/dds_runin_gain_scan.json` oppure con
`configs/experiments/dds_runin_gain_scan_spectral.json` per `gamma = 1`.
Un rilancio riusa i forward salvati quando gli ingressi coincidono.
Le destinazioni di input e risultato includono un prefisso dell’identità
registrata nell’NPZ. Per il risultato contano gli argomenti effettivi dei
trial, inclusi materiali e limiti di velocità usati per spazio e tempo.
Una richiesta di mappe distingue il relativo insieme di prodotti.
Un NPZ con identità uguale viene riusato. Identità assente o diversa
blocca la pubblicazione su un percorso occupato.

Nel formato 1, `mechanical_selection.time_interval_s: null` consente
di riusare la selezione salvata o di sceglierla durante l’esecuzione.

### Opzioni alternative

Lo schema mantiene i controlli per contrasto di velocità, ridistribuzione
dello spessore, ricerca cinematica congiunta, diagnostica di densità,
ricerca elastica, banco P2 e P2 continuo, scansione del guadagno e
preselezione adattiva. L’esempio canonico mantiene gli stessi rami attivi
della base. I gruppi e le chiavi ammessi sono dichiarati in
[`_schema.py`](../lab_uw/configuration/_schema.py).

- Per P2 globale disabilitare inversione locale e modalità adattiva,
  selezionare un solo backend P2 e conservare gli operatori
  `free/body_force/velocity`.
  Il banco risolve le matrici da `teeth_bank.directory`, da
  `LAB_UW_TEETH_BANK` oppure dal percorso storico accanto al checkout.
  Il continuo accetta `teeth_continuous.model_directory` o
  `LAB_UW_TEETH_CONTINUOUS`, e in assenza di entrambi usa i modelli
  predefiniti del provider. Si possono fornire assi o materiali espliciti.
  Per entrambi i backend, omettere `misfit_interval_us` o impostarlo a
  `null` per usare la finestra automatica. Un intervallo esplicito
  contiene due estremi crescenti in µs.
- La locale materiale DDS richiede `effective_surface`, gli operatori
  accoppiati e L-BFGS abilitato. Il forward globale e le calibrazioni
  conservano i propri requisiti.
- Con la modalità adattiva attiva, `output_subdirectory` accetta un
  singolo nome di cartella relativo oppure `null`. Nella modalità
  indipendente, omettere `local_inversion_workers` o impostarlo a
  `null` usa il conteggio automatico esistente, che tiene conto delle
  CPU riservate e del numero di job.
- La scansione del guadagno richiede la sorgente calibrata e il forward
  FD. La preselezione può esportare e terminare oppure proseguire verso
  la modalità indipendente o la scansione del guadagno.
- Nella preselezione adattiva `signal_window_us` prevale se esplicito.
  Con `null` e `signal_window_source: "local"`, l’arrivo viene calcolato
  sulla geometria del primo record che supera l’SNR. Si usano le
  velocità dei gouge già disponibili. Per ciascuna chiave assente o
  con valore `None`, la mediana della griglia omogenea della
  polarizzazione attiva è una nuova scelta preliminare, usata soltanto
  per il gate prima del fit. La durata segue
  `local_misfit_duration_us`, incluso il valore esplicito `"stf"`.
  Il runner indipendente usa le maschere di questo piano congelato.
  La finestra della successiva inversione locale è risolta dal solutore.
- Per una continuazione sulla stessa onda, usare
  `restart.local_restart.enabled` e impostare
  `local_inversion.reduce_factor` secondo la run che si intende
  continuare. `pickle_path: null` usa il pickle del file corrente
  nella directory risultati effettiva. `output_directory: null`
  usa `local_continuations` accanto al pickle sorgente.
  Se omesso, `additional_iterations` vale 200. Usare solo
  checkpoint di fiducia. Il formato dei checkpoint resta invariato.
- L’ispezione meccanica usa la stessa API del programma autonomo e
  riceve il dato già preprocessato e i record sincronizzati.
  `diagnostics.mechanical_selection_inspection.script_path` è ritirata,
  anche se valeva `null`. `only: true` termina il workflow dopo
  l’ispezione. `spectrum_max_mhz` limita i prodotti spettrali in MHz.
  Se omesso usa la frequenza di taglio DDS, mentre `null` usa
  Nyquist. I valori superiori a Nyquist vengono limitati a Nyquist.
  Il control file canonico imposta 8 MHz per riprodurre la vista
  precedente. Quest’opzione è indipendente dal filtro e dalla finestra.
  Per i soli spettri dell’ispezione DDS, `spectral_remove_mean`,
  `spectral_taper_fraction` e `spectral_zero_padding_factor` controllano
  la rimozione della media, la frazione Tukey in [0, 1] e il fattore
  intero positivo di zero padding. Se omessi valgono `true`, 0,10 e 4.

Per ispezionare nuove acquisizioni, modifica il blocco
`USER CONFIGURATION` in `visual_ispection_standard.py` e avvia
`poetry run python visual_ispection_standard.py`. Il blocco contiene
finestre per canale, filtro, limite spettrale, esempi, categorie e
opzioni di memoria ed esportazione. Le finestre sono espresse in µs,
le frequenze in MHz e i tempi di acquisizione sono convertiti in secondi.

## API e salvataggio

`lab_uw.configuration.experiment.read_control_file(path)` legge il
documento. `resolve_experiment(document, control_path=path)` accetta lo
stesso oggetto in memoria per risolverlo e validarlo. Il percorso fornisce
la directory di riferimento e può essere il percorso previsto di un
documento non ancora salvato. `load_experiment(path)` compone le due
operazioni. `select_uw_files(paths, selection)` restituisce le coppie
`(indice_sync, percorso)` dopo avere indicizzato l’elenco completo.

Durante l’avvio reale il workflow salva
`<basename>.effective-config.<id>.json` nella directory effettiva dei
risultati, incluso l’eventuale sottolivello adattivo o batch di restart.
Registra profilo, percorsi risolti, valori runtime, indice di
sincronizzazione e, ove risolto dalla selezione meccanica, il suo
intervallo. Il riferimento al control file include un hash del documento
JSON normalizzato. Il file effettivo è un artefatto di provenienza e usa
un nome nuovo per ogni esecuzione. La configurazione utente e i risultati
precedenti non vengono sostituiti da questo salvataggio.
Nel restart l’artefatto descrive gli ingressi risolti del control file.
La scala e la finestra ripristinate provengono dal checkpoint. Per un
checkpoint storico privo della finestra, il runner la ricostruisce o usa
l’intervallo esplicito previsto dal percorso di continuazione.

Per analizzare risultati DDS salvati, usa l'ingresso comune:

```bash
poetry run python -m lab_uw.analysis export risultati.pkl copia.analysis.pkl.gz
poetry run python -m lab_uw.analysis waveforms --results risultati_P.pkl --output analisi/onde
poetry run python -m lab_uw.analysis profiles --p risultati_P.pkl --gouge both --output analisi/profili
poetry run python -m lab_uw.analysis pca risultati.pkl --all-times --output analisi/pca
poetry run python -m lab_uw.analysis mechanics risultati.pkl --output analisi/meccanica
```

Usa pickle attendibili e a scrittura conclusa. L'export compatto conserva
i dati di analisi e scarta lo stato necessario alla ripresa. Per le mappe
d'onda usa il risultato completo. Sono disponibili cache numeriche e
figure PNG. I profili preservano coordinate native, spessori e distinzione
fra stima, riuso, indisponibilità e provenienza storica ignota. Per le
mappe puoi anche fornire un file meccanico con `--mechanical`.
La PCA mantiene il taglio storico a 11000 s salvo scelta esplicita di
`--t-start-s` o `--all-times`. La meccanica usa il modulo
normalizzato per densità `V²`, gli spessori salvati e lo spostamento
salvato. In assenza dello spostamento, indica esplicitamente
`--loading-rate-cm-s` per imporre una rampa. La scansione storica di
rigidezza è limitata a questa diagnostica e si può sostituire con
`--stiffness-mpa-per-cm`.

`waveforms` usa per default asse, osservazioni, sintetiche già scalate e
finestre dei checkpoint. Il ridisegno via `--input-npz` usa la cache.
Per recuperare le finestre da un pickle quando mancano nel vecchio NPZ,
indicalo con `--window-results`. Puoi anche scegliere `--window-us`
oppure richiedere l'intero asse con `--full-window`.

Se mancano le osservazioni salvate o serve la mappa densa, chiedi
esplicitamente la preparazione delle acquisizioni originali:

```bash
poetry run python -m lab_uw.analysis waveforms --results risultati.pkl \
  --output analisi/onde --reconstruct-observed --config ~/run/dds.json \
  --wave P --uw-basename 005_reload_ss_1_P --dense
```

La ricostruzione delle osservazioni riusa la preparazione del driver DDS.
Polarizzazione e basename della mappa prevalgono sulla configurazione.
Le sintetiche provengono sempre dai checkpoint. I percorsi di
`--config` sono interpretati rispetto alla directory del documento.
In assenza di `--config` vale il control file canonico del repository.
`--main` può indicare il driver DDS come riferimento per il control file
adiacente. Il driver indicato serve solo a risolvere il percorso.

Nel driver il flag storico `diagnostic_plot_only=true` prepara il dato
e crea le directory, poi salta l’intero workflow per file, comprese le
diagnostiche. R029 conserva questo comportamento. Le modalità
diagnostiche con `only` restano gestite dalle rispettive opzioni.

### Esecuzione adattiva DDS

Il blocco adaptive_inversion contiene finestre e criteri del gate,
conferma del cambiamento e budget di iterazioni. Il modo sequenziale
continua dal modello accettato. Il modo indipendente parte dallo
stesso modello omogeneo o dalla prima stima locale, secondo initial_model.

L’ottimizzatore materiale gestisce convergenza e ripartenza. Sono ritirate
le chiavi del monitor sostituito: noise_stop_factor, plateau_noise_fraction,
block_accepted_updates, patience_blocks, update_block_accepted_updates,
update_patience_blocks, update_plateau_noise_fraction e probe_factors.

Il riuso eredita il modello con la sua provenienza. Il misfit del record
saltato resta non valutato e il riuso non esegue una propagazione.

La ripartenza adattiva usa l’identità versione 2. Se è attiva la
preselezione, l’identità include le tracce considerate, anche quando
scartate dal gate, e le associazioni meccaniche ordinate. Budget e flag
grafici del gate restano modificabili. I checkpoint precedenti richiedono
di rigenerare la run in una nuova cartella.

L’NPZ salva anche la propria identità di esportazione. La geometria
effettivamente esportata concorre a determinarla, insieme ai metadati e
ai risultati del piano. Se il percorso esiste già, il workflow verifica
l’identità salvata prima di riusare il prodotto.

`plot_gate_updates` e `plot_gate_reused_records` controllano le
figure del confronto del gate.

### Ricerche materiali e geometriche DDS

In `global_search.global_material_mode` scegliere una modalità primaria.

| Modalità | Assi cercati | Valori fissati |
| --- | --- | --- |
| `kelvin_voigt_fixed_density` | Velocità e damping | Densità fisica del gouge da `fixed_gouge_density_g_cm3`. |
| `elastic` | Velocità e densità | Damping esattamente zero. |
| `kelvin_voigt_variable_density` | Velocità, damping e densità | Densità dei blocchi dalla configurazione forward. |

Il motore materiale usa gli assi `impedance_*_values` del profilo P/S e
`impedance_points_per_wavelength`. I valori di velocità sono in cm/µs,
il damping cinematico in cm²/µs e la densità in g/cm³. Ogni famiglia
seleziona il minimo campionato di (J_\gamma). Per una primaria KV,
`compare_elastic_material` esegue una ricerca elastica diagnostica
separata. Il confronto lascia invariati griglia KV e seed locale. Nel
profilo DDS fornito resta selezionato KV a densità variabile.

| Fase opzionale | Parametri esplorati e vincoli |
| --- | --- |
| `velocity_contrast_search_enabled` | Contrasto tra le velocità a tempo gouge e groove costante, spessori e damping fissi. |
| `gouge_thickness_search_enabled` | Trasferimento di spessore tra strati a totale costante, velocità comune e damping fissi. |
| `joint_kinematic_search_enabled` | Contrasto e trasferimento insieme a tempo gouge e groove costante. Gli assi congiunti possono usare quelli delle ricerche singole. |
| `density_search_enabled` | Ricerca diagnostica della densità comune a velocità e damping fissati, con propagazione a densità fisica. |
| `post_impedance_thickness_search_enabled` | Trasferimento di spessore dopo la primaria KV, con le proprietà materiali selezionate. |

Le fasi di contrasto, spessore preliminare e densità comune usano il
seed omogeneo storico a densità normalizzata. La globale fisica ordinaria
salta questa griglia quando tali fasi sono disabilitate. La convenzione
normalizzata e quella a densità fisica prescritta descrivono operatori
diversi. Il checkpoint registra gli assi effettivi delle fasi opzionali,
inclusi gli assi ereditati di contrasto e spessore quando quelli
congiunti sono omessi. Registra anche la discretizzazione effettiva e
la tolleranza di parità dello spessore.

`local_inversion.local_material_mode` usa gli stessi tre nomi e dichiara
i parametri fisici attivi indipendentemente dal seed. In KV a densità
fissa si conserva il profilo di densità del seed. Nei due modi a densità
attiva soltanto i nodi puri dei gouge possono cambiare densità.
La locale elastica richiede un seed elastico e mantiene il damping
vincolato a zero. `local_optimizer.parameterization` sceglie le
coordinate `velocity_damping` oppure `modulus_viscosity`.
`density_bounds_g_cm3` può dichiarare limiti espliciti. Con `null` e
densità attiva i limiti sono quelli dell’asse d’impedenza configurato.

I risultati salvano l’obiettivo globale in `global_objective_list` e
registrano gli assi, la famiglia primaria e la selezione locale. Il
checkpoint locale include policy, limiti effettivi, profili e scala.
Per la ripresa ordinaria la riga globale salva anche gamma, taper e la
definizione della finestra locale di arrivo diretto, con padding, sorgente
della durata e durata effettiva. La durata può essere prescritta o
derivata dall’asse della STF. La finestra globale resta indipendente.
Un contratto mancante o diverso blocca la ripresa prima della locale e
della scrittura dei risultati.
`local_restart` apre un nuovo batch L-BFGS sullo stesso record, con policy
e limiti verificati e con la convenzione di ampiezza salvata. La memoria
L-BFGS del batch completato resta distinta dalla ripresa di un job
adattivo pendente. I checkpoint privi del contratto R035 richiedono
rigenerazione. Il controllo di output `l2norm_plot` conserva il nome
storico per le immagini del seed omogeneo.

Le mappe delle ricerche salvate sono accessibili con
`poetry run python -m lab_uw.visualization.material_maps --help`.

### Figure DDS e rigenerazione

Nel gruppo `output`, `plot_objective_maps` attiva le mappe campionate e
`plot_candidate_waveforms` controlla separatamente le figure per
candidato. `plot_constitutive_maps` controlla i prodotti costitutivi
esistenti, inclusi i prodotti diagnostici spettrali. Le minimizzazioni
costitutive sono prodotti distinti dalle sezioni campionate. Nel
workflow DDS tutte le sezioni della ricerca primaria sono riunite in
`global_objective.png`, nella cartella `joint_impedance_material_search`
o `elastic_material_search` del record.
`plot_waveform_comparisons`, `plot_material_profiles`,
`plot_local_convergence` e `plot_local_summary` selezionano i rispettivi
prodotti. La cadenza per record resta `plot_save_interval`; le diagnostiche
di ispezione, gate e calibrazione mantengono i propri interruttori.
`l2norm_plot` fornisce il valore storico quando manca
`plot_objective_maps`, anche nelle fasi di contrasto, spessore
(inclusa quella successiva alla ricerca dei materiali), cinematica congiunta
e densità comune. I flag di fase `*_plot_all` restringono
ulteriormente le figure dei candidati opzionali.

`objective_map_levels` contiene soglie finite e strettamente crescenti.
La scala condivisa usa intervalli discreti, celle ai punti medi fra
campioni, triangoli per valori sotto la prima soglia o a partire
dall’ultima, grigio per campioni mancanti, croci per campioni falliti e
stelle per minimi campionati. Il vincitore complessivo della griglia 3D
è cerchiato nella relativa sezione. Nessuna interpolazione delle mappe.
A coordinate ripetute, esiti equivalenti occupano una sola cella. Un
rombo indica punteggi finiti diversi o una combinazione di esiti validi
e falliti. La cella mostra il minimo valido. La figura distingue il numero
di valutazioni da quello delle coordinate uniche. Candidati, ordine,
punteggi e selezione della ricerca restano invariati.

Da un pickle DDS salvato si possono rigenerare figure senza driver o
solver, ad esempio:

```sh
poetry run python -m lab_uw.visualization.material_maps results.pkl \
  --record 42 --phase both --output figures
```

Per i pannelli P/S, aggiungere `--paired-input results_s.pkl
--paired-record 91`. La coppia richiede polarizzazioni opposte, stessa
fase e tempi UW effettivi compatibili con `--pair-time-tolerance-s`
(default zero). Le righe salvano `uw_acquisition_time_s` sulla scala
temporale sincronizzata, in secondi, e `mechanical_sample_time_s` per il
campione meccanico associato. Il campo storico `acquisition_time_s`
mantiene il significato meccanico per report e ripartenze. Se manca il
tempo UW effettivo, anche nei risultati precedenti a questa modifica,
la coppia è dichiarata non verificabile (codice d’uscita 2). Per le
mappe appaiate devono coincidere anche modalità e gamma. `--products` limita i prodotti e
`--levels` permette di scegliere i livelli del ridisegno senza modificare
il contratto scientifico. Gli ingressi CSV/NPZ della CLI continuano a
generare i prodotti costitutivi. I pickle vanno aperti da fonti fidate.
Se si richiede `convergence` in fase locale e la cronologia è assente o
vuota, la CLI segnala il prodotto indisponibile, salva gli altri grafici
richiesti disponibili e termina con codice 0, come per gli altri prodotti
indisponibili.

Il confronto temporale usa le ampiezze effettive salvate. Gli spettri
usano la stessa finestra per osservato e simulato, con rimozione della
media, taper Tukey 10% e padding di quattro volte la prossima potenza
di 2, minimo 256 campioni, secondo la diagnostica esistente.
La normalizzazione al picco è grafica. La figura usa la banda diagnostica
salvata se disponibile e indica (D_f) solo quando è salvato. Il valore
di (J_\gamma) viene dal risultato. Finestre, assi, geometrie e
contrazioni provengono dal checkpoint. Risultati incompleti, riusati o
diagnostici dei dentini riportano i prodotti indisponibili.

### Preselezione adattiva e sequenziale (R037)

Con `record_selection.preselection.mode: save_only` il comando termina
dopo l’esportazione. Con `mode: run` e
`record_selection.adaptive_runner.mode: sequential` prosegue con la
ricerca globale e il runner sequenziale. La prima onda selezionata
fornisce il seed globale e il primo riferimento locale. Il sequenziale
inverte tutte le onde del piano in ordine e parte dall’ultimo modello
accettato per ciascuna inversione successiva. Lo stesso criterio vale
con `from_npz`. La matrice completa resta in memoria con gli indici UW
originari durante il percorso `run`. Il percorso indipendente in memoria
conserva il contratto esistente.

`all_gate_decisions.csv` registra le associazioni, gli esiti SNR, il
riferimento effettivo, le metriche del confronto tra dati e le soglie
applicate, il motivo della decisione e le finestre congelate. La riga
globale salva il piano e la sua provenienza. Il gate sequenziale decide
eventuali riusi nelle esecuzioni senza preselezione. I confronti iniziali
non producono un obiettivo di inversione. Per reinvertire una vecchia run
in cui il sequenziale ha riusato onde preselezionate, usare una nuova
directory di output. Un prefisso già invertito e coerente può essere
ripreso nella nuova directory.

`record_selection.preselection.save_figures` controlla le immagini del
piano per le sole onde selezionate dopo il riferimento iniziale. Il CSV
continua a riportare anche gli scarti. L'export usa la sottocartella con
il nome del dataset sotto `adaptive_noise_preselection`. A parità di
ingressi e contratto scientifico riusa la preselezione già salvata,
anche da una precedente sottocartella con suffisso identificativo.
Se la cartella standard contiene una preselezione valida con ingressi
diversi, il nuovo archivio usa una sottocartella con suffisso.
`record_selection.consecutive_comparison.save_figures` controlla quelle
del confronto distinto fra acquisizioni consecutive. Entrambe le opzioni
lasciano invariati calcolo e riepiloghi numerici. I flag sequenziali
`plot_gate_updates` e `plot_gate_reused_records` controllano anche la
visualizzazione dei confronti in attesa di conferma secondo il loro esito.

Per proseguire in un secondo processo, impostare
`record_selection.preselection.mode` a `from_npz` e `input_npz`
sul file `P_adaptive_selected.npz` o `S_adaptive_selected.npz` prodotto dal
workflow. Il percorso è relativo al control file. Sono necessari il
sequenziale attivo e l’ispezione disattivata. Il DDS usa
i campioni, gli assi (µs), i tempi UW e meccanici (s), la sorgente,
la geometria e la selezione dell’archivio. Conserva `uw_idx` e usa una
posizione separata per accedere alla matrice compatta. Il nome dello
stream deriva dal nome dell’ingresso originale registrato nell’NPZ.
Per riprendere uno stream, usare la stessa directory di risultati.

L’NPZ schema 2 verifica un SHA-256 di array e metadati, inclusi le
associazioni, le finestre, la sorgente e il digest di provenienza.
Quest’ultimo copre i campioni dei record abbinati considerati dalla
preselezione, inclusi gli scarti del gate, e i metadati delle associazioni
senza match. I campioni delle tracce senza match sono fuori dal perimetro
del pianificatore e del digest. Viene verificato il payload disponibile,
senza ricalcolare la provenienza sui soli record selezionati.

Export e caricamento richiedono campioni finiti nelle finestre del piano.
I campioni esterni alle finestre rimangono intatti. Il runner applica i
controlli delle proprie finestre ai campioni che usa effettivamente.
Le annotazioni diagnostiche restano fuori dall’impronta scientifica
della ripresa, che conserva la compatibilità con i checkpoint indipendenti
R036 equivalenti.

I vecchi export schema 1 richiedono una nuova preparazione. Le
impostazioni scientifiche effettive devono coincidere. Restano
modificabili i budget e le preferenze grafiche previsti dal runner.
L’ingresso NPZ non usa restart manuale, scansione del guadagno,
ispezione della selezione o runner indipendente.
