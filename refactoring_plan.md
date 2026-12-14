# lab_UW — piano operativo di refactoring

Aggiornato il 21 novembre 2026. Modalità operativa: Codex locale sul checkout dell’utente. Questo file contiene stato verificato, vincoli e lavoro successivo; `mappa_lab_UW.json` conserva il dettaglio dell’audit. La presenza nel codice e la chiusura di un intervento Git sono stati distinti.

**Stato operativo corrente.** Chiusa la scheda 41 sulla pubblicazione
del risultato locale e sulla grafica. I conteggi della sezione 1
restano quelli dell’audit storico.

## 1. Stato verificato e conteggi

Base dell’audit: `lab_UW_current_20261120_202405.yhJUzs.zip`, SHA-256 `4f5e851f965cf9fe8c65022006e71ee98c3f7037be49af0e82c96862e9d16891`. I conteggi sono righe fisiche dei sorgenti in questo snapshot, inclusi commenti e righe vuote. Descrivono questa base; vanno aggiornati dopo modifiche del codice.

| Perimetro Python | File | Righe |
|---|---:|---:|
| Moduli funzionali nella radice di `lab_uw` | 35 | 12.241 |
| `lab_uw/__init__.py` | 1 | 1 |
| Sottopacchetti di `lab_uw` | 39 | 9.231 |
| Script nella radice del progetto | 10 | 11.037 |
| Test | 24 | 2.921 |
| Configurazione della documentazione e strumenti | 2 | 129 |
| **Totale** | **111** | **35.560** |

| File o gruppo | Righe | Responsabilità ancora presenti |
|---|---:|---|
| `local_optimization_FWI_velocity_1D.py` | 5.267 | Preparazione DDS, globale/locale, worker, restart, risultati e grafici. |
| `lab_uw/forward_modeling.py` | 1.132 | Facciata, preparazione/pubblicazione dello stato, dispatch, alias e helper residui. |
| `lab_uw/plotting.py` | 2.018 | 29 metodi di Plotter, più InteractivePlotter e supporti d’interazione. |
| `lab_uw/simulation_setup.py` | 1.193 | Classi per griglia, tempo, materiali e operatori spaziali. |
| `lab_uw/adaptive_sequence.py` | 706 | Runner sequenziale, policy, configurazione della locale e persistenza. |
| `lab_uw/adaptive_independent.py` | 538 | Pianificazione indipendente, job, riuso, stato e ricomposizione. |
| Sei moduli `adaptive_*` complessivi | 1.736 | Gestione dei record e monitor storico del solver. |

Il controllo AST compatibile con Python 3.11 è passato sui 111 sorgenti. Suite numerica, dati sperimentali, checkpoint reali, GUI e processi worker non sono stati eseguiti nell’audit. L’archivio esclude intenzionalmente metainformazione Git, `teeth_formula` e relative risorse: HEAD corrente e contenuto escluso si verificano nel checkout.

## 2. Base di lavoro e uso del documento

- Il checkout locale, `AGENTS.md` e questo piano aggiornato sono i riferimenti operativi. Codex legge i file presenti nel checkout; gli aggiornamenti condivisi nella conversazione vanno prima integrati nella copia locale.
- All’inizio dell’intervento registra directory, branch, HEAD e modifiche preesistenti. Usa il contenuto corrente, preservando le modifiche estranee al perimetro.
- Verifica le istruzioni applicabili nei percorsi coinvolti. Affronta un intervento circoscritto alla volta e aggiorna il piano alla consegna.
- Le destinazioni seguenti sono proposte, salvo i componenti già presenti elencati nella sezione 13. Assegna l’identificativo dell’intervento dopo aver controllato il registro locale.

## 3. Destinazione dei 35 moduli

Percorsi relativi a `lab_uw/`. Le destinazioni multiple indicano separazione del contenuto con una sola implementazione per operazione. Crea file o classi quando chiariscono una responsabilità o eliminano una dipendenza effettiva.

| Origine | Righe | Destinazione proposta | Criterio |
|---|---:|---|---|
| `directory_manager.py` | 97 | `data_io/paths.py` | Percorsi e interfacce esistenti. |
| `signal_processing.py` | 323 | `processing/signals.py, se confermato utile` | Solo test come consumatori espliciti; filtro storico diverso dal filtro operativo. |
| `utils.py` | 226 | `processing/signals.py; workflows/inspection.py; visualization/*` | Distribuire SNR, picking e figure; valutare separatamente gli helper orfani. |
| `inversion_windows.py` | 62 | `processing/windows.py` | Maschere, intervalli e convenzioni agli estremi. |
| `orchestration_selection.py` | 222 | `processing/selection.py; visualization/interactive.py; configuration/` | Separare selezione meccanica, interazione e validazione pura. |
| `wave_difference_preinversion.py` | 255 | `processing/signals.py e windows.py; visualization/data.py; workflows/inspection.py` | Separare rumore, finestre, confronto e figura. |
| `adaptive_diagnostics.py` | 92 | `execution/selection.py; visualization/data.py; data_io/results.py` | Conferma del gate separata da figure e scritture. |
| `adaptive_preselection.py` | 189 | `execution/selection.py; workflows/dds.py; data_io/results.py` | Unico planner condiviso; esportazione separata. |
| `adaptive_sequence.py` | 706 | `execution/sequential.py e selection.py; execution/restart.py; data_io/*; inversion/medium_properties.py` | Separare runner, policy, persistenza e configurazione della locale. |
| `adaptive_independent.py` | 538 | `execution/independent.py e parallel.py; execution/restart.py; data_io/checkpoints.py` | Separare planner, job, processi e pubblicazione cronologica. |
| `adaptive_reuse.py` | 101 | `execution/reuse.py; data_io/results.py` | Riuso senza forward, provenienza e flag di valutazione. |
| `adaptive_stopping.py` | 110 | `inversion/stopping.py, se mantenuto` | Monitor storico del solver; ritirato in R022. |
| `orchestration_restart.py` | 328 | `execution/restart.py; data_io/checkpoints.py e results.py` | Protocollo di ripresa distinto dalla serializzazione. |
| `material_parameters.py` | 249 | `inversion/parameters.py; data_io/results.py` | Coordinate, bounds, policy e provenienza. |
| `material_optimizer.py` | 330 | `inversion/optimizer.py; inversion/medium_properties.py` | Appiattire factory e policy; conservare L-BFGS e salvaguardie. |
| `density_inversion.py` | 332 | `inversion/parameters.py, optimizer.py e medium_properties.py; visualization/models.py; data_io/results.py` | Preservare proiezione accoppiata a rho e gradienti. |
| `impedance_search.py` | 81 | `inversion/candidates.py` | Griglie e raffinamento degli assi. |
| `gouge_thickness.py` | 146 | `inversion/candidates.py` | Candidati a spessore totale costante e scelta del minimo. |
| `velocity_contrast.py` | 205 | `modeling/geometry.py; inversion/candidates.py` | Tempi teorici distinti dai generatori a tempo costante. |
| `joint_kinematic.py` | 87 | `inversion/candidates.py` | Composizione dei vincoli su velocità e spessori. |
| `fd1d.py` | 764 | `modeling/fd1d.py` | Nucleo coerente di propagazione, ricevitore, trasposte e gradiente. |
| `simulation_setup.py` | 1193 | `modeling/grid.py, geometry.py e operators.py; visualization/models.py` | Trasferire le classi nei proprietari già parzialmente estratti. |
| `forward_modeling.py` | 1132 | `modeling/*; inversion/*; visualization/inversion.py` | Assottigliare la facciata; algoritmi inversi già estratti. |
| `source_amplitude.py` | 208 | `data_io/sources.py; modeling/operators.py; processing/signals.py; workflows/source_gain_scan.py; data_io/results.py e checkpoints.py` | Separare sorgente persistita, scala, applicazione e guardie. |
| `source_gain_scan.py` | 337 | `workflows/source_gain_scan.py; inversion/candidates.py e global_search.py; execution/parallel.py; visualization/inversion.py; data_io/results.py` | Separare ricerca, worker, figure ed esportazione. |
| `teeth_bank.py` | 205 | `modeling/interfaces/scattering.py e bank.py` | Algebra modale/scattering indipendente dal provider. |
| `teeth_bulk.py` | 24 | `modeling/interfaces/scattering.py` | Primitive condivise, senza ciclo con il provider. |
| `teeth_continuous.py` | 149 | `modeling/interfaces/continuous.py; inversion/candidates.py` | Provider, candidati e percorso esplicito delle risorse. |
| `teeth_bank_search.py` | 286 | `modeling/interfaces/*; inversion/global_search.py e candidates.py; visualization/inversion.py` | forward_with_bank e temporal_trace fuori dalla ricerca. |
| `teeth_continuous_search.py` | 182 | `inversion/global_search.py e candidates.py; execution/parallel.py; visualization/inversion.py` | Driver, backend e worker espliciti; figure condivise. |
| `kinematic_velocity.py` | 321 | `analysis/kinematics.py; data_io/results.py` | Diagnostica basata su modelli propagati e riferimento globale. |
| `spectral_diagnostics.py` | 167 | `analysis/spectra.py; visualization/data.py` | SpectralComparison e confronto separati dalla figura. |
| `material_search_maps.py` | 388 | `analysis/search.py; visualization/inversion.py; data_io/results.py; workflows/analysis.py` | Tabella, interpolazione, lettura, figure e CLI distinti. |
| `mechanical_inspection.py` | 188 | `workflows/inspection.py; visualization/data.py` | API condivisa in R021. Modulo originario eliminato. |
| `plotting.py` | 2018 | `visualization/_style.py, data.py, models.py, inversion.py e interactive.py` | Grafici trasferiti in R020. Facciata eliminata in R021. |

`configuration/`, `data_io/` e `validation/` sono sottopacchetti esistenti da conservare. `workflows/` compone gli usi; `processing/` contiene trasformazioni e selezione meccanica; `execution/` governa i record; `analysis/` produce quantità derivate; `visualization/` le rappresenta.

## 4. Ordine degli interventi

| Ordine | Perimetro | Risultato richiesto |
|---|---|---|
| 1 | Plotter e chiamanti diretti | R020 chiuso. Prodotti grafici separati in visualization. |
| 2 | Ispezione | R021 integrato. API condivisa e blocco USER CONFIGURATION nello script autonomo. |
| 3 | Policy e planner adattivo | Piano condiviso indipendente dai runner e validazione indipendente dall’esecuzione. |
| 4 | Risultati, checkpoint e runner | Contratti persistenti condivisi; adaptive raccolti in execution; worker e restart coerenti. |
| 5 | Preparazione DDS e mappe | prepare_dataset pubblico; esportatore corrente libero dalla riscrittura AST del principale. |
| 6 | Confini scientifici residui | Materiali/ottimizzatore, classi di setup, FD, dentini, calibrazione e analisi; un perimetro verificabile per volta. |

I ritiri confermati entrano nel perimetro pertinente. Le modifiche di formulazione scientifica hanno una scheda distinta dagli spostamenti di codice.

## 5. Separazione della grafica

| Destinazione | Contenuto di Plotter |
|---|---|
| `visualization/_style.py` | Impostazioni, palette, `get_color`, inizializzazione dello stile e `output_path_choice`. |
| `visualization/data.py` | `uw_all_plot`, `amplitude_map`, `amplitude_spectrum_map`, `amplitude_spectrum_distribution`, `filtered_amp_and_phase_spectrum_plot`, `signal_vs_filtered_signal_plot`, `wavelet_selection_plot`, `plot_direct_and_reflections`, `plot_reflection_windows`; supporti alle mappe. |
| `visualization/models.py` | `make_movie_from_simulation`, `plot_velocity_model`, `plot_synthetic_spatial_function`, `plot_velocity_and_stresses`. |
| `visualization/inversion.py` | `plot_simulation_waveform`, `plot_l2_norm_vs_velocity`, `plot_original_vs_updated_stf`, `plot_boxplot_parameters`, `plot_histogram_l2_distribution`, `plot_scatter_l2_vs_parameters`, `misfit_map`; helper già presenti. |
| `visualization/interactive.py` | `InteractivePlotter.manual_pick_arrival_times` e supporti del picking. |

R020 ha introdotto la facciata di `lab_uw.plotting`. R021 la elimina e mantiene impostazioni, firme e lookup dei plotter nei chiamanti correnti.

`_bounded_map`, estremi delle celle e aggregazione sono supporti di rendering. L’overview R021 riusa `_bounded_map`; elaborazione e grafica condividono il rilascio memmap. Il picking restituisce una selezione e la persistenza dei pick appartiene al workflow/I/O.

I grafici della diagnostica spettrale e del confronto tra acquisizioni sono in `visualization/data.py` da R024. Restano i prodotti autonomi di `source_gain_scan` e del driver, da valutare nelle rispettive aree.

## 6. Esecuzione adattiva dopo R022

| Responsabilità | Proprietario |
|---|---|
| Finestre di segnale, rumore e arrivo | `processing/windows.py` |
| Gate, conferma, identità del record e piano congelato | `execution/selection.py` |
| Continuazione cronologica dal modello accettato | `execution/sequential.py` |
| Seme comune, job per acquisizione e pubblicazione cronologica | `execution/independent.py` |
| Riuso senza forward | `execution/reuse.py` |
| Prodotti dell’esecuzione | `data_io/adaptive_results.py`, `visualization/data.py`, `workflows/adaptive_preselection.py` |
| Setup locale e convergenza materiale | `inversion/local_setup.py`, `material_optimizer.py` |

`reuse_without_forward` invalida il misfit e registra
`forward_evaluated=False`. `reuse_material_model` effettua una
propagazione receiver-only. La differenza compare nei risultati e nei flag.

## 7. Collegamenti con gli script esterni

| Script | Collegamento da trattare | Destinazione o contratto |
|---|---|---|
| `local_optimization_FWI_velocity_1D.py` | Composizione DDS, callbacks via globals, worker e schema dei risultati. | workflows/dds, execution, inversion/global_search, results/checkpoints; conservare indici sync e rec_n. |
| `visual_ispection_standard.py` | Ispezione autonoma con un blocco USER CONFIGURATION e chiamata all’API importabile. | workflows/inspection e visualization/data; conservare already_preprocessed e override P/S. |
| `crea_mappa_simulazioni.py` | Mappe delle tracce osservate e sintetiche. | `analysis waveforms`, array salvati e ricostruzione delle osservazioni esplicita. |
| `mappe_profili_fwi.py` | Lettura diretta pickle/NPZ, profili e meccanica. | `analysis profiles`, coordinate native, spessori e flag di valutazione. |
| `identify_effective_source_wavelet.py` | Configurazione e picking della wavelet efficace. | Preparazione e prodotti HDF5/JSON in `workflows/wavelet.py`, nel perimetro TSV ad angolo zero. |
| `source_receiver_simulation_parameters_patched_v3.py` | Ricerca storica con scala firmata, pesi per pacchetto e perturbazioni della STF. | Ritirato. Il percorso PZT parte dal comando elettrico sul blocco noto. |
| `compatta_pkl.py` | Esportazione per analisi con rimozione dello stato di ripartenza. | `analysis export`, originale intatto e pubblicazione senza sovrascrittura. |
| `plot_and_pca.py` | Lettura propria ed elaborazione al livello di modulo. | `analysis pca`, standardizzazione e coordinate native. |
| `phase_plot_and_stress-velocity-damping-proflies_ODE.py` | Lettura propria, funzionali, stima della rigidezza e ODE. | `analysis mechanics`, ipotesi di densità e unità conservate. |
| `analyze_pkl.py` | Analisi storica con percorsi personali e vecchio dict per record. | Ritirato. Profili e mappe usano gli strumenti correnti per i risultati DDS. |

Il driver DDS passa dati già selezionati, metadati e opzioni proprie all’API di ispezione. Lo script autonomo configura la stessa API dal proprio blocco visibile.

R019 condivide il resolver della configurazione con le mappe, ma conserva l’intercettazione AST. Migra l’esportatore corrente insieme alla preparazione DDS, nel perimetro di compatibilità della sezione 11.

## 8. Dati, risultati e ripartenze

- Riusa lettori, scrittori e schema in data_io. Porta le trasformazioni numeriche condivise in processing mantenendo unità, assi, canali, copie/mutazioni e ordine delle operazioni.
- Esponi la preparazione DDS con tracce, meccanica associata, record, tempi, configurazione effettiva e provenienza; usa la stessa uscita per inversione, ispezione e mappe.
- Consolida la lettura ripetuta dei pickle: mantieni gli adattatori richiesti dai percorsi correnti. I pickle storici possono essere rigenerati.
- results definisce il prodotto d’analisi; checkpoints lo stato necessario alla ripartenza; execution/restart il protocollo di recupero.
- Conserva ripartenza dal globale, dall’ultima locale e continuazione della stessa onda, finestre/scala salvate, riparazione della coda incompleta, cronologia, digest e revisioni dell’ottimizzatore richieste.
- Mantieni in output coordinate, spessori, proprietà effettivamente invertite, provenienza della densità, modello d’origine e distinzione fra misfit valutato e modello riusato.

## 9. Ottimizzazione, modello diretto e dentini

R023 separa validazione e coordinate in `inversion/parameters.py` e motore in `inversion/optimizer.py`. Le definizioni sovrascritte e i passaggi tramite alias sono rimossi.

La ricerca del passo con Armijo e la cache dei trial sono condivise. La proiezione accoppiata, le coordinate, i fattori storici e il restart della densità variabile restano espliciti.

R025 colloca griglia e asse temporale in `modeling/grid.py`, materiali e contrazione in `modeling/geometry.py`, sorgente e ricevitore in `modeling/operators.py`. Il kernel FD resta insieme a campionamento, trasposte e gradiente discreto. L’aggiunto legacy resta separato.

Separa scattering, provider e ricerca dei dentini; forward_with_bank e temporal_trace appartengono al diretto. Nel checkout completo verifica import e risorse models. La configurazione P2 attuale richiede run_local_inversion=False: l’aggiunto multimodale non è implementato.

## 10. Candidati al ritiro

L’assenza di riferimenti vale per lo snapshot censito. Verifica gli usi richiesti e la compatibilità prima della rimozione; flag disabilitato e assenza di chiamanti interni non bastano da soli.

| Candidato | Evidenza e condizione |
|---|---|
| Sette helper finali di forward_modeling: compute_time_derivatives, compute_laplacian, compute_dt_laplacian, compute_dx, compute_dt, extend_model, sigmoid. | Ritirati in R025 dopo verifica dei consumatori interni. FD e aggiunto legacy attivi conservati. |
| Prime definizioni di material_optimizer.policy_digest, policy_changes e make_optimizer; prima material_parameters.policy_changes. | Eliminate in R023; la composizione effettiva di policy e coordinate è mantenuta in una sola sede. |
| adaptive_diagnostics.reusable_step_limits; source_amplitude.preprocess_dds; teeth_continuous_search._edges. | Nessun utilizzatore interno rilevato; valutare ritiro del solo helper. |
| utils.pick_arrival_times. | Chiama load_UW_data, assente dal data handler attuale; migrare al caricatore corrente se serve ancora. |
| SignalProcessor e quattro helper utils: solve_quadratic_equation, cross_correlate_wavelet_signal, plot_wavelet_over_signal, is_compact. | SignalProcessor ha solo test come consumatori espliciti; altri senza usi interni. Il filtro FFT/Hanning è diverso dal Butterworth operativo. |
| `analyze_pkl.py` e metodi grafici senza chiamanti eseguibili. | Ritirato lo script storico dopo la verifica di profili e mappe. I metodi grafici e le animazioni del Plotter restano disponibili. |
| load_pickle_log, plot_with_windows, _pre_echo_normalization_interval, _profiled_material_metric, _parameter_bounds nel principale. | Nessun uso eseguibile rilevato; alcuni richiami sono commentati. |
| adaptive_stopping e sole opzioni che lo servono. | Ritirati in R022, con L-BFGS conservato. |

Conserva calibrazioni e relativo aggiunto legacy, densità opzionale, confronto elastico/KV, ricerche su contrasto/spessori/cinematica, backend dentini, restart e analisi PCA/ODE finché richiesti.

## 11. Vincoli scientifici e di compatibilità

- Mantieni formula, default e semantica dell’obiettivo: gamma=0 è L2 quadratico relativo senza contributo spettrale aggiuntivo; il gradiente esposto resta quello di 0.5*J_gamma.
- Mantieni indipendenti STF, finestra globale e finestra locale, con scelte esplicite per canale P/S.
- Preserva scala, segno, unità e provenienza delle ampiezze; nessuna rinormalizzazione implicita. Lo script del riferimento ammette scala firmata, mentre fit_trace_scale condivisa ha nonnegative=True per default e un contratto più ampio per le maschere.
- Gli spettri diagnostici normalizzati non modificano la politica di ampiezza del fit.
- Conserva forward/aggiunto, L-BFGS e salvaguardie, densità, bounds, coordinate costitutive e nodi aggiornabili. Gli alias temporanei devono avere una condizione di rimozione.
- Conserva run_local_source_receiver_inversion e run_local_stf_inversion senza assumere separabili le risposte PZT.
- Mantieni l’ispezione autonoma e quella del dato effettivamente invertito, senza doppio preprocessing.
- Da R021, conserva comandi, risultati e checkpoint del repository corrente, compresi i plotter personalizzati. Il supporto a script esterni e pickle storici è fuori perimetro. Dopo la migrazione dei chiamanti interni elimina i moduli originari completamente trasferiti e le facciate esclusivamente storiche.
- gouge_1_eta/gouge_2_eta indicano coordinate spaziali normalizzate; non sono automaticamente la viscosità.
- kinematic_velocity confronta arrivi di modelli propagati con una famiglia omogenea a densità/damping globali fissati. Una misura diretta dai dati richiede un procedimento distinto.
- Nello script ODE i funzionali attuali sono J0=∫1/mu dz, J1=∫nu/mu² dz, J2=∫nu*dmu_dt/mu³ dz, con mu=v² dopo conversione in cm/s. Preserva le formule nel trasferimento; l’interpretazione con densità libera richiede una scelta scientifica.

## 12. Dipendenze, leggibilità e strumenti

- Kernel del diretto e primitive dell’obiettivo indipendenti da grafica, I/O e runner. Provider indipendenti dalla ricerca inversa.
- Validatori e piano di selezione indipendenti dai runner. Sostituisci progressivamente globals/callback testuali con dipendenze esplicite.
- visualization riceve dati o quantità già definite; workflows compone le fasi. Evita nuovi contenitori utils, registri dinamici o import wildcard.
- Import espliciti, nomi chiari, codice disteso, una definizione effettiva per funzione. Documenta unità, shape, mutazioni e risultati dei confini modificati.
- Usa l’ingresso condiviso con la CI, `poetry run python tools/check.py`. Ruff e la baseline tecnica applicano la policy progressiva descritta nella scheda dell’intervento 36.
- Nel principale sono motivate due eccezioni E402: import di typing e processing.windows dopo la configurazione dell’ambiente. Mantieni la sequenza di inizializzazione; le eccezioni non si estendono ai moduli estratti.
- Mantieni i nomi canonici e una sola implementazione; niente copie updated/patched/vN. Il nome storico dello script sorgente/ricevitore non autorizza a crearne un’altra copia.

L’audit rileva quattro componenti cicliche di import, inclusi import locali: materiali/ottimizzatore/densità; adaptive/configuration/restart; teeth_bank/teeth_bulk; modeler/teeth_bank_search/teeth_continuous. Sono accoppiamenti da sciogliere, non prova di errore immediato. I 47 accessi letterali a functions, con 19 nomi distinti, e i 12 usi di globals richiedono migrazione dei consumatori effettivi.

## 13. Componenti già presenti e stato degli interventi

| Componente | Stato osservato nello snapshot |
|---|---|
| `inversion/objective.py` | Obiettivo, fit delle scale, segmentazione e confronto delle tracce già estratti. |
| `inversion/medium_properties.py` | Inversione del mezzo estratta; ingresso pubblico nel modeler conservato. |
| `inversion/instrument_response.py` | Entrambi gli algoritmi di calibrazione estratti; ingressi pubblici conservati. |
| `modeling/geometry.py` | Costruzione del materiale e contrazione della griglia estratte. |
| `modeling/operators.py` | Builder di sorgente e ricevitore estratti. |
| `modeling/forward.py` e `legacy_adjoint.py` | Propagazione/ricevitore e helper dell’aggiunto storico separati. |
| `visualization/inversion.py` | Helper di nomi/percorsi e storia del misfit presenti. Plotter resta da distribuire. |
| `configuration/`, `configs/experiments/dds.json`, `docs/experiment_control.md` | Control file R019, resolver e documentazione presenti; mappe collegate al resolver. |

Le estrazioni R003–R018 e le relative revisioni sono già documentate: parti dal loro risultato attuale. R019 e R020 sono chiusi. R021 è integrato. I 35 moduli originari restano il riferimento per il conteggio.

## 14. Esecuzione, verifica e registro locale

1. Identifica base, modifiche preesistenti, perimetro e contratto atteso. Scegli il numero libero del registro locale.
2. Rileggi proprietari e chiamanti del solo perimetro; implementa senza cambiare silenziosamente formule o parametri.
3. Esegui con Poetry i controlli pertinenti. Sintassi/import/stile verificano contratti software; confronti numerici, gradiente e convergenza si applicano alle operazioni scientifiche coinvolte.
4. Rivedi il diff e i consumatori. Aggiungi regressioni solo per contratti rilevanti non coperti. Registra errori già presenti distinguendoli dalle regressioni.
5. Consegna diff pronto per revisione, risultati e limiti. Elenca i file originari eliminati e indica il numero residuo dei 35 moduli censiti nella radice di `lab_uw`. Registra revisione/commit soltanto quando effettivamente disponibili; un candidato non equivale a un intervento chiuso.

Per ciascun nuovo intervento conserva una sola scheda breve: identificativo/stato; base; obiettivo e file; codice sostituito/rimosso; controlli con esito e limiti; revisione integrata; residuo successivo. A chiusura aggiorna stato, conteggi toccati e prossima azione. Evita di accumulare nel piano prompt passati, tentativi superati e log completi: usa Git e artefatti di verifica per il dettaglio storico.

## 15. Workflow scientifici da mantenere

**Calibrazione C1.** Identifica la wavelet efficace dalle coppie P/S ad angolo zero sul riferimento omogeneo in acciaio, usando metadati geometrici. Il percorso immediato è TSV Euroscan/Mistras; conserva picking, asse/durata, unità e convenzione della sorgente.

**Calibrazione C2.** Riproduci numericamente il riferimento con wavelet e operatori dichiarati: condizioni al contorno, quantità osservata e scala coerenti. Il prodotto è una rappresentazione calibrata riutilizzabile nel DDS. La separabilità delle risposte dei due PZT resta da verificare.

**DDS.** Ispezione e immagini standard autonome; selezione meccanica sincronizzata con le onde; ricerca globale dei parametri medi; inversione locale dei profili; associazione a tempi/meccanica; analisi e verifica di leggi di stress drop. Campionamento, scheduling e restart sono servizi di questi workflow.

| Passaggio | Contratto essenziale |
|---|---|
| Dataset → globale/locale/ispezione | Stesse tracce preprocessate, canali, rec_n, tempi, sincronizzazione, finestre e provenienza. |
| Modello medio → locale | Parametri, geometria, operatore, scala, finestra e componenti dell’obiettivo. |
| Profili → analisi | Coordinate e spessori, proprietà e densità effettivamente stimate, record/tempo, meccanica, fit e flag di valutazione. |
| Analisi → previsione | Definizioni, ipotesi, ingressi e criterio di confronto con eventi osservati. |

## 16. Chiusura del refactoring DDS

Il refactoring del percorso DDS è chiuso a `7efc326`, integrato
in `main` locale. I 35 moduli originari censiti sono stati migrati
fuori dalla radice di `lab_uw`. La verifica consolidata e le prove
sui dentini sono registrate nella sezione 32. I problemi operativi
già censiti restano in questo registro per eventuali interventi.

Le scelte locali di `configs/experiments/dds.json` e la rimozione
locale di `analyze_pkl.py` sono state conservate nello stash dedicato.
Lo sviluppo della validazione DDS prosegue su `validation/dds-numerical`
con il [piano di validazione numerica](validation_development_plan.md).

## 17. R020 — Plotter e chiamanti diretti

**Stato:** R020 chiuso dopo il superamento della revisione conclusiva.

**Perimetro:** trasferisci il contenuto di plotting.py nelle destinazioni della sezione 5, integrando visualization/inversion.py esistente. Mantieni gli import pubblici Plotter/InteractivePlotter e una sola implementazione per operazione. Conserva anche metodi senza chiamanti e animazione.

**Consumatori:** forward_modeling.py, simulation_setup.py, utils.py, visual_ispection_standard.py, identify_effective_source_wavelet.py, script sorgente/ricevitore presente nel checkout e tests/test_model_plotting.py. Verifica anche gli usi via model.plotter nelle inversioni/backend dentini e il supporto _bounded_map in mechanical_inspection.

**Contratti:** firme/default/settings; plotter personalizzati; dati, scale, assi, unità, etichette e finestre; percorso/nome/formato degli output; prodotti disattivati; comportamento interattivo e chiusura figure; memoria limitata, aggregazione e memmap. Mantieni invariati algoritmi e dati scientifici.

**Verifiche:** Poetry e Agg; test grafici/import pertinenti; confronti prima/dopo dei prodotti trasferiti con stessi input e impostazioni, incluse opzioni disattivate; nessun ciclo nuovo; compatibilità della facciata e dei plotter personalizzati. Registra ciò che richiede prova interattiva o dati locali.

**Consegna:** diff, responsabilità trasferite, chiamanti migrati, controlli con esito, limiti e scheda aggiornata. L’estrazione completa dei grafici autonomi e dell’API d’ispezione è il residuo successivo.

### Esito del candidato

- **Base.** Branch `refactor/continuous-development`, HEAD `23c52e913fcf682cc0d6475c1797d03b0996cef7`. Il piano operativo era già modificato e `crea_zip_lab_uw.sh` era non tracciato. Preservati entrambi, con il solo aggiornamento di questa sezione nel piano.
- **Trasferimento.** I 29 metodi di `Plotter` sono distribuiti fra stile, dato, modelli e inversione, conservando i quattro helper d’inversione già presenti. Picking e relativi helper sono in `visualization/interactive.py`. La classe completa compone le tre famiglie di grafici. `lab_uw.plotting` è sostituito da una facciata di import compatibile con le classi e i pickle storici.
- **Chiamanti.** Migrati forward, setup, utility di picking, ispezione standard, identificazione wavelet, script sorgente/ricevitore presente e test del modello. Gli accessi delle inversioni e dei backend dentini restano risolti sull’istanza `model.plotter`. L’ispezione meccanica usa il supporto condiviso per mappe e memmap e conserva il lookup del metodo sull’istanza. Nessuna correzione funzionale a grafici o calcolo scientifico.
- **Controlli.** Con Poetry e Agg, 18 test superati. Confronto AST delle firme e dei 30 corpi trasferiti, dei due helper di picking e dei quattro helper d’inversione esistenti. Verificate annotazioni e assenza di cicli nella grafica. I replay base/candidato coincidono per 30 file, inclusi PNG, PDF e MP4, e per mappe aggregate, dati selezionati già preprocessati, opzioni disattivate, chiusura delle figure salvate e picking via eventi sintetici. Verificati deserializzazione storica e inoltro a un plotter personalizzato.
- **Limiti e residuo.** Fixture sintetiche. Il picking è stato esercitato sotto Agg tramite eventi, senza prova con un backend desktop. Per l’import dello script di identificazione wavelet, sia la base sia il candidato richiedono esplicitamente TkAgg. Il controllo headless ha sostituito solo quella scelta del backend. Le inversioni e i backend dentini mantengono i chiamanti originali. L’estrazione dei grafici autonomi e dell’API d’ispezione resta un intervento successivo. Inventario, script, log e patch R020 in `/tmp/r020-check`.

### Correzioni dopo la revisione

- **P2, rilascio memmap.** Quando l’ispezione raggiunge il budget, il rilascio della matrice sorgente usa il metodo offerto dal `Plotter` dello script caricato tramite `script_path`. L’helper condiviso è il fallback e resta l’unica implementazione standard. Le due regressioni verificano il rilascio della matrice sorgente e il mantenimento della selezione preprocessata.
- **P3, stile.** Azzerate le 156 segnalazioni nei cinque moduli nuovi. Sulle righe modificate dei file esistenti restano due E402 nello script wavelet, corrispondenti agli import della grafica eseguiti dopo la scelta anticipata di TkAgg. Il controllo li segnala senza soppressioni. Le 1.028 segnalazioni fuori dal diff restano fuori perimetro.
- **Verifiche.** 20 test mirati superati con Poetry e Agg. Confronto AST con la base e con il candidato revisionato, isolando il lookup P2, il reflow delle docstring e la rinomina di due variabili locali. I replay prima/dopo coincidono per 30 artefatti. Verificate applicabilità della patch e corrispondenza del manifest. La suite completa della revisione precedente riportava gli stessi cinque fallimenti preesistenti su base e candidato; non è stata rieseguita dopo queste correzioni.

### Chiusura

- La revisione conclusiva ha confermato P2 e P3 risolti, 20 test mirati superati e 30 artefatti identici nel replay. Ha confermato i due E402 documentati per TkAgg e il confronto AST delle operazioni trasferite. I 18 percorsi coincidevano con il manifest approvato prima di aggiornare questa scheda. Il piano operativo preesistente è registrato separatamente nel commit `f92333460919d6cce2bc7b0e3e66497b71a25cd4`.
- Le verifiche usano fixture sintetiche e picking tramite eventi sotto Agg. Restano fuori perimetro la prova desktop, i dati sperimentali e la validazione scientifica end-to-end delle inversioni e dei backend dentini. Restano documentati i cinque fallimenti storici comuni a base e candidato.

## 18. R021 — Estrazione dell’API d’ispezione condivisa

**Stato:** R021 integrato su richiesta dopo le verifiche mirate. R020 resta chiuso.

- **Base e stato iniziale.** Branch `refactor/continuous-development`, HEAD `1c7acefdec780745a577051aadd0bfbfa3be7e88`. Lo script ZIP era l’unico file già indicizzato e resta fuori perimetro.
- **Uso autonomo.** Un unico blocco `USER CONFIGURATION` conserva i valori e le associazioni per canale della base. Finestre, filtro, limite spettrale, esempi, categorie, memoria ed esportazione sono modificabili direttamente nello script. La grafica condivide solo le impostazioni di presentazione.
- **API.** `workflows/inspection.py` contiene il flusso e le funzioni private per calcolare i prodotti richiesti; `processing/_memmap.py` gestisce il rilascio condiviso; `visualization/data.py` rappresenta anche l’input dell’inversione. Le opzioni passano in dizionari espliciti e i prodotti temporanei appartengono al loro contesto. Il driver DDS conserva selezione, tempi sincronizzati e percorso senza secondo preprocessing.
- **Rimozioni e correzioni funzionali.** Rimossi `lab_uw/plotting.py`, `lab_uw/mechanical_inspection.py`, il caricamento dinamico e la chiave `diagnostics.mechanical_selection_inspection.script_path`. Ritirati i soli test dei contratti storici soppressi. Il limite `spectrum_max_mhz` ora raggiunge davvero i grafici DDS. Se assente usa il cutoff DDS e se nullo Nyquist. Il canonico esplicita 8 MHz per preservare la vista effettiva precedente. La callback dell’overview consuma soltanto i prodotti richiesti. Il riepilogo sostituisce `visual_script` con `inspection_api`.
- **Conteggio.** Moduli funzionali nella radice di `lab_uw`, escluso `__init__.py`: **35 → 33**. I due moduli rimossi appartenevano entrambi al censimento originario.
- **Semplificazione del flusso.** Unificato il rendering degli esempi di traccia, delle mappe affini e del raccordo fra blocchi consecutivi. `process_channel` espone i passaggi principali. L’ispezione DDS separa scrittura del registro e durata della selezione memmap in helper privati dello stesso modulo. Sul dato già preprocessato riusa gli esempi e le loro ampiezze spettrali e omette la costruzione dei metadati del filtro per blocco. La sonda con un solo esempio spettrale registra due chiamate FFT prima e una dopo, con ampiezza, fase e frequenze identiche. Il replay del candidato prima e dopo l’ultima semplificazione coincide per 40 prodotti autonomi e 9 DDS.
- **Bilancio della semplificazione.** `workflows/inspection.py` passa da 1.224 a 1.139 a 1.122 e poi a 1.149 righe dopo il chiarimento delle costanti e delle opzioni. Rispetto a R020 il saldo fisico è +648 per Python applicativo, +136 per i test, +32 per la documentazione e +3 per il JSON. Sugli stessi file il saldo dopo `ast.unparse(ast.parse(...))` è +18 per l’applicativo e +72 per i test. La normalizzazione rende confrontabile l’impaginazione e omette i commenti, conservando le docstring. I conteggi per file e la sonda FFT sono in `/tmp/r021-visible/misura`.
- **Leggibilità e configurazione DDS.** La tupla delle categorie DDS precede le funzioni. Stime della memoria, tolleranze, lunghezza minima FFT e margini degli assi hanno nomi espliciti. Il control file espone i valori storici di rimozione media, taper e zero padding dell’ispezione. Il resolver ne valida i valori e l’API li inoltra ai soli prodotti spettrali, senza un secondo filtro sul percorso già preprocessato.
- **Verifiche.** 75 test mirati superati con Poetry e Agg. Il controllo del blocco visibile confronta 27 impostazioni con la base. I test esercitano modifiche a filtro, finestre, limite spettrale, esempi e categorie, oltre a selezione DDS, `only` e rilascio delle risorse in errore. Replay prima/dopo di 24 prodotti autonomi e 9 DDS equivalenti a parità di opzioni, con la sola differenza di provenienza nel riepilogo. Zero segnalazioni di stile nei file nuovi e sulle righe modificate. Patch, manifest e log in `/tmp/r021-visible`.
- **Limiti e residui.** Fixture sintetiche. Dati di laboratorio, picco di memoria e suite completa fuori dalle verifiche. La riorganizzazione degli adaptive è documentata in R022. I grafici autonomi residui restano un intervento separato.

## 19. R022 — Esecuzione adattiva DDS

- **Base.** Branch refactor/continuous-development, commit 7731964a525f0322fa9222665d9a2807aa2e772c. La modifica preesistente al blocco output del JSON è preservata.
- **Chiusura.** R022 approvato nell’ultima revisione e integrato su `refactor/continuous-development`. La revisione ha verificato il delta e l’autonomia dei test permanenti.
- **Ripartizione.** inversion_windows.py possiede le finestre. execution/selection.py possiede taratura, confronto, conferma, identità meccanica e piano cronologico. I runner indipendenti tra loro mantengono rispettivamente la continuazione dal modello accettato e il seme comune con job per acquisizione e pubblicazione ordinata. execution/reuse.py conserva geometria, provenienza e flag senza forward. Il driver passa un insieme esplicito di callback.
- **Prodotti.** workflows/adaptive_preselection.py compone la preselezione DDS. CSV, JSON e scritture atomiche dei pickle sono in data_io/adaptive_results.py. Il grafico è in visualization/data.py. Il raccordo all’ottimizzatore è in inversion/local_setup.py e conserva la finestra locale.
- **Ritiro.** Rimossi i sei file adaptive_*.py dalla radice, il monitor sostituito da L-BFGS, le sue otto chiavi operative, l’helper di limiti privo di chiamanti e la migrazione verso il ramo storico optimizer_v3. Restano **27 dei 35 moduli originari** (33 a inizio R022).
- **Provenienza della preselezione (P2).** L’identità adattiva versione 2 conserva il digest degli ingressi precedenti alla riduzione, incluse tracce usate e poi scartate, assi, associazioni e geometria. Il piano congelato conserva l’identità e la passa al checkpoint. I budget e i flag grafici restano modificabili.
- **Collisione NPZ già presente nella base.** Il nome della cartella deriva dall’identità completa dell’export, che comprende la geometria effettivamente esportata. La pubblicazione dell’NPZ evita la sovrascrittura e controlla l’identità interna in caso di percorso già esistente.
- **Riduzione delle scansioni.** Il workflow calcola il digest per traccia durante la preparazione. L’export e l’identità del checkpoint riusano il digest. I runner riusano l’impronta già prodotta all’avvio o verificata alla ripartenza. L’NPZ e il valore restituito condividono la selezione delle tracce.
- **Rimozione P3.** Ritirata l’opzione inerte `plot_reused_records` e i due rami che modificavano opzioni grafiche mai lette. Restano selezionabili le figure del gate, inclusa `plot_gate_reused_records`.
- **Compatibilità dei checkpoint.** Le sole chiavi ritirate presenti nella configurazione salvata sono ignorate. I formati precedenti, incluso lo schema 1 con la sola provenienza ridotta, richiedono rigenerazione in una nuova cartella.
- **Evidenze e limiti.** 77 test mirati con Poetry e Agg. Replay equivalenti per piano, ripartenza, riuso senza propagazione, preselezione e otto prodotti diagnostici. Le sonde di entrambi i runner verificano rifiuto di stress e tracce scartate modificati a selezione invariata, ripartenza con dati identici o soli budget e flag variati, geometria distinta con prodotto precedente intatto e una sola scansione delle tracce considerate. Restano fuori qualità scientifica sui dati di laboratorio e multiprocesso in una run DDS completa. Evidenze in /tmp/r022.
- **Regressioni permanenti.** `tests/test_adaptive_provenance.py` copre 11 casi sintetici con `tmp_path`. Per entrambi i runner verifica lo schema 2 da checkpoint effettivi, il rifiuto delle modifiche a stress e traccia scartati a selezione invariata, e l’accettazione di ingressi identici o soli budget e flag modificati. Verifica inoltre il riuso dell’NPZ, la geometria esportata distinta, il rifiuto di identità diversa o assente e il conteggio delle tracce passate al digest senza nuove scansioni al salvataggio o alla ripartenza. Eseguiti 62 test tra le nuove regressioni e il control file con Poetry e Agg. Stile e patch verificati. Nella revisione conclusiva sono passati separatamente gli 11 nuovi casi nella copia ricostruita da R021 e dal delta R022, con Poetry e Agg. I 77 test mirati precedenti, i 62 test pertinenti e gli 11 casi della verifica conclusiva si riferiscono a selezioni distinte. Sorgenti applicativi e test approvati sono rimasti invariati alla chiusura.
- **Bilancio applicativo.** +1.824 righe fisiche rispetto alla base effettiva. Il sorgente trasferito è stato reimpaginato secondo la policy, che separa le istruzioni concatenate e limita la lunghezza delle righe. Il conteggio dopo normalizzazione AST scende da 5.118 a 4.993 righe sui file applicativi coinvolti.

## 20. R023 — Ricerche sui materiali e sulla geometria

- **Base e stato.** Branch `refactor/continuous-development`, HEAD `3d3b27208381bf9da9d9542aef4fc3a19402307a`. La modifica preesistente al blocco `output` DDS resta nel checkout ed è esclusa dal delta R023.
- **Chiusura.** Revisione conclusiva superata e R023 integrato su `refactor/continuous-development`. Sorgenti, test e configurazione R023 coincidono con la consegna approvata.
- **Sedi.** `inversion/parameters.py` possiede policy, coordinate e provenienza. `inversion/optimizer.py` possiede L-BFGS e la ricerca del passo condivisa tra densità fissa e variabile. `inversion/candidates.py` possiede le griglie attive e usa i tempi analitici di `modeling/geometry.py`. `inversion/kinematics.py` conserva la diagnostica da arrivi propagati. `inversion/search_profiles.py` calcola i profili. `visualization/material_maps.py` li rappresenta per DDS e dentini e ospita il comando di esportazione. Il driver conserva sequenza delle ricerche, scelta dei minimi e passaggio alla locale.
- **Semplificazione e ritiri.** Rimossi i nove moduli di radice censiti in R023. Eliminati i metodi sovrascritti, le factory intermedie, il raffinamento d’asse senza chiamanti applicativi e tre helper orfani nel driver. I trial geometrici condividono la chiamata al forward mantenendo le diverse finestre di normalizzazione. I checkpoint L-BFGS verificati mantengono i campi delle revisioni correnti. Il vecchio stato del monitor rumore richiede rigenerazione.
- **Correzione funzionale.** Le figure riepilogative di contrasto, spessore, ricerca congiunta, densità e impedenza/elastico rispettano ora `save_plot`. Griglie, metriche spettrali esposte ai risultati e selezione del minimo restano disponibili.
- **Configurazione.** Resi espliciti i flag preesistenti disattivati e gli assi di partenza nel DDS. Restano attivi i percorsi omogeneo, fisico d’impedenza e locale del canonico. Lasciato intatto il blocco `USER CONFIGURATION` dello script di ispezione.
- **Verifiche rieseguite in revisione.** Su fixture piccole coincidono quattro configurazioni locali e sei ricerche DDS con forward effettivo. La revisione ha confrontato anche passi rifiutati, un trial instabile, il recupero con direzioni alternative e la conservazione del modello accettato. Con `save_plot=False` la base ha prodotto otto PNG e il candidato zero, a risultati numerici identici.
- **Evidenze consultate.** Log dei 107 test mirati con Poetry e Agg e del replay dei 34 prodotti con sostituto del forward globale. Queste prove non sono state ripetute alla chiusura.
- **Limiti.** I backend dentini sono stati verificati tramite import e mappe. Restano fuori il confronto numerico del loro forward, le campagne complete di ricerca e le run di laboratorio. Evidenze e delta in `/tmp/r023`. Restano **18 dei 35 moduli originari** nella radice (27 a inizio R023).

## 21. Moduli originari residui e interventi R024–R028

Censimento dopo R023 sulla base `ea61b638bcee55085a08a328c8ca96c1dc550e1a`
del branch `refactor/continuous-development`. In radice restavano 18
moduli dei 35 originari. I cinque `teeth_*` restano fuori dagli interventi
seguenti, salvo migrazione di import quando necessaria.

| Area | Moduli originari | Confine e sedi da riusare |
| --- | --- | --- |
| R024, chiuso | `signal_processing`, `inversion_windows`, `wave_difference_preinversion`, `spectral_diagnostics` | Filtri, finestre e spettri in `processing`, confronto in `inversion/objective.py`, figure in `visualization/data.py` e composizione in `workflows`. |
| R025, chiuso | `simulation_setup`, `forward_modeling`, `fd1d` | Geometria, griglia, operatori e kernel in `modeling`. Il modeler lega stato e ingressi pubblici, mentre obiettivo, ottimizzazione e calibrazione sono in `inversion`. |
| R026, chiuso | `source_amplitude`, `source_gain_scan` | Prodotto calibrato in `data_io`, stima di riferimento in `validation/reference`, scansione e prodotti in `workflows` e `visualization`. |
| R027, chiuso | `orchestration_selection`, `orchestration_restart` | Associazione e selezione in `execution/selection.py`, picking in `visualization/interactive.py`, stato in `data_io/adaptive_results.py` e continuazione puntuale in `workflows/continuation.py`. |
| R028, chiuso | `directory_manager`, `utils` | Percorsi in `data_io/paths.py`, SNR in `processing/windows.py` e picking operativo in `visualization/interactive.py`. |

### R024 — Segnali, finestre e diagnostica

- **Stato e perimetro.** Revisione conclusiva superata. R024 chiuso con il candidato approvato. La personalizzazione preesistente di `output` in `dds.json` resta nel checkout, fuori dal commit. Configurazione dell’ispezione autonoma e backend dentini invariati.
- **Contratti.** Il filtro Butterworth è condiviso con il calcolo della sua risposta. L’ispezione autonoma filtra la traccia intera prima del ritaglio. Diagnostica e ispezione DDS continuano a ricevere il dato già preprocessato. Lo spettro diagnostico resta distinto dall’obiettivo. Il forward riusa una sola FFT dell’osservato per i due confronti spettrali.
- **Correzione funzionale.** La finestra automatica di confronto, preselezione e ispezione DDS usa `misfit_duration_us`, come quella globale, anche quando si accorcia la STF. Restano le finestre esplicite e la durata locale separata, compreso il valore esplicito `"stf"` già supportato. I checkpoint con preselezione automatica antecedenti alla correzione possono richiedere rigenerazione se l’identità o la finestra cambia.
- **Ritiri.** Rimossi i quattro moduli originari. Il filtro FFT/Hann, la derivata FFT e gli altri helper di `SignalProcessor` non avevano consumatori applicativi. Ritirati i test esclusivi della classe.
- **Verifiche rieseguite in revisione.** 25 test mirati con Poetry e Agg. La sonda base/candidato con durate globale, locale e STF distinte ha confermato il cambio della finestra automatica, la precedenza degli intervalli espliciti e il rifiuto del checkpoint quando cambia la finestra di preselezione a parità di record selezionati. Artefatti in `/tmp/r024-review.lhcP0H`.
- **Evidenze consultate e limiti.** Log dei 99 test d’implementazione, degli import, del control file e dello stile. Il replay conferma l’equivalenza dei percorsi con finestre esplicite sui 42 prodotti (24 dell’ispezione autonoma, 9 DDS e 9 del confronto tra acquisizioni). Comprende anche i confronti numerici per le tre modalità Butterworth e per gli spettri. Le fixture sono sintetiche, la copertura dei dentini si limita agli import e le run di laboratorio restano fuori verifica. Artefatti in `/tmp/r024`.
- **Censimento alla chiusura.** Aggiunti quattro moduli applicativi e rimossi quattro dalla radice. Restavano **14 dei 35 originari**, di cui cinque dentini.

### R025 — Geometria, operatori e simulazione 1D

- **Base e stato.** Revisione conclusiva superata e R025 chiuso sul branch `refactor/continuous-development` da `a2e56957f1861fed4fe25f121ae8f07c4512e0d0`. Fuori dal delta la personalizzazione preesistente di `output` nel control file DDS.
- **Responsabilità.** `grid.py` discretizza spazio e tempo. `geometry.py` possiede le classi dei materiali, le interfacce e la contrazione dei due gouge. `operators.py` costruisce pesi e STF interpolata. `fd1d.py` conserva stencil, campionamento e gradiente discreto. `forward.py` compone propagazione e interpolazione, anche per la traccia ricostruita al restart. `modeler.py` conserva stato, API del modello e dispatch di grafici e inversioni. I calcoli inversi dipendono direttamente dai proprietari in `inversion` e `modeling`.
- **Accorpamenti e ritiri.** Una sola costruzione dei pesi spaziali, una sola rampa di smoothing delle interfacce, una sola assegnazione dei profili scalari o nodali dei gouge e coefficienti costitutivi alle facce condivisi fra stencil, stabilità e gradiente. L’alias `pseudospectral_1D_damped` delegava già alle differenze finite ed è rimosso insieme agli helper orfani. Il kernel mantiene il caso elastico a damping nullo, Kelvin–Voigt e le convenzioni a densità uniforme o variabile. Conservati aggiunto legacy e ingressi di calibrazione STF/sorgente/ricevitore. Nessuna correzione numerica intenzionale.
- **Migrazione.** Driver DDS e ricerche, calibrazione, validatori sintetico e di riferimento, restart, source gain scan e import locali dei due percorsi dentini. Gli algoritmi dentini restano identici.
- **Rieseguito in revisione.** 80 esiti base/candidato identici per contorni, densità, damping, campo, campionamento e supporti ai bordi. Un ciclo di salvataggio e ripartenza con il candidato ha conservato scala e finestra, verificato il misfit iniziale e scritto un checkpoint separato dopo un’iterazione accettata. Evidenze in `/tmp/r025-review.trXwwG`.
- **Evidenze consultate.** Log dei 118 test mirati con Poetry e Agg e confronto dei 186 output numerici dei due alberi. Il replay copre geometrie, contrazione, operatori, trial elastico e Kelvin–Voigt, gradienti, inversione DDS ed entrambe le calibrazioni legacy. Evidenze in `/tmp/r025`.
- **Limite preesistente al bordo.** Su griglia 0–1,50 cm con passo 0,05 cm, posizione 1,46 cm, raggio 3 ed estensione zero, `legacy_odd` produce un operatore nullo e lo rifiuta per sorgente e ricevitore. Sulla stessa fixture `truncate` produce pesi finiti e non nulli. Modalità e default conservati.
- **Limiti e censimento.** Equivalenza verificata con fixture sintetiche. Restano fuori run di laboratorio, ricerche complete, esercizio numerico dei dentini, animazioni e pickle delle sedi rimosse. Tre moduli applicativi aggiunti e tre rimossi dalla radice senza facciate. Restano **11 dei 35 originari**.

### R026 — Sorgente calibrata e diagnostica dei guadagni

- **Base e stato.** Revisione conclusiva superata e R026 chiuso su `refactor/continuous-development`, a partire da `a84bc8c3c6b730a0abaf95ef31d6cdad98c13125`. Esclusi dal commit la personalizzazione DDS di `output` e la rimozione preesistente di `analyze_pkl.py`.
- **Contratti e sedi.** `validation/reference` stima sul pacchetto diretto un guadagno scalare effettivo e lo incorpora nella STF esportata. `data_io/calibrated_source.py` possiede formato NPZ e provenienza usata da driver, preselezione e checkpoint. `modeling/operators.py` controlla il contratto dell’operatore e il modeler vincola la scala DDS a 1. Le calibrazioni iterative di forma della STF e pesi spaziali restano in `inversion/instrument_response.py`. La calibrazione di riferimento determina la risposta strumentale complessiva.
- **Scansione.** `workflows/calibration.py` riceve le funzioni DDS esplicite e riusa una propagazione unitaria per tripla materiale. L’obiettivo corrente valuta tutti i moltiplicatori positivi del sintetico. Riusati profilo di densità e minimi per tabelle e grafici in `visualization/material_maps.py`. Il minimo è diagnostico. Ritirato il preprocessing calibrato orfano. Le opzioni DDS restano visibili e la scansione canonica resta disattivata.
- **Correzione della finestra automatica.** La scansione usa `misfit_duration_us` al posto della durata STF. La finestra esplicita conserva estremi e precedenza. Nessun cambio alle finestre globale e locale dei solutori.
- **Correzione della pubblicazione.** Riprodotta sulla base la collisione fra scansioni con `min_velocity2simulate` diverso. L’identità del risultato deriva ora dagli argomenti effettivi dei trial, inclusi modello, operatori, limiti risolti di velocità, damping massimo e punti per lunghezza d’onda. Il digest completo è registrato nell’NPZ e verificato prima del riuso. Protetti anche gli NPZ portabili degli ingressi. La pubblicazione dei risultati riserva la cartella in esclusiva e rende disponibile l’NPZ dopo tabelle e mappe. I prodotti con identità assente o diversa restano intatti. L’identità dei checkpoint resta invariata.
- **Completezza al riuso.** Dopo il controllo dell’identità, verifica del riepilogo, delle tabelle, dell’NPZ portabile e delle mappe se richieste, con i nomi usati in pubblicazione. L’errore elenca i file mancanti e interrompe il riuso prima di propagare o scrivere.
- **Prove rieseguite in revisione.** Confronto seriale e a due worker con quattro materiali, tre guadagni e gamma 0 e 1. Verificati il trasferimento di una sorgente identica e il rifiuto di campioni, asse o metadati diversi. Dalle copie ricostruite sono passati i sei casi della protezione dalle collisioni e, nella verifica conclusiva, i cinque casi del P2 sulla completezza al riuso.
- **Evidenze consultate.** 101 test d’implementazione, 16 test mirati della pubblicazione e 14 test mirati del riuso, con selezioni sovrapposte. I replay attestano l’equivalenza dei 15 prodotti originari a finestra esplicita e dei 12 prodotti dopo la correzione della pubblicazione, con la nuova identità nei metadati. La ripartenza calibrata conserva scala unitaria, finestra e identità. Consultati anche import, validazione DDS, stile e controlli del diff. Le prove già valide non sono state ripetute all’integrazione.
- **Censimento e limiti.** Rimossi i due moduli originari senza facciate, aggiunti due moduli applicativi a responsabilità distinte. Restano **9 dei 35 originari**. Verifiche sintetiche in `/tmp/r026`; run di laboratorio, scansioni complete e dentini numerici fuori perimetro.

### R027 — Selezione e ripartenza

- **Base e stato.** Revisione conclusiva superata e R027 chiuso su `refactor/continuous-development`, a partire da `34bf55b51a9c3fddb30205fb5b4472abba9e4836`. Fuori dal commit la personalizzazione DDS di `output` e la rimozione preesistente di `analyze_pkl.py`.
- **Responsabilità.** `execution/selection.py` associa misure e acquisizioni, risolve l’intervallo persistito e seleziona i record. Il picking resta in visualizzazione e usa la stessa maschera temporale inclusiva. La validazione delle griglie P/S passa alla configurazione. `data_io/adaptive_results.py` possiede la lettura del flusso, la cattura, il ripristino e la fusione della cronologia. La continuazione della stessa onda legge, ricostruisce, verifica ed esporta una nuova run in `workflows/continuation.py`, con dipendenze esplicite dal driver.
- **Duplicazioni ritirate.** Una sola lettura del flusso di risultati e una sola cattura dello stato runtime per riga o seed prodotto. Il ripristino runtime è condiviso con la ripartenza sequenziale. I runner restano indipendenti. Nessuna nuova scansione dei dati per le identità.
- **Collegamento del gate locale.** Prima del fit la preselezione passa alla finestra locale esistente geometria del primo record che supera l’SNR, STF, parametri e funzione del tempo di volo. L’intervallo esplicito ha precedenza. La durata numerica è indipendente dalla STF e l’opzione esplicita `"stf"` conserva il proprio significato. Il runner indipendente usa le maschere congelate. Il vincolo del driver e la finestra del solutore locale restano invariati.
- **Fallback per strato.** Chiave assente e valore `None` attivano il fallback separatamente per ciascun gouge. I valori forniti seguono la validazione esistente.
- **Scelta preliminare.** Il fallback usa la mediana della griglia omogenea della polarizzazione attiva soltanto per il gate prima del fit. Assembly originale, inizializzazione dell’inversione e calcolo del tempo di volo conservano il loro comportamento.
- **Verifiche rieseguite in revisione.** Verificati anchor, geometria, precedenza e durata con SNR effettivo e record non consecutivi. Nella verifica conclusiva sono passati dieci casi P/S dalla copia ricostruita. Con `gouge_velocity_1=0,4` cm/µs, la seconda velocità assente o `None` seleziona gli stessi campioni tra 4,875 e 6 µs. Evidenze in `/tmp/r027-final-review.IInYjE`.
- **Evidenze riusate.** Log dei 100 test d’implementazione e dei 24 test mirati del P2, con selezioni sovrapposte. Il replay conserva associazioni, identità e piano per finestre esplicite e globali. La prova del gate locale sul runner indipendente arriva al dispatch. La continuazione calibrata con solutore effettivo coincide su nove risultati, conserva il sorgente byte per byte e rifiuta dato o STF diversi. Riutilizzati anche gli esiti di import, `--validate-config` e stile.
- **Censimento e limiti.** Rimossi i due moduli originari senza facciate e aggiunto un modulo di workflow. Restano **7 dei 35 originari**. Prove sintetiche con Agg in `/tmp/r027`. Picking desktop, run di laboratorio e ricerche complete restano fuori verifica.


### R028 — Percorsi e responsabilità residue delle utility

- **Base e stato.** Revisione conclusiva superata e R028 chiuso su `refactor/continuous-development`, base `6cfc754d86b878295d2d4b9c8ab6fd7326faf238`. Restano fuori dal delta la personalizzazione DDS di `output` e la rimozione preesistente di `analyze_pkl.py`. Intatto il blocco di configurazione utente dell’ispezione.
- **Percorsi.** `data_io/paths.py` possiede risoluzione della base, composizione dei percorsi, elenco dei file e creazione esplicita delle directory. Rimossa la facciata `DirectoryManager`. Migrati risoluzione DDS, driver, ispezione autonoma e relativo workflow, picking della wavelet e calibrazione sorgente/ricevitore. Eliminato il secondo ordinamento dei file in ispezione e nello script wavelet. Conservati la precedenza della base, i nomi delle destinazioni e la gestione degli errori.
- **Segnali e codice ritirato.** L’SNR usa la stessa formula in `processing/windows.py`. Il driver la usa anche per il collegamento già richiesto dalle ricerche dentini. Il picking operativo resta nello script wavelet e in `visualization/interactive.py`. Ritirati il wrapper di picking che chiamava un metodo di lettura assente e il prototipo di correlazione e grafico senza consumatori. La calibrazione usa già una correlazione normalizzata con ricerca limitata. Ritirate anche la soluzione quadratica isolata e la verifica di contiguità senza consumatori. L’obiettivo già scompone le maschere nei rispettivi intervalli.
- **Verifiche rieseguite in revisione.** Confronto base/candidato su precedenza e composizione dei percorsi, tipi ed errori, ordinamento lessicografico con zeri non uniformi, filtri e sincronizzazione di un record intermedio. Coincidono risultati e tipi del calcolo SNR e tre PNG sintetici d’ispezione, con la sola lettura di acquisizione sostituita. Verificata l’applicabilità della patch e la corrispondenza dei 16 percorsi. Evidenze in `/tmp/r028-review.qzUmkD`.
- **Evidenze consultate.** Log dei 98 test mirati con Poetry e Agg, del replay originale, delle CLI e degli import. `--validate-config` passa con il percorso predefinito e quello esplicito, anche da fuori repository. Stile senza segnalazioni nel modulo nuovo e sulle righe Python cambiate. L’import wavelet in headless sostituisce la selezione di TkAgg. Evidenze in `/tmp/r028`.
- **Limiti e censimento.** Nessuna modifica scientifica intenzionale. Picking desktop, calibrazione completa, run di laboratorio e calcolo dei dentini restano fuori verifica. Aggiunto un modulo applicativo e rimossi `directory_manager.py` e `utils.py` senza facciate. Restano **5 dei 35 moduli originari**: `teeth_bank.py`, `teeth_bank_search.py`, `teeth_bulk.py`, `teeth_continuous.py` e `teeth_continuous_search.py`. I cinque moduli sono invariati. Si conclude il gruppo di interventi sui moduli originari non-teeth. La razionalizzazione complessiva del repository resta aperta.

## 22. R029 — Preparazione DDS e ingresso delle mappe

- **Base e stato.** Revisione conclusiva superata e R029 chiuso su `refactor/continuous-development` da `6e5d4ef2881e7de3ffff460e456d63f2c41177ba`. Fuori dal delta la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Il blocco utente dell’ispezione è intatto.
- **Confine condiviso.** `workflows/dds.py` carica sorgente e dati meccanici, prepara l’assembly e consegna un file per volta con indice di sincronizzazione, tracce preprocessate e finestra di righe meccaniche. Riusa i lettori e conserva l’ordine specifico del filtro calibrato e ordinario. Il tempo di volo esistente passa a `modeling/geometry.py`. L’associazione e la selezione dei record restano fasi successive.
- **Ingresso mappe.** L’esportatore chiama la preparazione con un control file esplicito e legge i sintetici salvati. Ritirati riscrittura AST, cattura di namespace e sostituzione dei metodi del modeler. `--main` può ancora ancorare il percorso del control file alla directory di un driver DDS omonimo. Il Python indicato non viene eseguito. Ritirato il supporto di script storici con impostazioni incorporate. Precedenza di `--config` e ridisegno da NPZ conservati.
- **Comportamento preesistente.** `diagnostic_plot_only=true` prepara il dato e crea le directory, poi salta il workflow per file, comprese le diagnostiche. R029 non ridefinisce il flag. Solver, trial globali, scheduler e checkpoint sono fuori dal delta.
- **Verifiche rieseguite in revisione.** Con lettori TSV, HDF5, CSV e metadati effettivi, due file consecutivi coincidono tra base e candidato fino all’associazione e alla selezione meccanica. Il primo risultato resta intatto dopo chiusura anticipata dell’iteratore o errore sul secondo TSV. Confronto del tempo di volo P/S con e senza velocità dei gouge. Nella copia ricostruita sono passati i 10 casi del gate locale R027 e 11 casi mirati di preparazione e CLI. Evidenze in `/tmp/r029-review.hzsvna`.
- **Evidenze consultate.** Log degli 83 test mirati con Poetry e Agg. Replay dei quattro casi P/S ordinari e calibrati all’ingresso del workflow e confronto di 64 prodotti dell’esportatore nei due modi temporali. Coincidono le immagini, le tabelle e gli array. Il confronto dei metadati tiene conto dei percorsi di fixture e dell’hash del driver cambiato. Verificate CLI, validazione del control file, import, stile e applicabilità del delta. Evidenze in `/tmp/r029`.
- **Limiti e censimento.** Le fixture della revisione sono sintetiche e si fermano al confine dell’ispezione. Lettori TSV, HDF5 ordinario, meccanica e metadati dei blocchi sostituiti nel replay sintetico. Filtro, altre trasformazioni, caricamento della sorgente calibrata e rendering effettivi. Nessuna ricerca completa, run di laboratorio o prova numerica dei dentini. Un modulo applicativo aggiunto. Nessun modulo originario eliminato. Restano 5 dei 35 originari, tutti dentini invariati.
- **Residuo preesistente.** L’associazione con `merge_asof` fallisce quando il CSV fa inferire `time_s` come intero e l’asse UW è `float64`. Riprodotto sulla base e sul candidato. Il comportamento resta invariato in R029.

### Aree successive

| Intervento | Perimetro previsto |
| --- | --- |
| R030 | Trial globali e geometria DDS. Accorpare il dispatch e le preparazioni equivalenti, preservando finestre, densità, normalizzazione e contratti delle singole ricerche. |
| R031 | Esecuzione locale, ripartenza e report. Ridurre callback testuali, ricostruzioni e riletture ripetute, preservando scheduling, riuso e checkpoint. |
| R032 | Primitive e ingressi di calibrazione. Condividere segmentazione e calcolo spettrale dove equivalenti, chiarendo i prodotti e mantenendo distinti gli obiettivi. |

## 23. R030 — Trial globali e geometria DDS

- **Base e stato.** Revisione conclusiva superata e R030 chiuso su `refactor/continuous-development` da `a52e0f9b48e173bdd4a47ef7371654e73cb327ca`. Preservate ed escluse la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Intatto il blocco utente dell’ispezione.
- **Trial e dispatch.** Il driver compone una sola chiamata DDS al forward per candidati e vincitori. La griglia omogenea, quella d’impedenza e quelle geometriche o di densità usano lo stesso dispatch ordinato. `inversion/candidates.py` resta proprietario delle griglie. Spessore e cinematica congiunta riusano la stessa preparazione dell’assembly per trial e rilancio. Il coordinatore condivide gli ingressi ripetuti e mantiene espliciti parametri e modello iniziale di ogni fase.
- **Contratti.** Invariate finestre di normalizzazione, limiti di velocità e damping, PPW, densità, obiettivi, criteri di minimo e conservazione del campo. La metrica spettrale resta disponibile senza figure dove già richiesta. Comportamento preesistente conservato. I trial omogenei richiedono figure anche con le mappe aggregate disattivate. Il calcolo delle quattro rampe è condiviso in `modeling/geometry.py`, con validazione, ramo steel-only e ordine delle somme distinti come sulla base.
- **Verifiche rieseguite in revisione.** Ricerca elastica con forward e rendering effettivi. Sette PNG identici, stessi argomenti risolti e stesso rilancio del vincitore. Il ripristino del seed recupera il profilo di densità del vincitore a 2,2 g/cm³ senza condividere l’array salvato. Coincidono gli errori per densità negativa in seriale e con due worker, griglia di densità vuota e misfit non finito nello spessore. Verificata la patch sui cinque percorsi. Evidenze in `/tmp/r030-review.87EaS0`.
- **Evidenze consultate.** Log dei 135 test mirati con Poetry e Agg. Replay base/candidato con 104 forward effettivi per albero in sei casi a gamma 0 e 1. Confrontati parametri risolti, griglie, tracce, scale, metriche, minimi, profili e campo del vincitore. Coincidono due avvii locali a densità fissa e la griglia d’impedenza di tre candidati con uno e due worker. Verificati P/S per il tempo di volo, import, control file, stile e diff. Evidenze e patch in `/tmp/r030`.
- **Limiti e censimento.** Fixture sintetiche a superficie efficace. Sostituito nel replay solo il rendering richiesto dalla griglia omogenea, lasciando il solutore effettivo. Nessuna griglia completa, run di laboratorio o prova numerica dei dentini. Nessun modulo aggiunto o eliminato. Restano 5 dei 35 moduli originari, tutti dentini invariati. Esecuzione locale, checkpoint, esportatore e correzioni diagnostiche fuori dal delta.

## 24. R031 — Esecuzione locale, checkpoint e report DDS

- **Base e stato.** Revisione conclusiva superata e R031 chiuso su `refactor/continuous-development` da `4b3f156148144c681d5a49133342d55c5111e87b`. Esclusi la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Intatto il blocco utente dell’ispezione.
- **Proprietà.** `execution/local.py` prepara finestra e ottimizzatore ed esegue la locale o il riuso. `execution/selection.py` aggiorna l’assembly con il record sincronizzato. `data_io/adaptive_results.py` costruisce la riga e possiede la cattura e il ripristino, compresa la copia comune di griglia, assi e sorgente. Conservate le verifiche distinte sul dato da ripristinare.
- **Dipendenze e scheduling.** Eliminato il dizionario `_adaptive_callbacks`. Raggiungibili direttamente sei operazioni su otto. Restano espliciti l’ingresso per ricostruire il modello salvato e quello per avviare i worker indipendenti. Il driver mantiene l’algoritmo di scheduling e il metodo fork. I due runner restano indipendenti. Eliminati gli accumuli del driver mai riletti e la seconda copia dei metadati cinematici.
- **Lettura e report.** Un solo attraversamento del flusso per il report, che conserva i soli campi grafici e li passa a `visualization/profiles.py`. Nessuna lettura con report disattivato. Flussi raw e gzip condividono la decodifica con l’ingresso delle mappe profili. Append e pubblicazione atomica conservano le regole precedenti.
- **Ritiro intenzionale della riparazione automatica (P2).** Lo stream pickle concatenato non registra un confine affidabile per distinguere troncamento dell’append e corruzione interna. Rimossa la riparazione automatica dello stream raw nei tre percorsi. Ogni errore di decodifica arresta la ripartenza e conserva tutti i byte, anche quando l’ultimo record è realmente incompleto. Ripartenza da stream validi, recupero dei job atomici e continuazione da checkpoint verificati restano supportati. Gzip resta in sola lettura e verifica l’integrità. I test permanenti coprono un FRAME interno alterato seguito da un record completo, troncamento finale, fine regolare e CRC gzip. Confronto dello stream e dello spool byte per byte nei due runner. Passati 91 test mirati dopo la correzione, con selezione sovrapposta alle prove iniziali. Evidenze in `/tmp/r031/p2-tests.log`.
- **Verifiche rieseguite nella revisione conclusiva.** Dalla copia ricostruita sono passati 24 test su fine stream, corruzione, troncamento, percorsi adattivi e gzip. Un ciclo indipendente con solutore effettivo e due worker ha ripreso da uno stream valido, pubblicando in ordine i job atomici già completati senza avviarne di nuovi. Coincidono righe, stato e cinque figure. Evidenze in `/tmp/r031-p2-review.c3QWqH`.
- **Evidenze riusate.** Log dei 119 test d’implementazione e dei replay per i soli percorsi conservati. Replay di avvio e ripartenza ordinari, sequenziali e indipendenti con risoluzione effettiva e due worker dove previsto. Coincidono righe, stato, piano, riuso senza forward, recupero dello spool e 15 PNG del report. La prova interrompe l’append e controlla il prefisso già pubblicato. Confermata la distinzione tra arrivo dei blocchi nell’ordinaria e pubblicazione cronologica nell’indipendente. Confronto della continuazione calibrata su nove quantità, con scala unitaria, rifiuto di STF o dato diversi e checkpoint sorgente intatto. Import, control file, stile e diff verificati. Evidenze in `/tmp/r031`.
- **Limiti e censimento.** Fixture sintetiche, griglie minime e completamento fuori ordine controllato con un ritardo. Run di laboratorio e calcolo dei dentini fuori verifica. Aggiunti tre moduli applicativi, nessun modulo originario eliminato. Restano 5 dei 35 originari, tutti dentini invariati. Trial globali, preparazione ed esportatore DDS restano fuori dal delta.

## 25. R032 — Primitive e ingressi di calibrazione

- **Base e stato.** Revisione conclusiva superata e R032 chiuso su `refactor/continuous-development`, da `c48b8cb28dae11582cae52f034ff6d5ad935a75f` (R031 integrato). Escluse la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Intatto il blocco utente dell’ispezione.
- **Primitive.** `processing/windows.py` condivide intervalli semiaperti e segmenti contigui. `inversion/objective.py` usa una sola implementazione per preparare gli spettri del misfit log-spettrale. La scansione dei pacchetti usa zero per il solo intervallo troppo corto. La wavelet calcola una volta i fit di decadimento e passa i coefficienti alle figure. Rimossi il fit scalare senza consumatori nello script della scansione e tre valutatori duplicati del decadimento.
- **Contratti.** Il fit con segno e bilanciato sui pacchetti, la scala sul diretto in acciaio con riflessioni di verifica, e le calibrazioni iterative conservano politiche distinte. La correlazione della wavelet per riflessioni resta sui pacchetti della stessa lunghezza in campioni del diretto e conserva il trattamento dei pacchetti degeneri. Schemi di esportazione HDF5 e NPZ invariati. Gli ingressi e i prodotti sono riepilogati in `docs/experiment_control.md`.
- **Ingressi.** Lo script della scansione sceglie `spawn` per il solo pool, senza impostare il contesto globale. Agg e workqueue sono impostati soltanto nell’ingresso autonomo. TkAgg si seleziona all’avvio del programma interattivo della wavelet.
- **Verifiche rieseguite in revisione.** Cinque regressioni permanenti superate dalla copia ricostruita. Coincidono 27 esiti base/candidato su bordi dei pacchetti, maschere disgiunte, FFT, scala ed errori. L’import isolato dei due script ha conservato forkserver, backend SVG e figura aperta senza generare output. Verificati applicabilità, corrispondenza degli otto percorsi e integrità dell’indice.
- **Evidenze consultate.** Log dei 53 test pertinenti con Poetry e Agg, inclusi cinque nuovi. Replay sintetico con lettore TSV, forward effettivo e due worker spawn, più estrazione dei picchi e fit di decadimento con rendering effettivo. Coincidono 29 campi numerici, inclusi campioni e asse HDF5 riletti. Tre PNG e il JSON di decadimento coincidono byte per byte. La CLI reference con forward effettivo produce lo stesso NPZ calibrato, la stessa figura e lo stesso report salvo il percorso del prodotto. Verificati help delle CLI, validazione DDS, stile nel perimetro e applicabilità della patch. Evidenze in `/tmp/r032`.
- **Limiti e fase R029–R032.** Il replay wavelet parte da arrivi sintetici, con TkAgg sostituito solo nell’import della base. Picking desktop e calibrazioni di laboratorio fuori verifica. Si conclude la fase R029–R032. R029 condivide la preparazione DDS con l’export, R030 accorpa trial e tempi di volo e R031 rende diretti stato e report, conservando i checkpoint validi. R032 accorpa le primitive e chiarisce gli ingressi. Restano i limiti preesistenti di `diagnostic_plot_only`, dei tipi temporali in `merge_asof` e delle figure dei trial omogenei. Dentini e validazione scientifica complessiva restano fuori da questa chiusura. La razionalizzazione complessiva resta aperta. Nessun modulo applicativo aggiunto o eliminato, cinque dei 35 moduli originari restano nella radice, tutti dentini invariati.

## 26. R033 — Preparazione numerica DDS importabile

- **Base e stato.** Revisione conclusiva superata e R033 chiuso su `refactor/continuous-development` da `b88c56ea21c176dfea6babbbc17072725a923b57`. Preservate ed escluse la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Intatto il blocco utente dell’ispezione.
- **Confine numerico.** `workflows/dds.py::run_dds_forward` compone il forward per trial, vincitore e ricostruzione. Riceve assembly, asse e traccia osservati, STF, finestra, parametri DDS e scelte risolte della fase. Il forward è utilizzabile senza importare il driver o accedere al suo stato worker. La ricostruzione indipendente del modello salvato resta assegnata a R034. L’export R029 usa soltanto le funzioni di preparazione. `modeling/geometry.py` possiede gli estremi del modello e le finestre previste. La politica legacy privilegia i limiti configurati e distingue i valori richiesti dal worker da quelli opzionali nel rilancio. La politica estesa contiene la velocità effettiva. I due ingressi dentini usano direttamente le primitive senza il namespace del driver.
- **Correzione distinta.** Nel banco dentini l’import relativo puntava a un modulo assente. Gli import diretti ripristinano il collegamento alla preparazione. I test arrivano al confine del calcolo del backend.
- **Avvio.** Agg e workqueue sono impostati nell’ingresso CLI prima degli import numerici e grafici. L’import lascia al chiamante il backend e l’ambiente. La risoluzione del numero dei worker ha una sede comune in `execution/local.py`. Scheduler, contesti multiprocessing, pubblicazione e checkpoint mantengono le proprie politiche.
- **Validatore sintetico.** Resta indipendente. Usa la propria finestra diretta, che in automatico dipende anche dalla STF, la normalizzazione del forward e una scala fissa nella locale. La locale DDS risolve la propria finestra, configura L-BFGS proiettato e richiede ampiezza profilata. L’ingresso numerico comune è disponibile per un successivo allineamento esplicito. V0–V6 restano fuori da R033.
- **Verifiche rieseguite in revisione.** Sei regressioni permanenti dalla copia ricostruita, 22 casi comparativi sui limiti e prove P/S con sequenza A–B–A e assembly invariati. Verificati import isolati, avvio con Agg e workqueue da un cwd esterno e corrispondenza dei 12 percorsi.
- **Evidenze consultate.** Log dei 125 test pertinenti con Poetry e Agg, inclusi i sei casi permanenti. Replay base/candidato identici per griglie P/S a gamma 0 e 1, vincitori e seed usati dalla locale. Verificati dispatch a due worker, ripresa calibrata e integrità del checkpoint sorgente. Il replay ordinario, sequenziale e indipendente conserva righe, checkpoint, piano e 15 figure dopo la sola normalizzazione di percorsi e PID. I replay delle griglie usano un sostituto del rendering dei trial omogenei. Verificati import isolati, inizializzazione Numba su workqueue dopo l’avvio CLI, validazione da un cwd esterno ed export senza forward.
- **Limiti.** Fixture sintetiche. Il calcolo numerico dei dentini e le run di laboratorio restano fuori verifica. Evidenze in `/tmp/r033`. Nessun modulo applicativo aggiunto o eliminato. Restano 5 dei 35 moduli originari.

## 27. R034 — Ricostruzione del modello salvato e riga globale

- **Base e stato.** R034 chiuso con nove percorsi su `refactor/continuous-development`, da `30cbff2aadda4cbbd77d0ff6f84fe934594dbdcc`. Preservate ed escluse la personalizzazione DDS di `output` e la rimozione locale di `analyze_pkl.py`. Intatto il blocco utente dell’ispezione.
- **Proprietà.** `workflows/continuation.py::rebuild_saved_model` ricostruisce griglia e profili con il forward R033 e verifica la sorgente. Continuazione e runner ripristinano poi lo stato esatto quando previsto e verificano gli ingressi come in precedenza. Spessori e densità comuni sono in `modeling/geometry.py`. Rimossa la callback di ricostruzione. Il collegamento esplicito per il dispatch dei worker resta.
- **Risultati.** `data_io/adaptive_results.py::build_global_result_row` costruisce la riga a partire dal vincitore, copia profili e metadati e riusa la cattura dello stato. I campi comuni e i profili sono riusati anche dalla riga locale. Il driver conserva selezione delle fasi, verifica adattiva, scheduler, pubblicazione globale prima della locale e ordine dei record.
- **Evidenze precedenti consultate.** 133 test con Poetry e Agg. I nuovi casi P/S isolati costruiscono e salvano il risultato, ricostruiscono il seed, verificano scala, traccia, obiettivo, finestra, griglia e profili e rifiutano sorgente o dato incompatibili. Quattro continuazioni brevi P/S, ordinarie e calibrate, con nove campi numerici identici per caso e checkpoint sorgente intatto. Il replay ordinario, sequenziale e indipendente conserva righe, checkpoint, piani e 15 figure dopo la sola normalizzazione di percorsi e PID. Verificati ordine di pubblicazione, import, CLI, validazione del control file, stile e patch. Evidenze in `/tmp/r034`.
- **Correzione del ramo elastico.** `elastic_coarse` è inizializzato prima di comporre la riga quando è presente il risultato elastico. I quattro nuovi casi permanenti verificano campi e copie con risultato elastico, ramo senza risultato elastico, metadati dei dentini senza backend numerico e lettura della riga pubblicata all’ingresso della fase locale. Tutti e quattro sono passati nella revisione conclusiva, dalla copia ricostruita con la patch approvata. Il confronto con la base ha confermato chiavi, tipi e valori delle righe con risultato elastico, senza risultato elastico e con metadati dei dentini. Patch, manifest e log della correzione in `/tmp/r034-elastic.Dp9xze`.
- **Limiti.** Fixture sintetiche e calcoli dei dentini fuori perimetro. La ripresa ordinaria è provata anche con densità attiva. Il batch manuale `local_restart` con `material_search` si arresta sulla base e sul candidato perché il solver riceve l’ottimizzatore disattivato. I confronti del batch manuale usano la modalità joint con profilo di densità fissato. Restano separati i tre residui già censiti. Nessun modulo applicativo aggiunto o eliminato. Restano 5 dei 35 moduli originari.
- **Criterio di arresto verificato.** Nei processi isolati il forward DDS e la ricostruzione del modello salvato funzionano senza importare il driver o inizializzare lo stato worker. Traccia, obiettivo, seed e risultati sono equivalenti nelle prove indicate. La fase di ristrutturazione concordata termina con R034. V0–V6 restano da avviare.

## 28. R035 — Modalità scientifiche DDS e parametri attivi

- **Base e stato.** R035 chiuso su `refactor/continuous-development`, da `08f3ef9c663b3ceb75a53e20521dd630346ed0a0`. Esclusi la personalizzazione di `output` e la rimozione locale di `analyze_pkl.py`. Preservati `USER CONFIGURATION` e backend dentini. Nessun modulo applicativo eliminato o aggiunto. Restano 5 dei 35 moduli originari.
- **Ricerca globale.** Una primaria esplicita fra KV a densità fisica prescritta, elastica e KV a densità variabile. Il motore dei candidati materiali e il forward DDS sono condivisi. Il confronto elastico facoltativo ha un risultato distinto e lascia invariati assi e seed KV. Il profilo in uso conserva la primaria KV a densità variabile. La ricerca storica normalizzata prepara solo le fasi di geometria o densità comune richieste. Una densità fisica prescritta usa l’operatore fisico con asse di densità singleton.
- **Locale.** Parametri attivi espliciti e indipendenti dalle coordinate numeriche e dalla famiglia del seed. Densità del seed fissata nel KV a densità fissa. L’inversione di densità conserva la maschera dei nodi puri. Nel caso elastico l’ingresso verifica damping zero e la proiezione blocca la componente in ogni trial. Invariate formule, trasformazioni e convenzioni del gate.
- **Collegamento e riprese.** L’ingresso ordinario passa la policy anche per `velocity_damping` a densità fissata. Il batch manuale `material_search` ripristina e verifica policy, limiti e scala, e apre un nuovo batch sul modello accettato. Il runtime R035 e il contratto globale e locale accompagnano le riprese. I checkpoint privi dei dati necessari vanno rigenerati. La ripresa di job adattivi pendenti conserva il proprio percorso.
- **Risultati.** `global_objective_list` contiene (J_\gamma). Eliminati il duplicato L2 nominale, i placeholder locali e il grafico storico misfit–velocità senza chiamanti interni. Conservati termine L2 quadratico relativo, gradiente della metà dell’obiettivo e metriche del gate. `l2norm_plot` resta la chiave storica di output per il seed omogeneo.
- **Verifiche ed equivalenza.** Quattro casi permanenti con forward effettivo verificano le tre modalità, entrambe le coordinate, un passo accettato, ordine e punteggi dei candidati, maschere, damping zero, scala ordinaria e calibrata, ricostruzione, ripresa ordinaria e batch manuale. I confronti piccoli con la base danno 13 campi identici per la globale elastica e 22 per ciascuno dei due casi KV, inclusa la locale in coordinate costitutive. L’equivalenza a densità fissa usa la griglia fisica singleton anche sulla base.
- **Esiti di esecuzione.** 131 test pertinenti passati dalla copia ricostruita. La suite estesa ha dato 230 passaggi e tre errori già riprodotti sulla base, nei test JSON del data handler e nei metadati TSV. Validazione del control file, import senza driver, stile sulle righe modificate e controllo del diff passati.
- **Limiti e consegna.** Fixture sintetiche. R035 non modifica l’operatore normalizzato per farlo coincidere con quello fisico. R036, R037 e V0–V6 restano da avviare. Patch, manifest e log in `/tmp/r035.7vRq29`.
- **Correzioni dopo la revisione.** La ripresa ordinaria confronta gamma, taper e definizione effettiva della finestra locale salvati con la riga globale prima di scrivere risultati o avviare il solver. Le fasi opzionali condividono la risoluzione degli assi, delle PPW e della tolleranza di parità dello spessore con il contratto globale. La cinematica congiunta registra gli assi effettivi, anche se ereditati. I fallback inutilizzati restano estranei al confronto.
- **Regressioni della correzione.** Ripresa ordinaria con append a contratto identico e rifiuti prima del solver per gamma 0 → 0.75, taper, durata, definizione e contratto assente o incompleto, con stream identico. Quattro casi verificano assi congiunti risolti, precedenza degli assi espliciti, fallback ignorati quando inattivi e PPW ereditate. 104 test mirati dalla copia ricostruita. Le evidenze numeriche precedenti restano di riferimento. Patch completa, manifest e log della correzione in `/tmp/r035-contracts.GvTPxh`.
- **Chiusura.** Verificate le tre modalità globali con densità fisica. La locale dichiara separatamente velocità e damping con densità fissata, velocità, damping e densità, oppure velocità e densità con damping zero. La policy raggiunge l’ingresso ordinario anche per `velocity_damping` a densità fissata. `local_restart` con `material_search` verifica la policy salvata e riparte dal modello accettato con nuova memoria L-BFGS. La revisione conclusiva ha verificato il contratto dell’obiettivo locale prima dell’append e il contratto globale degli ingressi effettivamente risolti. Dalla copia ricostruita sono passati 73 test mirati. I log dei 104 test della correzione, dei 131 test precedenti e delle equivalenze con R034 sono stati consultati senza sommare le selezioni sovrapposte. Le verifiche numeriche usano fixture sintetiche. I due errori JSON del data handler e l’errore dei metadati TSV della suite estesa sono già riprodotti sulla base. R036, R037 e V0–V6 restano da avviare.

## 29. R036 — Figure DDS e rigenerazione

- **Base e stato.** Candidato da revisionare su `refactor/continuous-development`, da `be8b3be468dd020a602164f0fe5ddee28b34d721`, chiusura di R035. Preservati l’output locale, la rimozione preesistente di `analyze_pkl.py`, `USER CONFIGURATION` e i backend dentini. Nessun modulo applicativo aggiunto o eliminato. Restano 5 dei 35 moduli originari.
- **Mappe.** Renderer a celle sui campioni effettivi per KV a densità fissata, elastico e sezioni KV a densità variabile. Livelli discreti configurabili, saturazione esplicita, mancanze e fallimenti distinguibili, minimo campionato e vincitore 3D marcati. Rimosso il renderer omogeneo interno al driver. Restano separati i prodotti costitutivi esistenti.
- **Tracce e profili.** Renderer condivisi per figure globali/locali, con ampiezze e finestre salvate, spettri con preprocessing diagnostico invariato e sola normalizzazione al picco per il grafico. Profili basati sulla griglia e sulle regioni salvate, con unità convertite e nomi dei blocchi dalla geometria. Legende condivise per P/S abbinati esplicitamente. Ritirate la vecchia ombreggiatura alternata e la duplicazione delle figure DDS nel percorso orchestrato.
- **Rigenerazione e controlli.** La CLI esistente accetta i pickle DDS e seleziona i prodotti senza driver, forward o solver. Dati indisponibili sono segnalati. Preferenze grafiche in `output`, indipendenti dai contratti R035. Le figure per candidato sono separate dalle mappe e la richiesta incondizionata del trial omogeneo è rimossa. Metriche scientifiche preservate.
- **Verifiche.** 145 test pertinenti passati dalla copia ricostruita. Controllati numericamente celle, stelle, scala, unità, ampiezze, finestre, P/S, assenza di mutazioni e rigenerazione con sentinelle. Confrontati punteggi, scala e traccia con grafica accesa/spenta. Rendering effettivo da piccoli risultati P/S delle tre modalità e ispezione visiva dei pannelli. Riferimenti esaminati nella sottocartella `figure_inversioni/figure_inversioni`. Patch, manifest, immagini e log in `/tmp/r036.lX4POz`.
- **Correzioni dopo la prima revisione.** Abbinamento P/S sul tempo UW
  sincronizzato in secondi, distinto da quello meccanico e verificabile
  solo se il tempo effettivo è salvato. Le mappe raggruppano le sole
  celle grafiche coincidenti, contano valutazioni e coordinate, marcano
  le discordie e mostrano il minimo valido. La CLI segnala una convergenza
  indisponibile e prosegue con i prodotti disponibili. La preferenza per
  le mappe ha la stessa precedenza e lo stesso fallback in ogni fase.
- **Consegna per revisione conclusiva.** I 67 test mirati dalla copia
  ricostruita includono il forward della fase omogenea con assi ripetuti, la CLI e le
  chiamate grafiche parziali. Le evidenze numeriche e visive precedenti per
  i percorsi invariati restano valide. Patch completa, manifest e log in
  `/tmp/r036-corrected.R9ktzr`.
- **Limiti.** Fixture sintetiche, nessuna campagna di laboratorio. Il ridisegno segnala i prodotti privi dello stato scientifico salvato. R037 e V0–V6 restano da avviare.
- **Chiusura.** R036 integrato su `refactor/continuous-development`.
  Le mappe campionate, i confronti di forme d’onda e spettri e i profili
  DDS usano renderer condivisi. La CLI rigenera i prodotti dai risultati
  salvati senza driver, forward o solver. La revisione conclusiva ha
  verificato la risoluzione dei quattro rilievi. L’abbinamento P/S usa il
  tempo effettivo UW in secondi, distinto dal campione meccanico, e
  rifiuta tempi mancanti o non finiti. Le coordinate duplicate sono
  raggruppate solo nel renderer, con conteggi distinti e un rombo che
  segnala gli esiti discordanti. Il minimo valido rappresentato lascia
  invariati candidati, punteggi e selezione. La CLI segnala i prodotti
  indisponibili e genera quelli disponibili. La primaria e le fasi
  opzionali condividono la risoluzione del controllo delle mappe,
  indipendente dalle figure per candidato.
- **Evidenze di chiusura.** La revisione conclusiva ha rieseguito 42
  test dalla copia ricostruita e prove CLI mirate su tempi UW non finiti
  (codice 2) e convergenza vuota (avviso, nessuna figura, codice 0).
  Consultati separatamente i log dei 67 e 145 test precedenti, il
  confronto numerico con grafica accesa e spenta e la revisione visiva
  delle tre modalità. Le selezioni sovrapposte non sono sommate.
  Verifiche su fixture sintetiche. Nessuna campagna di laboratorio.
  R037 e V0–V6 restano da avviare.

## 30. R037 — Preselezione adattiva e continuazione DDS

- **Base e stato.** Candidato da revisionare su
  `refactor/continuous-development`, da
  `788cdaa1b62b9d77d138b19f99bd4df4dcfc61d1`, chiusura di R036.
  Preservati indice, output locale, rimozione preesistente di
  `analyze_pkl.py`, `USER CONFIGURATION` e backend dentini.
- **Continuità in memoria.** Rimossi i due blocchi sul sequenziale.
  Il runner riceve la selezione sparsa e la matrice già preprocessata
  con STF, assi e associazioni originali, senza altre letture
  sperimentali, filtri o scansioni per il digest di provenienza.
  L’indipendente conserva il proprio percorso.
- **Decisioni e immagini.** Il piano precede la ricerca globale.
  Riepilogo con SNR, soglie, riferimenti, decisioni e finestre. Nel
  risultato globale il piano iniziale resta distinto dalle decisioni
  e dalle finestre del gate sequenziale. I confronti iniziali, quelli
  consecutivi e quelli del runner conservano controlli grafici propri.
  Rimossa la produzione incondizionata delle figure in attesa di conferma.
- **NPZ e ripresa.** L’ingresso sequenziale verifica schema 2, SHA-256
  del payload, provenienza, corrispondenza fra posizione compatta e
  indice UW, geometrie per record, sorgente, assi, finestre e contratti
  scientifici. La ripresa conserva piano, prefisso e riferimento.
  Gli stream corrotti e i checkpoint pendenti incompleti vengono
  rifiutati. L’archivio sorgente rimane intatto.
- **Prove e limiti.** 150 test pertinenti dalla copia ricostruita.
  Forward globale e locale effettivi in fixture
  ordinarie e calibrate, con equivalenza fra ingresso in memoria e
  NPZ, geometria variabile e ripresa da prefisso. Verificate sentinelle
  sui lettori, una sola scansione per la provenienza, corruzione
  dell’archivio e dello stream, compatibilità scientifica e indipendenza
  delle immagini. La provenienza copre i campioni dei record abbinati
  considerati, inclusi gli scarti del gate, e i metadati delle associazioni
  senza match. I campioni senza match sono fuori dal digest. Il
  caricamento verifica il solo artefatto disponibile.
  Gli export schema 1 richiedono rigenerazione. Nessuna campagna di
  laboratorio. Nessun modulo originario eliminato; ne restano 5 dei 35
  in `lab_uw`. Patch, manifest e log in `/tmp/r037.4Ny6Fo`.
  V0–V6 restano da avviare.
- **Correzioni dopo la revisione.** Impronta scientifica canonica
  compatibile con R036 e indipendente dalle annotazioni diagnostiche.
  Il test di ripresa indipendente usa un’identità minima prodotta da
  R036, con un’osservazione meccanica facoltativa mancante. Il piano
  completo alimenta la vista delle decisioni selezionate. L’NPZ conserva
  ciascuna maschera come array una sola volta. Export e caricamento
  condividono i controlli dei campioni consumati nelle finestre del piano.
  Un NaN esterno alle finestre rimane nel payload e nei checkpoint. La
  ripresa confronta anche la posizione dei NaN. Verificati il rifiuto di
  campioni non finiti necessari e la distinzione fra checksum NPZ e
  digest di provenienza, con prove sui record scartati e senza match.
  55 test mirati dalla copia ricostruita. Evidenze precedenti riusate
  per i percorsi invariati. Patch e manifest
  aggiornati in `/tmp/r037-corrected.7ykBcq`.
- **Chiusura.** R037 integrato su `refactor/continuous-development`.
  La preselezione passa al sequenziale in memoria senza riletture
  sperimentali, secondo filtro o nuova scansione per il digest di
  provenienza. L’ingresso NPZ conserva indici, associazioni e finestre.
  Il piano iniziale resta distinto dal gate sequenziale, con riferimento
  aggiornato. Le immagini della preselezione, del confronto fra
  acquisizioni consecutive e del gate hanno controlli indipendenti.
  L’impronta scientifica conserva la compatibilità con i checkpoint
  indipendenti R036 equivalenti. Export e caricamento condividono la
  validazione dei campioni necessari e preservano quelli fuori finestra.
  La provenienza copre i campioni abbinati considerati, compresi gli
  scarti del gate, e i soli metadati delle associazioni senza match.
  Il checksum NPZ verifica separatamente l’artefatto disponibile.
- **Evidenze di chiusura.** La revisione conclusiva ha rieseguito 55
  test mirati, riprodotto la fixture con il codice della base R036
  e verificato il rifiuto di un campione non finito richiesto dalla
  sola finestra locale, in memoria e da NPZ, con diagnostica spettrale
  attiva e disattiva. Consultati separatamente i log dei 150 test
  iniziali e dei 55 della correzione, senza sommare le selezioni
  sovrapposte. Le prove usano fixture sintetiche. Gli export schema 1
  richiedono una nuova preparazione e l’ingresso NPZ è riservato al
  sequenziale. R035–R037 completano le funzionalità preliminari richieste.
  V0–V6 restano da avviare.

### Esempio DDS — confronti della preselezione

Le figure iniziali mostrano le sole onde selezionate con un confronto
effettivo. Il CSV conserva tutte le decisioni. Il control file dell'esempio
produce il report consecutivo senza le relative figure. L'export usa una
cartella con il nome del dataset e riusa la preselezione compatibile dopo
aver verificato checksum, provenienza e contratto scientifico. Gli export
con il vecchio suffisso possono essere riusati nella nuova cartella.
Verifica circoscritta alle regressioni DDS e alla validazione del control
file. Nessuna campagna di laboratorio eseguita.

Il control file locale punta esplicitamente all'NPZ dell'esempio.
Verificati la validazione CLI e il caricamento applicativo delle 29 onde
salvate. Il driver annuncia archivio e conteggio prima di avviare o
riprendere il sequenziale. Nessuna inversione reale rilanciata.

### Esempio DDS S — run-in 002

La B-scan originale `002_runin_S.bscan.tsv` e il segmento meccanico
con i due trigger reali sostituiscono il precedente estratto nell’esempio
incluso. La CLI standard ha associato 9.179 onde, salvato 527 onde
preselezionate e generato le figure di ispezione e preselezione.
Verificati il caricamento dell’NPZ, i dati nel wheel e 85 test mirati.
La verifica reale si ferma prima dell’inversione.

Verifica dei commit tematici. Passati 28 test mirati sui grafici e 47
su preselezione e continuazione. La preselezione preserva gli archivi
di geometrie diverse e rifiuta un archivio incompatibile sul percorso
standard. Nella suite completa passano 300 test. I due errori relativi
alle API JSON e quello sui metadati TSV multicanale sono riprodotti
anche su 3da5ef5.

Nel run-in la finestra dell’ispezione è stata anticipata da 21,12 a
20,60 µs, con termine a 24,96 µs. La CLI DDS ha rigenerato le figure
di ispezione sulle 9.179 onde sincronizzate dell’intervallo salvato.

Scan DDS della scala sul run-in. Cinque record (10938, 12438, 15438,
18281, 20116), finestra 20,60–24,96 µs, sola griglia di impedenza
velocità–damping–densità e STF HDF5 a scala nominale unitaria.
La griglia iniziale non dà un intervallo comune di vincitori interni.
Con la griglia estesa del control file `dds_runin_gain_scan.json`,
l’intervallo comune è circa 1,601–2,151. Il minimo del L2 medio vincolato
è circa 1,602, in prossimità del limite inferiore dell’intervallo.
Il criterio di interiorità non identifica una scala univoca.
Verificati 77 test di configurazione e scansione di guadagno.

Lo scan multirecord esporta anche la graduatoria dei guadagni comuni
e i materiali vincitori in una cartella `common_gain_*`, anche quando
riusa gli archivi per record. Verificate le 210 righe della graduatoria
del run-in e la generazione della figura. Passati 33 test mirati.

Riesecuzione con `z_pzt2grove = 1,615 cm` su entrambi i blocchi
laterali. Ispezione rigenerata su 9.179 onde e 513 preselezionate,
con finestra automatica della preselezione 20,92–24,96 µs.
Gli scan delle cinque onde nella finestra 20,60–24,96 µs producono
`common_gain_dce362cd56a1` (griglia iniziale) e
`common_gain_a26b18dfad81` (griglia estesa). Sulla griglia estesa
il minimo campionato del L2 medio è 0,55946 a guadagno 2,10423
con 3 vincitori interni. Il migliore guadagno campionato con
5 vincitori interni è 3,57433 e dà L2 medio 0,60027. La griglia
iniziale non ha guadagni con 5 vincitori interni.

Scan con `global_spectral_gamma = 1` e Hellinger quadratica sulle
stesse cinque onde e sulla griglia estesa aggiornata. Il minimo medio
campionato è 0,63745 a guadagno 2,10423 (3 vincitori interni).
Il migliore con 5 vincitori interni è 3,57433, con media 0,70202.
Control file `dds_runin_gain_scan_spectral.json`.

La diagnostica multirecord dello scan confronta anche i vincitori
per singola onda di L2, Hellinger quadratica e somma. Riusa i sintetici
unitari dell’NPZ e i plotter DDS. Per il vincitore Hellinger, la scala
del grafico temporale è scelta per uguagliare gli RMS nella finestra.


## 31. R038 — Spessori dei dentini laterali nel forward FD

Il materiale DDS usa `side1_params.h_grooves` e
`side2_params.h_grooves` nelle rispettive rampe. La nuova regressione
controlla i nove strati del dominio con laterali di 0,5 e 0,8 mm e
lunghezza totale conservata. Il costruttore consente ancora lo
spessore comune per chiamanti con geometria simmetrica.

## 32. R039 — Provider, forward e ricerca multimodale P2

Candidato su `cf32cde`. Spostati scattering e propagazione bulk in
`modeling/interfaces/scattering.py`. I provider campionato e continuo
condividono la composizione della risposta in `provider.py`.
`forward.py` ricostruisce la traccia e pubblica lo stato del modeler.
`inversion/teeth_search.py` condivide finestra, setup del candidato e
pubblicazione dei risultati tra le due ricerche. Conservati i percorsi
P2, le matrici originali e i coefficienti del continuo nella loro sede.

Rimossi cinque moduli originari di radice dopo la migrazione dei
chiamanti. Ne restano zero dei 35 censiti. Verificati la regressione
sugli spessori, i due control file dello scan di scala, le figure e
l’equivalenza numerica nei replay P e SV con il banco originale e
il continuo ridotto. Eseguito un controllo di risposta P e SV anche
sul continuo full. Le prove P2 coprono casi selezionati e non la
campagna di validazione.

Verifica finale sul candidato: 301 test superati, con i tre errori
preesistenti JSON/TSV. Coincidono esattamente 40 prodotti di risposta,
traccia e metadati, e 20 prodotti di ricerca globale P/SV con tracce
di riferimento a scala positiva. I due scan di scala riusano gli
archivi e rigenerano ciascuno graduatoria, tabella dei 15 fit e 31 PNG.

Le densità dei blocchi DDS sono ora nei metadati, con
`density_g_cm3`. I control file dell’esempio e degli scan prendono
7,85 g/cm³ per i laterali d’acciaio e 4,50 per il centrale di titanio.
Aggiornato anche il catalogo di laboratorio. Rimosse le chiavi di
override dai control file e la sovrascrittura tramite l’opzione P2
delle velocità. Il forward a densità attiva richiede il campo nei
metadati dei blocchi. Rimossi il valore storico di ripiego e la
duplicazione dei valori nell’assembly. Su un record reale il profilo
nodale e il sintetico coincidono dopo la migrazione.

Prova globale sul run-in con banco P2 originale, 36 candidati elastici
per ciascuno dei record 10938, 15438 e 20116. Finestra 20,60–24,96 µs,
L2 relativa e guadagno positivo profilato per candidato. I minimi
sono 0,93065, 0,99422 e 0,93232, tutti a densità 3,0 g/cm³, bordo
della sottogriglia. Configurazioni, matrici estratte e prodotti standard
in `example_output/dds_s/runin/p2_bank_global/`.

Sul primo record S del run-in (10938), ricerca globale con il modello
continuo dei dentini e 36 candidati. A 1.350 m/s e 1,8 g/cm³, lo
smorzamento del gouge di 0,023 m²/s riduce la L2 relativa da 0,81632
a 0,31295, minimo della griglia. Il miglior candidato elastico dà
0,80874. Il minimo viscoelastico cade al limite inferiore di densità
e richiede un guadagno profilato di 6,43, quindi la prova lascia
aperte densità e calibrazione. Controllo e figure DDS in
`example_output/dds_s/runin/continuous_teeth_first_wave/`.


La diffrazione dei dentini può ridurre l’ampiezza che raggiunge il
ricevitore ad angolo zero. Nei benchmark distinguere questa perdita
apparente, dovuta alla redistribuzione tra direzioni e riflessioni, dalla
dissipazione del gouge. Il caso a smorzamento zero dà il riferimento
elastico. Per il confronto con la rampa usare la stessa geometria
macroscopica, sorgente, ricevitore e velocità dei blocchi. Il modello
continuo mantiene le velocità dei metalli previste dalle matrici e
introduce lo smorzamento nei tratti di gouge tra le interfacce.

Verifica del checkout consolidato: 307 test passati. Restano i due
fallimenti preesistenti sulle API JSON rimosse e il test dei metadati
TSV multicanale. Il catalogo originale dei blocchi è un file locale
esterno al repository.

## 33. Ritiro degli script storici di analisi e calibrazione

Base verificata `4fe6d9e4064d5a34617b72a49652111dcd17f107` su
`validation/dds-numerical`. Preservati il riordino locale del piano
di validazione, la configurazione dell'ispezione, l'indice e i tre stash.

- Ritirati `analyze_pkl.py` e
  `source_receiver_simulation_parameters_patched_v3.py` dopo la verifica
  degli usi eseguibili. Restano 0 dei 35 moduli originari censiti nella
  radice di `lab_uw`. Profili e riepiloghi DDS usano le figure correnti.
  `mappe_profili_fwi.py` produce le mappe di evoluzione dai risultati
  correnti. Il filmato dei profili da dizionari pickle storici è ritirato
  con lo script. Le animazioni del campo del Plotter restano disponibili.
- La scansione ritirata usava una STF perturbata, scala firmata e
  pesi per pacchetto propri del vecchio programma. I suoi helper non
  hanno chiamanti nei workflow mantenuti. Restano estrazione wavelet,
  replay del riferimento e scala sul diretto, esportazione calibrata
  NPZ, inversioni locali STF e sorgente/ricevitore e collegamento
  numerico PZT al blocco noto. Calibrazione fisica e trasferimento DDS
  rimangono aperti.
- Rimosso `tests/test_data_io.py`, interamente dedicato alle API JSON
  ritirate. Conservati i test delle primitive condivise, della wavelet
  e del riferimento. Il test multicanale TSV verifica ora
  `empty_line_number`, `is_complete`, conteggi, asse e campioni.
- Con Poetry e Agg sono passati 172 test mirati su lettura TSV,
  calibrazione e riferimento, PZT, figure e risultati DDS e
  configurazione. Verificato `--help` per mappe profili, mappe dei
  materiali e caso PZT. `git diff --check` superato. Nessuna prova
  sui pickle storici o sulle misure di laboratorio. Nessuna modifica
  a forward, aggiunto, inversione, nucleo PZT, HDF5 o convertitore.

**Chiusura software.** La revisione ha rieseguito 8 test delle
primitive di calibrazione e della lettura TSV, tutti passati.
I 172 test della consegna sono evidenze consultate separatamente.
Verificati il perimetro del ritiro, l'assenza di chiamanti attivi e
la conservazione dei workflow mantenuti. Nessuna campagna rilanciata.

## 34. Ingresso wavelet e denominazione del gain scan DDS

Base `2d7f948d12b8cc552a7281fcfd4bec605b0c1f30` su
`validation/dds-numerical`. Preservati il riordino locale del piano
di validazione, la configurazione dell'ispezione, indice e stash.

L'ingresso `identify_effective_source_wavelet.py` conserva la
configurazione utente, TkAgg all'avvio e il picking interattivo.
La preparazione, la selezione numerica e i prodotti passano a
`lab_uw.workflows.wavelet`. Il replay storico importa da lì il
raffinamento dei pick. Il filtro opera sull'intero B-scan prima
della media e del ritaglio semiaperto. Writer e formato HDF5
restano invariati. Rinominato `lab_uw/workflows/calibration.py`
in `source_gain_scan.py` senza modifiche al contenuto. Migrati
driver DDS, test e riferimenti. Nessun altro modulo originario
eliminato. Restano 0 dei 35 moduli censiti nella radice di
`lab_uw`.

Verifiche con Poetry e Agg: 38 test mirati passati, compreso
l'import senza avvio della grafica, effetti sull'ambiente o
produzione di file. Sul TSV S da 100 ns, base e candidato
coincidono esattamente per asse, traccia media e 288 campioni
HDF5 riletti. JSON e quattro PNG coincidono byte per byte.
Per questo replay di equivalenza sono stati fissati i pick e
i coefficienti di decadimento già registrati. Il picking
desktop resta fuori dalla prova. Sugli array salvati dai test
gain scan, punteggi, minimi e vincitori a gamma 0 e 1
coincidono esattamente, senza rilanciare una campagna. Nessun
nuovo fit sperimentale, nessuna analisi post-inversione.

**Chiusura software.** La revisione ha rieseguito 9 test, tutti
passati, e ha consultato separatamente i 38 test della consegna.
Confermata l'equivalenza di assi, campioni HDF5, report e figure
per la wavelet, e di punteggi e minimi per il gain scan.
Il collegamento al picking è verificato staticamente.
L'interazione desktop non è stata provata.

## 35. Analisi dei risultati DDS salvati

Candidato su `validation/dds-numerical`, base
`a61fa5e81e958cf3a24d49e3c8c0fbd8049fd592`. I cinque ingressi storici
sono sostituiti dai sottocomandi `export`, `waveforms`, `profiles`,
`pca` e `mechanics` di `python -m lab_uw.analysis`. Il lettore condiviso
usa `data_io.adaptive_results`. La copia compatta resta un prodotto di
analisi privo dello stato di ripresa. Le mappe usano gli array salvati.
`--reconstruct-observed` richiede la preparazione delle osservazioni
originali per le run senza tracce salvate o per le mappe dense.
Conservati profili e differenze, classificazione di stima e riuso con
indisponibilità esplicita, PCA standardizzata, selezione dei cicli,
operatori integrali e diagnostica ODE. Le figure prodotte sono PNG.

Con Poetry, 16 test mirati passati. Verificati ingresso e help dei cinque
comandi e import isolato senza I/O applicativo, driver o grafica. Su 130
record sintetici, equivalenza esatta di campioni, array e 21 PNG a parità
di impostazioni. Confrontati anche 14 array PCA e la varianza spiegata,
21 array della meccanica, oltre ai campi preesistenti della copia compatta.
Il confronto ODE finale usa una rigidezza esplicita. Le misure di
laboratorio e le inversioni complete sono fuori dalla verifica.
Restano 0 dei 35 moduli originari censiti nella radice di `lab_uw`.

**Correzione dopo la revisione.** Il pannello dello stress usa un solo
valore per timestamp meccanico, l'ultimo salvato a parità di tempo,
e conserva gli array originali nella cache. La PCA mantiene ogni
acquisizione UW e usa il passo mediano della sequenza originale per
selezionare i cicli. La meccanica verifica tempi strettamente crescenti
prima delle derivate. Passati 10 test mirati, inclusi quattro casi
nuovi. Sulla fixture sintetica di revisione con 130 record e un tempo
ripetuto coincidono con la base 14 array PCA, la varianza spiegata,
i marcatori dei cicli compresi negli array e i pixel dei tre PNG.
Riutilizzate le evidenze precedenti per gli altri percorsi.

**Chiusura software.** La revisione conclusiva ha rieseguito quattro
regressioni sui timestamp, tutte passate. Ha consultato separatamente i
dieci test della correzione, il confronto PCA con la base e le evidenze
precedenti di equivalenza numerica e grafica dei percorsi invariati.
Le fixture sintetiche documentano l'equivalenza software. Le misure di
laboratorio e le inversioni complete restano fuori dalla verifica.

## 36. Controlli di sviluppo riproducibili

Base `21eaa5e819bfe411c316de615f2016419205baa2`. Un ingresso Poetry
esegue lint, import, formato Ruff a 88 colonne, C901 e misure AST delle
soglie 80/400/3. Le righe fisiche di funzione comprendono decoratori,
firma e docstring. L’annidamento conta le istruzioni di controllo e
tratta `elif` allo stesso livello del relativo `if`. La baseline
registra misure eccedenti per simbolo e impronte delle singole differenze
di lint o formato, con molteplicità. Sono ammessi solo i rilievi già
misurati sulla base. La CI verifica anche che la baseline non cresca.
Il controllo non aggiorna la baseline. Rimossi `setup.cfg` e
`tools/check_changed_style.py`. Test ordinari e build Sphinx completa
con `-E -a -W` usano lo stesso ingresso. Le campagne restano esplicite.

**Priorità successive.** Il driver DDS misura 3.022 righe e
`process_uw_file` ha complessità 36. Prima ridurre la composizione
residua del driver e del restart usando i confini già esistenti.
`execution/sequential.py` e `execution/independent.py` iniziano da
`build_checkpoint_row` ma compongono separatamente metadati adattivi
comuni, fra cui origine del modello e diagnostica di arresto. Verificare
l'equivalenza di questi campi prima di condividere la costruzione,
preservando le diverse transizioni dei runner. La priorità numerica
successiva è circoscrivere le responsabilità reali di
`run_medium_properties_inversion` (1.223 righe, C901 93), con equivalenze
di obiettivo, gradiente, arresto e ripresa prima di estrarre logica.
Nessuna suddivisione basata sulla sola lunghezza.

**Verifiche.** Nella copia pulita del candidato, 453 test ordinari passati
e build HTML completa con `-E -a -W`. Dieci casi del gate verificano un
ingresso conforme, violazioni nuove e crescita oltre la baseline.
Verificato che la wheel installata fuori dal checkout esegue lo stesso
dispatch via console e `python -m`, con gli stessi help, errori e codici
di uscita. Il controllo qualità segnala sei differenze di formato nella
personalizzazione locale di `visual_ispection_standard.py`, preservata
senza aggiungere deroghe. CI remota e campagne scientifiche fuori prova.

**Correzione del gate dopo revisione.** Il formato usa file, simbolo
qualificato e contenuto del diff, senza numeri di riga nell'impronta.
I001 usa l'intero blocco segnalato. Il gate individua il checkout dal
proprio percorso e invoca Ruff 0.15.12 dall'ambiente Poetry con il
`pyproject.toml` assoluto. Rigenerata la baseline dalla stessa base,
con verifica che le nuove chiavi non aumentino le tolleranze originarie.
Passati 13 test del gate, inclusi i casi di difetto spostato, import
sostituito, configurazione estranea e soli spostamenti di riga.
Qualità superata nella copia pulita, anche da fuori checkout. Le sei
differenze locali di formato restano segnalate. Riutilizzate le evidenze
precedenti per i percorsi numerici invariati.

**Chiusura software.** La revisione conclusiva ha rieseguito 13 test
del gate, tutti passati. Ha consultato separatamente le evidenze
precedenti dei 453 test ordinari, della build Sphinx e della wheel.
La baseline è stata rimisurata dalla base e le nuove impronte
conservano le tolleranze già approvate. CI remota non eseguita.

## 37. Metadati comuni dei checkpoint adattivi

Base `5bf00768c290fba26aebc6a26f8e4e5c99ada51d`. Il modulo
`data_io.adaptive_checkpoint` possiede la serializzazione comune degli
identificatori del riferimento, del cambio di griglia, della decisione
e dell'arresto. I runner conservano la provenienza dei valori, la
gestione del riferimento e il contratto di ripresa. La copia della
decisione resta propria del runner indipendente, che condivide anche
la costruzione del proprio contesto fra stima e riuso. Nessun nuovo
default per chiavi assenti o valori nulli. Saldo applicativo +37 righe.

Prima e dopo, sul caso sintetico DDS già disponibile, confrontati
sequenziale e indipendente con riferimento invertito, riuso, aggiornamento,
arresto per budget e ripresa del checkpoint pendente. Identici chiavi,
ordine, valori e byte degli array, escluso soltanto il campo volatile
`adaptive_independent.worker_pid`. Passati 50 test pertinenti e il
controllo qualità nella copia pulita, con baseline invariata. Rimangono
separati i sei rilievi della configurazione locale di ispezione.

**Chiusura software.** La revisione ha rieseguito le riprese dei
checkpoint pendenti dei due runner. Le riprese complete confrontate
mantenevano la stessa griglia. Prove dirette distinte hanno verificato
il cambio di valori e del numero di nodi della griglia. I 50 test
della consegna sono evidenze consultate separatamente. La costruzione
dei metadati comuni dei checkpoint è centralizzata in
`data_io.adaptive_checkpoint`. Saldo applicativo +37 righe.

## 38. Preparazione per file e ripresa ordinaria DDS

Base `a199baa08931b8c6edfb0678e5e4a3aff24c08b3`. `workflows.dds`
risolve gli ingressi della preselezione e abbina le forme d'onda in
memoria. `execution.local` possiede l'interlacciamento delle corsie
e il collegamento al runner adattivo. `workflows.ordinary_resume`
valida il contratto prima della selezione, individua i checkpoint
delle corsie e aggiunge solo i record mancanti. Usa la ricostruzione
esistente in `workflows.continuation`. Il batch manuale e i job
adattivi pendenti conservano i propri ingressi e stati. Il driver
conserva l'ordine delle fasi e il ciclo numerico locale.

Il driver passa da 3.022 a 2.629 righe. `process_uw_file` passa da
453 a 411 righe e da C901 36 a 33. La composizione della ripresa
passa da 220 righe e C901 17 a 79 righe e C901 5. Il workflow
ordinario occupa 345 righe e le altre responsabilità trasferite
aggiungono 49 righe a `workflows.dds` e 37 a `execution.local`.
Saldo applicativo +38 righe. Nessuna estensione della baseline.

Passati 66 test pertinenti. Sui casi DDS sintetici ordinari con uno
o due worker, prima e dopo coincidono tracce, obiettivi, modelli,
cronologie e array salvati. Per due worker il confronto usa il
record come chiave, dato che l'ordine di arrivo delle corsie può
variare. Verificati appending con prefisso intatto e sei rifiuti
del contratto dell'obiettivo senza modifica del file. Identico il
risultato di `--validate-config`, import del pacchetto senza il driver
e qualità superata nella copia pulita. Le sei segnalazioni locali
dell'ispezione restano separate. Nessuna prova su campagne estese.

**Correzione dopo revisione.** Il codice ereditato poteva completare
e salvare l'ancora locale mancante prima di rifiutare la policy di un
checkpoint successivo. Il preflight verifica ora policy e runtime di
tutti i checkpoint locali, confrontando traccia e asse con gli array
in memoria. La pianificazione dei prefissi e dei semi delle corsie
precede la ricostruzione. Il ripristino usa i dati già verificati.

Le nuove prove coprono il 41 mancante con policy incompatibile sul 47
per uno e due worker, e sul 52 nella seconda corsia. Nessun solver,
worker o scrittura parte e i file rimangono identici byte per byte.
Una prova distinta rifiuta una traccia salvata incompatibile. Per i
casi validi con uno e due worker vengono aggiunti solo i record mancanti
e una seconda ripresa lascia lo stream intatto. Le equivalenze di
tracce, obiettivi e modelli della consegna restano evidenze distinte.

**Seconda correzione della ripresa ordinaria.** Il ripristino ereditato
poteva rifiutare una sorgente calibrata incompatibile dopo aver già
salvato l'ancora mancante. Il primo preflight aveva inoltre esteso
l'obbligo del runtime ai record completati che non servivano a ripartire.
Ora la pianificazione distingue record presenti, suffissi mancanti
e semi effettivi. Prima di ogni ricostruzione e scrittura verifica per
i semi i contratti del ripristino, inclusi identità della sorgente nel
record e nello stato, policy, traccia, asse temporale e domini dei
profili salvati. Il ripristino riceve la geometria già preparata.
La CLI attende il preflight prima di creare le directory di output.
Uno stream completo lascia i file intatti e ammette record inutilizzati
privi di runtime.

Le regressioni controllano il 41 mancante con semi incompatibili
sul 47 e sul 52, uno e due worker, il runtime assente su un seme
e su un record inutilizzato, l'integrità dei file e l'idempotenza
della ripresa. Superati 70 test pertinenti e un controllo separato
sulla selezione meccanica. Il log precedente dei 78 test e le
equivalenze numeriche restano evidenze consultate. Qualità superata
nella copia isolata, baseline invariata e sei rilievi locali separati.

**Chiusura software.** Il riordino separa nel driver la preparazione
dagli array in memoria, il dispatch e la ripresa ordinaria. La
correzione anticipa il rifiuto dei checkpoint incompatibili, che nel
codice ereditato poteva avvenire dopo il salvataggio del 41.
Il runtime è obbligatorio per i soli checkpoint usati per ripartire.

Rieseguite 15 prove mirate con uno e due worker. Confermati i rifiuti
sul 47 e sul 52 prima di calcoli o scritture, l'accettazione dello
stream completo con runtime inutilizzato assente, l'aggiunta dei
soli record mancanti e l'idempotenza. Consultati separatamente i 70
test della consegna e le equivalenze precedenti sui casi sintetici.
Qualità superata nella copia pulita, baseline invariata. Il delta
cumulativo aggiunge 265 righe applicative nette.

## 39. Preparazione dell'inversione locale delle proprietà

Base `75f172c7c0a4859cfef7b84ee528241b14201b85`. In
`inversion.medium_properties` gli helper privati preparano coordinate
e compatibilità forward–aggiunto, selezionano i nodi aggiornabili,
costruiscono i limiti nodali e risolvono la scala iniziale sulla
finestra locale. DDS e blocco condividono il calcolo del limite
inferiore. La funzione principale mantiene contrazione della griglia,
ordine delle fasi, osservazioni e maschere, configurazione
dell'obiettivo, iterazione e persistenza. Le formule dell'obiettivo
e il gradiente di `0.5*J_gamma` restano nei proprietari esistenti.

`run_medium_properties_inversion` passa da 1.223 a 1.055 righe e da
C901 93 a 73. Il modulo passa da 1.440 a 1.429 righe, saldo
applicativo −11. Nessun nuovo modulo e baseline invariata.

Quattro casi DDS sintetici fissati prima dell'estrazione coprono
elastico e Kelvin–Voigt, densità fissa e attiva, coordinate fisiche
e costitutive, scala ordinaria e sorgente calibrata. Obiettivi,
gradienti, primo passo accettato, profili e stato di ripresa
coincidono esattamente. Confrontati 588 array e 3.356 valori scalari;
variano solo quattro percorsi temporanei del pickle sorgente.
Superati 84 test pertinenti e il controllo qualità nella copia
pulita. Le sei segnalazioni dell'ispezione locale restano separate.

Sul blocco legacy i nodi e i limiti coincidono in quattro prove
isolate. La riproduzione integrata di quel caso si ferma sia sulla
base sia sul candidato al controllo preesistente della contrazione
DDS, che richiede indici di gouge. Le prove sono circoscritte a
fixture sintetiche.

**Chiusura software.** Rieseguiti i quattro casi DDS su base e
candidato, con equivalenza esatta di 588 array e 3.356 scalari.
Le sole esclusioni sono i quattro percorsi temporanei del pickle
sorgente. I limiti di ripresa sono copiati e la preparazione accetta
array in sola lettura. Il codice di iterazione e persistenza coincide.
Consultati separatamente il log degli 84 test e il confronto della
consegna. Qualità superata nella copia pulita, baseline invariata.
Rieseguite le prove isolate sui limiti del blocco legacy. Il caso
integrato si arresta su entrambe le versioni alla stessa validazione
preesistente degli indici di gouge.

## 40. Valutazione del modello nell'inversione locale

Base `d6065cdfb73adbaa8cb31a43733355cc09114aab`. Il modello
iniziale e le proposte a campo completo condividono propagazione e
campionamento. I due percorsi condividono interpolazione e impostazioni
dell'obiettivo. La valutazione a sola traccia conserva il proprio kernel.
La scala iniziale mantiene l'ordine del confronto adattivo. Il gradiente
usa il campo e la traccia già accettati, attraverso gli aggiunti esistenti,
e rilascia le temporanee prima della proposta. Il ciclo conserva direzione,
ricerca del passo, accettazione, arresto e persistenza. Cache delle prove
e gestione delle proposte non valide restano nell'ottimizzatore.

`run_medium_properties_inversion` passa da 1.055 a 1.007 righe, con
C901 73 invariata. Il modulo passa da 1.429 a 1.382 righe, saldo
applicativo −47. Nessun nuovo modulo o ampliamento della baseline.

Confrontati nove casi DDS sintetici per versione, a gamma 0 e 1,
con scala ordinaria o calibrata, densità fissa o attiva e coordinate
fisiche o costitutive. Coincidono esattamente 976 array e 5.277
scalari, inclusi tracce, obiettivi, gradienti, proposte e stati
di ripresa. Esclusi quattro percorsi temporanei di pickle.
Per entrambi i gamma una prova con cinque proposte, una accettata,
ricalcola il gradiente soltanto due volte. Una prova separata
inietta una proposta instabile e verifica che la ricerca prosegua.
Il blocco legacy resta fuori dal perimetro.
Una prova aggiuntiva Kelvin–Voigt a densità fissa verifica anche
la ripresa con gamma 1. Coincidono 210 array e 1.135 scalari,
con la sola esclusione del percorso temporaneo del pickle.
Superati 84 test pertinenti e il controllo qualità nella copia
pulita. Le sei segnalazioni della personalizzazione locale restano
separate. `git diff --check` superato.

**Helper a livello di modulo.** Le cinque definizioni annidate
diventano helper privati con dipendenze esplicite, nello stesso
modulo. Il callback sincrono di ricerca riceve densità e scala
accettate a ogni iterazione. La valutazione a campo completo riceve
la densità della proposta e la scala corrente.

Rispetto al candidato precedente la funzione passa da 1.007 a
909 righe e da C901 73 a 65. Il modulo passa da 1.382 a 1.440
righe. Il saldo applicativo è +58 per rendere espliciti parametri
e collegamenti, pari a +11 rispetto alla base Git. La baseline
tecnica resta invariata.

Rieseguiti i dieci casi DDS a gamma 0 e 1, con rifiuti, instabilità
iniettata e riprese. Coincidono 1.186 array e 6.412 scalari sia
con la base sia con il candidato precedente. Esclusi gli stessi
cinque percorsi temporanei dei pickle.
Superati 84 test, il controllo qualità nella copia pulita e
`git diff --check`. Restano distinte le sei segnalazioni locali.

**Chiusura software.** Rieseguiti nove casi mirati, inclusi rifiuti
a gamma 0 e 1, instabilità iniettata e ripresa. Coincidono 976
array e 5.277 scalari con le evidenze consegnate. Esclusi quattro
percorsi temporanei di pickle. Consultati separatamente gli 84 test
e il confronto aggiuntivo della ripresa a gamma 1. Confermati i
cinque helper a livello di modulo, il passaggio della densità della
proposta e l'uso di scala e densità accettate a ogni iterazione.
Qualità superata nella copia pulita, baseline invariata. Rispetto
alla base, la funzione passa da 1.055 a 909 righe e da C901 73 a 65.
Saldo applicativo +11 righe.

## 41. Pubblicazione del risultato locale e grafici

Base `f2a273d0a9be64d857032eec975f4bce985ba2ff`. La conclusione
del ciclo pubblica lo stato accettato prima della grafica. Un helper
comune pubblica i profili di velocità e smorzamento e calcola le medie
DDS. La cinematica continua a usare il campo accettato anche quando
il Modeler non lo conserva. Un helper grafico riusa i renderer
esistenti per traccia, profili, cronologia e densità. La sequenza
di pubblicazione rimane distinta dalla sequenza dei file.

`run_medium_properties_inversion` passa da 909 a 862 righe e da
C901 65 a 64. Il modulo passa da 1.440 a 1.437 righe. Saldo
applicativo −3, baseline invariata. Rimossi il ramo filmato
già commentato e la variabile usata soltanto in quel ramo.

Il caso sintetico con densità attiva produce gli stessi cinque PNG,
con nomi e pixel identici in Agg. Coincidono gli stati del Modeler
con e senza `retain_wavefield`, anche dopo errori iniettati nella
cinematica e nella grafica. Le prove sono circoscritte a casi DDS
sintetici.
Nei quattro casi DDS aggiuntivi coincidono 834 array e 4.376
scalari, esclusi quattro percorsi temporanei di ripresa. Superati
65 test pertinenti, il controllo qualità nella copia pulita e
`git diff --check`.

**Chiusura software.** Rieseguiti quattro controlli DDS sul campo
conservato o rilasciato e sugli errori iniettati nella cinematica
e nella grafica. Gli stati coincidono con la base. Verificati
i riferimenti ai profili di velocità e smorzamento e la copia
della densità. Consultati il log dei 65 test, i quattro confronti
DDS e l'equivalenza dei cinque PNG in Agg. Questi ultimi riguardano
un caso sintetico con densità attiva. Il ciclo di ottimizzazione
e la baseline sono invariati.
