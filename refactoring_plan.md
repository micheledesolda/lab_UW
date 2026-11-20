# lab_UW — ricognizione e proposta di ristrutturazione

Data: 16 novembre 2026. Fonte: archivio `lab_UW.zip` fornito da Michele De Solda.

Questa è una ricognizione statica della versione caricata. Il software originale non è stato modificato. La struttura proposta è una destinazione da raggiungere gradualmente, mantenendo verificabile il comportamento scientifico.

## 1. Risultato della ricognizione

Il repository contiene già un pacchetto `lab_uw`, una separazione di lettori e scrittori in `data_io`, il nucleo numerico `fd1d`, moduli di ottimizzazione e due percorsi di validazione (`reference` e `synthetic`). Queste separazioni sono una base da conservare.

Sono stati esaminati sintatticamente 105 file Python, per 34.692 righe complessive, inclusi 22 file di test e la configurazione Python della documentazione.

| File | Righe | Responsabilità oggi presenti |
|---|---:|---|
| `local_optimization_FWI_velocity_1D.py` | 5.644 | Configurazione, preparazione dati, ricerche globali, scheduling locale, restart, salvataggi, grafici |
| `lab_uw/forward_modeling.py` | 3.920 | Forward, funzione obiettivo, aggiunto, inversione dei materiali, inversione sorgente/ricevitore e STF, diagnostica |
| `lab_uw/plotting.py` | 2.018 | Grafici dei dati, del modello, delle inversioni e strumenti interattivi |
| `lab_uw/simulation_setup.py` | 1.193 | Griglia, tempo, geometria, materiali e operatori sorgente/ricevitore |
| `lab_uw/adaptive_sequence.py` | 699 | Selezione e avanzamento sequenziale, checkpoint, policy e riepiloghi |
| `lab_uw/adaptive_independent.py` | 532 | Inversioni indipendenti, stato dei job e ricomposizione cronologica |

La sola dimensione non determina la priorità: il problema principale è la dipendenza reciproca tra configurazione, preparazione dei dati, calcolo, gestione dello stato e presentazione dei risultati.

## 2. Collegamenti che rendono delicato il refactoring

### Dati e configurazione recuperati eseguendo il principale

`crea_mappa_simulazioni.py:628` analizza con AST lo script principale, sostituisce il corpo di `process_uw_file`, modifica alcune assegnazioni nel blocco `__main__` e ne esegue la versione trasformata. Disabilita temporaneamente forward e inversioni per evitare calcoli durante l'estrazione.

Conseguenza: rinominare una funzione o cambiare la forma della configurazione può rompere la produzione delle mappe anche lasciando invariati i risultati numerici.

Destinazione: una funzione pubblica per preparare i dati e un lettore pubblico dei risultati salvati. Le mappe devono ricevere oggetti dati/configurazione, senza trasformare il sorgente di un altro programma.

### Moduli alimentati con il namespace del principale

`process_uw_file` passa `globals()` a restart, preselezione, diagnostica, source scan e sequenza adattiva. I moduli recuperano funzioni attraverso chiavi testuali, per esempio `functions['local_refine_waveform']`.

Destinazione: dipendenze esplicite e piccole interfacce. Durante la migrazione, un adattatore può conservare il vecchio contratto; ogni chiamante va migrato prima di eliminare quel contratto.

### Forward e inversione nello stesso oggetto

`UltrasonicModeler` include `forward_simulation` (righe 524–1092), `run_local_inversion` (1324–2383), l'inversione sorgente/ricevitore e quella STF. Include inoltre misfit e diagnostica. `forward_modeling.py` contiene anche funzioni dell'aggiunto e delle derivate.

Destinazione: separare il problema diretto, la valutazione dell'obiettivo e il procedimento di inversione, mantenendo inizialmente `UltrasonicModeler` come interfaccia compatibile.

### Dipendenze reciproche tra moduli dei materiali

`material_optimizer`, `material_parameters` e `density_inversion` si richiamano reciprocamente anche con import locali. `density_inversion.fit_density_trace_scale` recupera inoltre primitive dell'obiettivo da `forward_modeling`.

Destinazione: mettere trasformazioni dei parametri e primitive dell'obiettivo in moduli che non dipendono dall'orchestrazione. Gli import locali non dimostrano da soli un errore di esecuzione, ma segnalano un confine da chiarire.

### Grafica richiamata da componenti scientifici

`forward_modeling`, `simulation_setup` e `utils` importano componenti grafici. `mechanical_inspection` carica dinamicamente lo script di ispezione nella radice del repository per riutilizzarne il comportamento.

Destinazione: rendere le funzioni di ispezione importabili dal pacchetto e lasciare agli script la configurazione e l'avvio. Il percorso di ispezione usato durante l'inversione deve continuare a utilizzare gli stessi dati già preprocessati.

## 3. Struttura proposta — riordino dei 35 moduli, 18 novembre 2026

La radice di `lab_uw` contiene 35 file Python funzionali, oltre a `__init__.py`. Il censimento seguente deriva dall’archivio originale con i due file R001 verificati tramite hash; R002 non modifica Python. Non equivale alla lettura del checkout locale successivo a R002 e non comprende eventuali ulteriori modifiche locali.

Questo assetto sostituisce la precedente proposta generica di cartelle. Si organizzano le responsabilità contenute nei file: alcuni vanno accorpati, altri suddivisi. Non sono stati spostati sorgenti in questa sessione. I nomi indicano destinazioni da raggiungere con interventi circoscritti; non occorre creare subito tutti i file o un framework di plugin.

### Aree e confini

| Area in `lab_uw` | Responsabilità | Moduli di destinazione |
|---|---|---|
| `processing/` | Trasformazioni del dato, finestre, rumore e selezione meccanica | `signals.py`, `windows.py`, `selection.py` |
| `modeling/` | Esperimento fisico e propagazione: geometrie, operatori, FD e interfacce | `grid.py`, `geometry.py`, `operators.py`, `forward.py`, `fd1d.py`, `legacy.py`, `interfaces/scattering.py`, `interfaces/bank.py`, `interfaces/continuous.py` |
| `inversion/` | Obiettivo, coordinate dei parametri, L-BFGS e problemi inversi delle proprietà del mezzo e calibrazione strumentale | `objective.py`, `parameters.py`, `optimizer.py`, `candidates.py`, `global_search.py`, `medium_properties.py`, `instrument_response.py` |
| `execution/` | Politiche sui record, continuazione, modalità indipendente, processi e ripartenze | `selection.py`, `sequential.py`, `independent.py`, `parallel.py`, `restart.py` |
| `analysis/` | Quantità derivate e confronti scientifici ottenuti dai risultati | `kinematics.py`, `spectra.py`, `search.py` |
| `visualization/` | Figure e interazioni grafiche a partire da dati e risultati già calcolati | `data.py`, `models.py`, `inversion.py`, `interactive.py` |
| `workflows/` | Composizione dei workflow d'uso: calibrazione, ispezione, DDS e analisi | `calibration.py`, `inspection.py`, `dds.py`, `analysis.py` |

`data_io/` mantiene i lettori/scrittori e raccoglie accesso ai percorsi, sorgenti calibrate, risultati e checkpoint. `validation/` mantiene i percorsi reference/synthetic e usa le stesse API scientifiche del prodotto. `teeth_formula/` mantiene formulazione, risolutori e risorse: saranno possibili adeguamenti degli import per sciogliere i cicli, senza cambiarne implicitamente la matematica.

`configuration.py` contiene schema e validazione della configurazione effettiva; i valori scientifici restano espliciti nelle configurazioni delle run. Non serve un sottopacchetto per un solo schema. `__init__.py` espone poche API stabili, senza avviare calcoli o caricare ogni backend.

I file elencati sono confini possibili, non un obiettivo numerico sul numero di file: alcune destinazioni accolgono anche codice oggi nello script principale. Il successo si misura con un’unica implementazione per ogni operazione, dipendenze esplicite e parti modificabili separatamente. Un modulo piccolo si accorpa se condivide responsabilità e dipendenze; un modulo grande si divide quando contiene responsabilità diverse.

### Destinazione di tutti i file attuali

Le destinazioni multiple indicano una separazione del contenuto, non copie da conservare. La mappa JSON contiene anche cautele specifiche e livello qualitativo di rischio della migrazione.

| File attuale | Destinazione del contenuto | Intervento | Rischio |
|---|---|---|---|
| `directory_manager.py` | `data_io/paths.py` | Spostare conservando il contratto | Basso |
| `signal_processing.py` | `processing/signals.py`, `visualization/data.py` | Consolidare primitive | Medio |
| `utils.py` | `processing/signals.py`, `visualization/interactive.py`, `visualization/data.py` | Distribuire per responsabilità; eliminare il contenitore generico | Medio |
| `inversion_windows.py` | `processing/windows.py` | Consolidare le finestre | Basso |
| `orchestration_selection.py` | `processing/selection.py`, `visualization/interactive.py`, `workflows/inspection.py` | Separare selezione e interazione | Medio |
| `wave_difference_preinversion.py` | `processing/signals.py`, `processing/windows.py`, `analysis/spectra.py`, `visualization/data.py`, `workflows/inspection.py` | Separare primitive, diagnostica e workflow | Medio |
| `adaptive_diagnostics.py` | `execution/selection.py` | Accorpare la policy sui record | Medio |
| `adaptive_preselection.py` | `execution/selection.py`, `workflows/dds.py`, `data_io/results.py` | Separare piano di selezione ed esportazione | Alto |
| `adaptive_sequence.py` | `execution/sequential.py`, `execution/selection.py`, `execution/restart.py`, `configuration.py`, `data_io/checkpoints.py`, `data_io/results.py`, `inversion/medium_properties.py` | Scomporre le responsabilità | Alto |
| `adaptive_independent.py` | `execution/independent.py`, `execution/parallel.py`, `execution/restart.py`, `data_io/checkpoints.py` | Separare modalità scientifico-operativa, worker e persistenza | Alto |
| `adaptive_reuse.py` | `execution/sequential.py`, `execution/independent.py`, `data_io/results.py` | Integrare riuso e annotazione | Alto |
| `adaptive_stopping.py` | Nessuna destinazione automatica | Candidato al ritiro dopo verifica | Medio |
| `orchestration_restart.py` | `execution/restart.py`, `data_io/checkpoints.py`, `data_io/results.py` | Separare ripartenza e serializzazione | Alto |
| `material_parameters.py` | `inversion/parameters.py`, `configuration.py`, `data_io/results.py` | Consolidare coordinate e policy | Alto |
| `material_optimizer.py` | `inversion/optimizer.py`, `inversion/medium_properties.py`, `configuration.py` | Estrarre un unico motore L-BFGS | Alto |
| `density_inversion.py` | `inversion/parameters.py`, `inversion/optimizer.py`, `inversion/medium_properties.py`, `visualization/models.py`, `data_io/results.py` | Integrare densità e rimuovere duplicazione dell'algoritmo | Alto |
| `impedance_search.py` | `inversion/candidates.py` | Accorpare generatori di candidati | Basso |
| `gouge_thickness.py` | `inversion/candidates.py` | Accorpare generatori di candidati | Medio |
| `velocity_contrast.py` | `modeling/geometry.py`, `inversion/candidates.py` | Separare cinematica fisica e candidati | Medio |
| `joint_kinematic.py` | `inversion/candidates.py` | Accorpare generatori di candidati | Medio |
| `fd1d.py` | `modeling/fd1d.py` | Conservare il nucleo accoppiato | Alto |
| `simulation_setup.py` | `modeling/grid.py`, `modeling/geometry.py`, `modeling/operators.py`, `visualization/models.py` | Separare geometria, griglia e operatori | Alto |
| `forward_modeling.py` | `modeling/forward.py`, `modeling/legacy.py`, `modeling/geometry.py`, `inversion/objective.py`, `inversion/medium_properties.py`, `inversion/instrument_response.py`, `visualization/inversion.py` | Scomporre il contenitore principale | Alto |
| `source_amplitude.py` | `data_io/sources.py`, `modeling/operators.py`, `workflows/calibration.py`, `processing/signals.py`, `data_io/results.py`, `data_io/checkpoints.py` | Separare prodotto calibrato, operatori e I/O | Alto |
| `source_gain_scan.py` | `workflows/calibration.py`, `inversion/candidates.py`, `inversion/global_search.py`, `visualization/inversion.py`, `data_io/results.py` | Distribuire ricerca, workflow e figure | Alto |
| `teeth_bank.py` | `modeling/interfaces/scattering.py`, `modeling/interfaces/bank.py` | Separare primitive e lettura della banca | Alto |
| `teeth_bulk.py` | `modeling/interfaces/scattering.py` | Accorpare le primitive d'interfaccia | Medio |
| `teeth_continuous.py` | `modeling/interfaces/continuous.py` | Isolare il provider continuo | Alto |
| `teeth_bank_search.py` | `modeling/interfaces/bank.py`, `modeling/interfaces/scattering.py`, `inversion/global_search.py`, `inversion/candidates.py`, `visualization/inversion.py` | Separare operatore e ricerca | Alto |
| `teeth_continuous_search.py` | `inversion/global_search.py`, `inversion/candidates.py`, `execution/parallel.py`, `visualization/inversion.py` | Accorpare il motore di ricerca e separare i worker | Alto |
| `kinematic_velocity.py` | `analysis/kinematics.py`, `data_io/results.py` | Rendere esplicita l'analisi cinematica | Alto |
| `spectral_diagnostics.py` | `analysis/spectra.py`, `visualization/data.py` | Separare quantità e figura | Basso |
| `material_search_maps.py` | `analysis/search.py`, `visualization/inversion.py`, `data_io/results.py`, `workflows/analysis.py` | Separare elaborazione dei risultati, lettura e figure | Medio |
| `mechanical_inspection.py` | `workflows/inspection.py`, `processing/windows.py`, `visualization/data.py` | Integrare l'ispezione con funzioni pubbliche | Medio |
| `plotting.py` | `visualization/data.py`, `visualization/models.py`, `visualization/inversion.py`, `visualization/interactive.py` | Separare per famiglia di prodotti grafici | Medio |

Il rischio valuta l’impatto del trasferimento su risultati, stato o chiamanti; non è un voto PEP8, una misura di qualità scientifica o una stima di ore.

### Accorpamenti e separazioni prioritari

- **Modello diretto e inversione:** da `forward_modeling.py` escono l’obiettivo, l’inversione locale, l’inversione della sorgente e le figure. Il nucleo FD mantiene insieme forward, ricevitore, interpolazione trasposta e gradiente discreto. `UltrasonicModeler` può delegare temporaneamente alle funzioni estratte: una sola implementazione, adattatore da rimuovere quando i chiamanti sono migrati.
- **Materiali:** coordinate e limiti in `inversion/parameters.py`; un motore L-BFGS in `inversion/optimizer.py`; valutazione scientifica in `inversion/medium_properties.py`. La densità è un parametro opzionale del problema, senza mantenere un secondo algoritmo di ottimizzazione. Le ridefinizioni successive di factory e policy vanno sostituite con definizioni uniche, dopo aver verificato il comportamento effettivamente esposto.
- **Ricerca globale:** i piccoli generatori in `impedance_search`, `gouge_thickness`, `joint_kinematic` e parte di `velocity_contrast` confluiscono in `inversion/candidates.py`. L’esplorazione condivide il meccanismo quando equivalente; gli operatori scientifici differenti restano espliciti.
- **Record e ripartenze:** distinguere selezione meccanica (`processing/selection.py`), criteri di campionamento dei record (`execution/selection.py`) e convergenza dell’ottimizzatore. Continuazione sequenziale e inversioni indipendenti restano modalità diverse. Riuso, checkpoint e worker non devono duplicare l’algoritmo inverso né trasformare un misfit non valutato in un risultato verificato.
- **Grafica:** distribuire `plotting.py` per famiglia di prodotti. Estrarre calcoli scientifici e lettura dei file dai grafici; il picking interattivo restituisce una selezione esplicita. Preservare l’ispezione autonoma e quella del dato realmente invertito.
- **Dentini:** separare primitive di scattering, provider banca/continuo e ricerca inversa. `forward_with_bank` e `temporal_trace` appartengono al modello diretto, anche se oggi sono in un file chiamato `teeth_bank_search.py`. Le primitive indipendenti spezzano anche il collegamento reciproco con `teeth_formula`; il percorso delle risorse `teeth_formula/models` va mantenuto esplicitamente.
- **Calibrazione:** sorgente calibrata e provenienza in `data_io/sources.py`, rappresentazione fisica in `modeling/operators.py`, procedura in `workflows/calibration.py`, inversioni dedicate in `inversion/instrument_response.py`. Conservare `run_local_source_receiver_inversion`, `run_local_stf_inversion` e il supporto storico necessario, senza assumere separabili le risposte dei PZT.

Il censimento statico degli import rileva collegamenti reciproci fra i runner adattivi, fra componenti di inversione e forward e fra `teeth_bank`/`teeth_bulk`. Include import interni alle funzioni: indica accoppiamento da sciogliere, non dimostra da solo un errore di importazione a runtime.

### Dipendenze consentite

- I kernel del forward e le primitive dell'obiettivo non importano workflow, grafica o scheduling.
- processing espone trasformazioni e statistiche; non ricava dipendenze dal namespace del principale.
- inversion usa modello, operatori e obiettivo espliciti; il motore L-BFGS non conosce file, figure o sequenze di esperimenti.
- execution organizza chiamate al problema inverso e stato persistente; le policy di selezione sono condivise dai runner e non importano i runner.
- analysis consuma risultati o chiama esplicitamente il forward per una diagnostica; il forward non importa analysis.
- visualization riceve dati/quantità già definite e non avvia inversioni o ricostruzioni del principale.
- workflows compone le fasi. Gli script attuali diventano ingressi piccoli quando le funzioni sono migrate.
- teeth_formula e i provider condividono soltanto primitive indipendenti: niente import del provider da quelle primitive.

Schema e oggetti persistenti non devono dipendere dai runner. I provider del forward non importano la ricerca inversa. Usare funzioni Python con argomenti e risultati espliciti; dataclass per configurazioni/stato quando utili e classi per oggetti che possiedono realmente uno stato. Evitare registri dinamici, import wildcard e contenitori generici `utils`.

### Codice da estrarre anche dagli script

Il riordino dei soli 35 file lascerebbe parte delle responsabilità duplicate nel principale. Si mantengono i nomi e i comandi degli script durante la migrazione, riducendoli progressivamente a configurazione e chiamata del workflow.

| Contenuto attuale del principale | Destinazione |
|---|---|
| Configurazione e validazione | `configuration.py` + `configurazioni di run` |
| process_uw_file e ordine delle fasi | `workflows/dds.py` |
| Ricerche globali e generatori dei candidati | `inversion/global_search.py` + `inversion/candidates.py` |
| Worker, chunk e limiti delle risorse | `execution/parallel.py` |
| Cattura/ripristino dello stato e righe del risultato | `data_io/checkpoints.py` + `data_io/results.py` + `execution/restart.py` |
| Tempi teorici, aggiornamento della geometria e finestre | `modeling/geometry.py` + `processing/windows.py` |
| Grafici riepilogativi dei risultati | `visualization/inversion.py` + `visualization/models.py` |

`crea_mappa_simulazioni.py` deve usare preparazione dati e lettura risultati pubbliche, sostituendo l’esecuzione di frammenti estratti dal principale tramite AST. L’ispezione deve usare funzioni importabili invece di caricare dinamicamente lo script vicino al principale. Anche i test che importano worker e funzioni dal principale vanno migrati insieme ai relativi chiamanti.

### Ordine pratico e criteri di completamento

1. Contratti della configurazione e primitive condivise di segnali/finestre: estrazioni piccole e verificabili.
2. Lettura dei risultati, schema del risultato e checkpoint; uscita dalla dipendenza AST dal principale.
3. Separazione del Plotter e dell'ispezione, mantenendo i comandi e il dato effettivamente rappresentato.
4. Obiettivo e modello diretto separati; consolidamento dell'ottimizzatore con una base di validazione numerica.
5. Runner sequenziali/indipendenti e ripartenze con dipendenze esplicite.
6. Calibrazione e dentini migrati con i loro vincoli scientifici e di risorse, senza tagli impliciti.

Ogni intervento deve indicare simboli estratti, chiamanti migrati, codice precedente rimosso e verifiche. Per trasformazioni/finestre confrontare indici, estremi, unità e valori; per risultati/restart verificare provenienza e ripresa; per forward/obiettivo/ottimizzazione confrontare tracce, componenti dell’obiettivo, gradienti e brevi inversioni. Il semplice superamento degli import non dimostra equivalenza numerica.

Non cambiare insieme posizione del codice e formulazione scientifica. Finestre STF/globale/locale, politiche di ampiezza e calibrazione conservano i vincoli delle sezioni 7, 15 e 16. `adaptive_stopping.py` resta un candidato al ritiro: prima controllare gli usi storici, esterni e nei checkpoint. Un adattatore transitorio deve avere una condizione di rimozione e non duplicare il calcolo.

Primo intervento scelto dall’utente: R003, estrazione delle funzioni obiettivo da `forward_modeling.py` in `inversion/objective.py`, con scheda nella sezione 13. Il consolidamento delle finestre in `processing/windows.py` resta un candidato successivo. La riorganizzazione completa del forward procede con interventi separati.

## 4. Ordine degli interventi

### Passo 0 — riferimento riproducibile

Identificare la revisione del codice e conservare una piccola selezione rappresentativa di ingressi P/S, STF, geometria e configurazione. Registrare le tracce preprocessate, le maschere del misfit, una simulazione, i componenti dell'obiettivo e una breve inversione. La disponibilità dei dati sperimentali esterni all'archivio va verificata prima della prova completa.

### Passo 1 — configurazione e preparazione dei dati

Estrarre la costruzione della configurazione e una funzione comune di preparazione. Questa deve restituire tracce, tempi, meccanica associata, STF, geometria e finestre. Le operazioni che chiedono una selezione interattiva o scrivono un'esportazione devono essere esplicite.

Migrare per primo `crea_mappa_simulazioni.py` verso questa interfaccia. Mantenere sia il suo percorso basato sui risultati salvati sia l'uso delle informazioni disponibili negli output, evitando che una diversa configurazione corrente ridefinisca silenziosamente i risultati precedenti.

### Passo 2 — risultati e checkpoint

Raccogliere lettura del flusso pickle, costruzione delle righe di risultato, cattura/ripristino dello stato e compatibilità dei formati. Mantenere distinti i risultati scientifici, lo stato necessario alla ripartenza e i campi temporanei costosi.

Conservare i percorsi di ripartenza già disponibili: ripresa della sequenza, continuazione della stessa onda e ricostruzione da output precedenti. Non sostituire simultaneamente tutti i formati.

### Passo 3 — alleggerimento dell'orchestratore

Estrarre ricerche globali, scheduling dei worker e grafici riepilogativi. Migrare i consumatori di `globals()` verso dipendenze esplicite. Mantenere l'ordine scientifico delle fasi e le uscite anticipate.

### Passo 4 — separazione del calcolo scientifico

Estrarre funzione obiettivo e politica di ampiezza; poi separare forward, aggiunto e inversione locale. È il passaggio che richiede i controlli numerici più stretti, compresi quelli di gradiente già presenti nei test.

### Passo 5 — consolidamento

Riorganizzare le cartelle, aggiornare la documentazione e rimuovere gli adattatori soltanto dopo la migrazione dei chiamanti. I percorsi storici e sperimentali, inclusi i dentini, richiedono una decisione esplicita di conservazione o archiviazione: la loro presenza non autorizza a eliminarli.

## 5. Impostazioni e commenti da distinguere nella versione caricata

Questi punti descrivono il file fornito; non dimostrano di per sé un errore scientifico.

| Punto | Contenuto osservato | Conseguenza |
|---|---|---|
| Preselezione | `adaptive_noise_preselection.enabled=True`, `export_only=True` | Nel percorso ordinario, quando la preselezione restituisce un risultato, il workflow termina dopo l'esportazione e prima delle inversioni |
| Densità locale | `local_optimizer.invert_density=True` | È configurata l'inversione della densità; un commento precedente che la dice fissa non descrive questa opzione |
| Peso spettrale | `local_spectral_gamma=0`, `global_spectral_gamma=0` | La funzione obiettivo documenta gamma=0 come L2 relativo quadratico; il commento del principale che associa gamma=1 al solo L2 è obsoleto |
| Finestre | Sono presenti `stf_truncate_us`, `misfit_duration_us`, `local_misfit_duration_us` | La ristrutturazione deve mantenere indipendenti queste scelte |
| Percorsi | `DirectoryManager` ammette base esplicita, `LAB_UW_BASE` e fallback sul parent della directory corrente | Riutilizzare questa interfaccia durante la migrazione; lo script di ispezione conserva anche una propria base assoluta |

## 6. Verifiche svolte e limiti

- Analisi AST completata per tutti i 105 file Python estratti: nessun errore sintattico rilevato.
- Esaminati gli import interni e i punti di accoppiamento descritti sopra.
- Individuati 22 file di test; non è una dichiarazione sul numero di singoli test.
- Tentato `python -m pytest`: esecuzione non avviata perché il runtime disponibile non contiene `pytest`. Mancano anche `h5py` e `numba`.
- Nessuna simulazione o inversione eseguita; nessuna equivalenza numerica certificata in questa ricognizione.
- Il README attuale è molto breve e non descrive i workflow di inversione e restart: va ampliato durante il consolidamento.

## 7. Decisioni concordate e vincoli

L'obiettivo è ridurre duplicazioni, percorsi superati e impostazioni disperse. La sola distribuzione delle righe in più file non soddisfa questo obiettivo. Il primo lavoro è il censimento; il primo confine da rendere esplicito dopo il censimento è quello tra configurazione, preparazione dati e script delle mappe.

### Calibrazione da conservare e sviluppare

Conservare `run_local_source_receiver_inversion` e `run_local_stf_inversion`. Il workflow desiderato è precisato nella sezione 15: prima identificare una wavelet efficace da registrazioni ad angolo zero sul riferimento omogeneo; poi definire e calibrare il problema diretto che riproduce quell'esperimento, comprese condizioni al contorno, operatori di sorgente/ricevitore e convenzioni di ampiezza.

Lo studio di eventuali risposte strumentali separate dei due PZT rimane un obiettivo ulteriore, da verificare. Il prodotto minimo richiesto del secondo passaggio è una rappresentazione calibrata riutilizzabile che riproduca la registrazione di riferimento, non una separazione già dimostrata delle due risposte. La relazione fra wavelet efficace e spostamento, trazione o body force va esplicitata nel lavoro scientifico dedicato, secondo la formulazione pertinente di Aki e Richards.

### Altri vincoli

- L-BFGS è il percorso di ottimizzazione locale da mantenere; i vecchi aggiornamenti normalizzati e i loro monitor sono candidati al ritiro dopo la verifica dei chiamanti e delle ripartenze. Le salvaguardie interne al L-BFGS attuale restano parte dell'algoritmo.
- STF, finestra globale e finestra locale rimangono controllabili separatamente.
- La semantica attuale del peso spettrale è conservata: gamma=0 esclude il contributo spettrale aggiuntivo.
- L'ispezione richiamata durante l'inversione continua a lavorare sul dato effettivamente selezionato e preprocessato.
- Le modalità di ripartenza e i risultati precedenti vanno considerati durante ogni modifica del salvataggio.
- Un percorso disattivato nella configurazione corrente non è per questo eliminabile.
- I duplicati di algoritmi vanno distinti da modelli fisici, condizioni al contorno e modalità di calibrazione differenti.

## 8. Modalità operative: Codex locale e precedente ciclo nelle chat

### Scelta attuale — passaggio a Codex locale dopo R003

Codex locale è la modalità operativa per `lab_UW`. Il primo avvio e la sandbox sul checkout locale sono verificati (sezione 13). I passaggi di avvio qui sotto documentano la transizione.

Il 18 novembre 2026 l’utente ha chiesto di verificare la chiusura di R003 e procedere all’avvio di Codex locale. R003 è chiuso al commit `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb`, branch `refactor/continuous-development`. Il passaggio riguarda la modalità operativa; non assegna R004 e non autorizza un’ulteriore rifattorizzazione complessiva.

- La repository sul computer dell’utente diventa il luogo operativo di lettura, modifica, test, diff e registrazione. Questa chat nel browser non acquisisce accesso automatico a quel filesystem.
- Le chat 2 e 3 restano consultabili come storico. La chat 4 ha concluso R003; le revisioni successive si svolgeranno sul checkout locale, usando una sessione di revisione dedicata e i controlli numerici necessari. La chat 1 resta disponibile per architettura e scelte scientifiche, senza un passaggio obbligatorio dopo ogni modifica.
- `refactoring_plan.md` resta il piano/registro unico e deve essere aggiornato nella repository locale. `mappa_lab_UW.json` resta una mappa di supporto. `AGENTS.md`, se adottato, contiene soltanto istruzioni brevi e rimandi: non una seconda copia del piano. Leggere e integrare un eventuale file esistente, senza sovrascriverlo automaticamente.
- Il primo avvio di Codex è una ricognizione in sola lettura: controllare directory, branch, HEAD, presenza del commit R003, stato Git, istruzioni e dipendenze. Preservare le modifiche locali residue. Non riapplicare R003, non creare nuovi commit e non lanciare inversioni di produzione durante questo controllo.
- La base locale comprende ancora configurazione del principale, possibile rinomina dello script di calibrazione e piano non tracciato. Non ripulire, scartare o includere queste modifiche in un nuovo intervento senza averle identificate. L’archivio `lab_UW_current.zip` condiviso per R003 è ancora la base precedente alla patch: non usarlo per sostituire la repository locale aggiornata.
- Dopo aver acquisito lo stato locale si prepara/integra `AGENTS.md` e si sceglie un solo intervento successivo. Ogni intervento conserva scheda, confronto con la base, test pertinenti, revisione del diff e limiti. `/review` è un ausilio di revisione del codice, non sostituisce la verifica scientifica di forward, aggiunto e inversioni.

**Installazione e primo avvio sul computer dell’utente:** se il comando `codex` non è già disponibile, seguire l’installazione ufficiale Linux con `curl -fsSL https://chatgpt.com/codex/install.sh | sh`. Dalla radice della repository avviare `codex --sandbox read-only` e accedere con l’account ChatGPT. Il controllo dell’installazione non può essere eseguito da questa chat sul computer remoto dell’utente.

Messaggio di avvio:

```text
Questa è la repository lab_UW. Per questo avvio lavora in sola lettura.
Leggi refactoring_plan.md, in particolare lo stato R003 e la transizione a Codex locale; leggi anche le istruzioni AGENTS eventualmente presenti.
Mostra directory, branch, HEAD e stato Git. Verifica la presenza del commit R003 105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb nella storia corrente.
Descrivi le modifiche locali residue senza modificarle e controlla quali comandi Poetry/test sono disponibili, senza installare dipendenze o avviare inversioni.
Riassumi i vincoli scientifici del piano e proponi il contenuto breve di AGENTS.md, integrando eventuali istruzioni già esistenti.
Non riapplicare R003 e non iniziare R004. Riporta problemi di avvio o discordanze riscontrate.
```

**Contenuto minimo da riportare nelle istruzioni locali:** consultare piano e stato Git; un intervento circoscritto per volta; Python leggibile e conforme alle convenzioni del progetto, una sola implementazione per operazione, nessun file parallelo updated/patched/vN; preservare modifiche preesistenti e contratti dei checkpoint; gamma 0 con L2 quadratico relativo senza penalità spettrale aggiuntiva e gradiente di 0.5 J; finestre STF/globale/locale indipendenti e nessuna nuova rinormalizzazione implicita; preservare L-BFGS e le salvaguardie; conservare i due metodi di calibrazione e non assumere separabilità PZT; non eliminare percorsi solo perché disabilitati o senza chiamanti interni; controlli proporzionati, limiti espliciti e aggiornamento del registro. Comandi effettivi da ricavare da `pyproject.toml` e ambiente locale, senza cambiare dipendenze o parametri scientifici durante l’avvio.

Riferimenti ufficiali consultati: https://learn.chatgpt.com/docs/codex/cli ; https://learn.chatgpt.com/docs/cli/reference ; https://learn.chatgpt.com/docs/agent-configuration/agents-md ; https://learn.chatgpt.com/docs/code-review .

### Ruoli della modalità browser precedente

La suddivisione seguente documenta il ciclo browser usato fino a R003 e rimane disponibile come alternativa se si torna a lavorare tramite archivio e patch. In tale modalità le chat si usano in sequenza e non presumono di condividere il working tree. Non è più un passaggio obbligatorio per gli interventi eseguiti interamente con Codex locale.

| Numero e titolo | Responsabilità | Consegna |
|---|---|---|
| 1. `lab_UW — Coordinamento e censimento` | Questa chat. Inventario, decisioni, selezione di un intervento alla volta e registrazione dell'esito | Scheda dell'intervento con versione di partenza, obiettivo e confini |
| 2. `lab_UW — Configurazione, dati e risultati` | Configurazione, preprocessing, finestre, ispezione, risultati, checkpoint e mappe | Modifiche coerenti, codice sostituito/rimosso e controlli pertinenti |
| 3. `lab_UW — Calcolo scientifico e calibrazione` | Forward, obiettivo, aggiunto, L-BFGS, materiali e calibrazione block/DDS | Modifiche con motivazione scientifica e verifica numerica appropriata |
| 4. `lab_UW — Integrazione e verifiche` | Revisione della modifica rispetto al codice di partenza, controlli trasversali e aggiornamento del registro | Esito, eventuali correzioni, limiti e revisione pronta per il passo successivo |

La chat 4 interviene dopo ogni modifica significativa, non soltanto alla fine del refactoring. Se una modifica tocca entrambe le aree operative, la chat 1 assegna un unico responsabile oppure la divide in interventi consecutivi. Non si sviluppano copie concorrenti degli stessi file.

### Procedura dei sorgenti per la modalità browser — conservata come alternativa

Questa procedura si applica quando si lavora nelle chat del browser invece che nel checkout locale. Il collo di bottiglia è la disponibilità della stessa revisione, non il numero di chat. In tale modalità si mantengono i quattro ruoli, con un solo intervento attivo e una sola chat che modifica i sorgenti per volta. La chat 4 conserva la revisione indipendente; la verifica dell’autore non la sostituisce. Questa procedura sostituisce le proposte conversazionali di accorpare automaticamente implementazione e revisione nella chat 3.

**Accesso verificato:** la chat 1 ha trovato tramite ricerca dei file condivisi l’archivio `lab_UW_current.zip` caricato nella chat 3. Identità: `libfile_071b2d5373a08191b8fc64738d82702a`; percorso `/lab_uw/lab_UW_current.zip`; dimensione osservata 195.211.218 byte. È stata verificata la disponibilità del riferimento da questa chat, non l’uguaglianza dei contenuti con il computer locale. Le chat devono recuperare questo riferimento con i propri strumenti, senza chiedere automaticamente all’utente un altro allegato. Un eventuale errore di accesso va descritto precisamente prima di chiedere una nuova copia. Non viene presunto un filesystem di lavoro condiviso.

**Riferimento autorevole:** la repository locale dell’utente. L’archivio condiviso rappresenta uno snapshot esplicito del suo working tree, che può contenere modifiche non committate. Il solo hash HEAD non identifica quello snapshot. Alla prima lettura la chat operativa registra hash SHA-256 dell’archivio, HEAD comunicato, stato locale noto e hash dei sorgenti coinvolti. I riferimenti si conservano in questa scheda, senza un nuovo registro parallelo.

**Materiali minimi:** una base comune (`lab_UW_current.zip`) e una patch per intervento (`R003.patch`, poi la patch del successivo intervento), salvata fra i file condivisi con identità e hash nel registro. Il resoconto breve può stare nella scheda. Evitare un nuovo archivio completo per ciascun passaggio, duplicati dei sorgenti con suffissi e più patch concorrenti dello stesso intervento. Una correzione sostituisce la stessa patch condivisa, preservandone la storia; il registro indica quale versione è stata verificata.

1. La chat 2 o 3 recupera la base indicata, implementa la scheda e verifica il proprio diff. Salva la patch applicabile alla base e annota riferimento del file, hash, file interessati, test e limiti. Non sostituisce la base condivisa con codice ancora da revisionare.
2. La chat 4 recupera autonomamente quella stessa base e la patch dal riferimento nel registro, verifica gli hash e ricostruisce la versione candidata. Rivede diff e chiamanti ed esegue le verifiche pertinenti senza ripetere l’intera implementazione. In questa fase è l’unica chat autorizzata alle correzioni di chiusura dell’intervento; eventuali richieste all’autore seguono una consegna esplicita, senza scritture concorrenti. Pubblica una sola patch finale revisionata.
3. L’utente applica la patch alla propria repository, prima con controllo di applicabilità, esegue i controlli che richiedono dati o ambiente locali e crea il commit dedicato. Comunica esiti, hash del commit e stato residuo. Se un controllo fallisce, l’intervento resta aperto nella chat 4 fino alla correzione. Nuove modifiche locali esterne alla patch vanno rese note: non si presume sincronizzazione automatica.
4. Dopo la conferma dell’integrazione locale, la chat 4 ricostruisce dalla base e dalla patch finale lo snapshot verificato e aggiorna la stessa identità `lab_UW_current.zip`, annotando hash dell’archivio e commit comunicato. Non richiede all’utente di ricomprimere tutto quando il risultato è ricostruibile esattamente. Se il codice locale contiene ulteriori modifiche non disponibili, occorre acquisirle prima di dichiarare aggiornata la base. Un archivio incompleto di risorse necessarie non può sostituire quello attuale.
5. La chat 1 legge scheda ed esito della revisione, chiude l’intervento e ne assegna un altro. Non riesegue sistematicamente la revisione già registrata. Nel passaggio ordinario l’utente deve soltanto avviare la chat seguente con l’identificativo dell’intervento, applicare/testare localmente e comunicare il commit; non ricrea o riallega gli stessi sorgenti.

I file persistenti forniscono lo scambio; ciascuna chat ricostruisce la propria copia di lavoro. La perdita della copia temporanea si risolve recuperando base e patch, senza affidarsi alla memoria della conversazione. Un accesso diretto e verificato alla repository potrebbe sostituire in futuro gli snapshot; non è ancora configurato qui. Il plugin GitHub risulta disponibile e non installato: la sua effettiva capacità di operare sulla repository dell’utente non è stata verificata, quindi non è una dipendenza del presente ciclo.

### Ciclo di lavoro

1. Coordinamento: scegliere un intervento circoscritto e identificare branch e commit di partenza.
2. Area operativa pertinente: leggere la versione di partenza e implementare l'intervento, preservando gli altri contratti.
3. Integrazione: rivedere il diff, eseguire i controlli necessari e risolvere i problemi rilevati. Se un controllo non è eseguibile, annotarlo senza dichiararlo superato.
4. Repository: integrare la modifica verificata e identificarne il commit. Il modo di consegna può essere un commit locale, una patch o un archivio completo chiaramente identificato, secondo l'accesso effettivamente disponibile.
5. Coordinamento: aggiornare questo registro e avviare il prossimo intervento dalla revisione integrata.

La verifica riguarda ciascun intervento; non si mantengono modifiche non integrate attraverso più chat. Le correzioni necessarie a un intervento restano nello stesso ambito finché non è chiuso.

## 9. Messaggi iniziali per le chat

Le schede devono identificare il codice della revisione indicata e, in revisione, la patch candidata. La chat recupera prima i file condivisi dai riferimenti del registro secondo la sezione 8; non richiede automaticamente all’utente di riallegarli. Il solo titolo della chat non fornisce accesso al codice.

### Chat 1 — coordinamento

> Questa è la chat di coordinamento di lab_UW. Leggi il codice corrente e il piano/registro di refactoring. L'obiettivo è ridurre duplicazioni e complessità mantenendo le funzionalità necessarie. Censisci prima i percorsi attivi, storici e sperimentali, poi definisci un intervento circoscritto alla volta. Conserva run_local_source_receiver_inversion e run_local_stf_inversion per il percorso di calibrazione. Registra scelte, verifiche e revisione integrata. Non considerare una funzionalità eliminabile soltanto perché disabilitata o priva di chiamanti interni.

### Chat 2 — configurazione, dati e risultati

> Questa chat implementa gli interventi di lab_UW su configurazione, dati, finestre, ispezione, risultati e checkpoint. Leggi il piano/registro e il codice della revisione indicata nella scheda. Lavora sull'intervento assegnato, accorpa implementazioni duplicate e conserva i workflow richiesti. Mantieni indipendenti STF e finestre globale/locale e preserva l'ispezione sul dato realmente invertito. Consegna la modifica rispetto alla revisione iniziale, l'elenco di codice sostituito/rimosso, i controlli eseguiti e quelli non eseguibili. Non creare versioni parallele dei file con suffissi updated, patched o vN.

### Chat 3 — calcolo scientifico e calibrazione

> Questa chat implementa gli interventi di lab_UW su forward, funzione obiettivo, aggiunto, ottimizzazione e calibrazione. Leggi il piano/registro e il codice della revisione indicata nella scheda. Il percorso locale da conservare è L-BFGS, incluse le salvaguardie necessarie. Mantieni gamma=0 senza contributo spettrale aggiuntivo. Conserva run_local_source_receiver_inversion e run_local_stf_inversion: serviranno alla calibrazione su mezzo omogeneo e allo studio delle risposte dei PZT sorgente/ricevitore. Non presupporre la separabilità di tali risposte. Distingui gli spostamenti di codice dalle modifiche di formulazione scientifica. Consegna modifiche, rimozioni, verifiche numeriche appropriate e limiti.

### Chat 4 — integrazione e verifiche

> Questa chat verifica ogni intervento integrato di lab_UW. Leggi il piano/registro, il codice prima e dopo la modifica o il diff e la scheda dell'intervento. Verifica coerenza dei chiamanti, assenza di duplicazioni introdotte, comportamento scientifico pertinente, restart e output coinvolti. Esegui i controlli proporzionati alla modifica, correggi i problemi necessari a chiudere l'intervento e distingui ciò che è verificato da ciò che non è eseguibile. Aggiorna il registro con esito e revisione finale. Non dichiarare equivalenza numerica sulla sola base della sintassi.

## 10. Scheda unica per gli interventi

Usare questa struttura nello stesso registro; non occorre creare un documento diverso per ciascuna chat.

```text
Intervento e stato:
Branch e commit di partenza:
Obiettivo e comportamento atteso:
Chat responsabile:
File/interfacce coinvolti:
Funzionalità e risultati da preservare:
Codice da sostituire, accorpare o rimuovere:
Controlli richiesti:
Modifiche consegnate:
Controlli eseguiti ed esito:
Controlli non eseguibili e motivo:
Commit/revisione integrata:
Passo successivo:
```

### Stato iniziale

- Branch di sviluppo: da creare nella repository locale dell'utente; suggerimento `refactor/continuous-development`.
- Base esaminata: archivio `lab_UW.zip`, SHA-256 `2ca247863dc063b59a5eaab53a12773f720d69d9caf51d6a75e3bfb2db99fd28`.
- Commit nella metainformazione dell'archivio: `a0b04ae0b5e3c8d8b8286453e7b4c31ba6954971`, branch `main`, rilevato il 17 novembre leggendo HEAD e la relativa ref. Non è stata verificata l'uguaglianza tra working tree archiviato e commit. Branch e commit della repository locale attuale dell'utente restano da registrare.
- Stato del codice: nessuna modifica al software eseguita in questa ricognizione.
- Primo intervento: completare il censimento delle rimozioni e degli accorpamenti; preservare esplicitamente la calibrazione.
- Riferimento di verifica: controllo sintattico completato; test numerici ancora da eseguire in un ambiente con le dipendenze necessarie.

## 11. Uso con Git

Creare un branch dedicato dalla revisione locale che si vuole usare come base. Prima di iniziare, controllare lo stato della directory di lavoro: modifiche non ancora committate non diventano automaticamente un riferimento riproducibile creando il branch.

```bash
git status --short
git switch -c refactor/continuous-development
git rev-parse HEAD
```

Conservare una copia di questo documento nel repository come `REFACTORING.md`, aggiornandola con la revisione di partenza e poi con ogni intervento. Usare commit circoscritti; niente duplicati dei moduli per conservare versioni precedenti. Una chat nuova deve ricevere codice e registro dell'ultima revisione integrata.

## 12. Censimento di coordinamento — 17 novembre 2026

### Base effettivamente letta

Il piano corrente letto corrispondeva alla versione 1. L'unica versione del software disponibile per questa ricognizione è l'archivio del 16 novembre già identificato dal suo SHA-256. Tutti i 105 file Python della copia estratta sono stati confrontati byte per byte con i corrispondenti file nell'archivio: nessuna differenza. Non è stato acquisito un nuovo branch o archivio successivo.

La metainformazione Git presente nell'archivio indica `main` a `a0b04ae0b5e3c8d8b8286453e7b4c31ba6954971`. Questo identifica il riferimento Git archiviato, non certifica che il working tree fosse pulito né identifica il branch di sviluppo locale eventualmente creato dopo il caricamento. Finché non è disponibile quella revisione, il censimento vale per l'archivio esaminato.

### Classificazione dei percorsi

La colonna stato distingue configurazione corrente, disponibilità nel codice e ruolo scientifico. «Attivo» qui descrive la configurazione e le chiamate lette staticamente; non significa eseguito con successo su dati sperimentali.

| Percorso | Ingresso o componenti | Stato nell'archivio | Decisione |
|---|---|---|---|
| Lettura e sincronizzazione | `data_io`, `build_time_paired_waveform_mech_table`, `select_mechanical_records` | Percorso ordinario prima della preselezione | Conservare e rendere condivisibile |
| Preselezione ed esportazione | `adaptive_preselection.select_and_export`, `process_uw_file` | Configurato con `enabled=True`, `export_only=True`; termina il workflow quando restituisce la selezione | Conservare; rendere esplicita l'uscita prima dei calcoli |
| Ispezione del dato selezionato | `mechanical_inspection`, `visual_ispection_standard`, `wave_difference_preinversion` | Richiamabile dal principale; segue la preselezione e non è raggiunto se quella esporta e termina | Conservare l'identità del dato usato nell'inversione |
| Ricerca globale standard | `global_search_homogeneus`, `global_search_run` | Presente; nel percorso ordinario segue i passaggi precedenti | Consolidare l'orchestrazione senza equiparare modelli fisici diversi |
| Ricerca con densità fisica | `search_joint_impedance_material`, `impedance_material_search_run` | Opzione abilitata, ma non raggiunta dopo l'uscita `export_only` | Conservare |
| Confronto elastico senza damping | `search_elastic_material`, confronto elastic/KV | Opzionale, non abilitato nella configurazione letta | Conservare come confronto scientifico |
| Locale dei materiali | `local_refine_waveform`, `run_local_inversion`, `material_optimizer`, `material_parameters`, `density_inversion` | Configurati `material_search`, L-BFGS, coordinate `modulus_viscosity`, `invert_density=True`; non raggiunti dopo l'uscita di preselezione | Percorso principale da consolidare |
| Sequenza adattiva e riuso | `adaptive_sequence`, `adaptive_diagnostics`, `adaptive_reuse` | Modalità configurata `sequential`; contiene aggiornamenti e riuso del modello | Conservare; distinguere selezione dal criterio di convergenza dell'ottimizzatore |
| Inversioni indipendenti e worker | `adaptive_independent`, scheduler nel principale | Modalità alternativa; `independent` non selezionata | Conservare fino a decisione sul workflow; non è una copia equivalente della continuazione sequenziale |
| Restart | `orchestration_restart`, resume di sequenze e stato compatto | Resume abilitato; continuazione esplicita della stessa onda disabilitata | Conservare le modalità richieste e i controlli di coerenza |
| Forward e aggiunto correnti | `fd1d`, configurazione `effective_surface/free/body_force/velocity` | Operatore configurato per DDS | Conservare e verificare durante separazione del calcolo |
| Forward e aggiunto storici | `legacy_stack`, wrapper `pseudospectral_1D_damped`, operatori storici | Ramo storico ancora collegato ad altri percorsi, inclusa la calibrazione | Non rimuovere in blocco |
| Calibrazione da registrazione omogenea | `identify_effective_source_wavelet`, `source_amplitude`, validazione reference | Workflow separato; nel principale `calibrated_source_path` è `None` | Conservare e sviluppare |
| Inversione STF e sorgente/ricevitore | `run_local_stf_inversion`, `run_local_source_receiver_inversion` | Funzionalità protette; richiedono attualmente la configurazione dell'aggiunto storico | Conservare; migrazione all'operatore desiderato come intervento scientifico distinto |
| Scansione guadagno e riferimento | `source_gain_scan`, `source_receiver_simulation_parameters_patched_v3.py` | Percorsi opzionali/separati | Censire le primitive duplicate senza cancellare la calibrazione |
| Ricerche cinematiche e di spessore | `velocity_contrast`, `gouge_thickness`, `joint_kinematic` e rispettive ricerche nel principale | Diagnostiche opzionali non abilitate | Conservare fino a decisione di merito; non dedurre inutilità dai flag |
| Dentini | `teeth_bank*`, `teeth_continuous*`, `teeth_formula` | Percorsi sperimentali opzionali; non selezionati nella run configurata | Conservare e isolare; non riattivarli implicitamente |
| Analisi e grafici | Mappe di simulazioni/profili, PCA, script ODE, `plotting`, `kinematic_velocity` | Programmi separati e diagnostica riutilizzata | Accorpare letture e primitive comuni dopo confronto dei prodotti |
| Verifica | 22 file di test, `validation/reference`, `validation/synthetic` | Infrastruttura presente; non eseguita in questo runtime | Conservare e utilizzare per gli interventi pertinenti |

### Vincolo aggiuntivo emerso sulla calibrazione

Entrambi i metodi protetti chiamano `_require_legacy_adjoint_configuration`, che ammette l'operatore storico con `legacy_fixed`, `legacy_increment` e campionamento dello spostamento. Non sono dunque già adattati alla configurazione `effective_surface/free/body_force/velocity` usata per il locale dei materiali. Conservazione del codice e verifica della futura calibrazione sono due impegni distinti. Il ritiro dell'aggiunto storico deve attendere la migrazione dei suoi utilizzatori.

### Candidati alla semplificazione, senza eliminazioni eseguite

| Gruppo | Evidenza | Trattamento |
|---|---|---|
| Vecchio obiettivo interamente commentato | `forward_modeling.py`, blocco tra l'obiettivo attivo e `select_cross_talk_candidate` | Prima pulizia senza effetto sui simboli pubblici |
| Commenti obsoleti nel principale | Densità detta fissa con `invert_density=True`; gamma=1 detto solo L2; descrizione fissa di tre catene con parametri a 1 | Correggere senza cambiare valori o algoritmi |
| Funzioni senza riferimenti interni rilevati | `load_pickle_log`, `plot_with_windows`, `_pre_echo_normalization_interval`, `_profiled_material_metric`, `_parameter_bounds`; sette helper di derivate/padding in `forward_modeling` | Candidati successivi; verificare import wildcard, riferimenti dinamici e usi esterni prima di rimuovere simboli |
| Strati di adattatori dell'ottimizzatore | Definizioni ripetute di `settings`, `make_optimizer` e funzioni di policy, con alias che ne conservano parte del comportamento | Consolidare; non cancellare semplicemente le prime definizioni |
| Vecchi aggiornamenti locali | Rami joint/alternating/cross_talk e monitor precedenti accanto a material_search | Ritirare per il locale dei materiali dopo confronto di restart e test; non estendere la rimozione ai metodi di calibrazione |
| Primitive di ampiezza ripetute | `fit_trace_scale` nel calcolo centrale e nello script di riferimento | Confrontare maschere e vincoli sul segno prima dell'unificazione |
| Copie e materiale generato | Otto `.bak`, bytecode, cache, documentazione compilata | Pulizia separata di distribuzione; conservare la storia Git |

### Verifiche di questa sessione

- Piano corrente letto integralmente, versione di partenza 1.
- SHA-256 dell'archivio riconfermato e 105 file Python estratti identici ai file archiviati.
- Parsing AST ripetuto sui 105 file: nessun errore sintattico.
- Riletti configurazione, uscite anticipate, selezione dei percorsi globali/locali e vincoli dei metodi di calibrazione.
- Ricerca AST di nomi caricati, attributi, import espliciti e chiavi stringa esatte per i candidati elencati: nessun riferimento interno rilevato per quelle funzioni. Non è una prova di assenza di utilizzatori esterni.
- `pytest`, `h5py` e `numba` risultano ancora assenti nel runtime; nessun nuovo test numerico eseguito.
- Nessuna modifica al software; aggiornato soltanto questo piano/registro. Nessuna revisione di codice integrata.

## 13. Registro degli interventi

### C000 — censimento iniziale

- Stato: completato sull'archivio disponibile.
- Responsabile: chat 1, coordinamento e censimento.
- Base: archivio del 16 novembre, SHA-256 riportato sopra; HEAD archiviato `a0b04ae0b5e3c8d8b8286453e7b4c31ba6954971`, working tree rispetto al commit non verificato.
- Esito: percorsi classificati nella sezione 12; calibrazione protetta e dipendenza dall'operatore storico registrata.
- Modifiche al software: nessuna.
- Revisione integrata: nessuna.

### R001 — rimozione del vecchio obiettivo commentato e correzione dei commenti obsoleti

- Stato: R001 chiuso il 18 novembre 2026. Revisione indipendente superata e applicazione locale confermata dall'utente con corrispondenza degli hash finali; commit locale `99b4451dabb982858d246e5613af8453754287b4` sul branch `refactor/continuous-development`.
- Responsabile: chat 3, calcolo scientifico e calibrazione. Revisione successiva: chat 4.
- Base per l'analisi: archivio identificato sopra. Prima di applicare la modifica nella repository dell'utente, registrare branch/commit e verificare che i due file corrispondano alla base o rileggere il diff intervenuto.
- File coinvolti: `lab_uw/forward_modeling.py`, `local_optimization_FWI_velocity_1D.py`.
- Obiettivo: togliere la copia commentata di `relative_waveform_objective`; correggere i commenti sulla semantica di gamma, sull'opzionalità della densità locale e sulle catene di continuazione.
- Comportamento atteso: nessuna variazione di istruzioni eseguibili, docstring, firme, valori della configurazione, output o checkpoint.
- Vincoli: non toccare i due metodi di calibrazione, l'obiettivo attivo, il supporto storico, i rami degli ottimizzatori o le funzioni candidate ma prive di riferimenti.
- Controlli richiesti: diff limitato a commenti e righe vuote; uguaglianza degli AST prima/dopo senza attributi di posizione; uguaglianza dei token eseguibili ignorando commenti e newline non significative; parsing dei file; nessun file Python aggiunto. Non introdurre nuovi test per questa pulizia.
- Consegna: diff/patch identificato rispetto alla base, elenco dei commenti rimossi/corretti, righe prima/dopo e risultato dei controlli.
- Integrazione: registrare commit soltanto dopo la verifica. Fino ad allora nessun intervento dipendente deve assumere la modifica presente.
- Modifiche consegnate: rimosso soltanto il blocco commentato della vecchia `relative_waveform_objective`; corretti nel principale i commenti su catene/chunk, densità opzionale e gamma. Nessuna modifica scientifica, spostamento di codice o rimozione di simboli eseguibili.
- Base verificata: SHA-256 dell'archivio identico a quello censito; i due file iniziali sono stati letti direttamente da tale archivio. Branch/HEAD archiviati confermati (`main`, `a0b04ae0b5e3c8d8b8286453e7b4c31ba6954971`); nessun accesso alla repository corrente dell'utente. La patch è riferita al working tree archiviato, senza assumere che coincida con quel commit.
- Controlli eseguiti: diff limitato a commenti e righe vuote; uguaglianza degli AST senza posizioni e dei token eseguibili in entrambi i file; parsing dei 105 file Python; gli altri 103 file Python identici byte per byte; nessun file Python aggiunto o eliminato. `git apply --check` riuscito sulla base; applicazione effettiva in copia temporanea e confronto byte per byte con i due file consegnati riusciti.
- Righe prima/dopo: `lab_uw/forward_modeling.py` 3920 → 3784; `local_optimization_FWI_velocity_1D.py` 5644 → 5643.
- Preservati: docstring, firme, configurazione, obiettivo attivo, L-BFGS e salvaguardie, aggiunto, supporto storico, metodi `run_local_source_receiver_inversion` e `run_local_stf_inversion`. Nessuna assunzione introdotta sulla separabilità delle risposte PZT.
- Controlli numerici: non eseguiti, poiché R001 modifica esclusivamente commenti e la scheda prescrive i controlli di identità sopra indicati, senza nuovi test. Questa consegna non certifica la validità numerica preesistente di forward, gradienti, inversione o calibrazione.
- Consegna: pacchetto `lab_UW_R001.zip` con i due file modificati nelle posizioni originali, `R001.patch`, esiti e hash in `R001_checks.json`, relazione `R001_report.md` e copia del registro come `REFACTORING.md`.
- Esito della revisione: tutti i controlli prescritti ripetuti dalla chat 4 e superati; dettagli e identificativi nella verifica qui sotto. Nessuna correzione al codice o alla patch richiesta.
- Revisione integrata localmente: `99b4451dabb982858d246e5613af8453754287b4`, branch `refactor/continuous-development`, titolo `Remove obsolete commented objective and correct configuration comments`. Identificativo e output Git comunicati dall'utente; nessun accesso diretto alla repository locale e nessun push remoto attestato.
- Passo successivo: R001 non richiede ulteriori correzioni o applicazioni. Gestire separatamente la pulizia locale dei backup e la possibile rinomina indicate sotto; la chat 1 definirà il successivo intervento strutturale dalla revisione integrata.

Messaggio operativo da inviare alla chat 3, insieme al codice e al piano aggiornati:

> Implementa esclusivamente R001 della sezione 13 di REFACTORING.md. Rimuovi la vecchia relative_waveform_objective interamente commentata e correggi i commenti obsoleti indicati nel principale. Mantieni identici AST e token eseguibili dei file e non cambiare docstring, parametri o funzionalità. Non toccare run_local_source_receiver_inversion, run_local_stf_inversion o i loro supporti. Consegna il diff rispetto alla base identificata e l'esito dei controlli richiesti. Se la revisione fornita differisce dall'archivio censito, verifica prima la corrispondenza dei blocchi interessati.

### Verifica indipendente R001 — 18 novembre 2026, chat 4

- **Esito finale: revisione superata e applicazione locale registrata; R001 chiuso.** La verifica è stata eseguita sui byte dell'archivio iniziale e della consegna allegata, senza usare come prova i soli esiti dichiarati nella consegna. Non è stata avviata un'altra modifica del software.
- Registro usato: versione corrente 3 di `refactoring_plan.md`, inclusa la sezione 14. La copia `REFACTORING.md` dentro la consegna è un'istantanea precedente; non sostituisce questo registro corrente e non va usata per sovrascriverlo.
- Archivio iniziale: `lab_UW.zip`, SHA-256 riconfermato `2ca247863dc063b59a5eaab53a12773f720d69d9caf51d6a75e3bfb2db99fd28`. HEAD e ref archiviati confermano `main` a `a0b04ae0b5e3c8d8b8286453e7b4c31ba6954971`. Non è stata verificata l'uguaglianza del working tree archiviato con il contenuto del commit; la base della patch resta il working tree archiviato.
- Consegna verificata: `lab_UW_R001.zip`, SHA-256 `c80c39d759dc74383d47860757560aba70e5b45106c08ec7124c1915338ad183`; `R001.patch`, SHA-256 `72f2fc485aecb3079ea9a384ccfdf1325bcfdb9652877ae8d95782addad717cd`.

| File | SHA-256 della base archiviata | SHA-256 dopo R001 | Righe prima → dopo |
|---|---|---|---|
| `lab_uw/forward_modeling.py` | `e07eee908dbbb9fc30c0cef83c71af7ee4e5a5c3c0515522de7a6aa7bac2b6ef` | `ba0a7e291fd68ffd7e82136ada470a5809aa0e717cf68b2511a7ee29a947a8ee` | 3920 → 3784 |
| `local_optimization_FWI_velocity_1D.py` | `536ee4034db45af2f43f6775e7b0f013e6fcefc2f63214ec2194399051ab8aef` | `0858ad9312359909e1e68d13e305b1fbca6e01122a0584707c5dfcdd21715886` | 5644 → 5643 |

Controlli ripetuti ed esito:

- Diff riesaminato: esclusivamente commenti di riga e righe vuote. Rimossa la sola copia commentata dell'obiettivo; le tre correzioni del principale descrivono catene/chunk, densità opzionale e la penalità spettrale dell'obiettivo attivo. Nessuna modifica a istruzioni, docstring, firme o valori.
- AST prima/dopo identici senza attributi di posizione, con acquisizione anche dei type comment; token identici per tipo e testo ignorando soltanto `COMMENT` e `NL`. Conservati nel confronto `NEWLINE`, `INDENT`, `DEDENT` e gli altri token.
- Parsing riuscito per tutti i 105 file Python prima e dopo l'applicazione. Nella copia ottenuta applicando la patch sono cambiati soltanto i due file assegnati; gli altri 103 sono identici byte per byte. Nessun file Python aggiunto o eliminato; la consegna contiene solo i due file Python previsti e non aggiunge test o varianti dei moduli.
- `git apply --check` riuscito su una copia estratta della base; applicazione effettiva riuscita. Entrambi i file prodotti sono identici byte per byte ai file della consegna e agli hash dichiarati in `R001_checks.json`.
- Le definizioni delle funzioni dei due file restano identiche nel sorgente, inclusi l'obiettivo attivo, `run_local_source_receiver_inversion`, `run_local_stf_inversion` e `_require_legacy_adjoint_configuration`. Il ritiro riguarda un duplicato commentato, non una definizione eseguibile. Nessuna nuova duplicazione di funzioni o modulo introdotta.
- Coerenza dei chiamanti e dei contratti: AST invariati in tutti i file Python, funzioni dei due file identiche nel sorgente e moduli chiamanti non modificati. Nessun cambio di nome, firma, import, chiave di configurazione o accesso ai risultati introdotto. I commenti nuovi sulle catene e sui chunk sono coerenti con `_build_local_inversion_lanes`, `_chunk_local_inversion_lane` e `_run_parallel_local_inversions`.
- Ambito scientifico, restart e output: nessuna istruzione dell'obiettivo, del forward, dell'aggiunto, del L-BFGS, delle finestre, della calibrazione, del salvataggio o del ripristino è stata modificata. `gamma=0` resta senza penalità spettrale aggiuntiva; non viene introdotta alcuna separabilità delle risposte PZT. Questo è un riscontro statico dell'assenza di modifiche eseguibili, non un test numerico o una prova di restart.

Controlli non eseguiti e limiti:

- Nessuna simulazione, inversione, prova di gradiente, calibrazione, lettura di checkpoint o confronto degli output su dati sperimentali eseguito. La scheda R001 e la sezione 14 prevedono per questa pulizia i controlli di identità sopra ripetuti; non richiedono nuovi test. Non si dichiara equivalenza numerica sulla sola sintassi né si certifica la correttezza scientifica preesistente. Le posizioni delle righe successive alla rimozione cambiano, anche nei traceback.
- Base locale prima di R001: l'utente ha fornito l'output di `sha256sum` dei due file e di `git rev-parse HEAD`. Entrambi gli hash coincidevano esattamente con la colonna della base archiviata; HEAD locale comunicato: `860ab04d5ef99da9cac3a82cace8090684afe8e2`. La corrispondenza è accertata per i due file sulla base dell'output comunicato, senza accesso diretto al checkout; non implica identità dell'intero repository o uguaglianza con il commit archiviato. La differenza tra HEAD locale e HEAD archiviato non impedisce R001 sui due file identici.
- Applicazione locale: l'utente ha confermato che i due hash finali coincidono con quelli attesi dopo R001 e ha fornito l'output del commit, di `git rev-parse HEAD`, di `git branch --show-current` e di `git status --short`. Il commit `99b4451dabb982858d246e5613af8453754287b4` sul branch `refactor/continuous-development` contiene due file, 9 inserimenti e 146 rimozioni: 136 righe rimosse da `forward_modeling.py` e 19 righe interessate nel principale. Il riepilogo è coerente con la patch verificata. Nel successivo stato Git i due file R001 non risultano modificati. Non è stato acquisito direttamente l'oggetto commit locale: l'integrazione è registrata sulla base degli output e della conferma degli hash forniti dall'utente.

Chiusura della revisione: nessun difetto rilevato nel perimetro R001; consegna approvata senza modifiche. Chiusura dell'integrazione locale: registrata con il commit `99b4451dabb982858d246e5613af8453754287b4`, sulla base delle conferme e degli output dell'utente. Nessun intervento strutturale successivo assegnato in questa verifica.

### Modifiche locali separate da R001 — stato comunicato il 18 novembre 2026

- Gli otto file `.bak` già censiti sono stati rimossi per decisione esplicita dell'utente e risultano inclusi nel commit locale R002 `ca777e4309c4baad897b4b79e1b24165a10764ab`, secondo l'output Git comunicato. Revisione finale R002 completata; intervento chiuso come registrato nella scheda sotto.
- Risultano anche la cancellazione di `source_receiver_simulation_parameters_patched_v3.py` e la presenza del file non tracciato `source_receiver_simulation_parameters.py`. La possibile rinomina non è parte di R001; identità del contenuto e riferimenti al vecchio nome restano da controllare prima di integrarla. Il percorso di calibrazione va conservato.
- `refactoring_plan.md` risulta ancora non tracciato nel checkout locale. Questo registro aggiornato va riportato nella copia locale prima di registrarlo in Git, preservando eventuali annotazioni locali. Nessuna di queste modifiche residue è dichiarata integrata dal solo commit R001.

### R002 — rimozione dei backup di sviluppo e regola di esclusione

- Stato: R002 chiuso il 18 novembre 2026. Revisione della chat 4 superata sulla base del diff e degli output locali forniti dall'utente; commit locale `ca777e4309c4baad897b4b79e1b24165a10764ab`, branch `refactor/continuous-development`.
- Base: R001 chiuso al commit locale `99b4451dabb982858d246e5613af8453754287b4`, branch `refactor/continuous-development`.
- Responsabilità: coordinamento chat 1; esecuzione locale dell'utente, con supporto chat 2 se necessario; verifica e chiusura chat 4. Nessun nuovo ZIP necessario.
- Obiettivo: rimuovere i file ordinari con suffisso `.bak` dal sorgente di lavoro del repository e ignorare le nuove copie tramite `*.bak` in `.gitignore`.
- Inventario di riferimento, percorsi relativi alla radice della repository:

```text
lab_uw/adaptive_independent.py.before_no_forward_c70e62ae5191.bak
lab_uw/adaptive_sequence.py.before_density_5f38da46c80f.bak
lab_uw/adaptive_sequence.py.before_no_forward_cc3ac4f11b1e.bak
lab_uw/fd1d.py.before_density_cad8906c97b6.bak
lab_uw/forward_modeling.py.before_density_7bffec7a6758.bak
lab_uw/kinematic_velocity.py.before_density_kinematics_0b091cdaceb4.bak
lab_uw/material_optimizer.py.before_density_6cabde70c4d0.bak
lab_uw/material_parameters.py.before_density_291bbd352ce4.bak
```

- Correzione di `.gitignore`: sostituire la regola letterale `.bak` con `*.bak`; mantenere le altre regole. Verificare il contenuto corrente del file locale prima dell'edit.
- Confini: nessuna modifica ai file Python, alla calibrazione, agli algoritmi, ai dati, ai formati dei risultati o alla cronologia Git. Non operare sulla directory interna `.git`, sugli archivi storici già consegnati o sulle directory esterne degli esperimenti.
- Riferimenti rilevati: nessun riferimento ai nomi degli otto backup di sviluppo nel codice ispezionato. Sono invece presenti quattro punti in `adaptive_independent.py` e `adaptive_sequence.py` che generano backup runtime dei checkpoint con suffissi `.incomplete_tail_…bak` e `.before_policy_…bak`. Conservare queste salvaguardie: il presente intervento rimuove le copie presenti e ne impedisce il versionamento, non disabilita il recupero dei checkpoint. Nessun backup runtime di questo tipo è presente nell'archivio censito.
- Esclusioni dal commit: possibile rinomina di `source_receiver_simulation_parameters_patched_v3.py`, altri cambiamenti locali e modifiche non pertinenti al piano. Non usare `git add -A`.
- Controlli: elenco delle rimozioni, diff preparato limitato a backup e `.gitignore`, assenza di ulteriori `.bak` nel sorgente di lavoro, verifica della regola con `git check-ignore --no-index lab_uw/example.bak`. Nessun test numerico o nuovo test necessario.
- Commit locale comunicato: `ca777e4309c4baad897b4b79e1b24165a10764ab`, branch `refactor/continuous-development`, titolo `Remove development backups and ignore bak files`. L'output riporta 9 file modificati, 1 inserimento e 6970 rimozioni, con cancellazione esplicita degli otto backup dell'inventario. Nessun accesso diretto all'oggetto commit locale; nessun push attestato.
- Verifiche eseguite dalla chat 4: l'elenco completo del commit fornito dall'utente contiene soltanto `.gitignore` modificato e gli otto backup dell'inventario cancellati. Il diff di `.gitignore` mostra la sola sostituzione di `.bak` con `*.bak`, con aggiunta del newline finale. Le 6969 righe dei backup nell'archivio iniziale più la riga sostituita in `.gitignore` corrispondono alle 6970 rimozioni e all'unico inserimento del commit. Nessun file Python operativo modificato. L'ultimo stato Git fornito riporta ancora la possibile rinomina dello script e il piano non tracciato, estranei al commit di pulizia.
- Regola di esclusione verificata: l'output locale di `git check-ignore -v --no-index lab_uw/example.bak` è `.gitignore:139:*.bak lab_uw/example.bak`. La regola pertinente risulta applicata; il controllo non richiede la creazione del file di esempio.
- Controllo dei residui: `rg` non era disponibile nel computer dell'utente e il tentativo di installazione tramite Snap non è riuscito. Non era necessario installarlo per R002. Il controllo è stato sostituito con `find . -path './.git' -prune -o -type f -name '*.bak' -print`; alla richiesta di confermare il completamento senza errori e senza file elencati, l'utente ha confermato che termina senza errori, senza segnalare residui. Esito locale accettato per la chiusura; nessuna scansione eseguita direttamente dalla chat sul computer dell'utente.
- Limiti della verifica: commit, diff e controlli locali acquisiti tramite gli output e le conferme dell'utente, senza accesso diretto al repository. Nessuna modifica agli algoritmi o alle salvaguardie runtime dei checkpoint inclusa nel commit. Nessun nuovo test o test numerico richiesto o eseguito per questa pulizia; non viene dichiarata validazione numerica del software.
- Revisione integrata: `ca777e4309c4baad897b4b79e1b24165a10764ab`; verifica conclusa e R002 chiuso, senza correzioni aggiuntive. Non riapplicare la rimozione e non creare un secondo commit identico. La possibile rinomina dello script di calibrazione resta fuori da R002.

Procedura locale conservata come traccia dell'intervento già concluso; non ripeterla per R002. Comandi di preparazione:

```bash
git status --short
git add -u -- '*.bak'
git add -- .gitignore
git diff --cached --name-status
git diff --cached --stat
git check-ignore --no-index lab_uw/example.bak
```

Se l'indice contiene soltanto le rimozioni dei backup e la correzione della regola:

```bash
git commit -m "Remove development backups and ignore bak files"
git rev-parse HEAD
git status --short
```

### C001 — organizzazione per responsabilità dei 35 moduli

18 novembre 2026, chat 1. Stato: **proposta documentata; nessuna modifica ai sorgenti**. Ricontati 35 moduli funzionali più `__init__.py` nella base archivio + R001. Sostituita la struttura generica della sezione 3 con destinazioni per tutti i file, accorpamenti/separazioni, regole di dipendenza e ordine di migrazione. Registrati nella stessa `mappa_lab_UW.json` i dettagli per file e le cautele. R001 e R002 rimangono chiusi; nessun R003 assegnato. Verifica svolta: copertura esatta dei 35 nomi e coerenza delle destinazioni; nessun test numerico eseguito per questa modifica documentale.

### R003 — estrazione delle funzioni obiettivo da forward_modeling

- **Intervento e stato:** scheda definita e assegnata alla chat 3 il 18 novembre 2026, su richiesta dell’utente di iniziare dal materiale di forward modeling. Implementazione completata dalla chat 3, revisione indipendente della chat 4 superata senza correzioni e applicazione locale attestata dall'utente. R003 chiuso al commit `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb` sul branch `refactor/continuous-development`. Sostituisce la priorità proposta per le finestre; non assegna l’intera riorganizzazione di `forward_modeling.py` in una sola modifica.
- **Branch e commit di partenza:** `refactor/continuous-development`; ultima revisione integrata attestata nel registro: `ca777e4309c4baad897b4b79e1b24165a10764ab`. All’avvio la chat 3 deve registrare HEAD, stato dei file interessati e ogni correzione successiva della chat 4. Il contesto contiene una segnalazione recente di errore nella selezione dei dati, con traceback incompleto: causa e correzione non sono state verificate qui. Eventuali correzioni di quel problema restano distinte da R003 e diventano parte della base se già integrate.
- **Base effettivamente esaminata nel coordinamento:** archivio originale con R001 applicato ai due file verificati. SHA-256 di `lab_uw/forward_modeling.py`: `ba0a7e291fd68ffd7e82136ada470a5809aa0e717cf68b2511a7ee29a947a8ee`. R002 non modifica Python. Se il file corrente differisce, esaminare il diff e adattare l’estrazione alla versione corrente; non sovrascriverlo con la copia dell’archivio.
- **Archivio operativo disponibile per R003:** `lab_UW_current.zip`, identità condivisa `libfile_071b2d5373a08191b8fc64738d82702a`, caricato dall’utente nella chat 3 e reperito dalla chat 1. Usare questo snapshot per l’implementazione e per la revisione; l’archivio originale + R001 resta la base del precedente censimento, non sostituisce il working tree corrente. La chat 3 registra SHA-256 e contenuti effettivi alla lettura. La chat 4 recupera lo stesso archivio e la patch consegnata, senza un nuovo caricamento manuale della base.
- **Obiettivo e comportamento atteso:** creare `lab_uw/inversion/objective.py` come modulo importabile autonomamente per confrontare due tracce, senza importare solver, geometrie, dati sperimentali o grafica. Un’unica implementazione per funzione, firme, default, campi restituiti e numeri invariati. L’estrazione alleggerisce il contenitore forward ed elimina la necessità di importarlo per una semplice valutazione del misfit.
- **Chat responsabile:** chat 3, calcolo scientifico e calibrazione. Revisione indipendente e chiusura nella chat 4. La chat 2 non sviluppa modifiche concorrenti sugli stessi file per questa scheda.

#### Contenuto da trasferire

| Simbolo attuale | Destinazione |
|---|---|
| `_waveform_interval_indices` | `lab_uw/inversion/objective.py` |
| `relative_waveform_objective` | `lab_uw/inversion/objective.py` |
| `fit_trace_scale` | `lab_uw/inversion/objective.py` |
| `fit_spectral_amplitude_scale` | `lab_uw/inversion/objective.py` |
| `compute_log_spectral_amplitude_misfit` | `lab_uw/inversion/objective.py` |
| `compute_combined_initial_model_misfit` | `lab_uw/inversion/objective.py` |

Nella base letta sono sei definizioni per complessive 409 righe, esclusi spazi fra le funzioni. `_waveform_interval_indices` resta un helper interno; l’uso già presente in `density_inversion` va migrato esplicitamente, senza allargare o cambiare le convenzioni degli intervalli durante questo intervento.

Creare un `lab_uw/inversion/__init__.py` minimo se necessario. Il nuovo modulo richiede NumPy, `scipy.signal.windows.tukey` e le annotazioni già usate; nessuna dipendenza da `forward_modeling`, `UltrasonicModeler`, Matplotlib, I/O o workflow. Non introdurre classi o registri per questa estrazione.

#### File e chiamanti

| File/interfaccia | Modifica prevista |
|---|---|
| `lab_uw/forward_modeling.py` | Rimuovere le sei definizioni e importarle esplicitamente dal nuovo modulo. I vecchi nomi restano alias degli stessi oggetti per compatibilità, incluso l’helper privato già usato esternamente. Nessun wrapper numerico o seconda implementazione. |
| `lab_uw/density_inversion.py` | Importare scala e indici direttamente da `inversion.objective`. |
| `lab_uw/teeth_bank_search.py` | Migrare i soli import di obiettivo/scala; gli eventuali import di `UltrasonicModeler` restano al loro posto. |
| `lab_uw/source_gain_scan.py` | Migrare l’import dell’obiettivo; conservare la composizione e le scelte di scala esistenti. |
| `lab_uw/validation/synthetic/metrics.py` | Usare l’obiettivo dal nuovo percorso. |
| `local_optimization_FWI_velocity_1D.py` | Rendere espliciti gli import delle funzioni estratte effettivamente usate. Conservare i nomi attesi da `globals()` e dai consumatori del principale. La rimozione generale degli import wildcard è un altro intervento. |
| `tests/test_waveform_objective.py`, `tests/test_effective_surface_modeler.py` | Migrare gli import dei simboli estratti; le altre dipendenze e i test di cross-talk restano distinti. Registrare le asserzioni obsolete descritte sotto. |

Ricercare anche usi qualificati, import wildcard, namespace passati come dizionari e riferimenti nei test/documentazione della revisione corrente. I vecchi alias hanno una funzione di compatibilità: si potranno rimuovere solo in un successivo intervento che definisca la migrazione dell’API e verifichi chiamanti esterni e risultati serializzati pertinenti. Non aggiungere un `__all__` incompleto a `forward_modeling`: oggi il principale importa altri nomi da quel namespace.

#### Funzionalità e risultati da preservare

- La formula corrente è `J_gamma = ||d-p||² / ||d||² + gamma * D_f²`, con le convenzioni già implementate per i casi degeneri. `gamma=0` resta L2 quadratico relativo senza contributo spettrale aggiuntivo.
- `gradient_predicted` resta il gradiente di `0.5 * J_gamma`, con stessa finestra, taper e convenzione FFT. Conservare i campi restituiti, il comportamento per dati/predizioni nulli e gli errori attuali.
- Ogni funzione conserva i propri default e le opzioni di scala, inclusi i rami storici. L’esistenza di `fit_trace_scale` non autorizza nuove rinormalizzazioni DDS; l’estrazione non risolve né cambia le politiche di ampiezza discusse nella sezione 15.
- Finestre globale/locale e STF restano indipendenti. Non unificare in R003 le diverse implementazioni di indicizzazione o di misfit presenti nello script di calibrazione: richiedono confronto scientifico dedicato.
- `UltrasonicModeler`, forward, aggiunto, L-BFGS, `run_local_source_receiver_inversion` e `run_local_stf_inversion` conservano corpo, firme e supporti. `compute_misfit` resta il metodo attuale e usa l’obiettivo importato.
- `select_cross_talk_candidate`, grafica, shrink della griglia, `fd1d` e operatori storici non vengono redistribuiti in R003. Nessun cambio di layout dei checkpoint o delle righe di risultato.

#### Verifiche richieste e criterio di chiusura

1. Registrare il comportamento della revisione iniziale prima di modificarla. Confrontare prima/dopo valori e campi dell’obiettivo, gradiente sulla traccia e tutte le funzioni trasferite, con gli stessi ingressi: gamma 0/1/>1, taper nullo/non nullo, intervalli ammessi per ciascuna funzione, segnali nulli e bande frequenziali. Verificare anche che gli ingressi non subiscano nuove modifiche.
2. Controllare la derivata direzionale dell’obiettivo con differenze finite per gamma 0 e gamma positivo, rispettando il fattore 0.5; verificare separatamente la formula analitica L2 e un puro cambio d’ampiezza. Riutilizzare i test pertinenti; aggiungere solo la copertura mancante del nuovo confine.
3. In un processo nuovo, importare `lab_uw.inversion.objective` e verificare l’assenza di import del forward, di Matplotlib e dei lettori dati. Verificare che vecchi e nuovi percorsi espongano gli stessi oggetti funzione e che esista una sola definizione di ciascuna funzione estratta.
4. Eseguire i test pertinenti dell’obiettivo e del modello, inclusi i controlli disponibili sugli operatori sorgente/ricevitore. Con gli ingressi necessari disponibili, confrontare almeno un forward DDS e un caso block prima/dopo, conservando traccia, misfit e scala. Per i metodi di calibrazione non eseguiti, registrare il limite senza dichiararne verificata l’equivalenza completa.
5. La chat 4 rivede il diff, i chiamanti diretti e indiretti, la conservazione dei metodi protetti, il confronto con la base e l’assenza di cambi scientifici. Solo dopo integra e registra la revisione. La sola sintassi non basta per chiudere R003.

#### Disallineamenti dei test già presenti nella base

Nel coordinamento sono state eseguite esclusivamente le sei definizioni numeriche estratte tramite AST, con NumPy/SciPy, per controllare due asserzioni di `tests/test_waveform_objective.py`. Non è stata eseguita la suite, né l’import completo del pacchetto.

| Test | Riscontro prima della modifica |
|---|---|
| `test_profiled_scale_recovers_normalized_shape_objective` | Usa gamma predefinito 1 e attende `1-correlation²`, senza la penalità spettrale indipendente. Con gli ingressi del test: totale corrente `0.30920866525376445`, valore atteso dall’asserzione `0.3036293731082812`. |
| `test_spectral_phase_decomposition_is_exact` | Verifica ancora una decomposizione con gamma moltiplicato per il rapporto d’ampiezza. Totale corrente `0.22178330353308576`, valore atteso dall’asserzione `0.2094201431172178`. |

Questi due scarti sono antecedenti all’estrazione. La chat 3 deve riprodurli sulla revisione effettiva di partenza. Se presenti, adeguare esplicitamente le sole asserzioni obsolete alla formula corrente, separando nel resoconto manutenzione dei test e spostamento del codice. Per il primo test gamma 0 verifica il caso L2 profilato; per gamma positivo verificare l’aggiunta indipendente `gamma * D_f²`. Non cambiare l’obiettivo per soddisfare la vecchia decomposizione e non dichiarare superati i test senza eseguirli.

- **Codice da sostituire, accorpare o rimuovere:** le sei definizioni lasciano `forward_modeling.py` e hanno una sola sede nel modulo nuovo. I chiamanti interni migrano; gli alias di compatibilità restano. Nessuna eliminazione funzionale.
- **Modifiche consegnate:** pacchetto `lab_UW_R003.zip` con patch `R003.patch`, 11 file Python modificati/nuovi, relazione, manifest degli hash e script/log/snapshot di verifica. Sei funzioni trasferite testualmente in `lab_uw/inversion/objective.py`, alias identici mantenuti nel forward e chiamanti migrati; nessuna modifica alla formulazione o alle politiche di ampiezza. Due asserzioni obsolete adeguate separatamente e copertura aggiunta per il nuovo confine.
- **Controlli eseguiti ed esito:** prima della modifica, suite pertinente con import completi: 36 superati e 2 falliti, riproducendo gli scarti già censiti. Dopo estrazione e manutenzione esplicita dei test: 42 superati. Confronto esatto prima/dopo di 734 casi (701 valutazioni delle primitive, 8 forward DDS/block, 25 valutazioni di chiamanti), incluse scale, componenti, errori, gradienti e byte degli array; nessuna nuova mutazione degli ingressi. Dodici controlli direzionali di `0.5 * J_gamma`, errore assoluto massimo `2.9152776026553084e-10`, identici prima/dopo; sei controlli di puro cambio d’ampiezza. Import autonomo in processo nuovo senza forward/FD/geometria/Matplotlib/data_io; sei alias identici e vecchi riferimenti pickle delle funzioni risolti. Sorgenti e AST delle sei funzioni identici; altri corpi del forward invariati e altri chiamanti di produzione modificati soltanto negli import. Parsing di 108 file Python, 97 invariati byte per byte. Applicazione reale della patch alla base e confronto byte per byte riusciti, anche con `--whitespace=error-all`.
- **Controlli non eseguiti e limiti:** suite completa, inversioni DDS di produzione, campagne scientifiche di recuperabilità/risoluzione, calibrazioni complete STF/sorgente-ricevitore, restart da checkpoint sperimentali e forward da banca dentini. I brevi test locali esistenti non validano il workflow L-BFGS di produzione. Le diverse convenzioni degli helper spettrali storici sono conservate, non uniformate. Cambia il modulo di definizione delle funzioni; alias e vecchi riferimenti pickle sono verificati, non tutti gli usi esterni di introspezione. Nessuna separabilità PZT assunta. La segnalazione di errore nella preselezione resta distinta e non viene dichiarata risolta da R003.
- **Commit/revisione integrata:** `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb`, branch `refactor/continuous-development`, titolo `Extract waveform objectives into inversion module`; R003 chiuso. Commit attestato dall'output locale dell'utente dopo la revisione della patch SHA-256 `b29a057aea27c88917ecbaaad5bacdb2315093e756baabdf9a38da22474efe7c`; nessun accesso diretto all'oggetto commit e nessun push remoto attestato.
- **Passo successivo:** tornare alla chat 1 per definire il prossimo intervento dalla revisione R003 integrata, preservando e identificando le modifiche locali ancora non committate. Nessuna ulteriore applicazione o commit R003 richiesti; la separazione successiva di forward, inversione locale e grafica richiede una nuova scheda.

#### Base e consegna effettive — chat 3, 18 novembre 2026

- Snapshot corrente letto: `lab_UW_current.zip`, identità `libfile_071b2d5373a08191b8fc64738d82702a`, SHA-256 `506c1f4860b723a3576f71b505c077eb3eebf312a0a1a6867973a58e55354546`. Base della patch: questo working tree, non il solo commit dichiarato. Nessun checkout Git corrente completo disponibile; nessun commit o push R003 creato.
- Metadato `R003_BASE.txt`: branch `refactor/continuous-development`, HEAD `ca777e4309c4baad897b4b79e1b24165a10764ab`, principale modificato, vecchio script di calibrazione cancellato e nuovo nome non tracciato, piano locale non tracciato.
- Modifiche locali preesistenti conservate: identificativo esperimento/cartella di uscita, `signal_window_source="global"`, preselezione ed `export_only` disabilitati, formattazione della catena di preprocessing. Lo script rinominato è byte-identico al precedente script archiviato; R003 non ne modifica il contenuto. Non si attribuisce una correzione del traceback a questi soli riscontri.
- Righe: forward 3784 → 3375; nuovo obiettivo 427 righe incluse docstring/import/separatori, con 409 righe di definizioni trasferite identiche. Le implementazioni differenti dello script di calibrazione restano fuori dall’unificazione, come previsto dalla scheda.
- SHA-256 della patch: `b29a057aea27c88917ecbaaad5bacdb2315093e756baabdf9a38da22474efe7c`. Hash dei singoli file prima/dopo, ambiente e dettagli numerici in `R003_manifest.json`; confronto e comandi riproducibili in `R003_report.md` e `verification/`.
- Il pacchetto è una proposta parziale di codice per la chat 4. L’archivio condiviso `lab_UW_current.zip` non è sostituito: rimane il riferimento iniziale di questa revisione.

#### Revisione indipendente R003 — chat 4, 18 novembre 2026

**Esito finale: revisione superata senza correzioni; applicazione locale e commit registrati. R003 chiuso il 18 novembre 2026.**

Base e identificativi riconfermati:

- Recuperati lo stesso `lab_UW_current.zip` fornito alla chat 3 e la consegna `lab_UW_R003.zip`; non usato il vecchio archivio come sostituto del working tree corrente. SHA-256 della base `506c1f4860b723a3576f71b505c077eb3eebf312a0a1a6867973a58e55354546` e della consegna `259d3bc9ce318f09a863a878f81988108e58a4ea7e9c76b3133c9609f69c0c94` riconfermati.
- `R003_BASE.txt` conferma il branch e HEAD dichiarati dall'utente e le modifiche locali preesistenti già registrate sopra. Non è disponibile un oggetto Git locale corrente: la base verificata è lo snapshot, non una presunta directory di lavoro pulita al commit R002.
- La patch allegata a questa chat coincide byte per byte con `R003.patch` nella consegna; SHA-256 `b29a057aea27c88917ecbaaad5bacdb2315093e756baabdf9a38da22474efe7c`. Tutti gli hash iniziali dei file modificati coincidono con il manifest. Applicabilità controllata con `git apply --check --whitespace=error-all`, seguita da applicazione effettiva su copia isolata dello snapshot. Gli 11 file prodotti coincidono byte per byte con la consegna.

Controlli ripetuti dalla chat 4, con esecuzione nuova sulla base e sulla copia ottenuta applicando la patch:

| Controllo | Esito indipendente |
|---|---|
| Sei funzioni trasferite | Sorgente, AST, firme, default e docstring identici; una sola definizione per ciascun simbolo nel pacchetto, in `inversion/objective.py` |
| Altri corpi del forward | AST invariato escludendo le sole definizioni trasferite e l'import; verificata anche l'identità testuale dei metodi forward, misfit, inversione e dei due metodi protetti di calibrazione |
| Altri chiamanti di produzione | Cambiano soltanto gli import; nomi nel principale e chiavi usate tramite `globals()` preservati; nessun ulteriore chiamante da migrare rilevato |
| Inventario Python | 105 file iniziali, 108 finali; 11 nuovi/modificati, 97 identici; nessun file Python eliminato; parsing riuscito |
| Suite pertinente sulla base | 36 superati e 2 falliti, riprodotte le due asserzioni obsolete censite nella scheda |
| Suite pertinente dopo R003 | 42 superati, nessun fallimento; include il confine di import e i controlli pertinenti su modeler, FD, aggiunto, DDS, densità, diagnostica e orchestrazione locale |
| Confronti numerici prima/dopo | 734 casi identici esattamente: 701 delle primitive, 8 forward DDS/block e 25 dei chiamanti; 5147 nodi confrontati, inclusi valori, dtype e byte degli array, componenti, errori e scale; nessuna nuova mutazione degli ingressi |
| Derivate e ampiezze | Ripetuti 12 controlli direzionali di `0.5 * J_gamma` per gamma 0/1/3.5 e taper 0/0.2, errore assoluto massimo `2.9152776026553084e-10`; risultati prima/dopo identici. Superati anche i 6 controlli di puro cambio d'ampiezza |
| Confine di import e compatibilità | Import del nuovo modulo in processo nuovo senza forward, FD, geometria, Matplotlib o lettori dati; sei vecchi alias identici ai nuovi oggetti; vecchi riferimenti pickle delle funzioni risolti |
| Restart e output | Moduli di restart, ottimizzatore, sequenze, finestre e FD identici byte per byte; nessuna modifica ai formati o ai corpi dei metodi che li usano. Questo controllo e quello dei riferimenti pickle non equivalgono a un restart sperimentale completo |

Per ripetere le verifiche sono state installate soltanto nell'ambiente temporaneo della chat le dipendenze mancanti pytest/h5py/Numba/llvmlite e quelle necessarie a pytest; nessuna modifica a `pyproject.toml` o `poetry.lock`. Runtime: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0; versioni delle dipendenze scientifiche aggiunte uguali a quelle della consegna. Gli script di verifica consegnati sono stati letti e rieseguiti; i confronti usano snapshot rigenerati dalla chat 4, non i soli pickle o log forniti dalla chat 3. Il diff è stato inoltre rivisto per perimetro, chiamanti e conservazione dei metodi protetti.

La manutenzione delle due asserzioni obsolete è conforme alla scheda ed è distinta dallo spostamento del codice numerico: la formula non viene cambiata per ottenere il successo dei test. I forward numerici confrontati sono fixture sintetiche, con geometrie DDS e block e scala fissata/profilata già previste: non sono fit sperimentali o una dimostrazione di identificabilità. Non sono state eseguite suite completa, campagne di recuperabilità/risoluzione DDS, inversioni sperimentali di produzione, calibrazioni complete STF/sorgente-ricevitore, restart da checkpoint sperimentali o forward con banca dentini. Non si assume la separabilità delle risposte PZT. R003 preserva, ma non uniforma né valida in ogni caso, le convenzioni degli helper spettrali storici.

La segnalazione sul gate locale rimane distinta: in questa chat l'eccezione era stata riprodotta anche sull'archivio iniziale. Il chiamante della preselezione non fornisce il contesto richiesto da `_masks` nel ramo locale; prima della ricerca globale mancano inoltre il modello e le velocità dei gouge richiesti da quel ramo. R003 non modifica né risolve quel percorso; i flag cambiati dall'utente nello snapshot restano parte della base.

Procedura di integrazione locale conservata come traccia dell'intervento concluso; non ripeterla per R003. È stata indicata la verifica dell'applicabilità della patch alla directory corrente. Il principale conteneva già modifiche di configurazione prima di R003: evitare di includerle involontariamente nel commit dell'estrazione. Si può preparare l'indice con la sola patch mediante `git apply --cached --check` e poi `git apply --cached`, dopo avere controllato che l'indice non contenga cambi estranei; la patch va applicata separatamente anche al working tree. Se uno dei controlli fallisce, confrontare la revisione corrente senza forzare l'applicazione. La rinomina dello script e il piano locale non tracciato restano distinti dal commit del codice R003. Nessun commit o push effettuato dalla chat 4; nessuna nuova copia della patch o del software creata per la consegna.

#### Applicazione locale e chiusura R003 — chat 4, 18 novembre 2026

- L'utente ha comunicato il riepilogo dell'indice prima del commit: gli 11 file previsti, 556 inserimenti e 456 rimozioni, coerenti con la patch verificata. Il principale risultava `MM`: l'indice conteneva il solo import R003, mentre le modifiche di configurazione preesistenti rimanevano nel working tree. Possibile rinomina e piano locale erano fuori dall'indice.
- Successivamente l'utente ha fornito l'output di `git commit`, `git rev-parse HEAD`, `git branch --show-current` e `git status --short`: commit `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb`, branch `refactor/continuous-development`, titolo `Extract waveform objectives into inversion module`, 11 file modificati, 556 inserimenti e 456 rimozioni. I tre file nuovi sono `lab_uw/inversion/__init__.py`, `lab_uw/inversion/objective.py` e `tests/test_objective_imports.py`.
- Il successivo stato riporta soltanto il principale modificato nel working tree, il vecchio script di calibrazione cancellato e il nuovo nome non tracciato, più `refactoring_plan.md` non tracciato. Questo è coerente con il mantenimento delle modifiche preesistenti fuori dal commit R003. Non si dichiara pulito l'intero working tree e non si considera integrata la rinomina.
- La revisione e i controlli numerici della chat 4 riguardano la patch applicata allo snapshot fornito; l'integrazione locale è attestata dagli output comunicati dall'utente. Non è stato scaricato o ispezionato direttamente l'oggetto commit locale e non si dichiarano test aggiuntivi eseguiti sul computer dell'utente. Distinti il commit del codice e le impostazioni locali non committate presenti nello snapshot di verifica.
- Esito: R003 chiuso, senza correzioni necessarie dopo la revisione. Nessun secondo commit identico o nuova applicazione della patch richiesti. Il successivo intervento sarà definito dalla chat 1 dalla revisione identificata sopra; i limiti scientifici e di restart già registrati rimangono validi.

### C002 — controllo della chiusura R003 e avvio della transizione locale

18 novembre 2026, chat 1. Letto il registro alla versione 17: confermata la chiusura R003 e la revisione locale comunicata `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb`. Controllata la coerenza fra scheda, revisione indipendente e resoconto dell’applicazione locale: 11 file, 556 inserimenti, 456 rimozioni; 42 test pertinenti superati dopo la modifica e 734 confronti numerici esatti riportati dalla chat 4. Il coordinamento non ha rieseguito i test né ispezionato l’oggetto commit sul computer dell’utente. Restano i limiti già dichiarati, incluse prove sperimentali complete e restart. La mappa riportava ancora R003 assegnato: stato e destinazione corrente dell’obiettivo aggiornati sulla base del registro, senza riclassificare come già migrato il resto del forward.

Definito nella sezione 8 il primo avvio di Codex locale in sola lettura, con conservazione delle modifiche locali residue e preparazione delle istruzioni. Installazione, autenticazione e primo controllo sul computer dell’utente non ancora attestati. Nessun R004 assegnato, nessuna nuova modifica ai sorgenti e nessun commit creato in questa sessione.

### Passi successivi

R001, R002 e R003 sono chiusi. L’ultima revisione locale integrata attestata è `105bcf2caeb6e7845fa1387390ac8aa1bb0d2bdb`, branch `refactor/continuous-development`. Avvio e sandbox verificati nella sessione Codex locale del 18 novembre 2026, con lettura dello stato Git e scrittura dei soli documenti nel workspace autorizzato. Creato `AGENTS.md` nella radice. Verificato che la rinomina dello script di calibrazione conserva il contenuto della versione tracciata. Preservate le modifiche del principale, la rinomina e lo storico del piano locale. Nessun test o inversione eseguiti. R004 resta da assegnare. Consolidamento dei dati/configurazione, ritiro dei vecchi algoritmi e ulteriori separazioni del forward richiedono schede dedicate.

### R004 — estrazione degli helper grafici dell’inversione

- **Stato e base:** avviato con Codex locale su `refactor/continuous-development`, commit documentale `0c50801` sopra R003.
- **Perimetro:** trasferire `_local_inversion_plot_paths`, `_filename_decimal` e `_plot_local_misfit_history` da `lab_uw/forward_modeling.py` a `lab_uw/visualization/inversion.py`. Creare il sottopacchetto minimo e mantenere gli alias nel modulo di origine.
- **Usi e destinazione:** il forward DDS e l’inversione locale usano il formato decimale nelle etichette delle figure. L’inversione locale costruisce i percorsi per onda e modelli e traccia la storia dell’obiettivo. Il restart traccia la storia cumulativa già calcolata. Sono responsabilità di `visualization/inversion.py`, coerenti con la sezione 3.
- **Contratti:** preservare firme, nomi e percorsi, dati rappresentati, gestione della storia vuota e comportamento grafico. Conservare calcolo scientifico, inversioni e checkpoint.
- **Controlli previsti:** import e identità degli alias, chiamanti interni, nomi e percorsi, figure con backend non interattivo per storia vuota, un solo punto e più iterazioni. Revisione del diff prima dell’integrazione.
- **Modifiche consegnate:** le tre definizioni risiedono nel nuovo sottopacchetto `lab_uw.visualization`. I chiamanti in `forward_modeling.py` e `orchestration_restart.py` usano la nuova destinazione e i tre nomi originali in `forward_modeling.py` restano alias delle stesse funzioni.
- **Verifiche:** ricerca delle definizioni e dei chiamanti, import dei tre moduli e confronto di identità e firme degli alias. Con Poetry e Agg, superati i due test esistenti su percorsi e formattazione decimale. Il confronto con gli helper del commit di partenza ha confermato tre casi di percorso e dodici formati decimali. A `gamma=0` e `gamma=0.25`, sei PNG identici byte per byte per storie con un punto, con tentativi accettati e rifiutati e con storia cumulativa. Nei due casi vuoti non sono stati creati file. Verificata la chiusura delle figure.
- **Limiti:** nessuna inversione di produzione, ripresa completa da checkpoint o prova con backend interattivo.
- **Esito della revisione:** nessun problema rilevato. La revisione è stata statica, senza ripetizione indipendente dei test.
- **Stato finale:** R004 chiuso con il commit `Extract local inversion plotting helpers`.

### R005 — separazione dell’aggiornamento geometrico della griglia

- **Stato e base:** avviato con Codex locale su `refactor/continuous-development`, da `0d90007639d16615dc0bb74c4a50f7e803680eb6`. Le modifiche locali del principale e la rinomina dello script di calibrazione restano fuori dall’intervento.
- **Perimetro e chiamanti:** spostare `shrink_grid_if_gouge_shrinks` in `lab_uw/modeling/geometry.py`, come previsto dalla sezione 3. I quattro chiamanti diretti sono `run_local_inversion`, `run_local_source_receiver_inversion`, `run_local_stf_inversion` e `adaptive_reuse.reuse_without_forward`. Mantenere un alias in `forward_modeling.py`.
- **Contratti:** preservare firma, convenzioni geometriche, output, identità e mutazioni degli ingressi, errori e aggiornamenti dei chiamanti. Conservare discretizzazione, proprietà materiali, sorgente, ricevitore e politiche di inversione.
- **Casi registrati prima dello spostamento:** 24 chiamate dirette e 2 passaggi di riuso adattivo senza forward. Le chiamate coprono lunghezza invariata e redistribuita, soglia di tolleranza, crescita o arrotondamento senza contrazione, contrazione di uno o entrambi i gouge e contrazione con crescita dell’altro, minimo di un nodo, pareggi di arrotondamento, modalità legacy ed effective surface, snap disabilitato, damping assente, indici vuoti, chiavi mancanti, lunghezze incoerenti e indice di rimappatura fuori griglia.
- **Modifiche consegnate:** il nuovo sottopacchetto `lab_uw.modeling` contiene la definizione originale, trasferita senza modifiche. I tre metodi locali e il riuso adattivo chiamano la nuova destinazione. L’alias in `forward_modeling.py` punta allo stesso oggetto funzione. Verificato che `geometry` si importa senza caricare `forward_modeling`.
- **Verifiche ed esiti:** i 26 confronti prima/dopo rigenerati dopo il rilievo P2 hanno prodotto snapshot identici byte per byte (SHA-256 `d9d6a30e6a0eb26301a6fd1dac1b8897462685b22fa24939c6912995b20cbafe`). Il confronto copre tutti gli output, valori, forme e dtype degli array, riferimenti condivisi, stato degli ingressi, output a console e tipo e argomenti degli errori. Il riuso adattivo è stato esercitato con e senza contrazione, confrontando griglia, modello e densità, sorgente, ricevitore e diagnostica. Nella verifica iniziale, con backend Agg, sono passati 16 test esistenti in `test_gouge_thickness.py`, `test_dds_effective_surface.py` e `test_effective_surface_modeler.py`. Questi test non sono stati ripetuti per P2.
- **Provenienza del confronto P2:** gli snapshot iniziali, privi di metadati sufficienti a dimostrare la provenienza, sono sostituiti come evidenza dal confronto rigenerato. La base è stata estratta con `git archive` dal commit indicato nella scheda. Base e checkout corrente sono stati eseguiti in processi separati con il Python dell’ambiente Poetry in modalità isolata (`-I -B`), anteponendo la rispettiva radice al percorso d’importazione. I manifest separati registrano percorsi e SHA-256 dei 23 moduli `lab_uw` caricati dalla base e dei 25 caricati dal checkout, incluso `adaptive_reuse`. Ogni file della base è stato confrontato byte per byte con il blob del commit. Le 26 chiamate tracciate per processo, incluse le due dal riuso adattivo, eseguono rispettivamente la definizione in `forward_modeling.py` e quella in `modeling/geometry.py`, con lo stesso SHA-256 del sorgente della funzione (`ab01b0ad5f3f98eeb5441ddd01a5a961df3bf5c0df791c05f1cf2dfe9a88e87c`).
- **Limiti:** i confronti usano fixture sintetiche e il riuso senza propagazione. I due metodi legacy di calibrazione sono stati controllati nei punti di chiamata, senza eseguirli end-to-end. Nessuna inversione di produzione o ripresa completa da checkpoint.
- **Esito finale della revisione:** la revisione statica non ha rilevato regressioni. P2 è chiuso dopo la verifica dei manifest di provenienza, dei sorgenti della base e della traccia delle 26 chiamate per processo. La revisione si è basata sulle evidenze consegnate, senza ripetizione indipendente dei test o dei confronti numerici. Nessun rilievo aperto.
- **Stato finale:** R005 chiuso con il commit `Extract gouge grid updates into modeling geometry`.

### R006 — estrazione della catena dell’aggiunto storico

- **Base e perimetro:** `f16513c36ffd0626d736326a5a76b30ba905fa4f`. Trasferire in `lab_uw/modeling/legacy_adjoint.py` i nove helper di interpolazione del residuo, distribuzione sui nodi, operatore sulle mezze celle, ricorrenza aggiunta e gradiente nodale. Il modulo dipende solo da NumPy. I nomi in `forward_modeling.py` restano alias delle definizioni estratte.
- **Chiamanti e contratti:** conservare i corpi di `run_local_inversion`, `run_local_source_receiver_inversion` e `run_local_stf_inversion`, incluse convenzioni legacy, maschere, scale, contrazioni e shift STF. Wrapper FD, catena DDS corrente e altri helper restano fuori dall’estrazione. Le modifiche preesistenti del principale e la rinomina della calibrazione restano separate.
- **Controlli previsti:** confrontare firme, alias, output e mutazioni di tre fixture dirette e di un aggiornamento sintetico per ciascun metodo di calibrazione. Eseguire base isolata e checkout in processi distinti, con tracciamento del codice eseguito e provenienza separata dai risultati. Riutilizzare i test del percorso DDS.
- **Equivalenza verificata:** i nove sorgenti e l’intera classe `UltrasonicModeler` sono identici alla base. Verificate firme, identità degli alias e import autonomo del nuovo modulo. I cinque scenari hanno prodotto snapshot identici byte per byte (SHA-256 `b06d1d2303dba91d47e8f6bff7119924de1a3a86dcd257013e2cf3cc1a18e0b5`). Le fixture dirette coprono griglie temporali sfalsate, campioni fuori intervallo, modelli eterogenei, damping nullo e non nullo, estremi e condizioni terminali. Il confronto include valori, forme, dtype, stato degli ingressi e riferimenti condivisi. Entrambi i metodi di calibrazione hanno accettato l’unico passo sintetico, con maschere, scala, gradienti, proposte, tracce e stato finale identici. Il misfit passa da `0.0068306462` a `0.0054079506` per sorgente/ricevitore e a `0.0055260668` per STF.
- **Provenienza:** base estratta con `git archive` e processi separati con Python dell’ambiente Poetry (`-I -B`). I manifest registrano percorsi e SHA-256 di 21 moduli `lab_uw` sulla base e 22 sul checkout, più il sorgente di ciascuna funzione. I file caricati dalla base coincidono con i blob del commit. Tracciate 449 chiamate agli helper per processo, eseguite in `forward_modeling.py` sulla base e in `modeling/legacy_adjoint.py` sul checkout. Snapshot dei risultati e manifest di provenienza sono separati.
- **Regressione DDS:** 26 test passati con Poetry e Agg in `test_fd1d_core.py`, `test_fd1d_adjoint.py`, `test_variable_density_fd1d.py`, `test_dds_effective_surface.py` e `test_effective_surface_modeler.py`.
- **Osservazione scientifica preesistente:** nei due metodi di calibrazione le direzioni d’aggiornamento partono dal residuo mascherato, mentre `compute_misfit` valuta anche il termine spettrale con `spectral_gamma=1.0`. L’estrazione conserva questa combinazione. I confronti non stabiliscono che le direzioni legacy siano il gradiente esatto dell’obiettivo di accettazione.
- **Esito finale della revisione.** La revisione ha verificato che i nove helper sono definiti una sola volta, con alias compatibili e senza cicli di importazione. Ha riscontrato i manifest con i blob Git e i file del checkout, confermato la stessa sequenza di 449 chiamate per processo nei moduli attesi e verificato che i cinque snapshot coincidono byte per byte. Il confronto copre gli output, lo stato prima e dopo, l’identità degli oggetti tracciati e un passo accettato per ciascuna calibrazione sintetica. I 26 test DDS sono documentati nelle evidenze della consegna. La revisione si è basata su tali evidenze per l’esito dei test.
- **Limiti.** La verifica di equivalenza riguarda le fixture indicate. Restano fuori dalla validazione il gradiente legacy, le inversioni di produzione, il riavvio da checkpoint e i dati sperimentali.
- **Stato finale.** R006 chiuso senza rilievi con il commit `Extract legacy adjoint helpers into modeling module`.

### R007 — propagazione FD e traccia al ricevitore

- **Base e perimetro.** Base `01a170d6eb0d1cd942edef4650af7fdbe87cf790`. `lab_uw.modeling.forward.propagate_receiver_trace` riceve per keyword griglie, materiali, operatori e opzioni già risolti. Usa le primitive FD esistenti per propagare e campionare e interpola la traccia sull’asse osservato. Restituisce la traccia non scalata e il campo facoltativo. Il percorso solo ricevitore continua a evitare l’allocazione del campo completo.
- **Contratto.** Il metodo pubblico mantiene preparazione, dispatch, copia della traccia grezza, scala, obiettivo, assegnazioni, grafica e ritorno. Verificati anche ordine delle scritture, stato parziale e identità dei risultati su istanze nuove e riutilizzate. Gli errori di validazione, propagazione, interpolazione o obiettivo lasciano intatti gli eventuali risultati precedenti. L’errore di grafica avviene dopo la pubblicazione dei nuovi risultati. Il damping massimo registrato sul blocco resta distinto dal valore zero usato per la discretizzazione temporale.
- **Confronto prima/dopo.** I 26 scenari coincidono byte per byte (SHA-256 `53b81bb5d2df636748d6ea77dd520b942958270bd0b76ce180e6f8bf31e19d7a`). Coperti blocco legacy, DDS legacy e DDS effective surface con campo completo e solo ricevitore, densità variabile, bordi assorbenti e di impedenza, ricezione di stress, override degli operatori, fit su finestra dedicata, STF calibrata a scala unitaria, gamma nullo e positivo, taper, output grafico delegato e proprietà di alias/mutazione.
- **Consumatori.** Confrontati il candidato sintetico di calibrazione su blocco, la locale DDS a scala fissata (due passi accettati, misfit da `0.50845987` a `0.44243039`), un tentativo per ciascuna calibrazione legacy (stesso rifiuto, proposte e stato finale), ripristino compatto e ricostruzione da riga storica fino a traccia e obiettivo iniziali. Verificati dispatch e guardie degli aggiunti per bank e continuous con un fornitore sintetico di risposta.
- **Provenienza.** Processi distinti con Python Poetry, `-I -B`, base da `git archive` e checkout. Import autonomo del nuovo modulo verificato prima del modeler. Manifest separati dagli snapshot con percorsi, hash dei file, sorgenti e code object delle funzioni tracciate. Stessa sequenza di 257 chiamate comuni e 31 chiamate all’estrazione sul checkout. Verificati i blob di base, l’identità del contenuto dello script di calibrazione rinominato e l’identità delle definizioni di funzione nel principale.
- **Test riportati nei log.** 41 test pertinenti passati su ciascun albero con Poetry e Agg. Coprono nucleo e aggiunto FD, densità variabile, modello DDS effective surface e obiettivi waveform e di riferimento. La revisione ha acquisito questo esito dai log della consegna, senza rieseguire i test.
- **Esito della revisione.** Verificati gli hash dei 52 moduli della base, la corrispondenza del checkout al manifest, l’identità byte per byte degli snapshot e la copertura dei 26 scenari (7 forward riusciti, 12 errori su istanze nuove e riutilizzate, 2 dispatch dei denti e 5 scenari dei consumatori). Confermati l’ordine delle 257 chiamate comuni, le 31 chiamate alla funzione estratta sul checkout e la compatibilità dei contratti verificati. Nessun rilievo aperto.
- **Limiti.** Evidenze sintetiche. Il restart è verificato fino all’inizializzazione, i backend dei denti con risposta sintetica e la grafica tramite gli argomenti al plotter e i test esistenti. Restano fuori dalla verifica inversioni di produzione, riprese end-to-end, matrici P2 reali, dati sperimentali e correttezza matematica dell’aggiunto legacy.
- **Stato finale.** R007 chiuso con il commit `Extract FD propagation into modeling module`.

### R008 — separazione delle inversioni di calibrazione strumentale

- **Base e perimetro.** Base `03cae2e8ba41c52aff76e010fed175e383e1a9b1`. Spostare in `inversion/instrument_response.py` i due algoritmi mantenendo gli ingressi pubblici di `UltrasonicModeler`. Consolidare la sola sequenza duplicata di contrazione e aggiornamento degli handler delle due calibrazioni. Inversione del mezzo, densità, riuso adattivo, restart e wrapper FD restano fuori dal perimetro.
- **Responsabilità scientifica.** L’inversione del mezzo stima proprietà materiali con operatori strumentali dichiarati. La calibrazione usa un mezzo noto per rappresentare il collegamento tra segnale elettrico e onda meccanica mediante eccitazione, propagazione e ricezione. La calibrazione congiunta può aggiornare STF, distribuzione spaziale della sorgente e pesi spaziali del ricevitore. La seconda aggiorna solo la STF. I pesi di ricezione non identificano una risposta temporale e la STF efficace non identifica automaticamente l’onda meccanica emessa. La separabilità delle risposte PZT resta da dimostrare.
- **Stato letto e dipendenze.** Gli adattatori verificano la presenza del sintetico e la configurazione dell’aggiunto legacy. Gli algoritmi leggono assemblaggio, assi e passi, indici e array di velocità/damping, operatori sorgente/ricevitore, flag di assorbimento, dato, finestra e plotter. Ricevono esplicitamente il propagatore legacy e l’accesso differito al valutatore di misfit, risolto al momento di ogni chiamata come nel metodo originale. Il modeler rimane temporaneamente il contesto mutabile, senza dipendenza d’importazione dal nuovo modulo verso il modeler.
- **Stato scritto e ritorno.** Durante la contrazione scrivere nell’ordine assemblaggio, asse e conteggio dei nodi, velocità, damping, indici, asse del modello e pesi spaziali di sorgente e ricevitore. Conservare alias, scritture dirette e soppressione storica degli errori di questa fase, con eventuale stato parziale. Pubblicare nell’ordine sintetico, STF, pesi spaziali, misfit, velocità e damping, preservando anche la sostituzione degli array fissi con copie. Conservare il ritorno implicito `None`, le stampe, i nomi delle figure e gli errori propagati fuori dalla contrazione.
- **Controlli previsti.** Confronto isolato su geometria invariata, contrazione ed errore durante l’aggiornamento degli handler, passi accettati e rifiutati, scala e smoothing. Registrare firme, valori, gradienti, proposte, decisioni, stato, identità e provenienza del codice. Verificare import autonomo, diff e test pertinenti.
- **Lavoro scientifico successivo.** Verificare e allineare i gradienti, compreso il rapporto tra direzione legacy e obiettivo di accettazione. Solo dopo questa verifica valutare un motore unico con blocchi aggiornabili. Studiare identificabilità e significato fisico delle risposte stimate.
- **Estrazione strutturale e duplicazione eliminata.** Le due implementazioni risiedono nel modulo strumentale, con adattatori a firma invariata. Un solo helper applica la contrazione degli handler condivisa. Il confronto statico degli AST conferma la corrispondenza dei corpi numerici dopo le sostituzioni dei riferimenti alle dipendenze. I sorgenti degli altri metodi e il wrapper FD coincidono con la base.
- **Confronto prima/dopo.** I 16 scenari, otto per metodo, producono snapshot identici byte per byte (SHA-256 `6e3fe0379afc2b92d08309e3b4bff679bc64c9af5335fe9723fd7c8100fd6e79`). Le fixture R005–R007 coprono griglia invariata e contrazione da 13 a 11 nodi, scala unitaria e fit, smoothing STF attivo e disattivato, passi accettati e rifiutati. Confrontati gradienti, shift dell’aggiunto STF, maschere, proposte, misfit, tracce, stato, scritture e riferimenti. L’errore iniettato nell’ultima scrittura della contrazione conserva gli aggiornamenti precedenti e produce lo stesso errore a valle. Verificati anche lookup del misfit dopo la propagazione, errori iniziali e di grafica, nomi e argomenti delle figure.
- **Provenienza e test.** Base da `git archive` e candidato in processi Poetry isolati con `-I -B`. Manifest separati con percorsi, hash dei moduli e hash di sorgenti e code object tracciati. Verificati 24 moduli della base contro i blob Git e 25 del candidato contro il checkout. Stessa sequenza di 189 chiamate comuni, 12 chiamate alla contrazione consolidata e import autonomo del modulo strumentale prima di `forward_modeling`. Passati 47 test pertinenti su ciascun albero con Agg.
- **Limiti.** Equivalenza verificata su fixture sintetiche e grafica delegata al plotter. Restano fuori inversioni di produzione, identificabilità strumentale, verifica matematica dei gradienti legacy e validazione su dati sperimentali.
- **Rilievo P2.** La revisione ha rilevato che gli adattatori catturavano il propagatore prima della contrazione. La base risolve il simbolo dopo la contrazione e di nuovo a ogni proposta. Le 16 fixture iniziali non esercitavano una sostituzione del simbolo durante la calibrazione.
- **Correzione P2.** Entrambi gli adattatori passano `get_propagator`. Ciascuna delle quattro chiamate risolve il simbolo prima di valutare i propri argomenti, con la stessa sequenza della base. Il lookup già differito del misfit, i corpi numerici e l’helper di contrazione sono conservati.
- **Nuove verifiche P2.** Tre copie da archivio Git in processi Poetry isolati con `-I -B`: base, variante precedente ricostruita dalla patch archiviata e candidato corretto. I 16 scenari precedenti coincidono in tutti e tre gli alberi. Nei quattro scenari aggiuntivi, per entrambi i metodi, il setter della contrazione fa usare il nuovo propagatore già al primo forward e il misfit lo fa usare dalla proposta. La variante precedente usa due volte il propagatore acquisito all’ingresso e differisce per traccia della proposta e stato. Nel caso della sostituzione dal misfit, la variante precedente accetta il passo, mentre base e candidato lo rifiutano. I 20 snapshot complessivi di base e candidato coincidono byte per byte (SHA-256 `a61a53b6070fdfa5fd7b0fa8c70eb6ccbc085a197c0d25010f548bad4185d08a`). Registrati separatamente percorsi, hash dei sorgenti e chiamate, incluse le funzioni usate per la sostituzione. Confermati firme, import autonomo e 47 test sul candidato.
- **Esito finale della revisione dedicata.** Nessun problema aperto. P2 sul lookup del propagatore chiuso. Il revisore ha rieseguito il replay dei 20 scenari in processi Poetry isolati e ha confermato l’identità byte per byte degli snapshot di base e candidato e la divergenza della variante precedente nei quattro nuovi casi. Ha verificato la provenienza dei tre alberi contro i 24 blob Git della base, i 25 moduli della variante ricostruita e i 25 moduli del candidato. I 47 test passati sul candidato risultano dal log d’implementazione. Il revisore ha rieseguito il replay e i controlli di provenienza, senza rieseguire i test.
- **Limiti P2 e stato finale.** Le sostituzioni sono controllate da fixture sintetiche e i limiti scientifici e operativi sopra registrati restano applicabili. Il modeler resta il contesto mutabile e i due algoritmi di calibrazione restano distinti. R008 chiuso con il commit `Extract instrument response inversion into dedicated module`.

### R009 — estrazione dell’inversione delle proprietà del mezzo

- **Base e perimetro.** Branch `refactor/continuous-development`, commit R008 effettivo `de68cf2ed3cb0a7190470da484aff8f5919cc58b`. L’implementazione risiede in `lab_uw/inversion/medium_properties.py`. L’ingresso `UltrasonicModeler.run_local_inversion` mantiene firma, default e ritorno. `forward_modeling.select_cross_talk_candidate` è un alias della funzione estratta. `compute_misfit` e l’orchestrazione conservano il proprio sorgente.
- **Contratto del contesto.** L’algoritmo legge il dato e l’intervallo di misfit, gli assi e i passi dei due handler, l’assemblaggio e gli indici, le proprietà materiali, la STF e gli operatori spaziali, le condizioni al contorno, la scala di riferimento, le politiche e gli stati di continuazione. Il modeler fornisce il controllo di configurazione dell’aggiunto e il plotter. Gli helper esistenti di riuso, cinematica e densità continuano a ricevere il modeler. Il modulo è importabile in autonomia.
- **Scritture e dipendenze.** Sono conservati l’azzeramento anticipato del campo, l’ordine delle scritture su assemblaggio e handler durante la contrazione e lo stato parziale in errore. Il percorso iterativo pubblica diagnostica di arresto, eventuale densità, traccia e scala, componenti dell’obiettivo e storia, operatori, misfit, campo e profili accettati nell’ordine originale. Il ramo di riuso a zero iterazioni mantiene la delega a `reuse_material_model`. Gli accessori nominati preservano i lookup dinamici delle dipendenze applicative concordate nei punti originali, compreso `get_propagator` prima di valutare gli argomenti. La politica di scala, gli operatori receiver-only e a campo completo, campionamento, interpolazione e controlli di coerenza restano quelli della base.
- **Contratto di compatibilità del selettore.** L’estrazione conserva le API pubbliche, l’identità dell’alias verso la funzione estratta, il comportamento numerico e i risultati con NumPy importato normalmente. Il selettore risolve NumPy come dipendenza ordinaria del modulo proprietario, `lab_uw.inversion.medium_properties`. Una riassegnazione di `forward_modeling.np` non viene propagata al selettore estratto. Nel controesempio del revisore, con un sostituto il cui `isfinite` restituisce sempre `False`, la chiamata `select_cross_talk_candidate(4.0, 3.0, None, None)` solleva `ValueError` in R008 e seleziona `velocity` in R009. La differenza resta un limite esplicito di compatibilità.
- **Censimento della riassegnazione.** Nei sorgenti, nei test e nella documentazione del checkout, inclusi i due file non tracciati, non sono emersi usi concreti o documentati della riassegnazione. La ricerca ha seguito gli import e gli alias visibili e ha esaminato assegnazioni qualificate, `setattr`, patch nei test e scritture nei namespace. L’import wildcard del principale rende disponibile `np` nel namespace del chiamante e non scrive sul modulo di origine. I test sostituiscono moduli di supporto e verificano alias. I ripristini modificano istanze, l’esportatore delle mappe sostituisce metodi della classe e il loader di ispezione carica uno script in un’istanza di modulo dedicata. Il censimento è statico e riguarda i file locali visibili. Restano fuori chiamanti esterni, script indicati a runtime, file ignorati e riferimenti costruiti dinamicamente che la ricerca non intercetta. I confronti numerici già rieseguiti restano validi per gli scenari coperti, che non esercitano il controesempio.
- **Equivalenza.** Diciannove scenari e venti invocazioni locali in processi separati con Python Poetry `-I -B` e Agg. Gli snapshot coincidono byte per byte, SHA-256 `da893ce825757dd75f6bf55137285a7ed89f5fe1da30c3e22700b62354f54b79`. Confrontati argomenti e risultati delle primitive tracciate, forme d’onda, obiettivi, profili, storia, diagnostica di continuazione, scritture del modeler, modifiche agli oggetti iniziali, identità e condivisione di memoria degli array esposti. Coperti aggiunti DDS effective surface e legacy, joint con passi accettati e rifiutati, alternating, cross-talk, L-BFGS con e senza densità, ripresa in memoria fino alla quarta iterazione, zero iterazioni con campo e riuso receiver-only, rilascio del campo, contrazione, errore durante la contrazione, validazione iniziale, incoerenza tra i forward e delega grafica con e senza errore. Verificati il cambio del propagatore durante l’assegnazione dell’assemblaggio, dopo l’obiettivo e durante la valutazione di un argomento.
- **Provenienza e regressione.** L’archivio della base viene estratto da Git. Il replay verifica 30 moduli della base contro i blob e 31 moduli del candidato contro il checkout. La verifica AST ricostruisce il corpo originale sostituendo gli accessori con i riferimenti precedenti, confronta il selettore e verifica gli altri metodi, incluso `compute_misfit`. Confermate firme pubbliche, identità dell’alias e import autonomo. 55 test pertinenti superati su ciascun albero, incluse le verifiche di orchestrazione locale, finestre, obiettivi, contrazione, FD e aggiunto. Il diff e il pacchetto di replay con script, snapshot, manifest e log accompagnano la consegna.
- **Limiti e stato.** Fixture DDS sintetiche e grafica osservata tramite le chiamate delegate. La ripresa esercita lo stato dell’ottimizzatore in memoria. Restano fuori dati sperimentali, inversioni di produzione, restart da checkpoint su disco, campagna di recuperabilità della sezione 16 e verifica matematica degli aggiunti legacy.

- **Chiusura della revisione dedicata.** La revisione ha confermato l’estrazione e i contratti applicativi, incluse firme, alias, lookup concordati e invarianza di `compute_misfit`, forward pubblico, calibrazioni e orchestrazione. Il rilievo P2 sul binding NumPy è chiuso mediante la delimitazione esplicita della compatibilità. Il controesempio resta valido e la differenza è accettata e documentata. Il censimento non ha rilevato usi interni concreti o documentati entro i limiti indicati sopra.
- **Evidenze acquisite in revisione.** Il revisore ha rieseguito il replay di 19 scenari e 20 invocazioni per albero, confermando l’identità degli snapshot di base, candidato e archivio. I 55 test per albero sono attestati dai log e il revisore non li ha rieseguiti. La continuazione è stata verificata in memoria e la grafica alla delega. Si applicano i limiti di verifica già dichiarati.
- **Stato finale.** R009 chiuso con il commit `Extract medium property inversion into dedicated module`.

### R010 — estrazione del calcolo di `compute_misfit`

- **Base e perimetro.** Branch `refactor/continuous-development`, base `87b8b503cd9f0d7b5a222cb48a512dae28338685`. L’helper privato `_compute_waveform_misfit` in `inversion/objective.py` contiene il calcolo e la divisione in segmenti. `UltrasonicModeler.compute_misfit` conserva firma, default, ritorno `float` e assenza di mutazioni. Le docstring descrivono la somma di L2 relativo quadratico e penalità di forma spettrale effettivamente valutata.
- **Contratto.** Restano l’ordine e i messaggi delle validazioni, le finestre slice, maschera e indici. Il ramo predefinito preserva ordine e duplicati. Il ramo a peso uguale ordina, deduplica, divide in segmenti contigui e calcola la media aritmetica dei totali. Il valutatore riceve `spectral_gamma=1.0` ed `eps` senza taper esplicito. `relative_waveform_objective` conserva formula, parametri, comportamento a gamma zero e gradiente di `0.5*J_gamma`.
- **Lookup e compatibilità.** Due accessori nominati risolvono dal modulo storico il parser e il valutatore nei punti originali, incluso il lookup del valutatore a ogni segmento. NumPy è una dipendenza ordinaria di `inversion.objective` secondo R009. La riassegnazione di `forward_modeling.np` non si propaga al calcolo estratto. Le calibrazioni conservano gli override del metodo e il lookup differito per ogni valutazione.
- **Equivalenza e provenienza.** Base da archivio Git e candidato in processi separati con Python Poetry `-I -B`. Snapshot identici byte per byte per 19 scenari diretti e 4 scenari di calibrazione, SHA-256 `d8627755ea9415fa2c8b36df0a4fdd8667f571260168e43febcf32d2f0ede3a0`. Confrontati valori, tipi, errori, argomenti e sequenza delle chiamate, input e stato. Coperti intervalli di forme diverse, segmenti di lunghezze ed energie diverse, indici disordinati e ripetuti, tracce nulle e quasi nulle, soglie `eps` esplicite e input invalidi. Il replay esercita il cambio del valutatore dal parser e tra segmenti. Per entrambe le calibrazioni esegue la valutazione iniziale e candidata, con metodo ordinario e con override sostituito sull’istanza dopo la prima valutazione. Verificati 25 moduli per albero, hash dei sorgenti delle funzioni e parità AST del corpo dopo la sostituzione degli accessori con i binding storici. Confermati import autonomo, firma e invarianza degli altri corpi.
- **Regressione, limiti e stato.** 55 test pertinenti superati per albero con Poetry e Agg. Le calibrazioni usano fixture sintetiche legacy e una sola iterazione. Restano fuori dati sperimentali, calibrazioni di produzione, verifica matematica degli aggiunti legacy e ripresa da checkpoint su disco. Diagnostica, grafica, guardie, forward, ottimizzatore, checkpoint, orchestrazione e chiamanti sono fuori dal perimetro.
- **Chiusura della revisione dedicata.** Nessun problema aperto. Il revisore ha rieseguito il replay di 23 scenari, 19 diretti e 4 di calibrazione, con snapshot identici alla base e all’archivio della consegna. Ha verificato la provenienza dei sorgenti, gli hash delle funzioni e i manifest di 25 moduli per albero contro i sorgenti e i blob Git applicabili. I 55 test per albero sono attestati dai log e il revisore non li ha rieseguiti. Il termine spettrale è rimasto identico e la correzione della sua descrizione riguarda soltanto le docstring. Restano applicabili i limiti delle verifiche e il contratto R009 sulla riassegnazione di `forward_modeling.np`.
- **Stato finale.** R010 chiuso con il commit `Extract modeler misfit calculation into objective module`.

### R011 — dipendenze numeriche del restart

- **Base e perimetro.** Base `a4d97c9f73e51e36ba33e60e7bf902213b0a11bf`. `orchestration_restart._model_trace(simulation)` risolve il wrapper dal modulo `forward_modeling` e il campionatore da `fd1d`. La verifica iniziale risolve il valutatore da `inversion.objective`. Gli import sono locali ai percorsi numerici. I callable sono risolti nei punti originali, prima degli argomenti. Il wrapper storico rimane l’unica sede del fallback del bordo e di `N_pad=200`. Sono conservati campo completo, parametri, campionamento, interpolazione, scala salvata, finestra, gamma e taper.
- **Compatibilità.** Il restart ignora le chiavi `pseudospectral_1D_damped`, `sample_receiver` e `relative_waveform_objective` di `functions`. La loro sostituzione nel namespace del principale non influenza più il restart. Conservati la firma di `continue_saved_waveform`, i sei lookup di orchestrazione e il dispatch di `simulation.run_local_inversion`. Il censimento statico di sorgenti, test e documentazione del checkout non ha trovato sostituzioni numeriche usate o documentate da questo percorso. Restano fuori chiamanti esterni, script forniti a runtime e riferimenti costruiti dinamicamente. Il principale e gli altri consumatori del namespace restano invariati.
- **Equivalenza e provenienza.** Quattordici scenari canonici in processi Poetry isolati con `-I -B`, base da `git archive`. Snapshot identici byte per byte, SHA-256 `aa6f0193213f0cb0a6c50c433be64694d9681f1fbfbf3223e3564f5eb58839f0`. Verificati 26 moduli per albero e gli hash dei sorgenti delle funzioni eseguite. Confrontati argomenti, ordine, campo, tracce, componenti dell’obiettivo, errori e stato. Coperti bordo esplicito, fallback con e senza assorbimento, runtime, finestre storiche da intervallo esplicito, predecessore o seme globale, tolleranze di traccia e misfit, errori per dato, passo, gamma e taper e stato parziale per `additional_iterations` invalido. I callback di caricamento, ricostruzione, ripristino e finestra sono tracciati. Le fixture riuscite raggiungono l’override del solver.
- **Nuovo contratto e regressione.** Due casi dedicati dimostrano che le chiavi numeriche possono mancare o contenere sostituti vietati. Nel secondo caso i moduli proprietari vengono modificati tra le chiamate e durante la valutazione degli argomenti per verificare la risoluzione prima degli argomenti. L’import del restart e l’uso degli helper non numerici non caricano forward, FD, obiettivo, grafica o I/O. Superati 55 test pertinenti per albero con Poetry e Agg.
- **Limiti e stato.** Fixture sintetiche con callback di orchestrazione controllati e interruzione all’ingresso del solver. Restano fuori lettura e scrittura dei checkpoint reali, iterazioni, grafica e ripresa completa su dati sperimentali. Nessuna modifica al wrapper, al percorso receiver-only, al wildcard, alle altre chiavi di `functions`, a schema, formule, finestre, ottimizzatore o output.
- **Chiusura della revisione dedicata.** Nessun problema aperto. Il revisore ha rieseguito i 14 scenari canonici per albero e i due casi del nuovo contratto, riproducendo byte per byte gli snapshot consegnati. Ha verificato la provenienza dei sorgenti contro checkout e archivio Git, i manifest di 26 moduli per albero e gli hash delle funzioni. I 55 test per albero sono attestati dai log e il revisore non li ha rieseguiti. La differenza intenzionale è confermata: le tre chiavi numeriche di `functions` non governano più il restart, che risolve i callable nei moduli proprietari. Le fixture si fermano all’ingresso del solver e non verificano I/O di checkpoint reali, iterazioni, grafica o ripresa sperimentale completa.
- **Stato finale.** R011 chiuso con il commit `Resolve restart numerical dependencies from owning modules`.

### R012 — rimozione del wildcard di forward_modeling dal principale

- **Base e perimetro.** Base Git `e80c30037ba0134b879a6626deaafa7670620a32`. Nel principale si esplicita `typing.Optional` e si rimuove il solo wildcard di `forward_modeling`. Restano gli import espliciti da `forward_modeling`, `inversion.objective` e `inversion_windows`. La riduzione del namespace è intenzionale. Nella configurazione Poetry esaminata spariscono 45 dei 64 nomi esposti dal wildcard, tutti privi di consumatori rilevati nel principale e nei percorsi esaminati.
- **Provenienza e controllo dei sorgenti.** Tre alberi in processi Poetry isolati con `-I -B`: archivio di HEAD, archivio con il sorgente del working tree iniziale e candidato. Il sorgente iniziale ha SHA-256 `62d93ad623f69790714b004e31dbda7c86cae821e84d6c05e96ba8f6ee83b7f8`. Ripristinando nel candidato le due sole righe d’import si ottiene il sorgente iniziale byte per byte, incluso il blocco `__main__`. Verificati percorsi e hash di 41 moduli per albero. Prima dell’import è stata controllata la guardia del punto d’ingresso. Il blocco `__main__` resta fuori dalle esecuzioni.
- **Binding e namespace.** Verificate presenza e identità con i proprietari per modeler, obiettivo, finestre, tipi, handler, NumPy e Matplotlib. `get_type_hints` risolve le annotazioni di 74 funzioni senza errori e con risultati identici nei tre alberi. Il controllo statico segue le chiavi letterali di worker e runner adattivi, preselezione, guadagno sorgente, ispezione, preinversione e restart. Una fixture del worker verifica la consegna del namespace effettivo e del valutatore al runner indipendente.
- **Restart e regressione.** Due fixture sintetiche derivate dal replay R011 esercitano, tramite il principale, il checkpoint con runtime e la finestra storica da predecessore. Verificati i callback, la consegna del namespace effettivo al restart e gli snapshot identici nei tre alberi fino all’override del solver. Superati i 3 test esistenti di orchestrazione locale su ciascun albero. Le fixture intercettano l’ingresso del solver e non avviano iterazioni, I/O di checkpoint reali o analisi sperimentali.
- **Limiti e stato.** Il censimento copre i riferimenti visibili e le chiavi letterali dei consumatori esaminati. Restano fuori chiamanti esterni, nomi costruiti dinamicamente e riferimenti serializzati al namespace del principale.
- **Esito della revisione.** Ripristinando le due righe originali degli import si ottiene l’hash registrato del working tree iniziale. I tre test di orchestrazione sono passati con Poetry. L’ingresso sperimentale non è stato eseguito. Gli altri controlli sopra riportati restano evidenze d’implementazione.
- **Stato finale.** R012 chiuso con il commit `Replace forward modeler wildcard import in main script`.

### R013 — import espliciti del principale

- **Base e perimetro.** Branch `refactor/continuous-development`, base `0059124c1efa441f2c6d50f2d78ca4dfaf32b287`. Rimossi i wildcard di `simulation_setup` e `utils`. `utils.evaluate_snr` è il solo import esplicito aggiunto. Gli import espliciti già presenti forniscono gli stessi oggetti per i binding utilizzati che i wildcard potevano sovrascrivere, inclusi `np`, `Path`, `pickle`, `UltrasonicDataHandler`, `sys` e i tipi di `typing`. Verificata byte per byte la parità del principale dopo il ripristino delle due righe, incluso il blocco `__main__`.
- **Riduzione del namespace.** Dei 29 nomi pubblici esposti dall’unione dei due wildcard, 19 scompaiono dal principale: `ABC`, `Grid1D`, `InteractivePlotter`, `Literal`, `Receiver1D`, `SimulationTime`, `Source1D`, `SpatialBoundaryMode`, `SpatialNormalization`, `VelocityModel1DBase`, `VelocityModel1D_DDS`, `VelocityModel1D_SingleBlock`, `abstractmethod`, `arbitrary_source_and_receiver_positioning`, `cross_correlate_wavelet_signal`, `is_compact`, `pick_arrival_times`, `plot_wavelet_over_signal`, `solve_quadratic_equation`. Il censimento segue riferimenti diretti, annotazioni e chiavi letterali del namespace. Le definizioni nei moduli proprietari restano disponibili.
- **Provenienza e verifiche.** Base da archivio Git e candidato in processi Poetry isolati con `-I -B`. Verificati percorsi e hash di 42 moduli per albero. Prima dell’import è stata verificata la guardia dell’ingresso sperimentale. Identità rispetto ai proprietari per i binding necessari e annotazioni di 74 funzioni risolte con `get_type_hints` senza errori, con risultati identici. Confermate le 20 chiavi distinte lette per nome dai consumatori esaminati. Fixture del worker indipendente e della preselezione confermano la consegna del namespace effettivo, inclusi l’obiettivo e `evaluate_snr`. I due replay sintetici R012, runtime e finestra storica da predecessore, producono snapshot identici fino all’override del solver. Superati i 3 test esistenti di orchestrazione locale su ciascun albero.
- **Limiti e stato.** Restano fuori chiamanti esterni delle riesportazioni accidentali, nomi costruiti dinamicamente e riferimenti serializzati al namespace del principale. I replay usano callback controllati e si fermano all’ingresso del solver. Nessuna analisi sperimentale o iterazione eseguita.
- **Esito della revisione.** Nessun problema aperto. Il revisore ha verificato la corrispondenza della patch, la parità byte per byte del sorgente al di fuori degli import e gli hash dei 42 moduli per albero. Ha rieseguito il controllo del namespace sul candidato con Poetry isolato, confermando i binding, le annotazioni, le chiavi dei consumatori e le fixture del worker e della preselezione. Ha riscontrato gli snapshot identici dei due restart e i log dei 3 test per albero, senza rieseguire questi controlli. R014 resta fuori dal perimetro.
- **Stato finale.** R013 chiuso con il commit `Replace remaining wildcard imports in main script`.

### R014 — costruzione del modello materiale del forward

- **Base e perimetro.** Base `db338a152e7e2f4788b4f49d8f8e0a8391ae4f22` su `refactor/continuous-development`. `modeling.geometry.build_material_model` costruisce l’handler DDS o blocco con ingressi espliciti, senza modeler. Il risultato nominato contiene l’handler e le coppie di velocità e damping del gouge, con zeri convenzionali per il blocco. Le etichette restano nel chiamante. `forward_simulation` passa da 540 a 466 righe, contando firma, docstring e commenti interni.
- **Contratto e accoppiamenti.** Il builder usa il riferimento a `side2_params` acquisito prima di griglia e tempo. Legge `central_params` e `side1_params` nel blocco materiale come prima. Conserva gli argomenti dei costruttori, densità unitaria o variabile, strati legacy e placeholder effective surface. Il chiamante conserva gli stessi handler e riferimenti agli array, la sequenza di pubblicazione e la tupla pubblica. Rimangono nel metodo preparazione di griglia e tempo, configurazione sorgente/ricevitore, dispatch P2, propagazione, scala, obiettivo e grafica. I costruttori sono importati dal proprietario `simulation_setup`; gli import storici del modeler restano disponibili. Nel censimento del repository non sono emerse sostituzioni documentate o utilizzate dei costruttori nel namespace del modeler. Una riassegnazione di quei binding storici non agisce sul builder.
- **Equivalenza e provenienza.** Base da archivio Git e candidato in processi Poetry isolati con `-I -B`; verificati 26 moduli per albero e hash dei sorgenti delle funzioni. Undici scenari tramite il forward pubblico producono snapshot identici, SHA-256 `2bb1df585ce7f7153bfa15d1a369c829499e81ea2d252390447b91e80e304869`. Coperti blocco legacy, DDS legacy ed effective surface, densità unitaria e variabile, DDS asimmetrico e sostituzione delle tre mappe materiali durante la costruzione dell’asse temporale. Confrontati argomenti dei costruttori, dtype, array, indici, identità e riferimenti, tracce, obiettivi, scritture e delega grafica. Verificati errori per gouge e densità mancanti, densità invalida e errore iniettato nel costruttore, anche con risultati precedenti sul modeler.
- **Riuso e regressione.** Il sorgente di `shrink_grid_if_gouge_shrinks` coincide con la base. I 26 casi di shrink e riuso adattivo producono snapshot identici, SHA-256 `d9d6a30e6a0eb26301a6fd1dac1b8897462685b22fa24939c6912995b20cbafe`. L’import autonomo di `modeling.geometry` e l’esecuzione del riuso non caricano il modeler o la grafica. Superati 55 test pertinenti per albero con Poetry e Agg.
- **Limiti e stato.** Fixture sintetiche; grafica verificata alla delega. Il dispatch P2 è verificato come sorgente invariato. Restano fuori dati sperimentali, backend P2 con matrici reali, inversioni di produzione e override esterni non censiti.
- **Chiusura della revisione dedicata.** Nessun problema aperto. Il revisore ha verificato la patch, i manifest e la provenienza contro il checkout e i blob Git della base. Ha rieseguito gli 11 scenari forward e i 26 casi di contrazione e riuso su entrambi gli alberi, riproducendo gli snapshot consegnati byte per byte. I 55 test per albero sono attestati dai log e il revisore non li ha rieseguiti. Le fixture sono sintetiche e la grafica è verificata alla delega. Il dispatch P2 coincide nel sorgente e la revisione non ha usato matrici reali. La riduzione da 540 a 466 righe riguarda la sola estrazione della costruzione del materiale, con gli accoppiamenti residui descritti sopra.
- **Stato finale.** R014 chiuso con il commit `Extract material model construction from forward simulation`.

### R015 — costruzione degli operatori sorgente e ricevitore

- **Base e perimetro.** Base `4594e07fef1d1a27d4b65360e84977f8b69c8199` su `refactor/continuous-development`. `modeling.operators.build_source` e `build_receiver` ricevono ingressi espliciti e restituiscono gli handler esistenti di `simulation_setup`. Un solo helper risolve raggio ed estensione, con priorità del raggio specifico sul raggio condiviso e poi sul default dell’embedding, e con estensione specifica sul default. Le espressioni di default rimangono valutate anche in presenza di override. La sorgente legge l’asse della STF, applica il guadagno e delega interpolazione relativa e costruzione spaziale ai metodi esistenti. Il ricevitore delega la costruzione spaziale. Il calcolo scientifico e gli operatori PZT restano quelli esistenti.
- **Contratto e accoppiamenti.** `forward_simulation` passa da 466 a 443 righe. Conserva risoluzione di normalizzazioni, bordi e guadagno, calcolo e pubblicazione delle due posizioni e ordine delle fasi. Il ricevitore viene preparato dopo l’interpolazione e il completamento spaziale della sorgente. Restano nel metodo griglia, tempo, materiale, dispatch P2, propagazione, scala, obiettivo, pubblicazione dei risultati e grafica. Firma, tupla restituita e identità degli handler sono conservate. Il modulo importa le classi dal proprietario e mantiene i metodi numerici come punti di composizione. Gli import storici di `Source1D` e `Receiver1D` restano disponibili in `forward_modeling`. Il censimento non ha rilevato sostituzioni applicative di quei binding nel repository, e loro riassegnazioni locali non si propagano ai builder.
- **Equivalenza e provenienza.** Archivio Git e checkout in processi Poetry isolati con `-I -B`; verificati 26 moduli della base e 27 del candidato, oltre agli hash dei sorgenti tracciati. I 24 scenari del forward pubblico producono snapshot identici, SHA-256 `d3fd105f1cfc4b20af486841ff4fc3b349ebde39b54a5fe1ff3e59b5d40f73c5`. Sei casi riusciti coprono blocco legacy, DDS legacy ed effective surface, posizioni, raggi ed estensioni di default e in override, normalizzazioni, `legacy_odd` e `truncate`, guadagno e STF traslata. Confrontati argomenti e ordine, dtype, riferimenti, ingressi, risultati pubblicati, tracce, obiettivi e delega grafica. Diciotto casi in errore coprono STF, costruttori, posizionamento e default valutati in presenza di override, su istanze nuove e riutilizzate, con confronto delle scritture e dello stato parziale.
- **Regressione, limiti e stato.** 55 test pertinenti superati su ciascun albero con Poetry e Agg. Verificato l’import autonomo di `modeling.operators` senza modeler, inversione, grafica o lettori sperimentali. Fixture sintetiche e grafica osservata alla delega. Il dispatch P2 è verificato mediante il confronto del sorgente. Restano fuori matrici P2 reali, dati sperimentali, inversioni di produzione e sostituzioni esterne non censite.
- **Chiusura della revisione dedicata.** Nessun problema aperto. Il revisore ha verificato patch, manifest e provenienza dei sorgenti contro il checkout e i blob Git della base. Ha rieseguito tutti i 24 scenari su entrambi gli alberi, inclusi i 18 casi in errore, riproducendo gli snapshot consegnati byte per byte. Ha confermato l’import autonomo del nuovo modulo. I 55 test per albero sono attestati dai log e il revisore non li ha rieseguiti. Le fixture sono sintetiche, la grafica è verificata alla delega e il dispatch P2 è stato confrontato nel sorgente.
- **Stato finale.** R015 chiuso con il commit `Extract source and receiver operator construction`.

### R016 — coordinamento del forward FD

#### Candidato iniziale

- **Base e perimetro.** Base `3f835efd570ef44c734e4f0bfcb9957805ed9bfd` su `refactor/continuous-development`. Fasi e proprietari: il metodo pubblico lega la calibrazione e sceglie il backend P2 passando `locals()` ai punti originali. Nel ramo FD, il metodo privato `_prepare_fd_problem` valida e prepara lo stato, riusando `build_material_model` e i builder degli operatori. `modeling.forward.propagate_receiver_trace` propaga e campiona. `inversion.objective._compare_forward_trace` conserva la traccia grezza, applica la scala e valuta l’obiettivo. `_publish_fd_result` pubblica i risultati nell’ordine originale. `visualization.inversion.plot_forward_result` risolve il nome e delega la grafica dopo la pubblicazione.
- **Contratto e accoppiamenti.** Immutati firma e sette riferimenti restituiti, convenzioni e formule, campo completo e receiver-only, ritenzione, copia grezza, normalizzazione con finestra propria o fallback, gamma e taper. I dati preparati e il confronto sono trasportati in risultati nominati. La preparazione e la pubblicazione conservano lo stato mutabile del modeler e la propagazione legge dal modeler le opzioni già pubblicate. Il plotting usa metadati del gouge e assemblaggio forniti dal forward e risolve il metodo del plotter al momento della chiamata. Gli accessori nominati preservano il lookup del fit e del valutatore, anche se il fit sostituisce il valutatore. Il metodo pubblico continua a risolvere il propagatore nel punto originale. Conservati anche l’accesso al percorso dopo il plot e gli errori che può produrre. Le librerie sono dipendenze ordinarie dei moduli proprietari.
- **Dimensioni.** `forward_simulation` passa da 443 a 183 righe, contando commenti e righe vuote interne. Firma e docstring occupano 64 righe in entrambi gli alberi, il corpo passa da 379 a 119. I tre file Python passano complessivamente da 1622 a 1793 righe, +171. La variazione include la preparazione trasferita, gli ingressi e risultati espliciti delle fasi e i due helper nei moduli proprietari. Nessun nuovo modulo.
- **Equivalenza e provenienza.** Base da archivio Git e candidato in processi Poetry isolati con `-I -B`. Verificati 41 moduli per albero e gli hash dei sorgenti delle funzioni. Confermata la parità del sorgente di calibrazione e dispatch P2, delle istruzioni di preparazione trasferite e delle funzioni fuori intervento. Identici gli snapshot dei 23 scenari di coordinamento (SHA-256 `7929a9b14d788898ee2e8e49ae64af83fefe64c9c33e6a73240ee8dfdfd340f5`) e dei 24 scenari degli operatori riusati da R015 (SHA-256 `d3fd105f1cfc4b20af486841ff4fc3b349ebde39b54a5fe1ff3e59b5d40f73c5`). Casi R014 ripresi per blocco legacy, DDS legacy ed effective surface, densità, asimmetria e grafica.
- **Copertura e regressione.** Campo completo e receiver-only, fit attivo e disattivo, finestra dedicata e fallback, gamma nullo e positivo, taper e sorgente calibrata. Confrontati argomenti, risultati, identità, scritture e sequenza delle chiamate. Su istanze nuove e riutilizzate, confrontati errori di validazione, propagazione, interpolazione, scala, obiettivo, grafica, risoluzione del percorso grafico dopo il plot e opzioni P2 incompatibili. Verificata la pubblicazione prima del plot. Bank e continuous esercitati con un fornitore sintetico, registrando il contenuto nominale del namespace e verificando i riferimenti e la normalizzazione alla delega. 55 test pertinenti superati per albero con Poetry e Agg.
- **Limiti e stato.** Fixture sintetiche e grafica verificata alla delega. Restano fuori matrici P2 reali, dati sperimentali, inversioni di produzione e override esterni non censiti. La prova di interpolazione con asse complesso emette lo stesso avviso in entrambi gli alberi prima dell’errore atteso. R016 predisposto per la revisione dedicata, senza commit e con indice invariato.

#### Audit del candidato iniziale

- L’audit ha riprodotto i 23 scenari di coordinamento, i 24 degli operatori e i 55 test pertinenti con Poetry e Agg. Ha aperto cinque P2 su binding iniziale, acquisizioni FD, pubblicazione, grafica e contratto del confronto. Diff e snapshot dell’audit in `/tmp/r016-audit.gxDwNb/current.patch` e `/tmp/r016-audit.gxDwNb/replay.Ctaq0d`.

#### Correzione architetturale

- **Binding e preparazione.** Il coordinatore riprende scritture e validazioni iniziali, incluse le opzioni filmato, subito dopo il dispatch. `_prepare_fd_problem` riceve 11 ingressi numerici espliciti. `_FDPreparation` documenta handler e array condivisi, acquisizioni prima dei builder e mutabilità dei contenuti. I campi restano necessari per l’identità degli handler, i riferimenti e i valori acquisiti o i metadati del gouge.
- **Pubblicazione, grafica e confronto.** Il coordinatore scrive i risultati subito dopo il confronto, convertendo scala, gamma e taper nei punti originali. Il solo helper grafico costruisce il percorso e il modeler chiama il plotter direttamente, poi legge `name` e `parent`. Il record del confronto documenta la copia pre-fit, la scala sul posto, il dizionario condiviso e le due fasi di conversione.
- **Dimensioni.** Il metodo pubblico conta 241 righe, 102 in meno rispetto a R015 e 58 in più rispetto al candidato iniziale. I tre file Python contano 1763 righe, 141 in più rispetto a R015 e 30 in meno rispetto al candidato iniziale.
- **Verifica e provenienza.** Riutilizzata la base archiviata dell’audit. Nuovi snapshot e manifest del candidato in `/tmp/r016-correction.BE4Yob`, ottenuti con l’interprete Poetry, `-I -B` e Agg. La fixture di coordinamento cambia soltanto l’elenco dei simboli nel manifest. Verificati 41 moduli per albero, hash delle funzioni, parità del dispatch e delle istruzioni di binding e preparazione. Snapshot identici alla base per tutti i 23 scenari di coordinamento e i 24 degli operatori con gli SHA-256 già registrati sopra. Sul candidato corretto sono passati 55 test pertinenti.
- **Prove mirate e limiti.** Altri 10 casi sintetici in `contracts.py`, con istanze nuove e riutilizzate, confrontano sostituzioni di attributi durante i builder, fallimenti delle conversioni di totale, scala, gamma e taper, sequenza delle scritture e accessi dopo il plot. Snapshot identici, SHA-256 `3b7bdca96144918742c52473ae65d838e8ce77c9de58a20c0d99c35f9363c205`. Restano i limiti scientifici del candidato iniziale e l’avviso atteso sull’asse complesso. Nessun commit e indice invariato.

#### Esito finale

- **R016 chiuso.** La revisione conclusiva conferma che tutti e cinque i P2 sono risolti. Nessun rilievo aperto.
- **Casi mirati.** Il revisore ha rieseguito con Poetry i 10 casi su base e candidato corretto. Gli snapshot sono identici tra i due alberi e coincidono con quelli consegnati.
- **Scenari di coordinamento e operatori.** Il revisore ha confrontato byte per byte gli snapshot dei 23 scenari di coordinamento e dei 24 degli operatori, senza nuove esecuzioni.
- **Test pertinenti.** La scheda d’implementazione attesta 55 test superati sul candidato corretto. La revisione conclusiva non ha verificato il log di quella esecuzione.
- **Bilancio.** Il saldo è di +141 righe Python rispetto a R015. La separazione delle fasi rende espliciti ingressi e risultati. La preparazione passa da 26 a 11 argomenti, la pubblicazione avviene direttamente nel coordinatore e l’helper grafico riceve soltanto gli ingressi per costruire il percorso.
- **Limiti.** Le verifiche usano fixture sintetiche e osservano la grafica alla delega. Restano fuori matrici P2 reali, dati sperimentali, inversioni di produzione e override esterni non censiti.

### R017 — stile e interfacce di R003–R016

- **Base e perimetro.** Base `698afc96689c0d62f8cf730bf2756852da8df877`. La storia da `ca777e4` individua 22 file Python tra componenti, chiamanti e test. Il restyling riguarda le funzioni riorganizzate del modeler, i moduli estratti in `modeling`, `inversion` e `visualization`, il ricalcolo nel restart e gli import interessati in density e nel principale. I chiamanti e i test già leggibili restano nel censimento. Nel principale l’intervento si ferma agli import.
- **API e compatibilità.** Gli ingressi pubblici restano `UltrasonicModeler` e i suoi metodi, le funzioni numeriche pubbliche dell’obiettivo e i punti d’ingresso del restart. Il modeler conserva le riesportazioni degli obiettivi, degli helper dell’aggiunto storico, della contrazione, del selettore cross-talk e dei tre helper grafici storici. Le firme pubbliche e i riferimenti usati dal ripristino conservano i rispettivi nomi. Conservati gli import locali, anche per il caricamento differito nel restart.
- **Collaborazioni interne.** Il modeler usa propagazione, builder di materiale e operatori, calibrazioni strumentali e inversione del mezzo. `_compute_waveform_misfit` supporta il metodo pubblico `compute_misfit`, `_compare_forward_trace` restituisce il record privato `_ForwardTraceComparison` e `_forward_plot_output_path` costruisce il percorso per il forward. I prefissi indicano collaborazioni interne al pacchetto. Il restart e il modeler condividono il grafico della storia. Il chiamante density condivide la risoluzione degli indici dell’obiettivo.
- **Helper locali.** `_prepare_fd_problem` prepara gli ingressi numerici nel modeler e restituisce `_FDPreparation`, che conserva i riferimenti acquisiti. Gli helper di supporto spaziale, contrazione della calibrazione, segmentazione e ripristino restano nei moduli proprietari. Nessuna rinomina, nuova riesportazione o modifica di `__all__`.
- **Stile e strumenti.** Sistemati spaziatura, continuazioni, import e paragrafi delle docstring. Esplicitati unità, shape, riferimenti condivisi e mutazioni ai confini scientifici. Criteri di 79 caratteri per il codice e 72 per la prosa. Ruff è proposto nella §14 e non risulta configurato o installato. Per questo intervento si usa il solo controllo diagnostico `pycodestyle` 2.11.1. Il launcher locale richiede il percorso del modulo quando l’interprete di sistema usa un’altra versione Python. La prima passata di formattazione è stata limitata alle funzioni selezionate e verificata sull’AST, poi rifinita a mano.
- **Diagnostica.** Sui 22 file storici, 2828 segnalazioni prima e 2486 dopo. Nei moduli estratti, 260 prima e 87 dopo, tutte residue per lunghezza del codice (68) o della prosa (19). Restano righe lunghe in espressioni, messaggi diagnostici e blocchi disabilitati. Nel principale gli import dopo l’impostazione dell’ambiente conservano il loro ordine rispetto a Matplotlib e Numba. Le sezioni preesistenti fuori intervento e i test contribuiscono ai conteggi globali. La diagnostica non decide se un nome è pubblico, se un import è una riesportazione o se il suo lookup deve restare differito.
- **Verifica.** Confrontati i 12 sorgenti modificati con la base a livello di AST, escludendo docstring, riordino degli import e l’annotazione di ritorno privata di `_model_trace`. Verificate sintassi 3.11, identità degli alias e risoluzione delle annotazioni. Una tornata Poetry con Agg ha superato 72 test pertinenti. Le rifiniture successive riguardano commenti e continuazioni ridondanti, verificate nuovamente sull’AST. I 23 scenari forward coincidono con gli snapshot R016. I 14 casi restart e i due casi di lookup coincidono con quelli R011. I replay usano fixture sintetiche e il restart si ferma al confine del solver. Restano fuori dati sperimentali, inversioni di produzione e chiamanti esterni costruiti dinamicamente.
- **Evidenze.** Diff, diagnostiche, censimento statico, manifest e snapshot in `/tmp/r017.1SCABx`. Il censimento include definizioni, riferimenti per simbolo e file coinvolti nella storia. La verifica è circoscritta ai componenti esaminati.

#### Completamento del candidato

- **Diagnostica finale.** Esaminate tutte le 87 segnalazioni residue dei moduli estratti e risolte con impaginazione, riformulazione delle docstring e concatenazione di letterali a valore identico. Zero segnalazioni nei tre sottopacchetti e nello script di controllo. Nei quattro file preesistenti controllati per riga modificata, risolti tre E501 del modeler. Restano due E402 in perimetro e 1509 segnalazioni sulle altre righe di quei file. Il censimento separato dei 22 file storici passa da 2828 a 2396 segnalazioni.
- **Eccezioni in perimetro.** `local_optimization_FWI_velocity_1D.py:24` mantiene l’import da `typing` nel blocco esistente dopo l’impostazione di `MPLBACKEND` e `NUMBA_THREADING_LAYER`. Anticipare il solo import standard spezzerebbe il blocco per soddisfare il controllo. Alla riga 33, l’import da `lab_uw.inversion_windows` resta dopo la configurazione e nella sequenza originale degli import del pacchetto. Entrambi gli E402 restano visibili. I moduli estratti non richiedono eccezioni.
- **Riproducibilità.** `pycodestyle` 2.11.1 è nel gruppo dev di Poetry. Il lock aggiunge soltanto questo pacchetto e il nuovo hash dei metadati. `setup.cfg` fissa 79 e 72. Si applica la selezione predefinita di pycodestyle 2.11.1, con la sua lista standard `E121,E123,E126,E226,E24,E704,W503,W504` e senza nuove esclusioni o soppressioni. Il controllo per righe usa il lato nuovo del diff dalla base R016; l’analisi completa dei file continua a contare separatamente le segnalazioni fuori da quelle righe.
- **Verifiche del completamento.** Confrontati tutti i 12 sorgenti già modificati con il candidato R017 precedente. L’AST coincide eccetto le docstring, con import e annotazioni confrontati nell’ordine effettivo. Verificate sintassi 3.11 e compilazione. Rispetto a R016, la prima passata aveva anticipato solo gli import standard `math` e `typing` in forward, senza spostare gli import di progetto. In density e medium aveva riordinato nomi definiti nei rispettivi moduli, con gli import rimasti locali e nello stesso punto. Nel principale aveva riordinato i nomi di `typing` senza spostare l’istruzione. L’unica annotazione aggiunta è il ritorno privato di `_model_trace`, differito da `annotations` e risolto a `np.ndarray` con NumPy già importato nel restart. Verificate nuovamente identità degli alias e risoluzione delle annotazioni.
- **Evidenze e provenienza.** I 72 test sono attestati dalla prima passata R017. Gli output archiviati dei 23 casi forward coincidono con quelli R016. Gli output dei 14 casi restart e dei due casi di lookup coincidono con quelli R011. Il confronto AST del completamento riguarda lo snapshot `/tmp/r017-final/initial` e il candidato applicativo consegnato, con parità dei valori dei messaggi e dell’ordine delle operazioni. In entrambi i manifest dei replay R017, gli hash di `lab_uw/forward_modeling.py` e `lab_uw/inversion/medium_properties.py` differiscono da quelli di `initial`. Lo snapshot esatto usato per quei replay resta non riconciliato. La coincidenza degli output resta documentata senza attribuire le esecuzioni a `initial` o al candidato finale. Restano i limiti delle fixture sintetiche e del restart fino al confine del solver.

#### Correzioni dopo la revisione

- **Controllo per riga.** Il diff usa `--no-color`. Lo script verifica che tutti i percorsi siano file Python disponibili e tracciati prima di avviare l’analisi. Un E902 viene mostrato come errore del controllo e causa uscita 2 a prescindere dalla riga interessata. Il controllo completo con pycodestyle continua a coprire direttamente anche i file nuovi.
- **Prove mirate.** Sul principale il controllo ordinario e quello con `color.ui=always` producono gli stessi due E402, 842 segnalazioni fuori dalle righe modificate e uscita 1. Percorsi mancanti e non tracciati danno uscita 2, anche insieme a un percorso valido. Una revisione inesistente dà uscita 1. Un file tracciato invariato dà uscita 0. Un E902 simulato nella risposta del linter su una riga fuori perimetro viene mostrato, dà uscita 2 e resta fuori dai conteggi di stile. Pycodestyle 2.11.1 sullo script corretto dà uscita 0.
- **Perimetro e limiti.** I 12 sorgenti applicativi, la configurazione e le dipendenze coincidono con la consegna revisionata. Nessuna nuova esecuzione numerica. Diff completo e log delle prove in `/tmp/r017-review-fixes`.

#### Esito finale

- **R017 chiuso.** La verifica finale conferma la risoluzione dei quattro rilievi. Rieseguite le prove mirate sullo script con gli stessi esiti registrati sopra. Verificati pycodestyle 2.11.1, coerenza del lock e identità dei 12 sorgenti applicativi, di `setup.cfg`, di `pyproject.toml` e di `poetry.lock` con il candidato revisionato. Restano documentate le due eccezioni E402.
- **Evidenze precedenti.** I 72 test e i replay numerici non sono stati rieseguiti per la chiusura. La coincidenza degli output archiviati e il confronto AST degli snapshot identificati restano evidenze distinte. Lo snapshot esatto dei replay resta non riconciliato. Si applicano i limiti già registrati.

Dalla radice del progetto, dopo `poetry install` con il gruppo dev:

```bash
poetry run python -m pycodestyle --version
poetry run python -m pycodestyle --config=setup.cfg \
    lab_uw/modeling lab_uw/inversion lab_uw/visualization \
    tools/check_changed_style.py
poetry run python tools/check_changed_style.py \
    698afc96689c0d62f8cf730bf2756852da8df877 \
    lab_uw/forward_modeling.py lab_uw/density_inversion.py \
    lab_uw/orchestration_restart.py local_optimization_FWI_velocity_1D.py
```

Censimento storico separato, in Bash:

```bash
mapfile -d '' r017_census < <(
    git diff --name-only -z ca777e4 \
        698afc96689c0d62f8cf730bf2756852da8df877 -- '*.py'
)
poetry run python -m pycodestyle --config=setup.cfg \
    -qq --count "${r017_census[@]}"
```

### R018 — pulizia delle dipendenze e dei collegamenti

- **Base e censimento.** R017 chiuso in `46a7798ec07c0b84ccdbf58d47d9a016e5ec4420`, base effettiva di R018. Il perimetro deriva dai file nominati nella storia da R001 a R017, comprese le rimozioni di R002. Consultati i riferimenti a definizioni, moduli e namespace nei sorgenti, nei test e nella documentazione. Elenchi e riferimenti raccolti in `/tmp/r018.08qUpK`. La ricerca statica può non intercettare nomi costruiti a runtime o consumatori fuori repository.
- **Dipendenze eliminate.** L’inversione del mezzo usa NumPy, pathlib e Matplotlib come dipendenze proprie. Rimossi i tre getter e le relative deleghe dal modeler. I 15 getter applicativi del mezzo restano nei punti di lookup concordati, inclusi propagatore, aggiunti, valutatori, geometria e grafica. Rimossi dal modeler `sys`, `floor`, `LA`, `csr_matrix` e `tukey`, da density `json`, dal banco `materials` e dal principale `Plotter`. Il principale conserva `relative_waveform_objective` perché i consumatori adattivi e di confronto accedono al suo namespace. Il restart continua a risolvere il wrapper dal modulo proprietario.
- **Chiamanti e distribuzione.** I test degli helper grafici e del selettore cross-talk importano dai moduli proprietari. Rimossi gli stub dei vecchi overlay dai due test e il fallback vuoto di `UltrasonicDataHandler` dal modeler. L’annotazione punta alla classe effettiva del pacchetto, mentre il forward continua a usare i campi STF senza introdurre controlli di tipo a runtime.
- **Residui e cambiamenti intenzionali.** Rimosse le letture di `name` e `parent` per il grafico disattivato del modello materiale nel forward, insieme ai relativi frammenti commentati e alle stampe grafiche di debug commentate. Il plot della traccia conserva dati e percorso. Dopo una chiamata riuscita, un percorso valido per il plotter non genera più un errore accidentale per la preparazione del grafico disattivato. Rimossi i salvataggi locali di `previous_misfit` inutilizzati, una lettura dell’asse senza consumatori nella calibrazione congiunta e la copia e ritenzione del campo migliore inutilizzate nella calibrazione STF. Il campo migliore della calibrazione congiunta resta necessario al gradiente. Conservate le opzioni filmato e i blocchi disabilitati che le rappresentano. Conservata la lettura anticipata di `central_params` nel forward per mantenere il punto di validazione.
- **Compatibilità.** Restano gli alias storici degli obiettivi, dell’aggiunto, della geometria, del selettore e della grafica, per identità degli oggetti e risoluzione dei nomi pubblici o storici. Rimangono i due metodi di calibrazione e i loro lookup tardivi di propagatore e misfit. Il wrapper `pseudospectral_1D_damped` conserva nome, firma e traduzione storica di bordo, iniezione e padding. Conservati gli helper numerici in coda e il loro fallback Numba, poiché non è escluso l’uso esterno di questi nomi scientifici e la loro dismissione esula dalla rimozione degli import inutilizzati.
- **Verifiche nuove.** Base estratta con `git archive` e candidato dal checkout, in processi Poetry separati con `-I -B` e Agg. I manifest di mezzo, forward e calibrazioni verificano rispettivamente 32, 41 e 27 moduli per albero contro i blob Git della base o i sorgenti del candidato. Identici byte per byte i 19 scenari del mezzo (20 invocazioni, inclusi L-BFGS, densità, continuazione in memoria, override e grafica) e i 20 delle calibrazioni (entrambe le modalità, contrazione e lookup). Dei 23 scenari forward, 21 coincidono e 2 restituiscono ora il risultato dopo il plot a stato, chiamate e scritture identici. Passati 59 test pertinenti. Verificati 20 alias con riferimenti pickle GLOBAL letterali, sei firme, due annotazioni e tre casi di traduzione del wrapper. I controlli R017 danno zero segnalazioni nei moduli estratti e sulle righe Python modificate. Il controllo per righe conta separatamente 1745 segnalazioni sulle altre righe degli otto file.
- **Bilancio e limiti.** Nella patch Python 48 inserimenti e 138 rimozioni, saldo −90. Replay sintetici, grafica osservata alla delega e stato dell’ottimizzatore ripreso in memoria. Nessuna nuova validazione di dati sperimentali, inversioni di produzione, checkpoint reali su disco o matrici P2 reali. I manifest dei nuovi replay identificano gli alberi R018 e non riconciliano lo snapshot storico di R017. Diff completo, script e log in `/tmp/r018.08qUpK`. Intervento predisposto per revisione senza commit.

#### Esito finale

- **R018 chiuso.** La revisione statica conferma la corrispondenza della patch con il checkout e del censimento con la storia Git. I consumatori interni, i lookup applicativi e le dipendenze di compatibilità restano coperti. Nessun rilievo aperto.
- **Replay rieseguiti dal revisore.** I 20 scenari di calibrazione producono snapshot identici tra base e candidato. Dei 23 scenari forward, 21 coincidono e 2 presentano la differenza post-plot intenzionale. Dopo la chiamata grafica il candidato restituisce il risultato e conserva traccia, obiettivo, scritture e chiamata al plotter. Verificati i manifest contro i blob Git e il checkout.
- **Evidenze consultate.** Il revisore ha consultato gli snapshot identici dei 19 scenari del mezzo (20 invocazioni) e gli artefatti dei contratti su alias, pickle, firme, annotazioni e default del wrapper. I 59 test superati sono attestati dal log d’implementazione. Il revisore non li ha ripetuti.
- **Bilancio e limiti.** Saldo di −41 righe Python applicative e −49 nei test. Restano applicabili i limiti scientifici e operativi registrati sopra. Lo snapshot storico R017 resta non riconciliato.

### R019 — control file dell’esperimento

#### Candidato iniziale

- **Base e perimetro.** Base `946bc2423e497edbbcceb005dc44d8cbc345cbed` su `refactor/continuous-development`, working tree iniziale pulito. La configurazione incorporata nel principale è sostituita da `configs/experiments/dds.json`, formato 1. Orchestrazione, namespace dei worker, algoritmo, preprocessing e checkpoint restano nei rispettivi percorsi. Il control file canonico riproduce i valori attivi del checkout, compresi profili P/S, scala, durate indipendenti, griglie, ottimizzatore e diagnostica.
- **Contratto.** `read_control_file` legge JSON standard, `resolve_experiment(document, control_path=...)` valida e risolve anche da memoria e `load_experiment` compone le operazioni. La fusione per campo dà precedenza al profilo, anche nella sorgente. Assenza eredita dove disponibile. `null` è esplicito solo nei campi ammessi. Gli assi dichiarati diventano array float mediante lista o `np.linspace`. La risoluzione dei percorsi espliciti usa la directory del control file e quella automatica riusa `DirectoryManager`. I validatori di polarizzazione, ottimizzatore, adattività e ricerca P2 restano attivi. La mappatura, le unità e le opzioni alternative sono in `docs/experiment_control.md`.
- **Avvio e sincronizzazione.** `--config` sceglie il documento. `--validate-config` termina prima dell’I/O sperimentale. La directory UW completa e ordinata per polarizzazione viene indicizzata prima dei filtri per basename. Il sottoinsieme conserva indice e ordine richiesti dai picchi meccanici. Basename richiesti ma assenti causano un errore esplicito. La configurazione effettiva viene salvata per file con nome esclusivo nella directory dei risultati, anche adattiva o del batch restart. Include l’intervallo meccanico quando risolto. La CLI delle mappe usa il caricatore condiviso con override P/S e basename. Conserva l’intercettazione della funzione di elaborazione e il supporto dei principali storici.
- **Verifiche.** Base da `git archive` e candidato dal checkout in processi Poetry isolati `-I -B`. Snapshot identici per i quattro casi P/S ordinario e calibrato, inclusi argv vuoto e control esplicito, e per l’esportatore delle mappe. Confrontate chiamate I/O sostituite, griglie a livello di byte e dtype, dizionari agli ingressi, troncamento STF, guadagno, ordine delle operazioni e assegnazioni dei percorsi. Il file intermedio seleziona la coppia sync 1 e il sottoinsieme le coppie 1 e 2, con nomi non contigui. Manifest verificati su 2 sorgenti della base e 6 del candidato. Import e annotazioni risolti. CLI valida nei due avvii e rifiuta il documento incompleto con uscita 2 senza creare la radice sperimentale. Superati 41 test pertinenti. Stile R017 pulito sui nuovi file e sulle righe modificate. Restano 1001 segnalazioni sulle altre righe dei tre script preesistenti esaminati.
- **Bilancio e limiti.** Python +1043/−471, saldo +572 tra codice, schema e test. Configurazione JSON +268 righe. Documentazione composta da README, guida e scheda R019. Fixture sintetiche e confini d’I/O sostituiti. Nessuna elaborazione sperimentale, verifica delle matrici P2 reali, riapertura di checkpoint di produzione o prova interattiva della futura GUI. La validazione preliminare non sostituisce le verifiche sui dati durante l’esecuzione. Evidenze e patch in `/tmp/r019-check`. Candidato senza commit.

#### Revisione in sola lettura

- La revisione ha confermato i replay canonici e la conservazione degli indici di sincronizzazione. Ha rilevato cinque P2: frequenza minima nulla, worker omessi in modalità indipendente, politica locale incompatibile con `legacy_stack`, intervallo P2 esplicitamente nullo e sottocartella adattiva non valida. Ha inoltre individuato la duplicazione del percorso canonico nell’esportatore e del default delle iterazioni di restart.

#### Correzione del candidato

- Il filtro e il resolver condividono la validazione delle frequenze. La diagnostica indipendente usa la stessa lettura facoltativa dei worker del calcolo esistente. Il resolver rifiuta le politiche `modulus_viscosity` e `invert_density` con operatori legacy quando usa il relativo percorso di inversione locale DDS. L’omissione e `null` selezionano l’intervallo automatico nei due backend P2. La regola della sottocartella adattiva è ora nella validazione pura chiamata anche da `prepare_params`.
- L’esportatore e il main condividono il percorso canonico. Il runner di restart fornisce il default storico di 200 iterazioni, riusato dal resolver. Il JSON canonico ha mantenuto lo stesso SHA-256. Nel batch di restart l’artefatto registra gli ingressi risolti del control file. La scala e la finestra ripristinate provengono dal checkpoint, con la gestione storica dei checkpoint privi della finestra.
- I 46 test mirati superati coprono la CLI prima dell’I/O, le configurazioni legacy compatibili, la preparazione dei job indipendenti senza avviare worker e i due backend P2 fino al confine di calcolo. Coprono anche l’isolamento delle risoluzioni in memoria e i tre modi del filtro. I replay P/S ordinari e calibrati e la mappa P coincidono con la base e con il candidato iniziale a parità di percorsi temporanei. Verificati mappa con e senza control esplicito, indici sync 1 e 2 e manifest di 5 sorgenti della base e 11 del candidato. Nessuna segnalazione di stile sui file nuovi o sulle righe Python modificate. Quattro test storici di I/O e segnale falliscono allo stesso modo sulla base e sul candidato.
- Le evidenze riproducibili, il log e la patch completa sono in `/tmp/r019-correction`. Le fixture sostituiscono I/O sperimentale, calcoli P2 e processi di inversione. Nessuna verifica su dati sperimentali, checkpoint di produzione o solver P2 reali. Candidato senza commit.

#### Revisione e correzione del percorso nell’esportatore

- La seconda revisione ha confermato i cinque P2 corretti e ha riprodotto una regressione con `--main` alternativo. Senza `--config`, l’esportatore apriva il documento del checkout che forniva il caricatore.
- Il main e l’esportatore condividono ora una sola definizione del percorso relativo. Per un main configurabile, `--config` prevale e i percorsi nel documento restano relativi al documento. Senza override, il percorso è relativo al main selezionato. L’assenza del file atteso produce un errore con il relativo percorso. Il ramo storico conserva la configurazione incorporata.
- Cinque regressioni dell’esportatore verificano main canonico, main alternativo, override esplicito, avvio da un’altra directory e file mancante con uscita 2. Il main storico della base è stato esercitato fino all’intercettazione dell’export. Le fixture sostituiscono l’I/O sperimentale e i casi configurabili si fermano al resolver. Il JSON canonico ha mantenuto lo stesso SHA-256. Diff, patch completa, comandi e provenienza dei sorgenti in `/tmp/r019-map-fix`.

#### Esito finale

- R019 chiuso. Le verifiche d’implementazione comprendono 46 test mirati e i replay P/S ordinari e calibrati. La revisione indipendente ha confermato con 28 regressioni la correzione dei cinque P2 su frequenze, worker indipendenti, politica locale legacy, finestre P2 e sottocartella adattiva. Restano documentati i quattro fallimenti storici comuni alla base e al candidato: due metodi assenti nei test I/O, un argomento scalare passato a `lowpass_mask` e una fixture con cutoff superiore a tutte le frequenze FFT.
- Le ultime cinque regressioni dell’esportatore e la prova separata con il main storico confermano la precedenza di `--config`, il default relativo al main selezionato, l’errore esplicito se il file manca e la compatibilità storica. Alla chiusura sono stati riconciliati patch, delta e hash dei sorgenti con il checkout. Il JSON canonico conserva lo SHA-256 precedente. La corrispondenza delle evidenze ha consentito di chiudere senza ripetere le suite.
- I replay usano fixture e sostituti dei confini d’I/O o di calcolo. Restano fuori dalla verifica le acquisizioni sperimentali, i calcoli P2 con matrici reali, i checkpoint di produzione e la selezione interattiva.

## 14. Leggibilità, convenzioni Python e preparazione al rilascio — 18 novembre 2026

### Obiettivo vincolante

La riduzione della complessità deve produrre codice leggibile, modificabile e conforme alle convenzioni consolidate dell'ecosistema Python. Il numero di righe o cartelle non è una misura sufficiente di qualità. La struttura della sezione 3 è una mappa di responsabilità: non impone di creare undici sottopacchetti. Introdurre file, classi o livelli di astrazione soltanto quando chiariscono un confine reale o eliminano una duplicazione significativa.

Le quattro chat sono un'organizzazione del lavoro, non uno standard di sviluppo Python. Il risultato deve essere utilizzabile e manutenibile dal repository, senza dipendere dalla ricostruzione delle conversazioni.

### Riferimenti e strumenti

- PEP 8 per stile, import, nomi e distinzione fra interfacce pubbliche e interne: https://peps.python.org/pep-0008/
- PEP 257 per convenzioni delle docstring: https://peps.python.org/pep-0257/
- Convenzioni NumPy/numpydoc per documentare funzioni scientifiche: https://numpydoc.readthedocs.io/en/latest/format.html
- Python Packaging User Guide per metadati, build e distribuzione: https://packaging.python.org/en/latest/tutorials/packaging-projects/
- Ruff è la proposta di strumento unico per lint e formattazione, con configurazione nel pyproject.toml: https://docs.astral.sh/ruff/

PEP 8 e PEP 257 offrono convenzioni, non una certificazione completa di qualità. Ruff è una scelta di progetto, non uno standard obbligatorio. Mantenere Poetry e pytest già presenti; non cambiare gestore delle dipendenze o backend di build per il solo refactoring.

### Regole per gli interventi successivi

1. Import espliciti e dipendenze leggibili. Sostituire progressivamente import wildcard, passaggio di globals() e dipendenze recuperate tramite nomi testuali. Non introdurre nuovi consumatori del sorgente AST di altri script per accedere a configurazione e dati.
2. Una funzione ha una responsabilità identificabile. Separare calcolo, I/O, selezione interattiva, salvataggio e grafici dove oggi si intrecciano. Non spezzare una formula o un nucleo numerico soltanto per rispettare una soglia arbitraria di righe.
3. Una sola definizione per ogni funzione nel modulo. Sostituire la stratificazione di ridefinizioni e alias con composizione esplicita. Le differenze scientifiche legittime restano modalità esplicite, non vengono cancellate come duplicati.
4. Codice disteso e nomi chiari. Evitare sequenze di istruzioni compresse con punto e virgola e condizioni complesse su una sola riga. Conservare notazione scientifica standard quando aiuta la lettura; esplicitare unità e significato ai confini delle funzioni.
5. Contratti degli ingressi e delle uscite. Per le interfacce modificate documentare tipi, shape degli array, unità, mutazioni e quantità fisiche. Usare type hint e, dove semplificano davvero, dataclass o TypedDict; non convertire automaticamente ogni dizionario in una nuova classe.
6. Import senza avvio di elaborazioni. La lettura dei dati dell'utente, la creazione di output, la GUI, i pool e le run devono avvenire tramite una funzione di avvio o un comando esplicito. Preservare i comandi esistenti durante la migrazione.
7. Eccezioni comprensibili e mirate. Non nascondere errori di configurazione, incompatibilità dei checkpoint o dati invalidi dietro fallback generici. Distinguere gli errori operativi dalle condizioni previste dal calcolo.
8. Formattazione e lint coerenti. Configurare Ruff in un intervento dedicato, con regole essenziali e poche eccezioni motivate. Applicare la formattazione per ambiti controllati, separandola dalle modifiche numeriche; non eseguire correzioni automatiche indiscriminate su tutto il repository.
9. Compatibilità gestita esplicitamente. Documentare quali funzioni, comandi e formati sono pubblici; migrare i chiamanti e i checkpoint necessari quando si ritira un'interfaccia. Ogni adattatore temporaneo deve avere una condizione di rimozione registrata, per evitare nuova stratificazione permanente.
10. Verifica proporzionata. Usare test di comportamento e regressioni pertinenti. Per modifiche numeriche: confronti con casi noti, convergenza e controlli di gradiente dove applicabili. Per modifiche di soli commenti: i controlli specifici di R001 restano sufficienti. Non sostituire i controlli scientifici con il solo superamento del linter.

### Requisiti prima di dichiarare il software pronto per un rilascio riproducibile

- Dipendenze e versioni Python supportate dichiarate e verificate in un ambiente pulito; distinguere l'installazione per uso dall'ambiente di sviluppo.
- Build della distribuzione e installazione del wheel verificate; import e comandi principali funzionanti anche fuori dalla directory del repository.
- Dati/configurazioni raggiungibili tramite percorsi espliciti, senza richiedere le directory personali dell'autore.
- Test pertinenti eseguibili e loro esito registrato. Automatizzare i controlli essenziali in CI con un intervento dedicato; l'esistenza di 22 file di test non certifica copertura o successo.
- README operativo con installazione, dipendenze, dati richiesti, esempio minimo riproducibile, comandi e limiti. Documentazione delle API e dei formati usati nei workflow supportati.
- Versione del pacchetto, licenza, note di rilascio e contenuto della distribuzione coerenti. La pubblicazione su PyPI non è necessaria per verificare questi requisiti.
- Nessuna garanzia di identificabilità, validità fisica o separabilità delle risposte PZT dedotta dai soli controlli di qualità software.

### Valutazione della base censita

La base presenta una struttura di pacchetto, pyproject.toml, poetry.lock, licenza MIT, 22 file di test e percorsi di validazione reference/synthetic. Sono elementi riutilizzabili.

I principali scostamenti osservati sono architetturali: dipendenze dinamiche, ridefinizioni successive, metodi con responsabilità sovrapposte, script con percorsi personali ed elaborazioni a livello di modulo, documentazione d'uso insufficiente. Nell'archivio non sono presenti configurazioni CI o di lint/formattazione. Non è stata verificata la build né l'installazione pulita; i test numerici non sono stati eseguiti in questo ambiente. R001 riguarda commenti e non cambia questa valutazione.

Conclusione: esiste una base di software scientifico strutturato, ma la manutenibilità è ancora disomogenea e la preparazione al rilascio non è dimostrata. Non si assegna un punteggio o una percentuale arbitraria di conformità.

### Applicazione nel coordinamento

Questa sezione integra i criteri di accettazione delle schede future. La chat 1 li traduce in confini e obiettivi circoscritti; le chat 2/3 li applicano nell'implementazione; la chat 4 li verifica nel diff. Non si estende retroattivamente R001 con formattazioni, rinomine o cambi di API. Prima di assegnare un altro intervento, completare la verifica e l'integrazione registrate per R001.

Modifica di questa sessione: aggiornato esclusivamente il piano unico refactoring_plan.md; nessun sorgente, dipendenza, test o configurazione della repository è stato modificato.



## 15. Workflow desiderato — specificazione dell'utente del 18 novembre 2026

Questa sezione è il riferimento funzionale per le prossime schede. Precisa il prodotto desiderato rispetto alla mappa iniziale, che era ricavata soprattutto dai file esistenti. Non assegna un nuovo intervento e non modifica il software. R001 e R002 sono chiusi; la base locale registrata è `ca777e4309c4baad897b4b79e1b24165a10764ab`, sul branch `refactor/continuous-development`.

### A. Calibrazione: due passaggi distinti

**C1 — identificazione della wavelet efficace.** Si usano le coppie P/S che saranno impiegate negli esperimenti, montate nella configurazione ad angolo zero sul grosso blocco omogeneo di acciaio, circa al centro delle facce maggiori. Geometria e proprietà del blocco vengono dai metadati JSON. Dalla registrazione e dalla funzione di Green pertinente si ricava una wavelet efficace, specificando la relazione con la quantità fisica che si inietterà nel forward.

Lo script di riferimento è `identify_effective_source_wavelet.py`, che l'utente considera attualmente funzionante in questa geometria. Per il lavoro immediato si accetta il perimetro TSV Euroscan/Mistras: supporto TiePie HDF5 e modalità ibrida emissione Mistras/registrazione TiePie sono rinviati. L'esistenza di lettori HDF5 generici non costituisce prova che il workflow di identificazione li supporti. Non generalizzare ora questo script senza una necessità emersa dal lavoro.

**C2 — riproduzione numerica dell'esperimento di riferimento.** Usando la wavelet ottenuta si costruisce una simulazione dello stesso esperimento omogeneo. Il passaggio, avviato con `source_receiver_simulation_parameters`, è ancora da completare: condizioni al contorno, rappresentazione del PZT sorgente/ricevitore, quantità campionata e scala di ampiezza devono essere scelte coerentemente.

Prodotto: una configurazione calibrata di wavelet e operatori che permetta di riottenere la registrazione di riferimento e sia riutilizzabile nel DDS. La corrispondenza con i dati impiegati nella calibrazione non è, da sola, validazione su dati indipendenti né dimostrazione di unicità della rappresentazione. Conservare i due metodi di inversione STF/sorgente-ricevitore e il supporto storico finché la migrazione non è verificata. La possibile rinomina locale dello script resta una modifica distinta da verificare.

### B. Esperimenti: perimetro attuale DDS

**E1 — ispezione indipendente e immagini standard.** Da un esperimento DDS si producono immagini per controllare l'acquisizione, studiare caratteristiche del dato ultrasonico, orientare le selezioni successive e disporre di figure per le pubblicazioni. Lo script è `visual_ispection_standard.py`. Questo è un uso autonomo del software, non soltanto un hook dell'inversione. Le primitive riutilizzate durante l'inversione devono anche poter rappresentare esattamente il dato selezionato per essa.

**E2 — selezione sincronizzata.** Si sceglie l'intervallo dei dati meccanici da invertire, limitato alla parte con onde disponibili e corrispondenza nota tra ogni onda e le misure meccaniche. Il risultato è il dataset effettivo con record, tempi, metadati e selezioni riproducibili.

**E3 — ricerca globale dei parametri medi.** Una grid search su velocità e assorbimento, con densità opzionale, cerca un modello medio che approssimi tempo di volo, contenuto in frequenza e, possibilmente, ordine di grandezza delle ampiezze. Il confronto richiesto conserva la scala di ampiezza: non rinormalizzare i dati o ogni candidato per nascondere il disaccordo. La calibrazione e le convenzioni di ampiezza sono scelte scientifiche esplicite, non espedienti di esecuzione. Le finestre globale, locale e STF restano indipendenti.

**E4 — inversione locale e prodotto primario.** Dal modello iniziale si stimano profili delle proprietà del gouge lungo la direzione di propagazione, associati ai tempi e alle misure meccaniche dell'esperimento. Il prodotto principale è l'insieme di profili, con definizione delle proprietà, coordinate/spessori, provenienza, qualità del fit e limiti di risoluzione; densità soltanto quando esplicitamente inclusa nell'inversione.

**E5 — interpretazione e leggi di stress drop.** I profili, combinati con misure meccaniche quali gli spessori dei due strati di gouge, costituiscono gli ingressi per costruire e verificare leggi che predicano lo stress drop. Analisi PCA, velocità equivalenti e funzionali dei profili sono strumenti possibili di questa fase, non sostituiscono automaticamente il suo obiettivo. L'esistenza di profili con basso misfit non dimostra da sola una legge predittiva: definizioni, dati necessari e verifica delle previsioni richiedono lavoro scientifico dedicato.

### C. Servizi a supporto, distinti dai prodotti scientifici

- Scelta di una onda ogni N, criteri di cambiamento rispetto al rumore e modalità sequenziale/indipendente: strategie di campionamento e gestione del calcolo, configurate e registrate. Cambiare campionamento può cambiare la sequenza di profili disponibile; i confronti devono dichiararlo.
- Ripartenze dopo arresto volontario o interruzione, scheduling, worker e memoria: meccanismi operativi da mantenere, senza moltiplicare le implementazioni del problema scientifico.
- L-BFGS, ricerca del passo e salvaguardie: strumenti dell'ottimizzazione. La correttezza del gradiente rispetto all'obiettivo e al forward scelti resta invece un requisito matematico, non una mera opzione di efficienza.
- Test di I/O, forward, obiettivo, gradienti e checkpoint: supporto trasversale alla verifica dei contratti; non un workflow scientifico alternativo.
- Distribuzione, configurazione esplicita, documentazione e stile: rendono gli stessi workflow eseguibili e modificabili, senza aggiungere nuove finalità fisiche.

### D. Contratti fra le fasi

| Uscita | Utilizzatore | Contenuto necessario |
|---|---|---|
| Wavelet identificata | Calibrazione del riferimento | Registrazione e geometria di origine, asse temporale, unità, convenzione fisica e finestre |
| Problema diretto calibrato | Ricerca e inversione DDS | Wavelet, rappresentazione sorgente/ricevitore, quantità osservata, convenzioni di ampiezza e limiti di trasferibilità |
| Dataset selezionato | Globale, locale e ispezione del dato invertito | Tracce, canali, record, tempi, sincronizzazione, meccanica e preprocessing effettivi |
| Modello medio | Inversione locale | Parametri, geometria, finestra, operatore e valore/componenti dell'obiettivo |
| Profili salvati | Analisi e modellazione dello stress drop | Proprietà stimate, coordinate e spessori, record/tempo, meccanica associata e diagnostica |
| Quantità derivate e previsioni | Confronto con gli eventi osservati | Definizioni, ipotesi, ingressi e criteri di verifica espliciti |

### E. Conseguenze per l'architettura e per la mappa

Organizzare il codice attorno a identificazione della wavelet, calibrazione del riferimento, ispezione, preparazione DDS, ricerca globale, inversione dei profili e analisi orientata allo stress drop. Forward, funzione obiettivo e rappresentazione dell'esperimento sono componenti scientifici condivisi; lettura/scrittura, ripartenze e strategie di esecuzione sono servizi condivisi. Questi sono confini di responsabilità, non una prescrizione di un sottopacchetto per ogni fase.

La mappa `mappa_lab_UW.json` viene aggiornata sulla stessa identità del file, distinguendo stato osservato nel codice, requisiti dichiarati dall'utente e proposte di organizzazione. Nessun ulteriore piano duplicato e nessun nuovo intervento R003 assegnato in questa sessione.

Punto da riesaminare in una scheda scientifica futura: nella base archiviata `local_refine_waveform` passa `amplitude_scale_mode="profiled"`; una sorgente calibrata può imporre il ramo a scala fissata. Occorre rendere coerenti ed esplicite le politiche di ampiezza lungo il percorso scelto. Questo riscontro non autorizza una modifica silenziosa dei risultati o dei parametri durante il refactoring.


## 16. Validazione numerica scientifica DDS: recuperabilità e risoluzione

Requisito aggiunto dall'utente il 18 novembre 2026. Questa è una componente scientifica autonoma del prodotto, distinta dai test di correttezza del software e dalle verifiche del solo riferimento omogeneo. Deve stabilire quali proprietà dei due strati di gouge sono ricostruibili, quando è rilevabile una shear zone e quali sue caratteristiche restano non identificabili.

### Prodotto richiesto

Un insieme riproducibile di esperimenti sintetici, con modelli veri noti, che produca confronti vero/ricostruito e mappe di rilevabilità, localizzazione e recupero dei parametri in funzione di banda, rumore, geometria e parametrizzazione. L'esito non è il solo superamento di un test o il solo basso misfit della traccia.

### Stato del supporto esistente

Riutilizzare `lab_uw/validation/synthetic/` e `configs/synthetic_validation/`, senza avviare un secondo validatore parallelo.

- `generate_observation` usa già una griglia di generazione più fine di quella d'inversione e può aggiungere rumore gaussiano a seme fissato. Questa separazione è utile ma non dimostra da sola l'assenza di errore di modello condiviso.
- `homogeneous.json` rende le proprietà dei gouge uguali a quelle dei blocchi: è un controllo omogeneo dell'intero assemblaggio, non esaurisce il recupero di due strati di gouge uniformi ma distinti dai blocchi.
- `asymmetric_velocity.json` propone velocità diverse per i due strati, con gli altri parametri fissati: è un punto di partenza per la loro identificabilità separata.
- `subwavelength_layers.json` assottiglia entrambi gli interi strati di gouge, permette variazioni del loro spessore e disabilita la locale. Non è un test di shear zone immersa nel gouge.
- La costruzione dei modelli veri e dei candidati attualmente letta usa proprietà uniformi per ciascuno strato. Servono profili veri controllati con banda interna e loro proiezione nel problema d'inversione.
- `_run_local_inversion` nel validatore configura i vecchi limiti di passo e non installa esplicitamente la policy L-BFGS del percorso di produzione. Inoltre costruisce il forward iniziale con `normalize_waveform=True` e poi ne fissa la scala nella locale. Prima di trarre conclusioni scientifiche bisogna allineare in modo esplicito ottimizzatore, obiettivo e politica di ampiezza al workflow che si vuole validare.
- Le metriche già presenti comprendono errori sulle tracce, spettri, tempi, profili e parametri medi; vanno completate con misure per ciascun gouge, falsi positivi, posizione e larghezza della banda. Non sono stati eseguiti nuovi test numerici in questa sessione.

### Campagna progressiva

| Fase | Modello vero | Parametri del test | Domanda |
|---|---|---|---|
| V0 | Riferimenti noti, senza inversione | Discretizzazione spazio-temporale e operatori | Il generatore fornisce dati convergenti e un problema fisico definito? |
| V1 | Due gouge uniformi con stessa velocità, distinti dai blocchi | Geometria, densità e damping noti inizialmente | Si recupera la velocità comune corretta? |
| V2 | Due gouge uniformi con velocità differenti | Prima una velocità ignota alla volta, poi entrambe | Si recuperano separatamente c1 e c2, o soltanto combinazioni equivalenti? |
| V3 | Gouge uniformi, inversione con libertà spaziale | Stesse libertà ammesse ai profili nelle run reali | La locale mantiene profili uniformi o inventa una shear zone? |
| V4 | Banda interna di larghezza finita, prima in un gouge e poi nell'altro | Posizione, larghezza, contrasto di velocità; damping e densità inizialmente noti | Quando la banda è rilevabile, localizzabile e descrivibile quantitativamente? |
| V5 | Banda pari a una/più celle inverse oppure più sottile di una cella | Larghezza fisica e contrasto indipendenti dalla griglia inversa; posizione anche fra i nodi | Che cosa è recuperabile oltre l'effetto efficace sulla traccia? |
| V6 | Gli stessi casi con rumore e maggiori libertà fisiche | Repliche di rumore, banda utile, inizializzazioni; poi damping e densità opzionale | Quanto sono robusti gli esiti e quali trade-off restano? |

All'inizio usare una sorgente nota e operatori coerenti per isolare il problema numerico DDS. Ripetere poi i casi pertinenti con banda e sorgente sperimentali, e con le incertezze del modello di calibrazione, una volta disponibili. La campagna sintetica ideale non deve attendere che sia dimostrata la separabilità delle risposte PZT.

### Due gouge uniformi: distinguere recupero e identificabilità

Con spessori noti, l'approssimazione cinematica elastica del contributo dei gouge al tempo di attraversamento è `T_g = h1/c1 + h2/c2`. Il solo tempo fornisce una combinazione dei due parametri, non una misura indipendente di ciascuno. Il test deve verificare quanta informazione aggiuntiva apportino le forme d'onda effettivamente disponibili nella finestra scelta, evitando di assumere che minimo misfit e parametri individuali corretti coincidano sempre. Esplorare soluzioni equivalenti e inizializzazioni differenti quando si liberano entrambe le velocità.

Per i modelli uniformi, misurare errore sulle velocità di ciascuno strato, variabilità spaziale spuria nei profili liberi, riproduzione della traccia e robustezza al rumore. Non permettere che il resto dell'assemblaggio, dominante in lunghezza, nasconda l'errore sul solo gouge in una metrica globale.

### Shear zone e significato di un punto numerico

Tenere distinti larghezza fisica della banda `w`, passo del forward di riferimento, passo del forward inverso, eventuale distanza fra parametri indipendenti del profilo e lunghezze d'onda della banda utile. La griglia scelta per propagare accuratamente l'onda non coincide automaticamente con la risoluzione del problema inverso.

Per `w` più piccolo della cella o della spaziatura dei parametri inversi, generare la verità su una rappresentazione sufficientemente fine e verificarne la convergenza, mantenendo fisso il modello fisico mentre si raffina. Invertire poi con la parametrizzazione realmente disponibile. Se il generatore non può rappresentare una banda fisica più sottile, serve un equivalente d'interfaccia derivato e verificato: non basta dichiararla presente in un nodo privo di supporto definito.

Una proprietà assegnata a un solo nodo ha un supporto determinato dall'interpolazione e dall'operatore discreto. Non è automaticamente una discontinuità di spessore nullo, né una misura di larghezza fisica pari al passo di griglia. Un parametro di cella può rappresentare un effetto efficace: non assegnargli velocità, contrasto o larghezza microscopici senza la corrispondente verifica d'identificabilità.

La campagna deve separare:

1. **Rilevabilità:** un gouge uniforme è incompatibile con i dati al livello di errore adottato?
2. **Localizzazione:** è distinguibile in quale gouge e in quale intervallo si trova la banda?
3. **Risoluzione dei parametri:** larghezza, contrasto e altre proprietà sono recuperabili separatamente, oppure molte bande producono risposte equivalenti?

Non fissare la soglia fisica di risoluzione uguale al passo di griglia o a una frazione universale della lunghezza d'onda. Determinarla per la configurazione e le quantità effettivamente osservate, esplorando sia `w/passo_inverso` sia `w/lunghezza_d_onda_utile`, con contrasto, posizione e rumore espliciti.

### Confronto dei modelli e controllo dei falsi positivi

Confrontare un modello uniforme e uno eterogeneo sugli stessi dati sintetici, con la stessa sorgente, finestra e politica di ampiezza. Un modello più flessibile può ridurre il misfit anche senza una banda reale: calibrare il criterio di rilevazione su repliche del caso senza shear zone e dichiarare il livello di falsi positivi scelto prima di valutare le bande. Aggiungere rumore realistico e repliche con semi registrati; il rumore gaussiano è un primo controllo, non una caratterizzazione completa del rumore sperimentale.

Evitare successi artificiali dovuti a modelli veri esattamente coincidenti con la griglia della ricerca o con i nodi inversi: includere valori e posizioni non allineati. Variare le inizializzazioni e riportare le famiglie di modelli equivalenti. Fissare prima i parametri di disturbo, poi liberare damping/densità e le incertezze geometriche o di sorgente che si intende ammettere nel workflow reale. Un fallimento controllato del recupero può essere un risultato utile sui limiti dei dati.

### Output della validazione scientifica

- Configurazione riproducibile del modello vero e del modello inverso: geometria, sorgente, operatori, banda, finestre, griglie, parametrizzazione, parametri fissi/liberi, inizializzazione e rumore.
- Traccia vera pulita, rumore, dato invertito e traccia ricostruita, sulla scala di ampiezza dichiarata.
- Profili veri e ricostruiti su coordinate fisiche, con rappresentazione delle celle/basi inverse; confronto per singolo gouge.
- Errori sui parametri recuperabili, localizzazione e larghezza apparente; dispersione fra repliche e soluzioni equivalenti.
- Mappe di rilevabilità/risoluzione in funzione di larghezza e contrasto, ripetute per le posizioni e le condizioni rilevanti; controllo dei falsi positivi nei casi uniformi.
- Separazione dei risultati «banda non rilevata», «eterogeneità rilevata ma parametri non risolti» e «posizione/larghezza/contrasto recuperabili entro criteri espliciti».

### Organizzazione e stato

Questa campagna appartiene alla chat 3 per formulazione scientifica e implementazione nel validatore esistente, con revisione della chat 4. È un requisito del prodotto, non una semplice esecuzione del linter o della suite di unit test. Il primo passo implementativo candidato è l'allineamento del validatore al percorso inverso di produzione; poi V1–V3, prima di ampliare la campagna sulle bande. Le schede operative verranno definite separatamente: nessun R003 e nessuna simulazione sono stati avviati qui.

Riferimenti metodologici di supporto: Fichtner & Trampert (2011), *Resolution analysis in full waveform inversion*, doi:10.1111/j.1365-246X.2011.05218.x; Kaipio & Somersalo (2007), *Statistical inverse problems: Discretization, model reduction and inverse crimes*, doi:10.1016/j.cam.2005.09.027. Le scelte sopra sono una proposta di protocollo per questo DDS, non una citazione di soglie universali da questi lavori.
