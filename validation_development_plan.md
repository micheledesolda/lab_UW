# lab_UW — piano di sviluppo della validazione numerica DDS

Il ramo `validation/dds-numerical` parte da `7efc326`, base integrata
in `main` locale. Il [registro del refactoring](refactoring_plan.md)
conserva gli interventi conclusi, le prove sul run-in e i problemi
operativi preesistenti. La verifica software di riferimento registra
307 test passati e tre fallimenti preesistenti, due sulle API JSON
rimosse e uno sui metadati TSV multicanale.

## Metodo di lavoro

Verifica branch, HEAD, stato Git e [istruzioni del repository](AGENTS.md).
Preserva le modifiche preesistenti e affronta un intervento circoscritto
alla volta. Riusa il percorso operativo DDS, i lettori e i plotter
condivisi. Mantieni generatori e metriche indipendenti da grafica e I/O.
Usa Poetry, pytest e i controlli di stile configurati. Registra qui la
configurazione effettiva, gli esiti e i limiti di ogni verifica,
distinguendo i fallimenti preesistenti dalle regressioni.

## Vincoli scientifici e di compatibilità

- Mantieni formula, default e semantica dell’obiettivo: gamma=0 è L2 quadratico relativo senza contributo spettrale aggiuntivo; il gradiente esposto resta quello di 0.5*J_gamma.
- Mantieni indipendenti STF, finestra globale e finestra locale, con scelte esplicite per canale P/S.
- Preserva scala, segno, unità e provenienza delle ampiezze; nessuna rinormalizzazione implicita. Lo script del riferimento ammette scala firmata, mentre fit_trace_scale condivisa ha nonnegative=True per default e un contratto più ampio per le maschere.
- Gli spettri diagnostici normalizzati non modificano la politica di ampiezza del fit.
- Conserva forward/aggiunto, L-BFGS e salvaguardie, densità, bounds, coordinate costitutive e nodi aggiornabili. Gli alias temporanei devono avere una condizione di rimozione.
- Conserva run_local_source_receiver_inversion e run_local_stf_inversion senza assumere separabili le risposte PZT.
- Mantieni l’ispezione autonoma e quella del dato effettivamente invertito, senza doppio preprocessing.
- Da R021, conserva comandi, risultati e checkpoint del repository corrente, compresi i plotter personalizzati. Il supporto a script esterni e pickle storici è fuori perimetro.
- gouge_1_eta/gouge_2_eta indicano coordinate spaziali normalizzate; non sono automaticamente la viscosità.
- kinematic_velocity confronta arrivi di modelli propagati con una famiglia omogenea a densità/damping globali fissati. Una misura diretta dai dati richiede un procedimento distinto.
- Le densità dei blocchi DDS provengono dai rispettivi metadati
  (`density_g_cm3`). Preserva in uscita coordinate, spessori, proprietà
  stimate, provenienza, modello d’origine e distinzione tra misfit
  valutato e risultato riusato.

## Workflow scientifici da mantenere

**Calibrazione C1.** Identifica la wavelet efficace dalle coppie P/S ad angolo zero sul riferimento omogeneo in acciaio, usando metadati geometrici. Il percorso immediato è TSV Euroscan/Mistras; conserva picking, asse/durata, unità e convenzione della sorgente.

**Calibrazione C2.** Riproduci numericamente il riferimento con wavelet e operatori dichiarati: condizioni al contorno, quantità osservata e scala coerenti. Il prodotto è una rappresentazione calibrata riutilizzabile nel DDS. La separabilità delle risposte dei due PZT resta da verificare.

**DDS.** Ispezione e immagini standard autonome; selezione meccanica sincronizzata con le onde; ricerca globale dei parametri medi; inversione locale dei profili; associazione a tempi/meccanica; analisi e verifica di leggi di stress drop. Campionamento, scheduling e restart sono servizi di questi workflow.

| Passaggio | Contratto essenziale |
|---|---|
| Dataset → globale/locale/ispezione | Stesse tracce preprocessate, canali, rec_n, tempi, sincronizzazione, finestre e provenienza. |
| Modello medio → locale | Parametri, geometria, operatore, scala, finestra e componenti dell’obiettivo. |
| Profili → analisi | Coordinate e spessori, proprietà e densità effettivamente stimate, record/tempo, meccanica, fit e flag di valutazione. |
| Analisi → previsione | Definizioni, ipotesi, ingressi e criterio di confronto con eventi osservati. |

## Vincoli per i dentini

Il forward FD a strati e il tempo teorico ora leggono separatamente
gli spessori dei due dentini laterali (R038). V0–V1 possono partire
con dentini simmetrici. Il banco e il continuo P2 mantengono il
contratto della loro geometria da 0,5 mm, distinta da quella FD.

La diffrazione dei dentini può ridurre l’ampiezza che raggiunge il
ricevitore ad angolo zero. Nei benchmark distinguere questa perdita
apparente, dovuta alla redistribuzione tra direzioni e riflessioni, dalla
dissipazione del gouge. Il caso a smorzamento zero dà il riferimento
elastico. Per il confronto con la rampa usare la stessa geometria
macroscopica, sorgente, ricevitore e velocità dei blocchi. Il modello
continuo mantiene le velocità dei metalli previste dalle matrici e
introduce lo smorzamento nei tratti di gouge tra le interfacce.

I modelli multimodali dei dentini si usano nella ricerca globale.
L’inversione locale richiede l’aggiunto del modello diretto, ancora
assente per questi modelli.

## Recuperabilità e risoluzione

Usa `lab_uw/validation/synthetic` e `configs/synthetic_validation`.
Il preflight documenta il collegamento a ottimizzatore, obiettivo e
politica di ampiezza del DDS nei controlli rapidi. Le prove sulle
bande interne richiedono i casi e i criteri definiti nelle fasi V3–V6.

| Fase | Domanda da verificare |
|---|---|
| V0 | Generatore convergente con operatori e discretizzazione dichiarati. |
| V1 | Recupero della velocità comune di due gouge uniformi distinti dai blocchi. |
| V2 | Recupero separato delle due velocità e famiglie di modelli equivalenti. |
| V3 | Assenza di shear zone spurie quando la verità è uniforme e l’inversione ammette profili. |
| V4 | Rilevabilità, posizione, larghezza e contrasto di una banda interna. |
| V5 | Banda su una/più celle o più sottile della parametrizzazione inversa; posizioni non allineate. |
| V6 | Robustezza a rumore, banda, inizializzazione, damping, densità e incertezze ammesse. |

Tieni distinti passo del generatore, passo del forward inverso, spaziatura dei parametri e larghezza fisica della banda. Un nodo inverso o una frazione universale della lunghezza d’onda non definiscono la risoluzione. Genera bande sottili su una rappresentazione convergente e confronta i due gouge separatamente.

Il tempo T_g=h1/c1+h2/c2 vincola una combinazione dei parametri: verifica l’informazione ulteriore delle forme d’onda. Usa valori/posizioni non coincidenti con la griglia, repliche di rumore e inizializzazioni differenti. Confronta modelli uniformi ed eterogenei con stessa sorgente, finestra e scala; calibra i falsi positivi sul caso senza banda.

Prodotti richiesti: configurazioni riproducibili; dato pulito/rumore/fit; profili veri e ricostruiti su coordinate fisiche; errori per gouge; mappe di rilevabilità/localizzazione/risoluzione; dispersione e soluzioni equivalenti. Distingui banda non rilevata, eterogeneità rilevata ma parametri irrisolti, e parametri recuperabili secondo criteri dichiarati. I test software e un basso misfit non sostituiscono questa verifica.

## Prima tranche eseguibile

1. **Preflight del validatore.** Candidato per revisione su `7efc326`.
   La globale e la locale usano le primitive numeriche DDS, con
   guadagno noto, finestre esplicite e densità prescritta nel controllo
   iniziale. Il caso P è eseguito con L2 quadratica relativa e ripetuto
   con il termine Hellinger. Il controllo S usa L2 con rumore noto.
   Vedi [implementazione e verifica](#preflight-del-validatore-sintetico).
2. **V0, separare errore di griglia da effetto fisico.** Confrontare la
   propagazione elastica 1D con un riferimento stratificato indipendente
   per trasmissione in ampiezza e fase. Usare poi almeno tre risoluzioni
   del generatore DDS sullo stesso asse di acquisizione. Misurare
   errore relativo della traccia, allineamento e spettro. Stimare il
   pavimento numerico prima di valutare contrasti o bande. Verificare
   la compatibilità di sorgente e ricevitore quando si cambia passo.
3. **V1, recuperare un modello noto.** Fare un controllo sulla stessa
   griglia con verità inclusa tra i candidati, poi un recupero con
   verità a griglia più fine e fuori dai nodi della ricerca. Partire
   da due gouge con materiale comune. Misurare recupero dei parametri,
   fit temporale e spettrale, sensibilità al seed e distanza tra i
   candidati equivalenti. Confrontare la globale e il risultato dopo
   la locale. Usare questo caso per provare l’identità fra il percorso
   di validazione e quello operativo.
4. **Confronto omogeneo–stratificato prima di V2–V6.** Aggiungere una
   verità interna a strati con spessore e tempo di transito equivalenti
   all’omogeneo. Il primo controllo analitico usa 0,60 mm a 1.500 m/s
   contro due strati da 0,30 mm a 1.200 e 2.000 m/s, con densità uguale.
   Nel DDS usare un profilo interno con materiale ai bordi controllato,
   per lasciare comuni i dentini. Generare i due sintetici a guadagno
   fisso e confrontare residui per lobo, rapporti di ampiezza, ritardo,
   forma spettrale e fase. Come diagnostica aggiuntiva, misurare il
   residuo dopo il solo guadagno e dopo guadagno più ritardo, sulla
   stessa finestra. Confrontare questi residui con il pavimento V0
   prima di tentare di recuperare il profilo.
5. **Estendere a V2–V6.** Usare il caso uniforme per misurare i falsi
   positivi. Aggiungere poi la posizione, la larghezza e il contrasto
   della banda, variando risoluzione, rumore, seed e parametri attivi.
   Distinguere il miglior fit dalla recuperabilità dei parametri.
   Conservare una suite rapida per regressione e configurazioni
   riproducibili per le campagne più costose.

## Benchmark di errore di modello: generatore 2D → inversione 1D

**Stato del benchmark 2D → 1D: pianificato.** Risultati da produrre
e da verificare. Il benchmark rientra nelle estensioni successive
alla prima tranche e richiede il preflight del validatore sintetico
e i controlli V0. Il primo intervento applicativo è il preflight.
Aggiungere una verità numerica con dentini espliciti in 2D. Invertire la traccia risultante con il percorso 1D
operativo, per misurare quanto velocità, densità, damping ed eterogeneità
ricostruiti compensino la riduzione geometrica. Un buon fit non dimostra
che i parametri recuperati coincidano con quelli del generatore.

### Generatore e operatori dichiarati

- Usare un modello elastodinamico vettoriale con materiali, interfacce,
  dentini e geometria macroscopica espliciti. Dichiarare il piano 2D e
  la sua relazione con dentini e polarizzazione: P–SV e SH costituiscono
  problemi distinti. Registrare l'ipotesi di invarianza nella direzione
  esclusa; il 2D non rappresenta automaticamente un PZT quadrato finito
  nelle due direzioni trasversali.
- Partire da materiali elastici e damping nullo. Per introdurre il
  Kelvin–Voigt, dichiarare la corrispondenza fra coefficienti elastici
  e viscosi 2D e proprietà usate nel forward 1D, senza estendere
  implicitamente un solo coefficiente scalare a tutti i modi.
- Nel primo benchmark usare operatori ideali per sorgente e ricevitore.
  Prescrivere una sorgente meccanica su apertura finita e dichiarare
  la componente osservata e la pesatura spaziale del ricevitore. La trazione normale o tangenziale, la wavelet, il
  segno, le unità e la normalizzazione devono essere espliciti.
- Il ricevitore ideale può integrare il moto sull'apertura. Il suo
  segnale non è automaticamente la tensione di un PZT reale. La
  direttività del problema prescritto emerge dalla soluzione del campo
  e dall'operatore di misura; non richiede una curva empirica assegnata
  indipendentemente a ogni angolo.
- Verificare convergenza spaziale e temporale, rappresentazione delle
  interfacce, estensione laterale e condizioni al contorno. Usare una
  finestra comune in cui gli effetti dei bordi artificiali siano
  controllati. Conservare i dati sullo stesso asse di acquisizione.

### Sequenza dei casi

| Verità 2D | Controllo richiesto sul modello inverso 1D |
|---|---|
| Interfacce piane e materiali elastici | Verificare il caso limite confrontabile, operatori e scala. |
| Dentini espliciti e damping nullo | Misurare errori di velocità/densità e damping apparente introdotti dalla riduzione. |
| Dentini espliciti e gouge KV uniforme | Quantificare il bias delle proprietà uniformi ricostruite. |
| Dentini espliciti e banda interna | Misurare rilevabilità e bias di posizione, larghezza e contrasto rispetto ai controlli senza banda. |

Confrontare il forward 1D a rampe e quello corretto tramite interfacce
multimodali a parità delle condizioni macroscopiche dichiarate. Se le
matrici provengono dal generatore 2D stesso, questa prova valuta la
riduzione/composizione delle interfacce, non costituisce una verifica
indipendente del generatore.

La locale usa il forward 1D dotato del proprio aggiunto. I modelli
multimodali conservano il perimetro globale finché il relativo aggiunto
non è disponibile. Non serve implementare un'inversione 2D per usare
la propagazione 2D come generatore.

### Ampiezze, energia e incertezza strumentale

Confrontare prima a guadagno noto e comune. Se il raccordo 2D–1D
richiede una calibrazione, determinarla sul riferimento dichiarato e
riusarla senza rifittarla per ogni candidato. Il residuo dopo il solo
guadagno o guadagno più ritardo resta una diagnostica separata, con
fattori e ritardi esportati.

Registrare il segnale sull'apertura ricevente e bilanci di energia
coerenti con sorgente, contorni e intervallo temporale: trasmissione,
riflessione, redistribuzione laterale, conversione di modo e dissipazione.
L'ampiezza ridotta sul ricevitore non misura da sola l'energia dissipata.

Ripetere i casi iniziali variando apertura, distribuzione della sorgente
e pesatura del ricevitore, mantenendo ciascuna scelta nota nel generatore.
Distinguere il bias geometrico a operatori noti dalla sensibilità alle
incertezze strumentali.

La calibrazione attuale sul riferimento assiale vincola la risposta
complessiva misurata; non identifica separatamente campo emesso e
sensibilità angolare ricevente. Una caratterizzazione successiva può
usare misure spaziali/angolari, vibrometria e un modello piezoelettrico
accoppiato oppure una sorgente efficace spazio-temporale. Una wavelet
efficace che incorpora già la catena strumentale non va combinata con
un modello esplicito che conteggi nuovamente la stessa risposta.

### Prodotti e dipendenze

Produrre configurazioni e verità 2D riproducibili, tracce e campi utili,
operatori e bilanci energetici, risultati delle ricerche/inversioni 1D,
errori delle proprietà per gouge e confronto dei residui con errore
numerico e rumore. L'artefatto 2D deve alimentare gli ingressi condivisi
del validatore senza duplicare obiettivo, ottimizzatore o renderer.

Prima dell'implementazione serve un audit del codice che genera le
simulazioni 2D originali: geometria, materiali, discretizzazione,
eccitazione, contorni ed estrazione dei segnali. Le sole matrici P2
esportate non sono sufficienti. Il modello ideale consente conclusioni
condizionate agli operatori prescritti; il trasferimento quantitativo
al laboratorio richiede verificarne l'adeguatezza sperimentale.

Riferimenti metodologici da valutare per la caratterizzazione, non
calibrazioni già disponibili dei PZT del DDS:

- [Bürchner et al., *Reconstructing effective ultrasound transducer models via distributed source inversion* (2026)](https://arxiv.org/abs/2603.24415): ricostruzione spazio-temporale di una sorgente efficace da misure del campo.
- [Aleksiewicz-Drab et al., *Directivity and Excitability of Ultrasonic Shear Waves Using Piezoceramic Transducers* (2024)](https://doi.org/10.3390/s24113462): modello e misure di onde guidate, con sensibilità al montaggio; non una risposta angolare direttamente trasferibile al DDS.
- [Ono et al., *Transmission Sensitivities of Contact Ultrasonic Transducers and Their Applications* (2021)](https://doi.org/10.3390/s21134396): caratterizzazione di trasmissione, ricezione e carico.

## Verifiche mirate emerse dal run-in

Queste prove si appoggiano ai riferimenti V0–V1. Usare la prima onda S
(record 10938, circa 60 MPa di sforzo normale) per il confronto con il
dato reale. Il gouge iniziale uniforme è un’ipotesi di lavoro. Per
misurare il recupero dei parametri usare sintetici a verità nota.

- **Minimi locali di velocità (V3–V6).** Rappresentare un minimo fisico
  con una banda di larghezza finita, anche se sul modello inverso
  occupa un solo nodo. Variare separatamente profondità del minimo,
  larghezza e posizione, anche tra nodi, e includere bande con lo
  stesso ritardo integrato rispetto al fondo. Per la banda in frequenza
  effettivamente osservata, riportare le lunghezze d’onda nel gouge
  circostante e nella regione lenta. Verificare prima la convergenza
  della traccia sintetica nei casi con velocità minima più bassa.
  Poi confrontare le differenze di traccia e spettro con l’errore
  numerico V0 e con il rumore. Distinguere il recupero del ritardo
  complessivo dalla capacità di recuperare separatamente velocità
  minima, larghezza e posizione. Misurare anche la frequenza con cui
  l’inversione produce un minimo spurio partendo da un gouge uniforme.
- **Spessore, velocità e densità (V1–V2, V6).** Ripetere lo stesso caso
  con i due spessori candidati della prima onda, `rgt_lt` (0,790647 mm,
  quello usato nell’analisi) e `lt_ec` (0,840429 mm). Tenere fissi sorgente,
  finestra e guadagno nel primo confronto. Tracciare come si spostano
  i minimi in velocità, impedenza e densità, prima a densità prescritta
  e poi a densità libera. Verificare se la densità ottima supera
  1,8 g/cm³ con il secondo spessore e quanto dipende dal guadagno e
  dallo smorzamento. Per le densità fisicamente plausibili dichiarare
  composizione anidrite–dolomia, porosità ipotizzata e sforzo normale.
- **Dentini, dissipazione e densità nelle cavità (V0, V6).** Confrontare
  rampa 1D, matrici elastiche dei dentini e modello continuo con
  smorzamento nel gouge, osservando la trasmissione ad angolo zero.
  Dichiarare geometria e velocità dei metalli in ogni confronto e
  partire da condizioni comuni come indicato sopra. Misurare ampiezza,
  ritardo, forma dei lobi e spettro, usando il caso elastico per
  misurare quanto cambia il segnale per la sola geometria. Usare come
  riferimento sperimentale la ricerca da 36 combinazioni sulla prima
  onda, con minimo a 1,8 g/cm³ al bordo inferiore e guadagno profilato
  circa 6,43. Considerare separatamente l’ipotesi di gouge più poroso
  nelle cavità. Il modello attuale usa una sola densità per cavità e
  strato centrale. Per isolare quell’effetto serve un modello con due
  densità, da provare inizialmente su sintetici rispetto al caso a
  densità uguale.
- **Finestra, metriche e guadagno comune (V1, V6).** Verificare sul
  dato ispezionato che la finestra includa l’inizio dell’arrivo diretto.
  Per confrontare i modelli usare stessa finestra e guadagno noto sui
  sintetici. Ripetere poi lo scan a guadagno fissato per tutti i record,
  profilando i soli parametri d’impedenza per onda. Riportare le
  curve minime per onda, la graduatoria comune, i parametri dei minimi
  e quanti cadono sui bordi. Provare su sintetici con guadagno noto e
  confrontare con le cinque onde del run-in. Usare L2 relativa,
  Hellinger quadratica e la loro somma, con figure DDS di traccia e
  spettro dei vincitori. Quantificare quanto è ampio l’intervallo
  compatibile col rumore e se il guadagno comune è identificabile.

## Preflight del validatore sintetico

Candidato per revisione su `validation/dds-numerical`, base `7efc326`.
Verifica il collegamento fra i componenti software e l'identità numerica
degli ingressi equivalenti. I controlli V0, il recupero a griglie
indipendenti, la risoluzione e l'identificabilità restano da studiare.

### Implementazione e migrazione

- Il generatore, la griglia globale e il seed usano `run_dds_forward`.
  Gli assi fisici usano il validatore DDS e il modello di materiali è
  quello del forward operativo. La ricerca conserva gli assi comuni
  e quelli distinti per gouge. Il seed è il minimo del punteggio
  dichiarato sull'insieme dei candidati delle due griglie.
- `amplitudes.mode=fixed` e `amplitudes.gain` sostituiscono la scala
  profilata per candidato e poi congelata al seed. Il guadagno agisce
  sulla traccia del ricevitore sull'asse di acquisizione. Ogni forward
  e ogni trial parte dalla propria traccia non scalata. Con una
  sorgente calibrata il guadagno è già nella STF e il fattore sulla
  traccia deve valere 1. La STF HDF5 ordinaria conserva segno e asse
  temporale e usa la troncatura del DDS.
- `windows.global`, `windows.local` e `windows.diagnostic` sostituiscono
  `direct_window`. Usare `mode=explicit` con `interval_us` per replicare
  gli indici, inclusi gli estremi campionati. Le configurazioni
  sintetiche precedenti usano `truth_travel_time`, una scelta del
  benchmark ricavata dal modello vero. I controlli rapidi usano
  finestre esplicite e una STF analitica a picco unitario dichiarato.
  La durata e il campionamento della STF sono indipendenti dalle
  finestre.
- `objective.global` e `objective.local` dichiarano `spectral_gamma` e
  `taper_fraction`. Gamma zero usa la L2 relativa quadratica. Gamma
  uno somma la Hellinger quadratica alla L2. Il gradiente resta quello
  di mezzo obiettivo. Gli spettri delle figure sono diagnostici.
- `inversion.local.local_material_mode` e
  `inversion.local.local_optimizer` sostituiscono passi, soglie e
  riduzioni del solver storico. La preparazione numerica condivisa
  attiva `material_search` con L-BFGS proiettato. Nel controllo
  rapido la densità è fissata al profilo del seed, velocità e
  smorzamento possono variare nei gouge e nelle rampe, e le coordinate
  dell'ottimizzatore sono modulo e viscosità. I nodi e i limiti di
  velocità sono quelli della locale DDS. Il limite massimo di damping
  dichiarato nel forward dimensiona il passo temporale. La proiezione
  locale impone damping non negativo secondo la policy operativa.
- `validation_summary.json` riporta configurazione risolta, indici,
  operatori, PPW, dx, dt, obiettivi, policy e cronologia. I CSV
  riportano candidati e componenti del punteggio. L'NPZ conserva
  traccia pulita, rumore, dato usato nel fit, STF, limiti nodali e gli
  stati di verità, vincitore globale e locale. Le metriche conservano
  i confronti preesistenti e aggiungono errori per gouge su velocità,
  smorzamento, densità e impedenza. I profili sono interpolati sulle
  coordinate fisiche della verità, entro il dominio campionato comune.
  Con verità nulla si riporta l'errore assoluto e il relativo è
  assente (`null`).

### Verifica rapida

```bash
MPLBACKEND=Agg NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.synthetic \
  --suite configs/synthetic_validation/preflight_suite.json \
  --no-plots --output-root /tmp/lab-uw-dds-preflight
```

```bash
MPLBACKEND=Agg NUMBA_THREADING_LAYER=workqueue poetry run pytest -q \
  tests/test_synthetic_preflight.py tests/test_synthetic_validation.py
```

I controlli includono P con gamma 0 e 1 sullo stesso caso e S con
gamma 0. La generazione e l'inversione usano la stessa griglia
(8 PPW richiesti), densità dei gouge 2,4 g/cm³ e guadagno 1,7. La prova
permanente costruisce separatamente materiali, STF, finestre e
candidati per l'ingresso operativo. Confronta punteggi, seed, griglia,
tracce, profili e cronologia con gli archivi del validatore, e verifica
che densità, regioni fissate e scala restino invariate. Un controllo
separato verifica il contratto di scala unitaria per la sorgente
calibrata. La finestra automatica e la calibrazione sperimentale
restano fuori dal confronto di identità.

| Controllo | Passi L-BFGS accettati | Obiettivo finale nella finestra locale |
|---|---:|---:|
| P, L2 | 2 su 2 | 0,00318434 |
| P, L2 + Hellinger | 2 su 2 | 0,00331506 |
| S, L2 | 2 su 2 | 0,00373534 |

La suite completa ha dato 313 passaggi e tre fallimenti riprodotti
separatamente su `7efc326`. Due test si aspettano le API JSON rimosse
(`save_waveform_json` e `serialize_value`). Il terzo si aspetta il
campo `empty_line_indices` nei metadati TSV multicanale.

Il prossimo intervento scientifico previsto è V0, con il riferimento
stratificato indipendente e i controlli di discretizzazione.

### Correzioni dalla revisione del preflight

- L'accettazione dei parametri della ricerca globale verifica ciascun
  gouge attivo. Per una verità esattamente nulla, dichiarare la
  tolleranza in `acceptance.absolute_parameter_tolerances`. Ogni
  voce usa il nome del parametro fisico, ad esempio
  `"gouge_damping_1": {"unit": "cm^2/us", "tolerance": 0.001}`.
  Il criterio è inclusivo. Se manca una tolleranza assoluta,
  `parameter_acceptance` indica `not_evaluated`. Quando il recupero
  dei parametri è richiesto, questo esito impedisce il PASS globale.
  Il caso `homogeneous.json` prescrive tolleranza assoluta zero
  per entrambi i damping. Per una verità non nulla resta in vigore
  `max_active_parameter_relative_error`. Il massimo riassuntivo
  aggrega solo gli errori relativi definiti.
- `waveform_relative_squared_l2` indica l'errore di forma d'onda
  nella finestra diagnostica, pari al quadrato della norma del
  residuo diviso il quadrato della norma del dato. Nei control file
  sostituire `max_waveform_relative_l2` con
  `max_waveform_relative_squared_l2` mantenendo il valore.
  Le voci `*_profile_relative_l2_norm` e `relative_l2_norm` per gouge
  indicano la norma L2 del residuo divisa per la norma della verità
  sulle coordinate fisiche comuni. L'obiettivo di fit `J_gamma`
  usa la propria finestra, il taper e il contributo spettrale
  dichiarati. I valori numerici delle metriche sono conservati.
- Il modeler crea il plotter predefinito al primo accesso. Con
  `--no-plots` il preflight numerico conserva le impostazioni
  Matplotlib. I plotter personalizzati continuano a usare lo stesso
  attributo, anche nelle istanze deserializzate.

Verifica delle correzioni su `7efc326` con le modifiche già
revisionate. Passati 59 test mirati, inclusi il damping recuperato
sopra, sotto e sul limite assoluto, la tolleranza mancante, il
criterio relativo, la sentinella sul costruttore e sulle impostazioni
Matplotlib, il rendering PNG effettivo, il dispatch dei plotter
personalizzati e il salvataggio e la ricostruzione DDS. La suite
rapida P-L2, P-spettrale e S-L2 ha ancora accettato due passi per
caso. Le prove di revisione sulle differenze finite direzionali
e sul guadagno 1,7 restano applicabili, poiché il calcolo numerico
è lo stesso. Candidato per verifica conclusiva delle correzioni.

### Chiusura del preflight sintetico

Preflight integrato su `validation/dds-numerical` dopo la revisione
conclusiva del candidato su base `7efc326`. Il validatore usa
`run_dds_forward` e la locale DDS `material_search` con L-BFGS
proiettato. Il guadagno noto è fisso e si applica una sola volta
alla traccia del ricevitore. I due ingressi numerici indipendenti
hanno prodotto risultati equivalenti nei casi P con L2, P con
L2 più Hellinger e S con L2.

**Verifiche rieseguite nella revisione conclusiva.** Passati 59 test
mirati. La suite CLI senza figure ha completato i tre casi con due
passi L-BFGS accettati ciascuno, senza costruire plotter, creare
figure o modificare le impostazioni Matplotlib. Verificati anche
dispatch dei plotter personalizzati, ricostruzione DDS e rendering
PNG effettivo. Per verità esattamente nulle si usa una tolleranza
assoluta per parametro, con unità dichiarata e limite inclusivo.
La tolleranza mancante produce `not_evaluated`. Quando il recupero è
richiesto, questo esito fa fallire il caso e la suite con codice CLI
1. Per verità non nulle resta il criterio relativo. Report e
riepilogo distinguono la L2 relativa quadratica della forma d'onda,
la norma L2 relativa del profilo e l'obiettivo `J_gamma`.

**Evidenze consultate nella revisione conclusiva.** I precedenti
confronti direzionali con differenze finite sui trial effettivi,
a guadagno 1,7 e gamma 0 e 1, confermano il gradiente di
`0.5*J_gamma`. Sono state riusate anche le verifiche del guadagno
fisso e dell'equivalenza dei due ingressi DDS. La suite completa
precedente aveva registrato 313 passaggi e tre fallimenti già
riprodotti sulla base. Le selezioni dei test restano distinte.
Sorgenti e test coincidono con il candidato approvato.

Il preflight verifica il collegamento software e l'identità numerica
nei casi coperti. Convergenza, risoluzione e identificabilità restano
da valutare nelle fasi V0–V6. V0 resta il prossimo intervento.
