# lab_UW — piano di sviluppo della validazione numerica DDS

Il ramo `validation/dds-numerical` parte da `7efc326`, base integrata
in `main` locale. Il [registro del refactoring](refactoring_plan.md)
conserva gli interventi conclusi, le prove sul run-in e i problemi
operativi preesistenti. La verifica software di riferimento registra
307 test passati e tre fallimenti preesistenti, due sulle API JSON
rimosse e uno sui metadati TSV multicanale.

Per il funzionamento corrente e la riproduzione da checkout, vedere
la [guida metodologica S10938](docs/validation/s10938_method.rst) e la
[procedura di riproduzione](docs/validation/s10938_reproduction.rst).
Questo piano conserva cronologia, evidenze e questioni aperte.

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

Il collegamento eseguibile è documentato nella
[guida PZT](docs/validation/pzt_instrumentation.rst#c2-1-rigenerazione-del-blocco-s-da-50-mm).
Il comando `python -m lab_uw.validation.reference pzt-block` legge il
caso `configs/reference_validation/pzt_block_s.json` e scrive
`response.npz` e `report.json`. La figura PNG è opzionale.

##### Esito del collegamento numerico C2.1

Base effettiva `ab0870d097ae2a0d8e24b1aa6f1a33d71c36b6ce` su
`validation/dds-numerical`. Le sette modifiche tracciate e i sette
file locali non tracciati del censimento iniziale sono preservati.
Il piano riceve la presente integrazione documentale. Indice vuoto
e tre stash preservati.

Censimento C1 del caso nella guida. Il profilo, la geometria, il
Green della lastra e la quadratura standard sono distinti dai TSV,
dal trigger e dalle misure strumentali necessarie a C2.2. Riutilizzati
`reference_si.slab_mobility`, `equations.mobility_matrix` e
`instrumentation.response_from_cache`. Stessa geometria, segno,
montaggi, impulso e asse di confronto della consegna. Il filtro è
separato dalla risposta. Il guadagno osservativo resta un metadato.

**Rieseguito.** Rigenerazione completa di 5.243 bin e confronto con
le fixture. Scarti massimi L2 relativi di 9,30e-16 nelle mobilità
(soglia 2e-12), 5,20e-16 nel trasferimento complesso (2e-12)
e 5,78e-16 nelle quattro forme d'onda (3e-11). Parte reale minima
delle parità 6,03e-5 m/s/N, sopra il limite di -1e-12, e reciprocità
esatta della matrice. Il trasferimento di riferimento è ricalcolato
dalle mobilità congelate. Le forme d'onda complete sono confrontate
con gli array archiviati.

La replica completa in copia isolata, senza fixture o cache e con
`--no-compare`, ha riprodotto esattamente tutti gli array del run di
confronto. La provenienza dei moduli è stata verificata e il processo
numerico ha escluso grafica, lettori e driver. La modalità rapida
a 42 bin ha confrontato la ricostruzione con la stessa proiezione
delle mobilità congelate. Verificato il PNG opzionale. Passati
35 test mirati, di cui due nuovi e 33 del nucleo già integrato.

**Consultato.** Le verifiche archiviate delle formulazioni SI e
adimensionali, della fattorizzazione e delle sensibilità rimangono
evidenze delle rispettive impostazioni. La nuova verifica usa la
quadratura standard e la passività campionata. Accuratezza al
raffinamento nel dominio sperimentale, fase, ampiezze fra durate,
echi predittivi e trasferimento DDS restano aperti. Il confronto
sulla fixture verifica la riproducibilità numerica. V0 resta aperto.

###### Chiusura software C2.1

Il collegamento dal Green SI al nucleo PZT accoppiato e alla
ricostruzione della tensione è riproducibile dal checkout.
La revisione conclusiva ha rieseguito due regressioni, entrambe
passate. Il log dei 35 test della consegna è stato consultato
separatamente e include le due regressioni e i 33 test del nucleo.

In una copia isolata, `--no-compare` ha rigenerato i 5.243 bin
senza cache, fixture o accessi all'archivio. Tutti gli array
coincidono esattamente con quelli del run con confronto. Gli errori
ricalcolati per mobilità, trasferimento complesso e quattro tensioni
coincidono con il report e rispettano le relative soglie. La
modalità rapida usa 42 bin e confronta le tensioni con la proiezione
sugli stessi bin, mentre il confronto con le forme d'onda congelate
resta riservato al run completo.

Un riferimento a norma zero produce `relative_l2=null`,
`passed=false` e un `RuntimeWarning`. Il rilievo è non bloccante
per i casi approvati, i cui riferimenti hanno norma positiva.

La chiusura riguarda il collegamento software. Sensibilità numerica,
calibrazione fisica, trasferimento al DDS e V0 restano aperti.

## Workflow scientifici da mantenere

**Calibrazione C1.** Identifica la wavelet efficace dalle coppie P/S ad angolo zero sul riferimento omogeneo in acciaio, usando metadati geometrici. Il percorso immediato è TSV Euroscan/Mistras; conserva picking, asse/durata, unità e convenzione della sorgente.

**Calibrazione C2.** Riproduci numericamente il riferimento con wavelet e operatori dichiarati: condizioni al contorno, quantità osservata e scala coerenti. Il prodotto è una rappresentazione calibrata riutilizzabile nel DDS. La separabilità delle risposte dei due PZT resta da verificare.

Un'eventuale correzione residua resta separata dalla calibrazione fisica.
Va motivata da un residuo ripetibile, dichiarata con il proprio dominio
e verificata su durate o pacchetti esclusi dalla stima prima dell'uso.

L'esportazione deve rendere espliciti
sorgente, risposta del ricevitore e carichi dei due montaggi, con unità e
orientamenti utilizzabili nel collegamento DDS.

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

## Prima parte di V0 — Riferimento elastico stratificato

Candidato per revisione su `validation/dds-numerical`, base
`f337d4f2361fcb6f7b2df7d3fe101a647bec501c`. Il riferimento è una
soluzione continua esatta in ciascuno strato, composta per continuità
di velocità e trazione. Usa lo stato (velocità, sforzo) senza
dipendere dal kernel FD o dall'aggiunto. I problemi scalari P e S
a incidenza normale rappresentano rispettivamente spostamento
longitudinale e tangenziale lungo la polarizzazione prescritta,
con sforzo normale o tangenziale corrispondente.

### Problema confrontato e convenzioni

Il controllo dichiara cinque strati piani e netti di spessori
0,50 / 0,125 / 0,75 / 0,125 / 0,50 cm e densità
7,8 / 2,5 / 7,8 / 2,7 / 7,8 g/cm³. Le velocità in cm/µs sono
0,56 / 0,24 / 0,60 / 0,27 / 0,56 per P e
0,34 / 0,15 / 0,36 / 0,17 / 0,34 per S. Il damping è zero.
Il forward DDS effettivo usa scanalature di larghezza zero
in questo controllo, per escludere le rampe. La modifica al
costruttore sintetico ammette questo valore. Le configurazioni
operative mantengono i propri spessori.

La sorgente meccanica a sinusoide finestrata è centrata a
1,25 MHz, dura 2 µs ed è campionata a 0,002 µs. Si acquisiscono
14 µs a passo 0,01 µs. Il cutoff di 2 MHz serve alla griglia
FD con 24 punti richiesti per la lunghezza d'onda minima.
La banda valutata è 0,50–1,75 MHz. Le finestre sono 2,5–11 µs
(P) e 5–13,5 µs (S). Entrambi i modelli includono le
riflessioni alle facce libere e alle interfacce interne.

L'origine temporale è il primo campione della sorgente.
Il DDS interpola la STF sulla griglia di simulazione. La sorgente
è un'accelerazione distribuita con pesi a normalizzazione integrale
e supporto troncato alla faccia sinistra. Si registra la velocità
alla faccia destra, usando i pesi del ricevitore DDS con somma
unitaria. Il segno positivo segue la polarizzazione. La STF
ha unità cm²/µs², il peso di sorgente ha unità 1/cm e il loro
prodotto ha unità di accelerazione. Integrando il bilancio della
quantità di moto nel volume di controllo si ottiene, per ogni
punto sorgente, la forza per area come densità per larghezza
del volume per accelerazione. La larghezza è dx nei nodi interni
e dx/2 ai bordi. Il salto dello sforzo a trazione positiva è
l'opposto di questa forza. Il riferimento applica la derivata
temporale del ricevitore con la stessa associazione dello stato
post-aggiornamento u[n+1] all'istante t[n], poi interpola
sull'asse acquisito. Il guadagno noto 1,7 si applica alla traccia.

La trasformata usa exp(-s t), con parte reale positiva per
rendere trascurabili le repliche FFT del sistema libero.
Il raddoppio del periodo a smorzamento esponenziale invariato
cambia la norma della traccia di meno di 8e-11 in entrambi i casi.
Il controllo omogeneo confronta anche le ampiezze e i ritardi
degli echi con la serie analitica. Lo smorzamento esponenziale
serve all'inversione della trasformata e viene rimosso dalla
traccia conservata.

### Controlli e risultati

Le regressioni verificano mezzo omogeneo, singola interfaccia,
lastra finita e sequenza con due gouge contro formule o ricorsioni
analitiche indipendenti. Nei test con semispazi aperti il bilancio
di potenza è |r|² + (Z_destra/Z_sinistra)|t|² = 1 per coefficienti
di velocità. La riflessione di sforzo ha segno opposto e la
trasmissione di sforzo include Z_destra/Z_sinistra. Per questi
controlli si usa un margine di cento epsilon di macchina per
prodotti di piccole matrici a contrasto finito. Il controllo
temporale omogeneo tiene conto delle repliche esponenzialmente
attenuate e dell'arrotondamento FFT.

Il confronto principale è con la geometria netta prescritta.
Un secondo riferimento sposta solo le interfacce a metà fra
nodi di materiali diversi. Una terza diagnostica sostituisce
la fascia di larghezza dx attorno a ciascuna interfaccia
campionata con uno strato che usa la rigidezza media aritmetica
della faccia FD e la densità media delle due mezze celle.
Quest'ultima prova misura l'effetto di un modello continuo
modificato e resta distinta dal confronto a interfacce nette.

| Caso | Primo transito [µs] | Norma L2 relativa netta | Netta, L2 quadratica relativa | FD/riferimento RMS | Ritardo da fase [µs] | Norma con rigidezza di faccia |
|---|---:|---:|---:|---:|---:|---:|
| P | 4,01951 | 0,331991 | 0,110218 | 1,02981 | -0,02467 | 0,02837 |
| S | 6,59314 | 0,247349 | 0,061181 | 1,02815 | -0,00612 | 0,04222 |

Il solo spostamento delle interfacce lascia norme del residuo
di 0,326 e 0,240. Il riferimento a rigidezza media di faccia
spiega gran parte dello scarto alla risoluzione scelta. I
massimi scarti di ampiezza e fase nella banda utile del
confronto netto sono 2,03 dB e 0,639 rad (P), 1,49 dB e
0,405 rad (S). Le stime spettrali usano una finestra Tukey del
10% ed escludono i bin sotto il 5% del massimo di ciascuna
traccia nella banda. Il ritardo è la pendenza con segno opposto
della fase differenziale svolta sul tratto continuo più lungo
di bin validi. Serve come diagnostica e le tracce esportate
conservano tempo e guadagno prescritti.

La prova uniforme FD usa dx pari a 0,005 cm come nel caso P e
verifica l'ampiezza e il ritardo senza il contributo delle
interfacce. La tolleranza del 5% sulla norma lascia margine
alla dispersione del secondo ordine in spazio e tempo.
I casi stratificati verificano, a griglia fissata, che il residuo
con il riferimento a rigidezza di faccia sia inferiore a un
quarto di quello con interfacce nette o spostate. Non si usa
questo criterio come soglia di accuratezza per le interfacce
nette. Il kernel operativo è rimasto invariato.

Il caso P ha 401 nodi con dx 0,005 cm e il caso S 641 nodi
con dx 0,003125 cm. Entrambi hanno 4.201 passi temporali con
dt 0,003333 µs. Nell'esecuzione registrata il forward ha
richiesto 0,62 s (P, prima chiamata) e 0,19 s (S). Tutti i
riferimenti e i controlli di padding hanno richiesto circa
0,35 s (P) e 0,37 s (S). I tempi dipendono dal riscaldamento
del kernel e dalla macchina.

### Riproduzione

```bash
MPLBACKEND=Agg NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic \
  --config configs/synthetic_validation/v0_elastic_layers.json \
  --output-root /tmp/lab-uw-v0-elastic

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render /tmp/lab-uw-v0-elastic/p
MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render /tmp/lab-uw-v0-elastic/s
```

Ogni caso salva `report.json` e `traces.npz` con riferimento,
traccia FD, residuo, assi, operatori, spettri e diagnostiche.
Il renderer usa solo questi prodotti. Passati 40 test mirati
del riferimento, del preflight sintetico e del forward DDS.

```bash
MPLBACKEND=Agg NUMBA_THREADING_LAYER=workqueue poetry run pytest -q \
  tests/test_elastic_layer_reference.py tests/test_synthetic_preflight.py \
  tests/test_synthetic_validation.py tests/test_dds_numerical_preparation.py \
  tests/test_effective_surface_modeler.py
```

La seconda parte di V0
resta il confronto DDS a più risoluzioni su asse di acquisizione
comune, per misurare la convergenza e il pavimento numerico.

### Chiusura della prima parte di V0

Integrato su `validation/dds-numerical` il riferimento elastico
stratificato indipendente dal kernel FD e dall'aggiunto. I
controlli analitici coprono mezzo omogeneo, singola interfaccia,
strato finito e due gouge, con bilancio energetico pesato per
impedenza e convenzioni distinte per velocità e sforzo. La
revisione ha verificato facce libere, segno e tempi di
propagazione, conversione della sorgente con i mezzi volumi di
bordo, campionamento temporale del ricevitore e guadagno fisso 1,7.

**Discrepanza rispetto al riferimento fisico.** La norma L2
relativa a interfacce nette resta 33,20% per P e 24,73% per S.
Il controllo P omogeneo allo stesso dx di 0,005 cm dà 0,97%.

**Diagnostica della rigidezza di faccia.** La norma L2 relativa
scende a 2,84% per P e 4,22% per S rispetto a questo secondo
modello. Ogni fascia larga dx fra nodi di materiali diversi
usa il modulo elastico medio aritmetico della faccia FD e la
densità media delle due mezze celle. La costruzione è
deterministica e usa i coefficienti discreti, senza adattare
guadagno o ritardo. La concordanza circoscrive l'effetto del
trattamento discreto delle interfacce nei casi provati. La
discrepanza con la geometria fisica resta aperta.

**Verifiche rieseguite in revisione.** Sette test sui casi
analitici e sul kernel, confronti CLI P/S e rigenerazione
delle figure. Dagli archivi sono state ricalcolate norme,
rapporti RMS e differenze spettrali. Il ritardo diagnostico
deriva dalla pendenza della fase nei bin validi. Raddoppiare
il periodo FFT a smorzamento esponenziale invariato cambia
le tracce di meno di 8e-11 in norma relativa.

**Evidenze consultate.** I 40 test mirati della consegna
precedente sono stati consultati senza rieseguirli o sommarli
alla selezione della revisione. Il kernel operativo è invariato.

Si chiude la prima parte di V0. V0 resta aperto: le prove a
griglia fissata lasciano da valutare convergenza e pavimento
numerico. La campagna a più risoluzioni resta da avviare.

## Seconda parte di V0 — Raffinamento elastico e controllo KV

Candidato per revisione su `validation/dds-numerical`, base
`b48d0ebc7596597a4de6d86c2669a37bd10fe828`. La campagna riusa
il riferimento stratificato e il forward operativo. Il kernel,
l'aggiunto e i percorsi di inversione sono invariati.

### Problema e confronti

La serie elastica stratificata mantiene geometria, materiali,
facce libere, sorgente, ricevitore, STF, asse d'acquisizione,
banda, finestre e guadagno 1,7 della prima parte. I quattro
livelli hanno 24, 48, 96 e 144 PPW richiesti. Per ogni livello
sono salvati materiali ai nodi, posizioni prescritte e
posizioni a metà fra nodi con proprietà diverse. I controlli
omogenei P/S usano il materiale del blocco esterno e gli stessi
dx e dt dei casi stratificati corrispondenti.

La sorgente e il ricevitore rappresentano punti alle facce
esterne, con estensione fisica nulla. Il raggio in celle
del sinc troncato cambia il supporto numerico. Gli altri
nodi hanno peso nullo in aritmetica esatta. La campagna
verifica che i pesi fuori bordo siano al livello
dell'arrotondamento, che dx per la somma dei pesi della
sorgente valga 1, che la somma dei pesi del ricevitore valga 1
e che il coefficiente di forza alla faccia valga densità/2.
Queste verifiche non coprono operatori ad apertura finita.

- **A, riferimento fisico fisso.** Velocità istantanea da
  interfacce nette e due operatori puntuali, campionata sul
  comune asse osservato. È calcolata con passo di
  ricostruzione 0,001 µs, comune fra livelli di ciascun
  problema, e confrontata con 0,002 µs. Le norme relative
  delle differenze dovute a questo dimezzamento sono
  3,53e-5 (P stratificato) e 2,68e-5 (S stratificato). Il
  raddoppio del periodo FFT cambia il riferimento di meno
  di 1,2e-10 nei casi provati. Sono misure di sensibilità del
  riferimento, senza un limite rigoroso sull'errore residuo.
- **Riferimento con operatori campionati.** Conserva le
  interfacce nette. Ripete i pesi, la STF interpolata,
  l'associazione temporale u[n+1] ↔ t[n] e la derivata del
  ricevitore del singolo livello, come nella prima parte.
  Aiuta a separare gli effetti di campionamento dal confronto A.
- **B, diagnostica della rigidezza di faccia.** Usa le
  fasce della prima parte, ricalcolate ad ogni dx. Il
  riferimento usa gli operatori campionati del livello.
- **C, FD più fine.** È un confronto aggiuntivo interno alla
  stessa famiglia. A, B e C hanno residui, metriche e spettri
  separati. Tempo e guadagno restano quelli prescritti.

Il controllo di dt aumenta il limite superiore di velocità
passato al pianificatore DDS di 1, 2 e 4 volte. Il limite
inferiore e quindi dx restano fissi. Le velocità dei materiali
rimangono invariate. Le verifiche confrontano esattamente i
nodi, materiali, pesi degli operatori, asse osservato e
finestre. I tre livelli temporali sono 1,667, 0,833 e
0,417 ns a 48 PPW, per entrambe le polarizzazioni. Il CSV
riporta gli indicatori quadrati di stabilità del pianificatore
e dei materiali, c_max² dt²/dx² + 2 nu_max dt/dx², con
c_max e nu_max secondo il rispettivo contratto. Sono
indicatori del passo, senza una stima modale della
stabilità per la geometria stratificata.

La sensibilità alle interfacce è un esperimento separato a
48 PPW. Il pacco interno è traslato di -0,4, 0 e +0,4 dx
variando solo i due spessori esterni, con lunghezza totale e
dx/dt invariati. Ogni traslazione usa il proprio riferimento
fisico. L'errore A passa per 17,37%, 17,69%, 17,09% per P
e 13,95%, 14,27%, 13,84% per S. Questa prova non copre tutte
le frazioni di cella.

### Risultati e limiti

| PPW | dx P / S [µm] | dt [ns] | A P / S [%] | B P / S [%] | C P / S [%] | A omogeneo P / S [%] |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 50,00 / 31,25 | 3,333 | 35,29 / 27,04 | 2,837 / 4,222 | 29,49 / 22,16 | 1,994 / 1,496 |
| 48 | 25,00 / 15,63 | 1,667 | 17,69 / 14,27 | 0,700 / 1,122 | 11,77 / 9,33 | 1,193 / 1,039 |
| 96 | 12,50 / 7,81 | 0,833 | 8,85 / 7,32 | 0,174 / 0,288 | 2,94 / 2,39 | 0,649 / 0,606 |
| 144 | 8,33 / 5,21 | 0,556 | 5,90 / 4,92 | 0,077 / 0,129 | 0 / 0 | 0,445 / 0,424 |

Le percentuali sono norme L2 relative. Lo scarto rispetto ad A
decresce nei quattro livelli stratificati, con ordini
adiacenti descrittivi vicini a 1 per P e 0,92–0,98 per S.
La geometria ha una fase rispetto alla griglia favorevole a
questo studio controllato. La traslazione separata mostra
che i coefficienti dell'errore dipendono dalla fase delle
interfacce. Le pendenze misurate non stabiliscono un regime
asintotico generale.

A dx fissato il residuo verso il riferimento campionato come
il DDS si appiattisce da 16,61% a 16,57% per P e da 13,09% a
13,01% per S. Il residuo verso il riferimento fisico fisso
passa da 17,69% a 16,84% e da 14,27% a 13,30%. Il risultato è
coerente con una componente spaziale dominante e una
componente temporale che include la convenzione di campionamento.
Il plateau è osservato a quel dx, separatamente dalla
convergenza spaziale e senza dedurne un pavimento generale.
Nei controlli omogenei il confronto con gli operatori
campionati scende dal 0,968% al 0,027% (P) e dal 1,698%
al 0,047% (S), isolando la scala dell'errore senza contrasti.

I livelli a 144 PPW sono i più accurati della serie. Hanno
2.401 nodi P, 3.841 nodi S e 25.201 passi, con forward
nell'ordine di 1–2 s per caso nella prova riportata. A
questo livello il rapporto RMS verso A vale 1,0061 (P) e
1,0056 (S), e la pendenza di fase dà -3,50 e -2,14 ns.
I massimi scarti sui bin validi sono 0,354 e 0,222 dB e
0,105 e 0,075 rad. Il ritardo è un indicatore di fase,
senza traslazione applicata alle tracce.

Non è dimostrata l'adeguatezza di alcun livello a distinguere
sui due canali effetti di pochi punti percentuali nei casi
stratificati. V0 resta aperto. Una decisione di accuratezza
per i confronti successivi richiede una tolleranza motivata
dalla differenza fisica da misurare e, se necessario,
risoluzioni più fini o un riesame della discretizzazione.

**Controllo KV.** Il caso S con densità prescritte usa
nu = 8e-5 e 1e-4 cm²/µs nei due gouge. A 24, 48 e 72 PPW
le differenze rispetto al più fine sono 15,76%, 4,12% e 0%.
Lo zero è la comparazione del livello con sé stesso. I
risultati KV misurano autoconsistenza fra griglie. Un
riferimento indipendente del modello dissipativo resta aperto.

### Riproduzione e prodotti

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic --campaign \
  configs/synthetic_validation/v0_convergence.json \
  --output-root /tmp/lab-uw-v0-convergence

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render-campaign /tmp/lab-uw-v0-convergence
```

Per la regressione rapida, usare `v0_convergence_quick.json` e
una cartella di uscita separata. Il calcolo salva `summary.json`,
`metrics.csv`, report e NPZ per livello senza grafica. Le
figure si rigenerano dagli archivi con scarti in funzione
di dx e dt, sensibilità alle interfacce, tracce, residui,
ampiezza e fase. Gli archivi contengono anche i campioni
della STF e i riferimenti a due passi temporali.

Verificati 32 test mirati sul raffinamento, sul riferimento
elastico già approvato, sulla preparazione DDS e sul
preflight sintetico. Coperti invarianti fisici e temporali,
supporto puntuale, geometria campionata, metriche e
classificazione, separazione KV e rigenerazione PNG.

```bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg NUMBA_THREADING_LAYER=workqueue \
  poetry run pytest -q tests/test_dds_elastic_convergence.py \
  tests/test_elastic_layer_reference.py tests/test_dds_numerical_preparation.py \
  tests/test_synthetic_preflight.py
```

### Chiusura dell'implementazione della campagna di convergenza V0

L'implementazione della campagna è completata su
`validation/dds-numerical`. Il confronto elastico P/S usa quattro
risoluzioni a problema fisico fisso e controlli omogenei con gli
stessi dx e dt. Il controllo temporale varia dt a dx fisso.
Le traslazioni delle interfacce costituiscono un esperimento
separato, con un riferimento fisico per ciascuna geometria.

A 144 PPW, la norma L2 relativa al riferimento fisico misura
5,90% per P e 4,92% per S. Con la diagnostica dei coefficienti
di faccia misura 0,077% e 0,129%. La diagnostica usa i coefficienti
della griglia corrispondente a guadagno e tempo prescritti.
Dimezzare il passo del riferimento da 0,002 a 0,001 µs cambia
le tracce stratificate in norma relativa di 3,53e-5 per P e
2,68e-5 per S. La massima variazione relativa osservata al
raddoppio del periodo FFT è 1,13e-10.

Il caso KV S misura l'autoconsistenza fra griglie. Le differenze
a 24 e 48 PPW rispetto al livello a 72 PPW sono 15,76% e 4,12%.
Una verifica indipendente KV equivalente a quella elastica
resta da eseguire.

**Verifiche rieseguite in revisione.** Otto regressioni, CLI
rapida e controlli mirati sul riferimento e sui valori effettivi
consumati dal propagatore. Dai dati esportati sono state
ricalcolate norme, rapporti RMS, scarti spettrali e ordini
descrittivi usando i dx effettivi.

**Evidenze consultate.** I 32 test precedenti e la riproduzione
della campagna completa. I 31 archivi, report, riepilogo e CSV
delle due esecuzioni disponibili coincidono salvo i campi di
durata. Le selezioni sovrapposte restano distinte. All'integrazione
sono stati verificati gli otto percorsi senza ripetere le prove.

V0 resta scientificamente aperto. Il pavimento numerico resta
indeterminato e la rilevabilità di differenze inferiori agli
errori misurati resta da verificare. Il kernel operativo è
invariato. V1–V6 restano da avviare.

## Estensione di V0 — Rampe DDS e riferimento Kelvin–Voigt

Candidato per revisione su `validation/dds-numerical`, base
`aee5fd4d3b6985a25cc602ec3a5b04acfa6bc8c9`. La prova usa
P e S scalari a incidenza normale e il caso dissipativo S.
Il kernel operativo, l'aggiunto e l'inversione sono invariati.

### Profilo fisico e campionamento DDS

Gli spessori macroscopici da sinistra sono 0,50 / 0,125 /
0,75 / 0,125 / 0,50 cm. Ciascuna delle quattro rampe è larga
0,05 cm ed è sottratta al blocco adiacente. Le parti uniformi
dei tre blocchi misurano quindi 0,45 / 0,65 / 0,45 cm.
I gouge uniformi conservano 0,125 cm ciascuno. I blocchi
hanno densità 7,8 g/cm³ e i gouge densità 2,5 g/cm³ in tutti
i casi. Le velocità esterne, centrali e dei gouge sono
0,56 / 0,60 / 0,24 cm/µs per P e 0,34 / 0,36 / 0,15 cm/µs
per S. Il caso KV assegna a entrambi i gouge nu = 1e-4
cm²/µs. I blocchi hanno damping nullo.

Il costruttore DDS usa una frazione lineare fra il primo e
l'ultimo **nodo** della rampa. Interpola c², rho e il damping
cinematico nu. La velocità è la radice della c² interpolata.
Il modulo elastico M = rho c² e la viscosità dinamica
eta = rho nu risultano dal prodotto delle quantità
interpolate. In generale quei prodotti non sono lineari.
Il riferimento applica le stesse leggi alla frazione di
**distanza fisica** nella rampa. Il modulo e la viscosità
hanno i valori delle rispettive parti uniformi ai raccordi
e il profilo continuo è unico per tutti i livelli FD.

Il modello nodale assegna le regioni per intervalli fisici
e interpola coi ranghi dei nodi selezionati. Con un solo
nodo, velocità e damping prendono il valore del gouge,
mentre la densità prende il valore iniziale della rampa.
Gli archivi riportano il numero di nodi e il supporto
effettivo per rampa, separati dalle estensioni fisiche.
Il riferimento non usa questi array per costruire il profilo.

Sorgente meccanica puntuale sulla faccia sinistra, ricevitore
di velocità sulla faccia destra, guadagno noto 1,7,
facce libere, STF, asse osservato, banda e finestre
sono quelli del controllo elastico precedente. La verifica
degli operatori controlla l'integrale discreto della
sorgente, il mezzo volume al bordo e la somma unitaria
del ricevitore. Il confronto principale usa la velocità
continua sul comune asse acquisito. La traccia FD conserva
la convenzione di campionamento operativa senza fit di
ampiezza, traslazione o correzione di fase.

### Riferimento elastico e dissipativo

La rampa prescritta si divide in strati sottili omogenei
valutati al punto medio. Il propagatore continuo in ogni
strato usa la trasformata exp(-s t), con s = sigma + i omega
e sigma positivo. Nel caso KV la legge di sforzo è
q = rho c² u_x + eta u_xt, quindi M(s) = rho (c² + s nu).
La velocità complessa è la radice principale di c² + s nu,
l'esponente spaziale è kappa = s / sqrt(c² + s nu) e
l'impedenza è Z = rho sqrt(c² + s nu). Per s = i omega,
omega positivo, il modo destrogiro exp(-kappa x) attenua
con Re(kappa) positiva e ritarda la fase con Im(kappa)
positiva. La radice è positiva su s reale positivo e
continua verso il limite elastico. Si compongono gli stati
di velocità e sforzo imponendone la continuità, con facce
a sforzo nullo e salto di sforzo pari alla forza puntuale
con il segno già verificato in V0. La parte reale di s
serve al recupero temporale e non aggiunge damping fisico.
La riscalatura esponenziale delle matrici evita overflow
alle frequenze molto attenuate e conserva la trasmissione
complessa.

Prima del forward si raddoppiano le suddivisioni fisiche
delle quattro rampe da 8 a 256 a passo temporale fissato.
Si confrontano poi 0,002 e 0,001 µs e si raddoppia il
periodo FFT con shift causale fisso. Il target esplicito
di 2e-4 sulla somma delle sensibilità tiene l'errore
osservato del riferimento ben al di sotto degli scarti FD
di interesse. È un criterio per il riferimento, senza
limite rigoroso e senza soglia di accettazione per il FD.
La diagnostica di rigidezza di faccia è esclusa dal
riferimento fisico delle rampe.

### Riproduzione

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic --ramps configs/synthetic_validation/v0_ramps.json \
  --output-root /tmp/lab-uw-v0-ramp-check

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render-campaign /tmp/lab-uw-v0-ramp-check
```

Il calcolo salva `summary.json`, `metrics.csv`, JSON e
NPZ di ogni livello e gli archivi del raffinamento
indipendente. Le figure di raffinamento, traccia,
residuo, ampiezza e fase si rigenerano da questi dati.

### Risultati misurati

| Caso | Sensibilità alle suddivisioni 128→256 | Sensibilità temporale | Sensibilità al periodo FFT | Somma |
|---|---:|---:|---:|---:|
| P elastico | 1,19e-4 | 3,28e-5 | 9,70e-11 | 1,52e-4 |
| S elastico | 1,01e-4 | 4,27e-5 | 8,94e-11 | 1,44e-4 |
| S Kelvin–Voigt | 8,90e-5 | 1,95e-5 | 2,88e-11 | 1,09e-4 |

Le differenze fra gli ultimi raddoppi delle suddivisioni
scendono circa di un fattore quattro. Tutti i riferimenti
soddisfano il criterio di sensibilità dichiarato. Il
calcolo dei riferimenti e dei controlli ha richiesto
circa 31, 32 e 40 s rispettivamente in questa esecuzione
con un thread BLAS.

| Caso | PPW | Nodi | Passi | Norma L2 relativa al riferimento | Norma L2 relativa al FD più fine |
|---|---:|---:|---:|---:|---:|
| P elastico | 4 | 68 | 1.401 | 104,29% | 103,54% |
| P elastico | 24 | 401 | 4.201 | 24,27% | 19,29% |
| P elastico | 96 | 1.601 | 16.801 | 6,87% | 1,77% |
| P elastico | 144 | 2.401 | 25.201 | 5,37% | 0,00% |
| S elastico | 4 | 108 | 1.401 | 132,66% | 132,87% |
| S elastico | 24 | 641 | 4.201 | 19,08% | 16,81% |
| S elastico | 96 | 2.561 | 16.801 | 4,57% | 2,16% |
| S elastico | 144 | 3.841 | 25.201 | 2,69% | 0,00% |
| S Kelvin–Voigt | 4 | 108 | 1.401 | 116,38% | 116,36% |
| S Kelvin–Voigt | 24 | 641 | 5.601 | 15,04% | 10,90% |
| S Kelvin–Voigt | 72 | 1.921 | 23.801 | 4,67% | 0,00% |

Il livello a 4 PPW corrisponde alla risoluzione richiesta
nel control file DDS operativo di esempio. Qui le rampe
contengono da uno a due nodi P e da due a tre nodi S. Il
rapporto RMS FD/riferimento è circa 0,525 (P), 0,586 (S)
e 0,515 (KV), con differenze di forma e fase. I forward
più fini hanno richiesto circa 0,9 s (P), 1,7 s (S) e
0,85 s (KV). Riportano rapporti RMS 0,9977, 0,9963 e 0,9891.
Nei bin validi fra 0,5 e 1,75 MHz gli scarti massimi
restano 2,26 dB e 0,094 rad (P), 0,69 dB e 0,175 rad (S),
1,23 dB e 0,100 rad (KV). Il CSV include le differenze
spettrali e il ritardo ricavato dalla pendenza della fase.
Il ritardo è diagnostico e i bin deboli sono esclusi.

Il precedente controllo a interfacce nette dava, a 144
PPW, 5,90% (P) e 4,92% (S). Il confronto con 5,37% e 2,69%
in questa prova riguarda problemi fisici diversi, incluse
le rampe e la scelta di due gouge identici. La riduzione
dello scarto non determina una risoluzione sufficiente
per verificare differenze dell'ordine di pochi punti
percentuali. Analogamente, il precedente caso KV netto
verificava l'autoconsistenza fra griglie. In questa prova
il valore 4,67% riguarda un confronto indipendente KV
per questo profilo e questi operatori. La differenza dal
FD più fine resta una misura separata di autoconsistenza.

### Verifiche e lavoro residuo

Passati 27 test mirati del caso rampato, del riferimento
elastico, della campagna di convergenza precedente e della
preparazione DDS. Le nuove regressioni controllano legge
continua e nodale, limite a damping zero, attenuazione
e fase del mezzo KV omogeneo inclusa la risposta fra due
facce libere, raffinamento del riferimento, forward
effettivo, invarianti, separazione degli archivi e PNG.

V0 resta aperto. Gli scarti misurati e la sensibilità del
riferimento valgono per i modelli e le finestre provati,
senza certificare un pavimento numerico o la rilevabilità
in inversione. Come verifica separata si propone un
confronto a geometria fissa tra campionamento per rango
dei nodi e campionamento in coordinata fisica della rampa.
Una modifica applicativa richiederebbe di verificare
l'effetto sulla risposta del forward e la coerenza delle
derivate di velocità, densità e damping lungo la catena
del modello nell'aggiunto. Questo intervento non cambia
la discretizzazione operativa.

### Chiusura dell'estensione V0 per rampe e Kelvin–Voigt

L'estensione software è completata su `validation/dds-numerical`.
Il riferimento indipendente rappresenta le rampe elastiche e la
propagazione Kelvin–Voigt con modulo complesso. Interpola c²,
densità e damping cinematico lungo la distanza fisica. Il DDS
usa la posizione ordinale dei nodi nella regione. Gli errori di
rappresentazione del materiale sono misurati agli stessi punti
fisici e restano distinti dal residuo della traccia, che include
anche propagazione e campionamento temporale.

Ai livelli più fini, le norme L2 relative al riferimento sono
5,37% per P e 2,69% per S a 144 PPW e 4,67% per S-KV a 72 PPW.
La sensibilità del riferimento a suddivisioni, passo temporale
e periodo FFT è un indicatore empirico, senza garanzia di
limite superiore dell'errore.

A 4 PPW il benchmark sintetico S usa dx circa 186,9 µm e
2–3 nodi per rampa. La griglia prevista dalla ricerca materiale
per il record S 10938 usa dx circa 33,3 µm e 15 nodi per rampa.
Gli errori del benchmark sintetico a 4 PPW non quantificano
quelli del record operativo. Il control file standard in modalità
`save_only` si ferma alla preselezione.

**Verifiche rieseguite in revisione.** Tredici regressioni,
rigenerazione delle figure e controlli indipendenti della legge
di rampa, della risposta e della sensibilità KV e delle metriche
dagli archivi. È stata verificata anche la risoluzione degli
ingressi operativi senza eseguire inversioni.

**Evidenze consultate.** I 27 test e la campagna completa della
consegna precedente sono stati consultati senza rieseguirli. Le
selezioni sovrapposte restano distinte. All'integrazione sono
stati confrontati i nove percorsi con il candidato approvato.

V0 resta scientificamente aperto e l'accuratezza del caso
operativo resta da misurare. Il campionamento operativo è
invariato. V1–V6 restano da avviare.

## V0 — Accuratezza alla discretizzazione del record S 10938

Candidato per revisione su `validation/dds-numerical`, base
`53be60849d236b72d0f84fc055c94bb03a23761d`. Il benchmark risolve
il record con lettura e preprocessing DDS, sincronizzazione
meccanica e aggiornamento dell'assembly condivisi. Non esegue
preselezione, ricerca globale o inversione locale e non scrive
nei percorsi di output del control file operativo. I file di
ingresso sono identificati nel riepilogo mediante SHA-256.

Il record meccanico 10938 a 3268,65 s si associa alla prima
traccia del file S. I due gouge hanno spessore misurato
0,7906467 mm. Le quattro rampe hanno larghezza 0,05 cm. I blocchi
e le densità provengono dai metadati. L'asse osservato ha
625 campioni a 0,04 µs da 0 a 24,96 µs. La sorgente ordinaria
è la STF HDF5 `s_70V_100nm`, ciclo zero, con origine a zero,
durata disponibile 2,87 µs e moltiplicatore 2,6.
La banda configurata è 0,1–6 MHz. Il confronto usa facce libere,
accelerazione alla faccia sinistra e velocità alla faccia
destra. Il valore di `trace_scale` è unitario. Si verifica la
compatibilità dei pesi nodali con i due operatori puntuali e si
riusa la conversione in forza al mezzo volume della faccia.

Il modello di prova prescrive per entrambi i gouge
0,135 cm/µs, 2,5 g/cm³ e damping cinematico 1e-4 cm²/µs.
Sono valori dichiarati entro i limiti della ricerca materiale,
senza stima dal dato. Il profilo fisico Kelvin–Voigt è definito
una sola volta, dai metadati e dal modello prescritto, nella
coordinata fisica delle rampe. Le proprietà continue sono
anche campionate nelle posizioni FD per misurare lo scarto di
rappresentazione sulle sole rampe.

La ricerca materiale standard prescrive 4 PPW, velocità
di progetto 0,08–0,33 cm/µs e limite di damping per il forward
pari al damping del candidato. Le finestre risolte sono
20,92–24,96 µs per la globale e 21,20–24,96 µs per la locale,
predetta dal modello prescritto. Quest'ultima è una finestra
di confronto e il fit di ampiezza della locale operativa non
viene usato. Entrambi gli estremi finali sono limitati
dall'acquisizione.

### Risultati e separazione degli effetti

La griglia operativa ha 1.918 nodi, dx = 33,3236 µm,
dt = 3,07692 ns e 8.113 passi. Le quattro rampe contengono
15 nodi ciascuna. Il profilo FD usa l'interpolazione
ordinale esistente. Lo scarto di rappresentazione su quei
nodi, rispetto al profilo fisico nei medesimi punti, è
2,85% per c², 1,99% per la densità e 3,96% per il damping
cinematico. Il residuo della traccia combina rappresentazione,
propagazione e campionamento. Le norme dei profili non
quantificano da sole il loro contributo alla traccia.

| Esperimento | PPW | dx [µm] | dt [ns] | Norma relativa, globale | Norma relativa, locale | Differenza dal FD più fine della serie |
|---|---:|---:|---:|---:|---:|---:|
| Operativo, controllo temporale | 4 | 33,3236 | 3,07692 | 80,22% | 80,22% | 13,05% |
| Controllo temporale | 4 | 33,3236 | 1,53846 | 83,81% | 83,81% | 4,39% |
| Entrambe le serie | 4 | 33,3236 | 0,44444 | 85,43% | 85,43% | 0% temporale / 87,54% spaziale |
| Raffinamento spaziale | 8 | 16,6661 | 0,44444 | 20,68% | 20,68% | 21,00% |
| Raffinamento spaziale | 16 | 8,3331 | 0,44444 | 4,14% | 4,14% | 0% |

A dx fisso, il limite superiore di velocità del pianificatore
DDS riduce dt. Non varia le velocità materiali. La serie
spaziale usa il medesimo dt su tutti e tre i livelli. A 16 PPW
ci sono 7.667 nodi, 60 nodi per rampa e 56.161 passi, con scarti
di rappresentazione pari a 1,14% per c², 0,78% per la densità
e 1,51% per il damping. La riduzione del solo dt sulla griglia
operativa non migliora l'accordo con il riferimento. La
discrepanza è dominata, in questi controlli, dalla risoluzione
spaziale. I risultati non isolano la quota dovuta
all'interpolazione ordinale. Il suo confronto diretto con il
campionamento in coordinata fisica resta un altro intervento.

La norma L2 relativa è ||FD−riferimento|| / ||riferimento||.
Il CSV ne conserva anche il quadrato come campo distinto.
Queste sono metriche rispetto al riferimento fisico, distinte
da J_gamma rispetto alla traccia sperimentale. L'errore
quadratico è circa 0,64346 alla risoluzione operativa e
0,001713 alla più fine nella finestra globale.

Il rapporto RMS FD/riferimento alla risoluzione operativa
è 0,9211 in entrambe le finestre. Con taper Tukey del 10%
e soglia pari al 5% del massimo di ciascuno spettro nella
banda 0,1–6 MHz, i massimi scarti di ampiezza e fase sono
2,49 dB e 2,974 rad nella globale, 2,88 dB e 2,929 rad
nella locale. A 16 PPW il rapporto RMS è 0,9938 e gli
scarti spettrali sono 0,216 dB e 0,079 rad nella globale,
0,308 dB e 0,058 rad nella locale. La pendenza di fase
è diagnostica e non viene usata per riallineare le tracce.
Il riferimento è campionato sull'asse UW senza applicare
uno spostamento per la convenzione temporale FD.

La sensibilità del riferimento è circa 7,53e-5 per il
raddoppio 128→256 delle suddivisioni per rampa, 9,43e-5
per il dimezzamento 0,002→0,001 µs del passo di
ricostruzione e 2,02e-11 per il raddoppio del periodo FFT.
La somma è circa 1,70e-4 in entrambe le finestre.
Queste misure sono indicatori empirici, senza garanzia
di limite superiore per l'errore del riferimento.
Nell'esecuzione registrata, il riferimento e i controlli
hanno richiesto circa 62 s. Il forward operativo ha
richiesto circa 0,65 s e quello a 16 PPW circa 5,5 s.

V0 resta scientificamente aperto. L'errore misurato sulla
griglia operativa è specifico del modello di prova, degli
operatori e del record. Non qualifica rilevabilità o
identificabilità e non determina un pavimento numerico.
Nessuna soglia di accettazione è applicata al forward.

### Riproduzione

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic --operational \
  configs/synthetic_validation/v0_s10938.json \
  --output-root /tmp/lab-uw-v0-s10938-final

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render-campaign /tmp/lab-uw-v0-s10938-final
```

Il riepilogo risolto, il CSV e gli archivi per finestra
e livello registrano gli ingressi, il profilo continuo
e nodale, operatori, tracce, residui e maschere spettrali.
La configurazione operativa e lo stash sono rimasti intatti.
Sono passati 23 test mirati del record, delle rampe,
del framework di convergenza e della preparazione DDS.
Le prove già approvate del riferimento analitico elastico
sono state riusate.

La campagna rieseguita dalla copia ricostruita con la patch
ha prodotto i 13 archivi numerici identici e tutte le
metriche CSV identiche, eccetto le durate. Sono stati
verificati anche i digest dei cinque ingressi effettivi.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg \
  poetry run pytest -q tests/test_v0_operational_record.py \
  tests/test_dds_ramp_reference.py tests/test_dds_elastic_convergence.py \
  tests/test_dds_numerical_preparation.py
```

### Chiusura del benchmark V0 S10938

L'intervento software è completato su `validation/dds-numerical`.
Geometria, STF, banda, operatori e campionamento provengono dal
record S 10938. Il modello uniforme dei due gouge è prescritto
con c = 0,135 cm/µs, densità 2,5 g/cm³ e damping cinematico
1e-4 cm²/µs. La norma L2 relativa misura lo scarto tra due
sintetici, FD e riferimento indipendente, con guadagno noto
e tempi prescritti. L'obiettivo J_gamma sul dato sperimentale
è distinto da questo confronto.

La griglia operativa ha 1.918 nodi, dx = 33,3236 µm e
dt = 3,07692 ns. Nelle finestre operative globale
(20,92–24,96 µs) e locale (21,20–24,96 µs) la norma L2
relativa arrotonda a 80,22%. Il raffinamento spaziale
provato raggiunge 4,14% a 16 PPW.

Una prova temporanea in revisione ha esteso il confronto
al pacchetto sintetico nella finestra 20–28 µs mantenendo
il problema fisico, il guadagno e il campionamento. Le
norme risultano 79,96437% alla griglia operativa e 4,15160%
alla più fine. La finestra globale contiene circa il 99,15%
dell'energia del riferimento misurata in quella finestra
estesa. L'effetto della coda esclusa è limitato nei casi
verificati. La prova estesa resta un'evidenza di revisione.

La sensibilità del riferimento a suddivisioni, passo
temporale e periodo FFT è un indicatore empirico, senza
garanzia di limite superiore. L'origine della discrepanza
residua e la possibile compensazione fra errori osservata
variando il solo dt restano da isolare.

**Verifiche rieseguite in revisione.** Tre regressioni,
cinque forward e rigenerazione di otto PNG senza nuove
propagazioni. Sono stati ricalcolati dagli archivi norme,
rapporti RMS, scarti spettrali e contributi dei campioni
esclusi dalla finestra locale.

**Evidenze consultate.** I 23 test e la riproduzione dei
13 archivi della consegna precedente sono stati consultati
senza rilanciarli per l'integrazione. Le selezioni
sovrapposte restano distinte.

V0 resta scientificamente aperto. Il campionamento
operativo resta invariato e V1–V6 restano da avviare.

## V0 — Campionamento delle rampe del benchmark S10938

Esperimento circoscritto alla validazione, con base
`668ef9ade77446f759f44914ef5cb770da6806b5`. A usa i profili
ordinali archiviati del benchmark S10938. B usa lo stesso
propagatore DDS, cambiando soltanto i campioni delle quattro
rampe. C usa il riferimento indipendente con il medesimo profilo
continuo Kelvin–Voigt. Proprietà prescritte, sorgente, ricevitore,
facce libere e guadagno fisso 2,6 sono quelli del benchmark
precedente. I coefficienti di faccia sono ricalcolati per A e B
con la stessa operazione DDS.

B valuta c², densità e damping cinematico ν con interpolazione
affine in `(x−inizio)/larghezza`, poi prende la radice di c².
Il raccordo ai valori uniformi avviene agli estremi fisici.
Restano valide le appartenenze DDS. Un nodo interno campiona
la frazione corrispondente alla sua posizione. Due o tre nodi
campionano le rispettive posizioni, che possono essere interne.
A, con almeno due nodi, colloca gli estremi ordinali sul primo
e sull'ultimo nodo. Con un solo nodo A usa i valori del gouge
per velocità e damping e il valore iniziale per densità.
La faccia destra può risultare fuori dalla partizione DDS per
arrotondamento e mantiene le proprietà archiviate.

Il confronto controlla i digest dei cinque ingressi e degli
archivi consumati. Riusa A e C originali per le finestre globale
20,92–24,96 µs e locale 21,20–24,96 µs. Nella finestra sintetica
20–28 µs i forward e C sono estesi a 40 µs. L'asse mantiene il
passo di acquisizione di 0,04 µs. Si verifica il prefisso delle
tracce A contro gli archivi e quello di B contro i forward a
durata originale. L'ultimo campione operativo usa la derivata
unilaterale del ricevitore nel calcolo a durata originale.
La diagnostica verifica i picchi e confronta l'energia di
20–28 µs con quella di 20–30 µs.

Gli archivi conservano profili, differenze, coefficienti di
faccia, pesi, STF, tracce, residui e spettri. La norma L2 relativa
divide per la norma del secondo membro di ciascuna coppia.
La norma, il suo quadrato e il rapporto RMS sono riportati
separatamente da J_gamma. La diagnostica spettrale usa Tukey
0,10, banda 0,1–6 MHz e soglia al 5% del massimo in banda di
ciascuna traccia. Ritardi di pendenza di fase e rapporti RMS
sono diagnostici. I confronti usano tempi e guadagno prescritti.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic --ramp-sampling /tmp/lab-uw-v0-s10938-final \
  --archive-manifest /tmp/lab-uw-v0-s10938-replay-wv995vh6/manifest.json \
  --output-root /tmp/lab-uw-v0-s10938-sampling

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render-campaign /tmp/lab-uw-v0-s10938-sampling

OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg \
  poetry run pytest -q tests/test_v0_ramp_sampling.py \
  tests/test_v0_operational_record.py tests/test_dds_ramp_reference.py
```

### Risultati sulla finestra sintetica 20–28 µs

| Griglia | dx [µm] | dt [ns] | Nodi / per rampa | A–C | B–C | A–B | Coseno dei residui B–C e A–B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Operativa, 4 PPW | 33,3236 | 3,07692 | 1.918 / 15 | 79,96% | 67,01% | 28,81% | +0,283 |
| Temporale, 4 PPW | 33,3236 | 1,53846 | 1.918 / 15 | 83,54% | 71,93% | 28,78% | +0,243 |
| Passo comune, 4 PPW | 33,3236 | 0,44444 | 1.918 / 15 | 85,16% | 74,14% | 28,75% | +0,225 |
| Passo comune, 8 PPW | 16,6661 | 0,44444 | 3.834 / 30 | 20,60% | 21,97% | 3,99% | −0,426 |
| Passo comune, 16 PPW | 8,3331 | 0,44444 | 7.667 / 60 | 4,15% | 4,60% | 6,21% | −0,744 |

A dt operativo lo scarto nelle finestre globale e locale passa
dall'80,21619% e dall'80,21615% al 67,29887% e al 67,29872%.
Nella finestra sintetica il rapporto RMS rispetto a C passa
da 0,9224 a 0,9924. Il massimo scarto spettrale di ampiezza
passa da 2,61 a 1,49 dB. Il massimo scarto di fase avvolta
resta vicino a π (3,10 e 3,11 rad sui rispettivi bin validi).
I picchi di A, B e C sono entro 20–28 µs, che contiene
oltre il 99,9% dell'energia misurata in 20–30 µs per tutte
le tracce della campagna.

Lo scarto di rappresentazione nodale sulle rampe per A,
nell'ordine c², densità e ν, è 2,85%, 1,99% e 3,96% a 4 PPW,
1,98%, 1,58% e 2,55% a 8 PPW e 1,14%, 0,78% e 1,51%
a 16 PPW. B coincide con la valutazione puntuale del profilo
continuo sulle rampe. La coincidenza dei campioni materiali
lascia aperto l'errore di propagazione e di osservazione.
La sostituzione migliora l'accordo a 4 PPW e lo peggiora a
8 e 16 PPW. L'identità A−C = (B−C) + (A−B) e i prodotti
scalari archiviati mostrano compensazione ai due livelli
più fini. Il residuo rimanente può anche comprendere effetti
di propagazione e di campionamento temporale e spaziale
degli operatori. La misura non attribuisce quote di errore.

I controlli del riferimento sulla finestra sintetica danno
sensibilità relative 7,60e-5 (128→256 sottostrati per rampa),
9,64e-5 (2→1 ns) e 1,03e-11 (raddoppio del periodo FFT).
La somma 1,72e-4 è un indicatore empirico. I controlli
richiedono circa 93 s. I forward estesi hanno 13.001,
26.001 e 90.001 passi. L'insieme delle tre propagazioni
per livello richiede circa 1,3–23 s, circa 50 s in totale
nel primo run. Le durate dipendono dall'ambiente.

V0 resta scientificamente aperto. La misura riguarda il
modello KV prescritto con operatori S10938 e lascia aperta
l'origine della discrepanza residua. Eventuali interventi
sul campionamento operativo e la verifica del relativo
gradiente sono rimandati.

### Verifiche e consegna

Rieseguite 19 regressioni pertinenti, di cui 10 nuove, dalla
copia ricostruita. Il percorso numerico è stato eseguito senza
grafica. La rigenerazione ha prodotto sei PNG dagli archivi.
La riproduzione ha restituito sei archivi uguali campo per
campo e 45 righe CSV identiche. Il confronto JSON esclude
solo i campi delle durate misurate in questa campagna.
Verificati provenienza degli import, applicabilità e stile.

Riusate le prove analitiche del riferimento KV e gli archivi
S10938 identificati dal manifest precedente. Ripetuti i controlli
di sensibilità per la finestra estesa e il confronto del
prefisso dei forward ordinali contro gli archivi operativi.

### Chiusura dell'esperimento S10938 sul campionamento delle rampe

L'intervento software è completato su `validation/dds-numerical`.
A (campionamento ordinale) e B (campionamento in coordinata fisica)
usano lo stesso kernel DDS e gli stessi ingressi, salvo i valori
nodali di c², densità e damping cinematico delle quattro rampe.
Per il modello KV prescritto, B migliora l'accordo con C a 4 PPW
e lo peggiora a 8 e 16 PPW.

Le norme relative A–C e B–C usano ‖C‖ come denominatore, mentre A–B
usa ‖B‖. La revisione ha anche confrontato i tre residui usando ‖C‖.
Con r_A = A−C, r_B = B−C e δ = A−B, valgono r_A = r_B + δ
e ‖r_A‖² = ‖r_B‖² + ‖δ‖² + 2⟨r_B, δ⟩. A dt comune il termine
incrociato diviso per ‖C‖² è +0,094668 a 4 PPW, −0,007431 a 8 PPW
e −0,004252 a 16 PPW. Il segno negativo mostra compensazione
parziale ai due livelli più fini. La relazione fra i residui
lascia aperta l'attribuzione causale dell'errore.

Le finestre operative globale e locale usano le tracce a durata
originale, fino a 24,96 µs, con la derivata unilaterale del
ricevitore all'ultimo campione. La finestra sintetica 20–28 µs usa
le tracce estese a 40 µs.

**Rieseguito in revisione.** Diciannove regressioni, due forward
A e B alla griglia operativa estesa e rigenerazione di sei PNG
dagli archivi con propagazione e riferimento disabilitati.
Ricalcolati metriche, termini incrociati e copertura energetica.

**Evidenze precedenti consultate.** Controlli analitici KV e
riproduzione dei sei archivi e delle 45 righe CSV. I controlli
delle due fasi sono riportati separatamente.

Restano aperte l'accuratezza operativa e la sufficienza scientifica
di V0. Il campionamento operativo e il relativo gradiente restano
fuori da questo intervento.

## V0 — Diagnostica stratificata dei coefficienti di faccia S10938

Candidato per revisione da `ddad3d5f8639138929cd9a80fb1b609d2789828a`.
Il confronto riusa A (FD ordinale), B (FD in coordinata fisica)
e C (profilo continuo prescritto), con digest verificati. D è una
risposta stratificata costruita separatamente dai coefficienti di A
e di B. Il kernel, il riferimento C e i controlli operativi restano
invariati. Tutte le tracce usano guadagno 2,6, tempi prescritti e
facce libere. La finestra principale 20–28 µs usa le tracce estese
a 40 µs. Le finestre globale e locale conservano FD e C a durata
originale, fino a 24,96 µs. D è valutato sugli stessi istanti
come velocità istantanea, anche nelle due finestre operative.

### Corrispondenza con l'operatore

Per unità di area, il volume nodale è Δx all'interno e Δx/2
alle due facce libere. La massa nodale è mᵢ = ρᵢ Vᵢ e la forza
della sorgente di accelerazione è mᵢ wᵢ STF(t), con guadagno
già applicato una volta. Il peso della sorgente alla faccia
sinistra vale 1/Δx a precisione numerica e la forza equivalente
per il riferimento stratificato è ρ₀/2 per unità di STF.
Il ricevitore è alla faccia destra, con pesi a somma unitaria.
Nel FD campiona gli stati post-aggiornamento etichettati t[n],
differenziati per ottenere la velocità e interpolati sull'asse
osservato. La derivata è centrata all'interno e unilaterale
agli estremi. D usa la velocità continua istantanea come C.
L'effetto di questa convenzione resta compreso nel residuo.

Il kernel forma Mᵢ = ρᵢ cᵢ² e ηᵢ = ρᵢ νᵢ, poi media ciascuno
fra i due nodi adiacenti. La trazione al tempo discreto è
q = M_f Δu/Δx + η_f Δ(∂ₜ⁻u)/Δx, con derivata all'indietro per
la parte viscosa. La differenza fra le trazioni divisa per la
massa nodale dà l'accelerazione, con trazione esterna nulla.
Lo strato D tra i due nodi ha spessore Δx, densità aritmetica
ρ_f e proprietà c_f² = M_f/ρ_f e ν_f = η_f/ρ_f. Di conseguenza
il suo modulo complesso è M_f + s η_f, pari alla media dei
moduli complessi nodali. Le medie sono applicate ai prodotti
ρc² e ρν. M è in g/(cm µs²), η in g/(cm µs), ν in cm²/µs
e s in µs⁻¹. Strati consecutivi identici sono accorpati.

Il riferimento usa la trasformata con exp(−st), s = σ+iω,
impedenza Z = √(ρ_f(M_f+sη_f)) e soluzione propagante
exp(−κx), con κ = s√(ρ_f/(M_f+sη_f)) sulla radice principale.
Per ω positivo e η_f positivo, la parte reale di κ attenua
e la parte immaginaria produce ritardo di fase. Alle interfacce
si raccordano spostamento e trazione. La costruzione conserva
la massa integrata, perché ogni intervallo conta metà delle due
masse a volume intero. La distribuzione di massa è continua
sugli intervalli e differisce dalle masse concentrate sui nodi.
Anche il termine viscoso usa s continuo in D e
(1−exp(−sΔt))/Δt nel FD. Dispersione spaziale, aggiornamento
temporale e campionamento del ricevitore restano quelli dei
rispettivi metodi. D è quindi una diagnostica dei coefficienti
di faccia con inerzia distribuita.

### Risultati sulla finestra 20–28 µs

Norme L2 relative in percentuale. FD−D usa ‖D‖, FD−C e D−C
usano ‖C‖. Per la scomposizione è esportata anche la norma
quadratica di ogni residuo divisa per ‖C‖². La colonna finale è
2⟨FD−D,D−C⟩/‖C‖², termine della somma quadratica con
normalizzazione comune.

| PPW | dt [ns] | Variante | FD−C | FD−D | D−C | Termine incrociato |
|---|---:|---|---:|---:|---:|---:|
| 4 | 3,07692 | A | 79,96% | 66,85% | 26,15% | +0,17234 |
| 4 | 3,07692 | B | 67,01% | 68,35% | 3,54% | −0,03339 |
| 4 | 0,44444 | A | 85,16% | 73,80% | 26,15% | +0,17080 |
| 4 | 0,44444 | B | 74,14% | 75,31% | 3,54% | −0,03583 |
| 8 | 0,44444 | A | 20,60% | 22,55% | 4,15% | −0,00842 |
| 8 | 0,44444 | B | 21,97% | 22,44% | 0,71% | −0,00243 |
| 16 | 0,44444 | A | 4,15% | 4,73% | 6,32% | −0,00448 |
| 16 | 0,44444 | B | 4,60% | 4,69% | 0,13% | −0,000086 |

A 4 PPW, D per A riproduce parte dello scarto e il residuo
resta ampio con entrambi i dt. B cambia meno passando da C a D
e a 8 e 16 PPW i residui compensano parzialmente per entrambe
le varianti. A 16 PPW le norme FD−D sono simili fra A e B, anche
se D−C differisce di circa 6 punti percentuali. Questo confronto
lascia aperta la separazione fra dispersione, inerzia discreta,
integrazione nel tempo e osservazione. Le norme e il prodotto
scalare descrivono le tracce senza assegnare quote causali.

Per A a 4 PPW operativo il rapporto RMS FD/C è 0,9224 e FD/D
è 0,9765. Il massimo scarto spettrale d'ampiezza passa da
2,61 a 1,76 dB, mentre il massimo scarto di fase avvolta resta
circa 3,09 rad nei rispettivi bin validi. Le maschere usano
Tukey 0,10 e soglia del 5% del massimo di ciascuna traccia in
banda 0,1–6 MHz. Gli scarti spettrali e i rapporti RMS per
tutti i livelli e le finestre sono esportati nel CSV.

La sensibilità di D al passo 2→1 ns vale circa 9,57e-5–9,69e-5
in norma L2 relativa e quella al raddoppio del periodo FFT
è inferiore a 1,6e-11. Sono confronti empirici. Le stratificazioni
contengono da 61 a 249 strati dopo accorpamento. A e B hanno
ciascuno D invariato fra i due dt sullo stesso dx. Propagazione
diagnostica e controlli di sensibilità richiedono circa 5–18 s
per variante e livello nell'esecuzione registrata.

### Riproduzione

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
  -m lab_uw.validation.elastic --face-diagnostic /tmp/lab-uw-v0-s10938-sampling \
  --archive-manifest /tmp/lab-uw-v0-ramp-sampling-replay-zObW829o/manifest.json \
  --output-root /tmp/lab-uw-v0-face-diagnostic

MPLBACKEND=Agg poetry run python -m lab_uw.validation.elastic \
  --render-campaign /tmp/lab-uw-v0-face-diagnostic

OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg \
  poetry run pytest -q tests/test_v0_face_diagnostic.py \
  tests/test_v0_ramp_sampling.py tests/test_elastic_layer_reference.py \
  tests/test_dds_ramp_reference.py
```

Nuovi controlli su coefficienti complessi, massa integrata,
limite elastico, barra KV omogenea, immutabilità, identità dei
residui e rigenerazione dagli archivi. La CLI ripete A e B alla
griglia operativa, sia a durata originale sia a 40 µs, e richiede
identità esatta con le tracce archiviate. Sono riusati gli
archivi approvati e i controlli del riferimento fisico C.

V0 resta scientificamente aperto. L'esperimento riguarda il
modello sintetico prescritto per S10938 e lascia aperta
l'accuratezza operativa.

Rieseguite dalla copia ricostruita 27 regressioni, comprese
quattro nuove, e la CLI con le quattro propagazioni di
controllo del kernel. Gli otto archivi coincidono campo per
campo e le 72 righe CSV coincidono. Il riepilogo JSON coincide
a parte le durate. La rigenerazione ha prodotto otto PNG.
Il confronto indipendente degli archivi verifica l'identità
dei residui in tutte le finestre e l'identità di D fra i due
dt alla griglia operativa. Verificati stile, applicabilità e
provenienza degli import dalla copia.

### Chiusura della diagnostica stratificata Kelvin–Voigt S10938

L'intervento software e documentale è approvato. La diagnostica D
usa i coefficienti elastici e viscosi delle facce DDS e conserva
la massa integrata. Distribuisce l'inerzia negli strati anziché
concentrarla ai nodi. La propagazione stratificata e il ricevitore
a velocità istantanea hanno convenzioni distinte da quelle FD.
Il residuo FD−D comprende queste differenze e lascia aperta la
separazione dei loro effetti. L'accuratezza scientifica resta
da valutare e V0 rimane aperto.

La [guida metodologica S10938](docs/validation/s10938_method.rst)
descrive modello, operatori e interpretazione. La
[guida di riproduzione](docs/validation/s10938_reproduction.rst)
parte dagli ingressi distribuiti e documenta il riuso degli archivi.

**Rieseguito in revisione applicativa.** Ventisette regressioni,
confronto elastico P e S con la base, due forward di A alla griglia
operativa con durata originale ed estesa, controllo del periodo FFT
e rigenerazione di otto PNG con propagatore e riferimento disabilitati.

**Rieseguito in revisione documentale.** Percorso rapido P/S,
campagna breve e rigenerazione di 22 PNG dagli archivi con sentinelle.
La build Sphinx circoscritta è passata con avvisi trattati come
errori, escludendo le pagine API sotto `source/**` e rimuovendo
dalla configurazione della build il percorso statico `_static`
assente nel checkout pulito. La build completa ha riprodotto
le stesse dieci diagnostiche osservate sulla base.

**Evidenze precedenti consultate.** Riproduzione applicativa
degli otto archivi e delle 72 righe CSV, con quattro forward di
controllo. La catena documentata completa ha generato i manifest
dagli ingressi distribuiti e riprodotto le 45 righe del
campionamento e le 72 della diagnostica. I conteggi delle prove
sovrapposte restano separati. La chiusura riusa queste evidenze.

## V0 — Scelta di una griglia di riferimento per S10938

Base iniziale `68b868f845c8c4b38c677e664bc41bdaf84f65ef`.
Prima della campagna si fissa l'errore di lavoro massimo all'1%
in norma L2 relativa verso C nella finestra sintetica 20–28 µs.
Si richiedono una variazione al dimezzamento di dt al massimo
dello 0,1% della norma della traccia a dt dimezzato, una somma
delle sensibilità già misurate di C al massimo dello 0,1% e un
livello spaziale più fine allo stesso dt anch'esso entro l'1%.
Le soglie sono inclusive. La somma delle sensibilità è un
indicatore empirico. Il requisito vale per questo sintetico,
a prescindere dalla parametrizzazione di una futura inversione.

La campagna riusa soltanto A e C dall'archivio approvato del
campionamento. Si verificano i digest degli ingressi, dei report,
dei profili e delle tracce riusati e si ricostruiscono con le
primitive DDS i materiali e gli operatori a 16 PPW per un
confronto puntuale con l'archivio. Si usano la geometria fisica,
il modello KV prescritto, la sorgente sperimentale con guadagno
2,6, le facce libere, il ricevitore e l'asse esteso invariati.
Il raggio degli operatori resta quattro celle, la cui
estensione fisica diminuisce con il passo spaziale. Le
normalizzazioni e la posizione fisica degli operatori restano
quelle del caso S10938. L'interpolazione ordinale assegna
diversi punti delle rampe alle diverse griglie.

Per una prova a 64 PPW il passo storico di 0,444444 ns darebbe
un indicatore conservativo del kernel pari a 2,519. Con
0,148148 ns, ottenuto dividendo l'intervallo di acquisizione
di 40 ns per 270, l'indicatore è 0,1844 a 32 PPW e 0,7361 a
64 PPW. È calcolato dai coefficienti effettivi divisi per la
densità minima dei nodi adiacenti alla faccia, con il termine
viscoso lineare in dt. Il passo di validazione è assegnato al
propagatore in modalità solo ricevitore dopo la preparazione
operativa di materiali e operatori. Il pianificatore operativo
resta invariato. Il gruppo storico 4, 8, 16 PPW conserva il
proprio orologio ed è separato dal confronto 32, 64 PPW.
La stima preliminare era circa 52 s per 32 PPW e 104 s per
64 PPW, estrapolando gli aggiornamenti nodali dal gruppo
archiviato a 16 PPW. La durata simulata è 40 µs.

I comandi e il riuso degli archivi sono nella
[procedura S10938](docs/validation/s10938_reproduction.rst).

### Risultato della campagna

| PPW | Passo spaziale [µm] | dt [ns] | Nodi | Nodi per rampa | Norma relativa a C | Differenza dalla più fine allo stesso dt | RMS FD/C | Scarto massimo ampiezza [dB] / fase [rad] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4, archivio | 33,3236 | 0,444444 | 1.918 | 15 | 85,156% | 87,277% | 0,9185 | 2,995 / 3,082 |
| 8, archivio | 16,6661 | 0,444444 | 3.834 | 30 | 20,598% | 20,918% | 0,9765 | 0,538 / 0,819 |
| 16, archivio | 8,3331 | 0,444444 | 7.667 | 60 | 4,152% | 0% | 0,9939 | 0,293 / 0,0723 |
| 32 | 4,1665 | 0,148148 | 15.333 | 120 | 1,888% | 1,188% | 0,9966 | 0,133 / 0,0261 |
| 64 | 2,0833 | 0,148148 | 30.665 | 240 | 0,761% | 0% | 0,9980 | 0,0654 / 0,00979 |
| 64, controllo temporale | 2,0833 | 0,074074 | 30.665 | 240 | 0,609% | — | 0,9978 | 0,0655 / 0,00867 |

I livelli d'archivio hanno 90.001 passi. I due livelli nuovi
a passo comune hanno 270.001 passi e il controllo temporale ne
ha 540.001. Nella copia ricostruita hanno richiesto 38,3 s,
67,4 s e 173,3 s, con picco cumulativo del processo di circa
189, 192 e 198 MiB. Per il campo completo sarebbero serviti
rispettivamente circa 33,1, 66,2 e 132,5 GB per la sola matrice
di spostamento. I tempi dei forward precedenti alla nuova
campagna erano aggregati su più propagazioni e restano
nei report originali.

**Nessuna griglia qualificata.** A 64 PPW lo scarto verso C
scende sotto l'1% con entrambi i passi, ma la variazione fra
i due passi è 0,2271% rispetto alla traccia a passo dimezzato.
La somma empirica delle sensibilità di C è 0,0172%. Manca
anche la conferma spaziale più fine. La campagna si arresta
ai livelli programmati. Per una futura conferma, 128 PPW a
0,037037 ns comporterebbe circa 66,2 miliardi di aggiornamenti
nodali, con indicatore di stabilità 0,6964. Ricalcolare 64 PPW
sullo stesso orologio ne comporterebbe altri 33,1 miliardi.
La stima preliminare da 16 PPW era circa 1.250 s per i due
forward. Estrapolando dai 60–67 s misurati a 64 PPW, la
stima aggiornata è circa 720–810 s, prima di ripetere il
controllo temporale. La griglia di propagazione resta
distinta dalla parametrizzazione futura dell'inversione.

Sono stati eseguiti i nuovi 32 e 64 PPW a passo comune e
riprodotti entrambi dalla copia ricostruita, con archivi
identici byte per byte e report coincidenti a parte tempi
e memoria. Il controllo temporale è stato eseguito nella
copia ricostruita. Passate 24 regressioni pertinenti,
comprese 11 nuove. La figura è stata rigenerata dagli archivi.
I 4, 8 e 16 PPW e C sono evidenze precedenti riusate previa
verifica di identità. V0 resta scientificamente aperto.

### Conservazione della campagna S10938

Campagna documentata e sospesa con esito nessuna griglia qualificata.
La sede delle copie verificate di campionamento, risultati e manifest
storici è `../validation_output/S10938_reference_archive`.
La [procedura S10938](docs/validation/s10938_reproduction.rst)
descrive la risoluzione dei percorsi e l'eventuale mapping esplicito
degli ingressi. I digest storici restano obbligatori. Il
`blocks.json` in uso coincide con l'ingresso atteso. Verificati
riapertura degli archivi dalla sede durevole e dispatch dei flag
della campagna. Nessun nuovo raffinamento o propagazione.

#### Chiusura software S10938

La revisione ha rieseguito 37 test, tutti passati. Il log dei
44 test della consegna dei due gruppi e le prove storiche
sono evidenze consultate, con conteggi separati.

Verificate le 46 copie dell'archivio e la lettura dopo
ricollocazione, con i vecchi percorsi resi inaccessibili.
Quando gli ingressi storici sono inaccessibili serve un
mapping esplicito. Un ingresso rimappato con contenuto
alterato viene rifiutato per digest errato.

L'esito resta nessuna griglia qualificata. La campagna
resta sospesa e V0 aperto.

## Integrazione preliminare del nucleo strumentale PZT

**Base effettiva.** Ramo `validation/dds-numerical`, HEAD
`68b868f845c8c4b38c677e664bc41bdaf84f65ef`, indice senza modifiche
in stage. Modifiche locali iniziali in `docs/index.rst`,
`docs/validation/s10938_reproduction.rst`, `lab_uw/examples/dds_s/blocks.json`,
`lab_uw/validation/elastic/{__main__,render}.py`, nel presente piano e in
`visual_ispection_standard.py`. File iniziali non tracciati in
`docs/validation/s_calibration_replay.rst`,
`lab_uw/validation/elastic/reference_grid.py`,
`lab_uw/validation/reference/{physical_s,replay_s}.py` e
`tests/test_{s_calibration_physical,s_calibration_replay,v0_reference_grid}.py`.
Preservati questi delta, le configurazioni e i tre stash.

**Provenienza e perimetro.** ZIP ricevuto con SHA-256
`fee532ac7a828627fb336a395ae8f9e9155a677b8ab75702a0db0d75a2e2b447`.
Tutti i 505 payload censiti in `MANIFEST.json` coincidono con lo ZIP
e con la directory già estratta. `migration.json` mappa i 467 percorsi
storici. Il controllo d'archivio conferma 114 figure in sedi distinte e
l'integrità dei payload immutabili. Lo SHA-256 storico comune a manifest
e migrazione identifica la sorgente v45 antecedente. Riutilizzata la
directory presente senza estrarre o sovrascrivere. Trasferiti undici
moduli fisici con import relativi e quattro profili JSON. Il confronto
preserva i kernel byte per byte e le formulazioni SI indipendenti.
La [guida PZT](docs/validation/pzt_instrumentation.rst) descrive
unità, opzioni e uso. I soli array inclusi sono due fixture mirate
(circa 338 KiB) con [provenienza e selezioni](tests/fixtures/instrumentation/README.md).
Nessun modulo originario eliminato. Restano 0 dei 35 moduli censiti
nella radice di `lab_uw`.

**Verifiche rieseguite.** Poetry, Python 3.12.3, NumPy 2.2.6 e SciPy
1.15.3. Passati 15 test originali e 18 del modulo integrato.
Confronto diretto con il nucleo originale a parità di ambiente sui
quattro profili. Scarto assoluto massimo zero per trasferimento sui
5243 bin, stato e fattori su 97 bin e 15 forme d'onda sugli istanti
delle fixture. Contro gli array congelati l'errore L2 relativo massimo
è 2,96e-16 per i trapezi e 1,12e-13 per il controllo nominale, con
soglia 3e-11. Stato simultaneo contro condensato, massimo 3,77e-14
con soglia 3e-11. Prodotto con mezzo caricato, massimo 2,40e-16
con soglia 3e-13. Verificati relazione SI forza-mobilità-velocità,
fronti e area firmata dell'impulso, inversione lineare al cambio di
segno della sorgente, indipendenza della scala osservativa e del
filtro, import senza driver, lettori e grafica, e opzioni di ceramica,
colla, supporto e modi. Wheel Poetry verificata con i quattro profili
inclusi. Build Sphinx delle guide superata con `-W`.
Il controllo pycodestyle passa sui test. Nei kernel importati
rimangono le lunghezze di riga e docstring già presenti nella consegna.

Suite completa con Agg: 391 passati, tre fallimenti e due errori
di setup. I cinque esiti sono riprodotti in una copia di HEAD con il
delta tracciato iniziale. I fallimenti riguardano le API JSON rimosse e
i metadati TSV multicanale. I due setup V0 richiedono `density_g_cm3`
in `side1`, assente nella configurazione locale preesistente.

**Evidenze consultate e limiti.** Il riepilogo della ristrutturazione
registra confronti bit-identici dei kernel prima del trasferimento,
tre verifiche storiche, 31 ridisegni e 34 studi in catalogo. L'audit
Qm80 riporta errore dell'1,98% sul modulo del picco del 100 ns,
168,87% sulla forma d'onda e 127,59° RMS di fase avvolta. Questi esiti
sperimentali restano evidenze d'archivio. L'intervento usa il Green
congelato e lascia in archivio ottimizzazioni, campagne, dati e plot.
Fase, fondo, scala fra durate ed echi predittivi restano aperti.

**Prossimo punto di collegamento.** Nel benchmark omogeneo sul blocco
noto, esplicitare la forza totale o la trazione e l'area, l'operatore
di osservazione e la chiusura meccanica con le due impedenze. Confrontare
prima la risposta complessa, quindi i forward a forzante e osservabile
uguali. V0 resta aperto. Forward DDS, aggiunto, inversione e checkpoint
operativi restano invariati. V1–V6 non avviati. Nessun commit.

### Correzioni dopo la revisione del nucleo PZT

Base di confronto: candidato revisionato sullo stesso HEAD, con i
delta locali preservati. La verifica del contatto quadrato richiede
area e lato finiti e positivi, con tolleranza relativa 1e-12 rispetto
al quadrato del lato e tolleranza assoluta zero. Le configurazioni
incoerenti producono un errore che espone area, lato ed area attesa.
L'area fornita resta il valore usato dal modello.

Trasferimento, stato interno, fattori e ricostruzione senza filtro
accettano configurazioni prive delle tre chiavi di analisi. Il filtro
attivo richiede `band_hz`, `band_order` e `filter_sampling_hz`
espliciti e segnala tutte le chiavi mancanti. Campionamento, asse e
padding di ricostruzione continuano a dipendere dalla cache e dagli
argomenti espliciti. Queste due correzioni cambiano deliberatamente
il contratto delle configurazioni personalizzate rispetto al nucleo
v45. L'archivio resta il riferimento di provenienza e gli array
congelati restano il riferimento numerico.

Passati 33 test mirati, inclusi il rifiuto di area 1e-10 m² a lato
1e-4 m, l'accettazione dell'area coerente a quella scala, geometrie
su altre scale e la rimozione separata e congiunta delle tre chiavi
con filtro attivo o disattivo. Riprodotti i confronti con le fixture
congelate alle soglie precedenti. Superati pycodestyle sui test e
build Sphinx delle guide con `-W`. Riutilizzate le evidenze della
suite completa precedente per i percorsi invariati. Nessun file
originario eliminato. Restano 0 dei 35 moduli censiti nella radice
di `lab_uw`.

La wheel Poetry installata in una directory temporanea è stata
caricata da un processo Python isolato, senza percorsi verso
l'archivio, driver, lettori o grafica. I 91 array e scalari di
confronto coincidono esattamente con il candidato revisionato:
quattro profili, trasferimenti sui 5243 bin, stati e fattori su
97 bin e 15 forme d'onda sugli istanti delle fixture. Scarto
assoluto massimo zero.

### Chiusura software dell'integrazione PZT

La revisione conclusiva ha rieseguito 19 test mirati, tutti passati.
I 33 test della consegna delle correzioni e le evidenze precedenti
sui percorsi invariati sono stati consultati come riscontri distinti.
I conteggi delle selezioni sovrapposte restano separati.

Le wheel precedente e corretta, installate in directory distinte,
sono state confrontate in processi Python isolati verificando la
provenienza degli import. Per i quattro profili, i 106 array e scalari
coincidono esattamente, con scarto assoluto massimo zero. Il confronto
copre trasferimenti complessi, stati interni, fattori con retroazione
e 15 forme d'onda per ciascuna modalità, con e senza filtro.

La chiusura riguarda l'integrazione software. Fase, ampiezze fra
durate, echi predittivi e trasferimento al DDS restano aperti.
V0 resta aperto. V1–V6 e il benchmark omogeneo restano da avviare.

## Priorità preliminare — replay della calibrazione S

Base `68b868f845c8c4b38c677e664bc41bdaf84f65ef` su
`validation/dds-numerical`. Il delta preesistente della selezione
della griglia è preservato nei suoi sei percorsi. La selezione
della griglia e la scelta del forward per l'inversione sono
sospese fino alla verifica della catena sorgente–propagazione–
ricevitore. Nessuna nuova campagna di raffinamento.

Il blocco noto da 5 cm e la misura `s_70V_100nm` forniscono
il controllo preliminare. Il ritaglio HDF5 è stato riprodotto
esattamente dopo il casting a float32 con filtro 0,1–12 MHz.
Il filtro corrente fino a 6 MHz produce lo scarto osservato
dell'11,276%. Il guadagno DDS 2,6 resta estraneo al replay.

Una risposta analitica con tempo di volo storico e scala
stimata soltanto sul diretto riproduce quel pacchetto entro
il 2,86%, ma sovrastima fortemente le riflessioni successive.
La loro ampiezza relativa osservata è circa 9,2% e 4,8% del
diretto contro circa 100% nella barra libera ideale. Il
risultato non separa perdite al bordo, risposta strumentale
e limiti geometrici. La convenzione operativa, la
trasferibilità al DDS e V0 restano aperti.

La [guida al replay](docs/validation/s_calibration_replay.rst)
documenta equazioni, unità, stime, prodotti e comandi.

Verifica ripetuta separatamente dalla base con il delta
preesistente applicato. Passati 16 test pertinenti. L'archivio
numerico e tre figure sono identici byte per byte. I report
coincidono salvo il percorso della copia HDF5 distribuita.
Superata la build Sphinx circoscritta alle guide.

### Modelli minimi della calibrazione S a 6 MHz

La base resta `68b868f845c8c4b38c677e664bc41bdaf84f65ef`.
Sono preservati i delta già presenti di selezione della griglia
e replay storico. Si confrontano a 0,1–6 MHz la barra libera,
l'apertura finita, il prodotto passivo di riflessione e la loro
combinazione. La quadratura usa il termine di taglio del Green
elastico di campo lontano, con aperture circolari ipotizzate.
Il diretto fissa la risposta efficace comune dopo la compensazione
della sua propagazione. La prima riflessione stima spaziatura
e prodotto di bordo. Gli ordini 2 e 3 restano esclusi.

L'apertura e il prodotto di bordo insieme danno i minori scarti
sui due pacchetti esclusi fra i modelli provati, circa 69,5% e 87,0%
in norma relativa complessa in banda. Nessuna rappresentazione
qualifica il trasferimento al DDS. Le misure di apertura e contatto
e il possibile contributo dei cammini laterali restano da chiarire.
La [guida di calibrazione](docs/validation/s_calibration_replay.rst)
documenta il contratto, la derivazione, i numeri e la riproduzione.
V0 resta aperto. La selezione della griglia rimane sospesa.

La sensitività al raddoppio del periodo FFT è 1,72e-8 sui
pacchetti. Il controllo FD della barra nominale misura
l'errore numerico separatamente. La calibrazione e il
confronto dei modelli usano i trasferimenti analitici.
Passate 13 regressioni, di cui quattro nuove, e la build
Sphinx circoscritta.

### Preparazione comune e priorità sul blocco noto

Replay e modelli minimi condividono la lettura del TSV originale,
il filtro delle ripetizioni intere e la selezione semiaperta.
La media resta senza normalizzazione. Restano distinti il replay
storico a 0,1–12 MHz e l'analisi a 0,1–6 MHz. Le tracce preparate,
le ripetizioni a 6 MHz e i ritagli coincidono esattamente con gli
archivi corrispondenti. Gli errori sugli echi esclusi restano
risultati per le ipotesi storiche. La catena PZT corrente ha un
contratto di eccitazione e osservazione distinto.

La priorità immediata è riprodurre la misura complessa sul blocco
omogeneo e ottenere una rappresentazione minima verificabile
della sorgente e della risposta strumentale. La condensazione,
il trasferimento al DDS e la qualifica V0 restano da ottenere.

#### Chiusura software della calibrazione storica S

La revisione ha rieseguito 7 test, tutti passati. Il log dei
44 test della consegna dei due gruppi e la prova storica con
ottimizzatore sintetico sono evidenze consultate separatamente.

La preparazione comune filtra ciascuna acquisizione intera
una volta. Assi, ripetizioni, medie e ritagli coincidono
esattamente con gli array archiviati. Il replay storico a
0,1–12 MHz resta distinto dall'analisi a 0,1–6 MHz.

Per il modello storico combinato, gli errori complessi in
banda sui pacchetti 2 e 3, esclusi dalla stima, restano
69,5% e 87,0%. La calibrazione PZT e il trasferimento
al DDS restano aperti.
