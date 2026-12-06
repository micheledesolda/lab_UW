Replay della calibrazione S sul blocco da 5 cm
==============================================

Questa procedura verifica la catena fra segnale ricevuto, forzante
meccanica e osservabile del modello. Usa il riferimento di calibrazione
``s_70V_100nm``, non la barra del record DDS S10938. L'acronimo STF
(*source time function*) è il nome storico del campo HDF5. Qui
contiene un pacchetto ricevuto e ritagliato. Le unità fisiche del
segnale elettrico o digitale registrato restano da calibrare.

Ingressi e ricostruzione
------------------------

L'esperimento è ``STF_pfake500_s250_multichannel`` sul banco
``on_bench``. Si usano il B-scan
``uw_data/data_tsv_files/only_s/s_70V_100nm.bscan.tsv``, il file
``data_analysis/source_time_functions_s/stf.h5`` e il report
``data_analysis/stf_reference_calibration_s/s_70V_100nm_reference_calibration.json``.
La geometria ``on_bench_STF2`` si legge dai metadati esterni
``blocks_metadata.json``. Il blocco è di acciaio, spesso 5 cm
lungo l'asse, con densità 7,85 g/cm³, velocità nominale S
0,320 cm/µs e dimensioni trasversali di 25 × 25 cm.
Il replay usa una componente trasversale scalare in 1D.

Il TSV ha un canale ``ch1`` con 100 acquisizioni e 12.000
campioni ciascuna a 100 MHz. L'asse in µs inizia a 0,11.
Si filtra ciascuna acquisizione con Butterworth di ordine 4,
in sezioni del secondo ordine, avanti e indietro, poi si fa la
media senza normalizzazione. Il report dà i pick iniziali
15,9489 e 18,8280 µs. Lo script trasla la finestra a durata
fissa entro circa ±1 µs, con passo 0,01 µs e punteggio dalla
correlazione con la prima riflessione intorno a tre volte
l'inizio del diretto. Con 0,1–12 MHz si riproducono
la finestra rifinita 15,9089–18,7880 µs e il punteggio
0,920312. La convenzione include l'estremo inferiore ed esclude
quello superiore. Gli indici Python sono [1580, 1868), i
campioni effettivi 15,91–18,78 µs.

Il risultato coincide campione per campione con il dataset
``/stf/s_70V_100nm/cycle_000000/source_waveform`` dopo il
casting a float32. Prima del casting lo scarto relativo è
2,73×10⁻⁸. Il filtro 0,1–6 MHz del sorgente Python corrente dà
invece 11,276% sullo stesso ritaglio, anche se la ricerca
restituisce la stessa finestra per questo caso. Il limite
12 MHz è ricostruito per identità numerica: il dataset
storico espone la frequenza di campionamento, mentre i
cutoff non sono metadata persistiti. Il dataset distribuito
coincide con il dataset HDF5 originale. Il replay non riscrive
nessuno dei due.

Contratto sorgente e osservazione
---------------------------------

Il percorso operativo carica i campioni strumentali, ne
sottrae il primo tempo e li interpola linearmente sul passo
di simulazione, ponendoli a zero fuori dalla finestra.
Sia ``w(t)`` questa serie numerica e ``g`` il moltiplicatore.
Con l'iniezione ``body_force``, il codice aggiunge
``dt² b_i g w(t)`` allo spostamento successivo al nodo
``i``, dove ``b_i`` è il peso spaziale. Nel caso puntuale
al bordo, la normalizzazione integrale rende ``b_0=1/dx``.
L'accelerazione numerica vale ``b_i g w(t)``. Per poterla
interpretare in cm/µs² occorrerebbe che ``g w(t)`` fosse
calibrata in cm²/µs². La massa del nodo di bordo per unità
di sezione vale ``ρ dx/2``. La forza per unità di sezione
equivalente vale quindi ``(ρ dx/2) b_0 g w(t) = ρ g w(t)/2``
in g/(cm µs²) **sotto tale convenzione meccanica**.
Il fattore ``dt²`` appartiene all'aggiornamento dello spostamento
e la forza equivalente non lo contiene. Il fattore ``dx``
si cancella per l'operatore puntuale sul mezzo volume. Una
sorgente distribuita richiede la relazione nodale completa.

Le due superfici sono libere, con la forzante al bordo
sinistro. Il ricevitore destro usa pesi a somma unitaria.
La velocità FD è la derivata delle posizioni campionate,
centrata all'interno e unilaterale agli estremi. Gli stati
post-aggiornamento sono etichettati al tempo del passo e la
traccia è interpolata sull'asse osservato. Il replay nominale
usa questo percorso con guadagno numerico 1, asse di
simulazione da zero al primo campione osservato a 0,11 µs,
velocità del blocco dai metadati e mappa di osservazione
numericamente unitaria. Il guadagno DDS 2,6 non è un
guadagno calibrato per il blocco e non viene applicato.

Confronti e separazione delle stime
-----------------------------------

Per controllare la propagazione si usa anche la soluzione
analitica della barra omogenea a facce libere. Detta
``F(t)`` la forza di taglio al bordo per unità di sezione,
la velocità all'estremo opposto è la somma delle repliche
``2 F(t − (2k+1)L/c)/(ρc)``, con interi ``k ≥ 0``.
Il FD a 48 punti per lunghezza d'onda di progetto è un
controllo della convenzione. Il confronto con la formula
esatta quantifica qui il residuo numerico di FD. La
valutazione fisica sulla barra ideale può usare direttamente
la formula, senza attribuire quello scarto alla strumentazione.

Nel secondo confronto analitico si usa l'origine del trigger
a 0 µs, perché la velocità storica 0,31429 cm/µs è stimata
dividendo 5 cm per il tempo assoluto del diretto. Le finestre
di misura restano quelle del report. Si stima solo una
scala di osservazione non negativa sul diretto, pari a 0,31521
per questo replay. Da quel momento velocità, origine e scala
sono fisse. Nessun modello di decadimento viene adattato.

Il diretto (ordine 0) e la prima riflessione (ordine 1) hanno
contribuito alla scelta del ritaglio. Il tempo del diretto
determina la velocità storica e il diretto determina la scala
del nuovo replay. Il report storico usa tutti i pacchetti
per il decadimento. Nel replay quella stima non è usata:
gli ordini 2 e 3 restano esclusi sia dalla scala sia da un
eventuale decadimento. Validano una previsione sulla stessa
acquisizione, con la limitazione che non sono una seconda
misura indipendente.

Il replay analitico calibrato sul solo diretto dà uno scarto
relativo della traccia pari a 2,86% sul diretto. Il secondo
e il terzo pacchetto riflesso misurati hanno rapporti di
ampiezza quadratica media (RMS), rispetto al loro diretto,
di circa 0,092 e 0,048. I rapporti simulati sono circa 0,995
e 0,997 sulle stesse finestre. Gli errori relativi sono
circa 1.047% e 2.075%, con denominatore dato dalla norma
del pacchetto osservato. Gli scarti includono differenze di
fase e forma e sono troppo grandi per attribuirli
automaticamente al solo fattore temporale o alla griglia.
I report includono picchi, rapporto RMS, norma L2 relativa,
ritardo ricavato dalla pendenza di fase, scarti spettrali
di ampiezza e fase nella banda 0,1–6 MHz. I bin validi usano
un taper Tukey del 10% e una soglia del 5% per ciascuno spettro.

Una risposta efficace combinata potrebbe collegare la
risposta meccanica del modello al segnale registrato, oppure
essere inglobata in una forzante efficace con osservazione
unitaria. Va scelta una sola collocazione. Occorre dichiarare
quale trasferimento del blocco noto si rimuove o si compensa.
Una sola misura in trasmissione vincola la risposta combinata,
con la propagazione del blocco assunta nota. Rimangono da
distinguere perdite alle facce, risposta strumentale e limiti
della barra 1D. Il trasferimento al DDS richiede la verifica
di accoppiamento, banda e osservabile compatibili. Non è
stato applicato un filtro inverso o un decadimento adattato
ai pacchetti esclusi.

Esecuzione e prodotti
---------------------

Dalla radice del repository, con le dipendenze Poetry installate
e gli ingressi di calibrazione esterni disponibili:

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
     -m lab_uw.validation.reference.replay_s \
     --experiment ../experiments_on_bench/STF_pfake500_s250_multichannel \
     --blocks ../metadata/blocks_metadata.json \
     --output ../validation_output/S_calibration_replay

   MPLBACKEND=Agg poetry run python -m lab_uw.validation.reference.replay_s \
     --render --output ../validation_output/S_calibration_replay

La prima invocazione salva ``report.json`` con digest, metriche,
parametri e ruoli dei pacchetti. ``traces.npz`` contiene tracce
complete preparate a 12 e 6 MHz, le tre wavelet, gli assi,
i pesi, l'ingresso campionato, la forza equivalente sotto la
convenzione indicata, i sintetici e gli spettri. Il secondo
comando ricrea ``packets.png``, ``wavelet.png`` e
``spectra.png`` dagli archivi.

Modelli minimi nella banda 0,1–6 MHz
------------------------------------

Per questo confronto si lavora esclusivamente sul B-scan preparato
a 6 MHz. Il Butterworth avanti e indietro di ordine 4 si applica
una volta alle 100 tracce intere, prima della media e del ritaglio.
Si conservano tutte le ripetizioni filtrate e l'asse originale.
Il ritaglio del diretto dalla media costituisce l'ingresso osservato
del modello. Trasferimenti e ritardi operano su questo ritaglio,
senza applicare nuovamente il Butterworth. Il ritaglio può produrre
leakage. I confronti di banda proiettano entrambi i pacchetti,
con lo stesso taper Tukey 0,10, sui bin tra 0,1 e 6 MHz.
Si esportano anche le tracce e le norme nel dominio del tempo.

Geometria e ipotesi
~~~~~~~~~~~~~~~~~~~

I dati disponibili identificano il blocco ``on_bench_STF2``,
25 × 25 × 5 cm, densità 7,85 g/cm³ e velocità S nominale
0,320 cm/µs. I metadati indicano spessore PZT 0,05 cm e
spessore PLA nullo. La registrazione è S in trasmissione su
``ch1``. Nel B-scan, nel report, nei metadati del blocco e
nella configurazione di acquisizione consultata mancano
diametro attivo, posizione e disallineamento misurati, direzione
assoluta della polarizzazione, materiale e spessore del contatto,
pressione di serraggio e impedenza di carico. Lo scenario di
apertura assume due dischi uniformi coassiali, centrati sulle
facce opposte e con polarizzazione di taglio parallela. Il raggio
fisso di entrambi è 0,35 cm, non stimato. Il comando permette di
dichiarare un altro raggio quando disponibile. La faccia
perfettamente libera è il riferimento ideale. Il modello
passivo rappresenta una perdita netta al giro di andata e ritorno,
senza dedurre due impedenze separate.

Trasferimento meccanico e risposta efficace
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Si assume una trazione tangenziale trasmessa e, al ricevitore,
la media della velocità trasversale lungo la stessa polarizzazione.
Nel modello 1D il trasferimento del primo attraversamento
dalla forza per unità di area alla velocità è
``2 exp(−i k L)/(ρ c_S)``. Qui ``L`` è lo spessore,
``ρ`` la densità e ``k = 2π f/c_S`` il numero d'onda.
Le unità meccaniche restano quelle definite sopra. I campioni
misurati restano in unità strumentali ignote.

Per lo scenario con apertura si usa il termine lontano S del
Green elastodinamico di un mezzo isotropo. A partire dalla forza,
lo spostamento di taglio propagante è proporzionale a
``(I−n nᵀ) exp(−i k R)/(4π ρ c_S² R)``, dove ``I`` è
l'identità, ``n`` la direzione di propagazione e ``R`` la
distanza fra due punti. Passando alla velocità compare il
fattore ``i 2π f``. Media uniforme sui due dischi e
proiezione sulla stessa polarizzazione trasversale danno,
dopo media azimutale, il fattore ``1−r²/(2R²)``.
Qui ``r`` è la distanza fra la proiezione di due punti sul
piano trasversale, ``R = √(d²+r²)`` e ``d`` il cammino
assiale. Per separare il tempo di volo si usa:

.. code-block:: text

   A(f,d) = media_dischi [(1−r²/(2R²)) exp(−i k (R−d))/R]
   G_m/G_0 = exp(−i 2π f · 2m τ) · A(f,(2m+1)L)/A(f,L) · R_rt^m

La media usa una quadratura sul raggio della sovrapposizione
dei dischi, con densità ottenuta dall'area sovrapposta per una
separazione data. Il termine 1/R deriva dal Green S, e la
media conserva le differenze di fase fra coppie di punti.
Nella formula ``τ = L/c_S``, ``m`` è l'ordine e
``R_rt`` il prodotto reale non negativo dei coefficienti
di riflessione di velocità dei due bordi, limitato a [0,1].
Nella versione 1D si elimina il rapporto delle due aperture.
Il termine di conversione in velocità e le scale meccaniche
comuni ai cammini si cancellano nel rapporto. Le riflessioni
sono rappresentate con cammini per immagini e perdita
costante a ogni giro. Si trascurano campo vicino, conversione
di modo, effetti angolari dei contatti e riflessioni laterali.

L'approssimazione mantiene la fase sferica. Alla distanza
diretta il massimo angolo geometrico è circa 8°. La lunghezza
d'onda S va da circa 3,14 a 0,052 cm, e il parametro
``kL`` da circa 10 a 600. L'approssimazione di campo lontano
richiede maggiore cautela presso il bordo basso della banda.
Il cammino diretto è corto rispetto ai 25 cm laterali. Per le
riflessioni più tarde una riflessione laterale può sovrapporsi:
in questa geometria centrata la prima immagine laterale di
un cammino diretto sarebbe a circa 25,5 cm, vicino al
cammino assiale del secondo eco da 25 cm. Apertura e bordi
fisici richiedono quindi misure per dare un significato ai
parametri, specie sulle riflessioni tarde.

Il diretto misurato determina la risposta efficace comune
dividendone lo spettro per il trasferimento del diretto.
Nell'implementazione il ritardo assiale diretto resta
nell'origine osservata e viene recuperato separatamente
tramite la spaziatura degli echi. La divisione per
``A(f,L)`` rimuove l'apertura del diretto dalla risposta
efficace relativa. La previsione reintroduce l'apertura
pertinente al singolo cammino. Il prodotto è espresso in
unità strumentali con una normalizzazione meccanica comune
assorbita nel diretto. Non si identifica una forza assoluta
o la risposta di ciascun PZT. Formalmente i rapporti
complessi cancellano la risposta efficace comune se questa
è invariata da un pacchetto all'altro. Finestratura e leakage
limitano la cancellazione nei rapporti stimati dai dati.

Stima, previsione e risultati
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Si confrontano barra ideale, sola apertura, sole perdite
al bordo e apertura con perdite. L'origine del diretto è
quella del ritaglio. Dal solo diretto si osserva la somma
del tempo di volo e del ritardo efficace. La prima
riflessione aggiunge il vincolo di separazione ``2τ``.
La stima di ``τ`` profila un'ampiezza di servizio sulla
prima riflessione, per evitare che una traccia troppo
ampia venga spostata fuori finestra. Si fa una scansione
di ±0,45 µs dal tempo nominale e un raffinamento locale
sulla finestra estesa della prima riflessione. La stima
del prodotto passivo usa la stessa finestra. Si congelano
ritardo, scala efficace, apertura e prodotto prima di
prevedere gli ordini 2 e 3. I modelli senza perdite
conservano il prodotto unitario. I gradi di libertà
scalari addizionali sono uno (tempo di volo) oppure due
(tempo di volo e prodotto). La forma della risposta
efficace deriva dai campioni del diretto, senza
coefficienti aggiustati sulle riflessioni escluse.
Nessun modello usa il guadagno DDS 2,6.

Le due riflessioni escluse misurano il 9,46% e il 4,96%
del diretto in rapporto RMS. Lo scarto è la norma
relativa di ampiezza complessa in banda, con la fase
inclusa e il pacchetto osservato al denominatore.

.. list-table::
   :header-rows: 1

   * - Modello
     - Prodotto di riflessione
     - RMS previsto, ordini 2 / 3
     - Scarto in banda, ordini 2 / 3
   * - Ideale
     - 1
     - 100,0% / 100,0%
     - 995% / 1976%
   * - Apertura
     - 1
     - 27,43% / 19,73%
     - 228% / 358%
   * - Bordi
     - 0,2121
     - 4,50% / 0,95%
     - 77,7% / 93,4%
   * - Apertura e bordi
     - 0,4711
     - 6,09% / 2,06%
     - 69,5% / 87,0%

L'incertezza stimata della media, ottenuta dalla dispersione
fra le ripetizioni, è circa 0,76% e 1,60% in norma relativa ai
rispettivi pacchetti esclusi. Il confronto combinato resta
troppo lontano per spiegare lo scarto con la ripetibilità.
Per l'ordine 2 il picco assoluto combinato è a 80,35 µs
contro 80,10 µs nella misura. Per l'ordine 3 è a 112,20 µs
contro 111,93 µs. Il solo modello ai bordi sottostima
l'ampiezza e restituisce picchi assoluti di segno opposto
su entrambi gli ordini. I rapporti spettrali complessi sono
esportati sui bin con ampiezza oltre il 5% del massimo in
banda e oltre cinque errori standard della media. La
varianza fra ripetizioni mescola rumore e variabilità
della misura. Non rappresenta un intervallo di confidenza
se le ripetizioni sono correlate.

Il confronto con la soluzione chiusa della barra nominale
misura, per la prova FD a 48 PPW, scarti di 9,5%, 36,6%,
63,6% e 85,3% sui quattro pacchetti. Quella griglia FD
non viene usata per calibrare o scegliere i modelli.
I confronti fisici usano propagazione analitica in 1D e
quadratura degli operatori finiti. Il controllo da 32 a 64
nodi di quadratura varia le tracce di circa 2,25×10⁻⁸
in norma relativa. Anche la sensibilità al raddoppio del
periodo FFT è circa 1,72×10⁻⁸ sui pacchetti.

Nessuno scenario riproduce tempi, forma e ampiezze dei
pacchetti esclusi. Il confronto di quattro famiglie resta
esplorativo. Per un passo ulteriore servono misura della
geometria attiva e del disallineamento dei PZT, geometria
e impedenza dei contatti, ed evidenza indipendente per
distinguere eventuali arrivi laterali o conversione di
modo. Il forward DDS dovrebbe rappresentare il percorso
nel mezzo e gli effetti di geometria e contorno che cambiano
tra calibrazione e DDS. Una risposta efficace esterna può
conservare la parte comune dei trasduttori, sotto ipotesi
verificate di accoppiamento e osservazione, e si applicherebbe
una volta sola. Nessun trasferimento operativo viene
accreditato da questo confronto.

Riproduzione
~~~~~~~~~~~~

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue poetry run python \
     -m lab_uw.validation.reference.physical_s \
     --experiment ../experiments_on_bench/STF_pfake500_s250_multichannel \
     --blocks ../metadata/blocks_metadata.json \
     --radius-cm 0.35 --output ../validation_output/S_calibration_physical

   MPLBACKEND=Agg poetry run python -m lab_uw.validation.reference.physical_s \
     --render --output ../validation_output/S_calibration_physical

Il report contiene digest, geometria, parametri, finestre
e metriche. L'archivio numerico contiene ripetizioni, media,
ritaglio, assi, tracce, spettri e rapporti complessi. La
seconda invocazione ricrea ``packets.png`` e ``ratios.png``
senza propagare.

Riuso della preparazione e limiti
----------------------------------

Replay e modelli minimi usano la stessa preparazione delle
ripetizioni. Il Butterworth di ordine 4 opera sulle acquisizioni
intere, poi si media senza normalizzare e si estrae la finestra
semiaperta. Il replay usa il ramo storico 0,1–12 MHz per il confronto
HDF5 e ricalcola separatamente il ramo 0,1–6 MHz. I modelli minimi
usano solo 0,1–6 MHz e conservano le ripetizioni per stimare il
supporto spettrale. Entrambe le CLI puntano al medesimo TSV originale
nell'esperimento indicato sopra. Il report registra percorso e SHA-256.
La consegna PZT censisce lo stesso payload in ``MANIFEST.json``.
Il consolidamento non aggiunge una copia del TSV nel repository.

Gli archivi già prodotti restano in
``../validation_output/S_calibration_replay`` e
``../validation_output/S_calibration_physical``. La barra e i modelli
di apertura e riflessione forniscono controlli storici sul pacchetto
ricevuto e sugli echi. La catena PZT corrente rigenera invece una
tensione a partire dal comando elettrico e include la reazione dei
due montaggi. Per la prossima fase sul blocco noto, la preparazione
comune è riutilizzabile con banda e finestre dichiarate. I limiti
sugli echi e la distinzione fra pacchetto ricevuto e forzante
restano parte del risultato storico.
