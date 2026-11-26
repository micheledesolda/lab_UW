Validazione numerica DDS con il caso S10938
===========================================

Questa guida descrive il banco biaxiale a doppio taglio diretto
(DDS, *double direct shear*) e la riproduzione dei confronti
sintetici usati nella fase V0 di validazione numerica. S identifica
l'onda di taglio. Il modello propaga una componente scalare a
incidenza normale lungo l'asse del banco. P, usato nei controlli
elastici complementari, identifica la polarizzazione longitudinale.

.. toctree::
   :maxdepth: 1

   s10938_reproduction

Problema e unità
----------------

Siano ``z`` la coordinata lungo la propagazione, ``t`` il tempo,
``u`` lo spostamento della componente osservata, ``ρ`` la densità,
``c`` la velocità elastica, ``ν`` il damping cinematico, ``M``
il modulo elastico scalare e ``η`` la viscosità dinamica. Indichiamo
con ``f`` la forza per unità di volume e con i pedici delle
variabili le derivate parziali. Il modello di Kelvin–Voigt (KV) è::

   ρ u_tt = ∂z[M u_z + η u_zt] + f
   M = ρ c²,  η = ρ ν

Le unità di calcolo sono centimetri, microsecondi e grammi. Lo
spostamento è in cm, la velocità in cm/µs, la densità in g/cm³,
il damping cinematico in cm²/µs, il modulo e la trazione in
g/(cm µs²), la viscosità dinamica in g/(cm µs) e ``f`` in
g/(cm² µs²). Un ciclo per microsecondo vale 1 MHz (megahertz).
Nei grafici dei confronti le tracce di velocità usano cm/µs,
i tempi µs e gli spettri MHz, decibel (dB) e radianti (rad).
Dove i grafici di raffinamento usano µm o ns, moltiplicano
rispettivamente il passo in cm per 10 000 e quello in µs per 1 000.
Per conversioni nel Sistema Internazionale, 1 cm/µs vale
10 000 m/s e 1 g/cm³ vale 1 000 kg/m³.

Solo a densità uniforme si può cancellare ``ρ`` nel flusso e
scrivere ``u_tt = ∂z[c² u_z + ν u_zt] + f/ρ``, anche se c e ν
variano nello spazio. Nel codice ``body_force`` inietta una
sorgente di accelerazione, cioè ``f/ρ``, nel passo temporale.
La forma normalizzata non vale a densità variabile. In particolare
la grandezza interpolata nelle rampe ``c²`` è il modulo diviso
per la densità. Il modulo elastico dimensionale è ``ρ c²``.

Discretizzazione e operatori
----------------------------

FD indica il metodo alle differenze finite. Con passo spaziale
``Δz``, ogni nodo interno rappresenta un volume di larghezza
``Δz`` per unità di sezione. I due nodi alle superfici libere
hanno larghezza ``Δz/2``. La massa per unità di sezione è
``m_i = ρ_i V_i``, con ``V_i`` pari alla larghezza del volume.
Una faccia interna è il punto fra due nodi adiacenti. Su quella
faccia si usano le medie aritmetiche dei prodotti nodali::

   M_f = (ρ_i c_i² + ρ_(i+1) c_(i+1)²)/2
   η_f = (ρ_i ν_i  + ρ_(i+1) ν_(i+1))/2

Il pedice ``f`` in ``M_f`` ed ``η_f`` indica la faccia.
Il flusso elastico usa la differenza di spostamento dei due
nodi divisa per ``Δz``. Il flusso viscoso usa la derivata
all'indietro di quella differenza, con passo ``Δt``. Il salto
di trazione per unità di sezione diviso per la massa nodale
contribuisce all'accelerazione. Alle estremità la trazione
esterna è nulla. Il mezzo volume raddoppia il contributo della
trazione interna all'accelerazione rispetto a un volume intero.
Gli stati di spostamento sono avanzati con la differenza
seconda esplicita nel tempo.

La funzione temporale della sorgente (STF, *source time function*)
viene moltiplicata per i pesi spaziali e iniettata come accelerazione.
Se ``w_i`` è un peso spaziale di sorgente, la forza nodale per
unità di sezione vale ``m_i w_i STF(t)`` dopo aver applicato
il guadagno alla STF. In S10938 il peso sinistro è ``1/Δz``
entro l'errore di arrotondamento. Gli altri pesi sono trascurabili.
La forza puntuale equivalente è quindi ``ρ_0 STF(t)/2``, con
``ρ_0`` densità del nodo sorgente. Le due facce esterne sono
libere e il ricevitore destro campiona la velocità con pesi a
somma unitaria, concentrati all'estremo. FD etichetta lo stato
post-aggiornamento ``u[n+1]`` con il tempo ``t[n]``.
La velocità usa la differenza centrata degli stati campionati,
quella in avanti al primo campione e all'indietro all'ultimo.
La traccia viene poi interpolata sull'asse osservato. Nei
confronti S10938 il riferimento stratificato restituisce la
velocità istantanea a quei tempi. Questa differenza di operatore
resta nel residuo.

Campionamento delle rampe
-------------------------

Per una rampa da ``z_L`` a ``z_R``, gli estremi geometrici
hanno proprietà sinistra e destra. Per ciascuna delle grandezze
``q = c², ρ, ν`` il valore interpolato a frazione ``α`` è
``q(α) = (1−α)q_L + αq_R``. La velocità è la radice di
``c²(α)``. Nei raccordi il profilo continuo coincide con le
regioni uniformi ai due estremi. Nel caso S10938 le regioni sono
contigue. Il nodo esattamente su un confine interno appartiene
alla regione che inizia lì. La faccia finale può cadere oltre
il limite nominale per arrotondamento e conserva il valore
operativo.

Nel campionamento ordinale, se i nodi assegnati alla rampa sono
``N ≥ 2``, la frazione è ``j/(N−1)`` per il nodo di indice
``j = 0, …, N−1``. Quindi due nodi ricevono i due estremi,
mentre tre ricevono gli estremi e il punto medio. Con un solo
nodo, c e ν assumono i valori adiacenti del gouge e ρ il valore
iniziale della rampa in direzione di propagazione. Con zero
nodi la rampa non modifica i campioni. Nel campionamento
fisico, per qualsiasi numero di nodi si usa
``α = (z_j−z_L)/(z_R−z_L)``, dove ``z_j`` è la coordinata
effettiva del nodo. Prima di valutare si ammettono solo minimi
sconfinamenti dovuti all'arrotondamento presso gli estremi.
Le proprietà uniformi conservano i campioni FD originali.

Per esempio, in una rampa ideale da 0 a 0,05 cm, dal blocco
``c_L = 0,30 cm/µs`` al gouge ``c_R = 0,15 cm/µs``, tre nodi
a 0,01, 0,025 e 0,04 cm ricevono frazioni fisiche 0,2, 0,5 e 0,8.
I valori fisici di c² sono 0,0765, 0,05625 e 0,036 in cm²/µs².
Le frazioni ordinali 0, 0,5 e 1 danno 0,0900, 0,05625 e 0,0225
nelle medesime unità. Densità e damping usano le stesse frazioni
con i rispettivi valori ai raccordi.

I quattro modelli di confronto
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 8 46 46

   * - Modello
     - Risposta
     - Uso
   * - A
     - FD con campionamento ordinale operativo.
     - Misura la risposta alla discretizzazione corrente.
   * - B
     - Stesso FD con campionamento in coordinata fisica.
     - Il confronto A–B isola l'effetto di cambiare i campioni
       delle quattro rampe a parità degli altri ingressi.
   * - C
     - Riferimento indipendente del profilo continuo, rappresentato
       da sottostrati uniformi campionati al punto medio.
     - I confronti FD–C misurano lo scarto complessivo dal modello
       continuo prescritto.
   * - D
     - Diagnostica stratificata dei coefficienti delle facce FD,
       costruita separatamente per A e per B.
     - I confronti FD–D e D–C verificano quanto lo scarto sia
       riprodotto da questa rappresentazione dei coefficienti.

A e B usano lo stesso propagatore. C e D usano la stessa
composizione stratificata con continuità di spostamento e
trazione. Per D ogni intervallo ha larghezza ``Δz`` e
densità ``ρ_f = (ρ_i+ρ_(i+1))/2``. Il suo modulo elastico è
``M_f`` e la sua viscosità dinamica è ``η_f``. Si passano
al solutore ``c_f = √(M_f/ρ_f)`` e ``ν_f = η_f/ρ_f``.
Il modulo complesso è quindi ``M_f + sη_f``. Nella trasformata
con fattore ``exp(−st)``, ``s = σ+iω``, dove ``σ>0``
è lo spostamento di Laplace, ``i`` l'unità immaginaria e
``ω`` la frequenza angolare in rad/µs. L'impedenza è
``Z = √[ρ_f(M_f+sη_f)]``. L'esponente di propagazione sulla
radice principale è ``κ = s√[ρ_f/(M_f+sη_f)]``: in
``exp(−κz)`` la parte reale governa l'attenuazione e quella
immaginaria la fase. Un controllo sul periodo di
ricostruzione tramite trasformata veloce di Fourier (FFT)
stima l'effetto delle repliche temporali.

La somma delle masse per unità di sezione degli strati D
coincide con quella dei volumi nodali, compresi i mezzi volumi
ai bordi. D distribuisce le masse dentro gli strati. La risposta
esatta del sistema discreto richiederebbe anche le masse
concentrate, i suoi operatori temporali e il suo campionamento
del ricevitore. D conserva i coefficienti delle facce e ha
dinamica continua. Il termine viscoso usa ``s`` in D e
``(1−exp(−sΔt))/Δt`` nel FD a parità di modo esponenziale.
C rimane il riferimento del problema continuo prescritto.
FD−D può contenere differenze dovute a più meccanismi.

Ingressi effettivi e natura sintetica
-------------------------------------

``configs/synthetic_validation/v0_s10938.json`` risolve
``configs/experiments/dds.json`` e il record meccanico 10938
associato alla prima traccia S del run-in distribuito. Il
workflow legge acquisizione e meccanica, sincronizza i loro
tempi e aggiorna gli spessori. L'ordine fisico è blocco
esterno, gouge, blocco centrale, gouge, blocco esterno.
I blocchi nominali misurano 1,615, 3,000 e 1,615 cm.
I gouge misurano circa 0,079065 cm ciascuno. Ogni rampa
occupa 0,05 cm sul lato del blocco. I metadati dei blocchi
stabiliscono velocità e densità. Per S i due blocchi esterni
usano 0,320 cm/µs e 7,85 g/cm³ e il blocco centrale
0,307 cm/µs e 4,50 g/cm³. Nei due gouge si prescrivono
``c = 0,135 cm/µs``, ``ρ = 2,5 g/cm³`` e
``ν = 0,0001 cm²/µs``. Il dato misurato fornisce contesto
operativo e asse di acquisizione. La verità di prova è il
modello continuo prescritto e le tracce confrontate sono
sintetiche.

La STF di provenienza sperimentale è un ingresso comune noto.
Il file contenitore HDF5 è ``lab_uw/examples/dds_s/source/stf.h5``
e il dataset è ``/stf/s_70V_100nm/cycle_000000/source_waveform``.
Il lettore seleziona la wavelet ``s_70V_100nm`` al ciclo 0,
conserva segno e ampiezza, usa l'asse in µs e seleziona i
campioni prima di 4 µs. La STF distribuita termina a 2,87 µs
con origine a zero. La preparazione sottrae il tempo del primo
campione prima dell'interpolazione lineare e usa valore zero
fuori dall'asse della STF. Il guadagno fisso 2,6 si applica una
volta, alla STF nel FD e alla risposta lineare nel riferimento.
Il modello a superfici effettive non aggiunge strati di
trasduttore in questo benchmark. La scala della traccia FD
è unitaria e i confronti usano tempi prescritti, senza fit
di ampiezza o riallineamento.

Metriche, finestre e risultati
------------------------------

L'asse osservato ha passo 0,04 µs. Le finestre globale
20,92–24,96 µs e locale 21,20–24,96 µs usano FD e C a durata
originale fino a 24,96 µs. La finestra sintetica principale
20–28 µs usa simulazioni estese a 40 µs e comprende il
pacchetto diretto. L'ultimo campione FD a 24,96 µs nella
traccia originale conserva la derivata unilaterale. Il
campione allo stesso tempo nella traccia estesa è interno.
D è valutato come velocità istantanea anche nelle finestre
brevi.

Con ``X`` e ``Y`` tracce nella medesima finestra, la norma
L2 relativa ``‖X−Y‖₂/‖Y‖₂`` usa la norma euclidea dei campioni.
È il campo ``waveform_relative_l2_norm``. Il suo quadrato
è ``waveform_relative_squared_l2``. A–C, B–C, FD–C e D–C
dividono per ‖C‖, A–B divide per ‖B‖ e FD–D per ‖D‖.
Il rapporto RMS (*root mean square*, valore quadratico medio)
``lhs_to_rhs_rms_ratio`` è ``‖X‖₂/‖Y‖₂`` su campioni
equiparati nel numero. Le diagnostiche spettrali applicano
un taper Tukey del 10% solo agli spettri. Si considerano
i bin della FFT tra 0,1 e 6 MHz, nei quali il modulo di
ciascuno spettro supera il 5% del proprio massimo in banda.
Su tali bin si registrano il rapporto d'ampiezza in
``20 log₁₀(|X̂|/|Ŷ|)`` dB e la fase avvolta di
``X̂ conj(Ŷ)``, dove i cappelli indicano i coefficienti
di Fourier e ``conj`` il complesso coniugato. Il ritardo
diagnostico è l'opposto della pendenza della fase svolta
rispetto a ω sul segmento più lungo di bin validi contigui.

L'obiettivo d'inversione ``J_gamma`` è un'altra quantità. Per
dato e predizione con la finestra e il taper dell'obiettivo,
somma l'errore L2 quadratico relativo rispetto al dato e
``γ`` volte la distanza di Hellinger quadratica fra le
distribuzioni spettrali di potenza normalizzate. ``γ`` è un
peso non negativo e con ``γ = 0`` resta il primo termine.
Nel benchmark le metriche sono confronti fra tracce
sintetiche con ampiezza prescritta.

Ponendo ``r = FD−C``, ``p = FD−D`` e ``q = D−C``, vale
``r = p + q``. Dividendo l'identità quadratica per ``‖C‖²``
si ottiene::

   ‖r‖²/‖C‖² = ‖p‖²/‖C‖² + ‖q‖²/‖C‖² + 2⟨p,q⟩/‖C‖²

Le parentesi angolari denotano il prodotto scalare dei
campioni. Il termine incrociato registra rinforzo o
compensazione. Sottrarre norme elimina questa informazione
e non fornisce quote causali dell'errore.

La griglia operativa è di 4 punti per lunghezza d'onda (PPW),
con 1.918 nodi, passo spaziale 33,3236 µm e passo temporale
3,07692 ns. Il passo temporale comune per 4, 8 e 16 PPW è
0,44444 ns. Nella finestra 20–28 µs si ottiene quanto segue.
Tutte le norme nella tabella dividono per ‖C‖, compresa FD−D.

.. list-table::
   :header-rows: 1

   * - Griglia
     - A−C
     - B−C
     - A−D
     - B−D
   * - 4 PPW, passo operativo
     - 79,96%
     - 67,01%
     - 63,14%
     - 69,37%
   * - 4 PPW, passo comune
     - 85,16%
     - 74,14%
     - 69,71%
     - 76,44%
   * - 8 PPW, passo comune
     - 20,60%
     - 21,97%
     - 22,16%
     - 22,51%
   * - 16 PPW, passo comune
     - 4,15%
     - 4,60%
     - 4,70%
     - 4,69%

Il campionamento fisico migliora FD−C a 4 PPW. A 8 e 16 PPW
l'ordinale si avvicina maggiormente a C. La diagnostica D
riduce lo scarto di A a 4 PPW, con un residuo ancora ampio.
A 8 e 16 PPW il termine incrociato è negativo per entrambe
le varianti. La sensibilità numerica di D al passo di
ricostruzione 2→1 ns è circa 9,6×10⁻⁵ in norma relativa.
Il raddoppio del periodo FFT produce variazioni inferiori
a 1,6×10⁻¹¹. Le sensibilità a passo, periodo e, per C, alla
suddivisione delle rampe sono indicatori empirici. Un limite
superiore garantito richiederebbe una stima distinta.

L'identità dei forward con quelli archiviati e i controlli
analitici documentano la verifica software. Gli scarti
riportati quantificano l'accuratezza numerica nel problema
prescritto. Una validazione fisica richiede il confronto
dedicato con l'esperimento. Risoluzione e identificabilità
richiedono prove dedicate sulle variazioni dei parametri
e sulle alternative di modello. V0 resta scientificamente
aperto.
