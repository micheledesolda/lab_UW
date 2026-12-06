Catena strumentale S con due PZT
================================

``lab_uw.instrumentation`` espone il modello lineare reciproco per il blocco
d'acciaio da 50 mm. La tensione equivalente di Thévenin attraversa il
circuito Tx, il PZT Tx, l'oro e la colla Tx, l'acciaio, la colla e l'oro Rx,
il PZT Rx e il circuito Rx. Entrambi i montaggi reagiscono sull'acciaio.

Equazioni e convenzioni
------------------------

Per lo shear15, con spostamento tangenziale :math:`u`, deformazione
:math:`S=\partial_z u`, trazione :math:`T`, campo :math:`E` e densità di
carica :math:`D`, valgono

.. math::

   T=c_{55}^E S-e_{15}E,\qquad D=e_{15}S+\epsilon_{11}^S E,\qquad
   \rho_p\partial_t^2u=\partial_zT,\qquad \partial_zD=0.

Per ogni strato uniforme di spessore :math:`h`, nel dominio di Laplace,
:math:`q=s\sqrt{\rho/G(s)}`. La matrice di trasferimento sullo stato
:math:`(u,T)` ha diagonale :math:`\cosh(qh)` ed elementi fuori diagonale
:math:`\sinh(qh)/(Gq)` e :math:`Gq\sinh(qh)`. La pila oro e colla
conserva l'inerzia. Ogni circuito usa
:math:`Z_p=50\,\Omega+R_c/(1+sR_cC_c)` e
:math:`Z_e=Z_p/(1+sC_{\mathrm{parallel}}Z_p)`.

La mobilità :math:`Y` in m/s/N collega forze totali tangenziali in N
alle velocità medie sulle due impronte quadrate dell'acciaio in m/s.
Il Green archiviato comprende i contributi P–SV/SH di una lastra
lateralmente illimitata, proiettati sulle impronte da 5 mm. Una misura
laser puntuale richiede il proprio operatore.

Per le configurazioni personalizzate, ``area`` e ``side`` devono essere
finite e positive. L'area fornita deve coincidere con il quadrato del lato
entro una tolleranza relativa di 1e-12 e tolleranza assoluta zero.
Una geometria incoerente genera un ``ValueError``.

.. math::

   \mathcal D=(1+Z_tY_{tt})(1+Z_rY_{rr})-Z_tZ_rY_{tr}Y_{rt},
   \qquad H=\frac{V_\mathrm{Rx}}{V_\mathrm{Th}}
             =a_t\frac{Y_{rt}}{\mathcal D}b_r.

``transfer_components`` espone :math:`a_t` in N/V, :math:`b_r` in
V/(m/s), i due carichi :math:`Z_t,Z_r` in N s/m e la retroazione
:math:`1/\mathcal D`. Il fattore del mezzo caricato dipende da entrambi
i montaggi. ``internal_response_per_volt`` restituisce anche spostamenti,
velocità, forze totali e densità di carica per volt di Thévenin.

Il riferimento di tensione è elettrodo esterno meno elettrodo incollato.
L'asse tangenziale positivo è il verso comune delle tacche nel riferimento
di laboratorio e :math:`e_{15}=-12.2719043` C/m² su entrambi i lati.
Il trapezio nominale è −70 V con durata dichiarata del plateau
e fronti completi di 5,2 e 4,8 ns. Per un plateau da 100 ns il comando
dura 110 ns e ha integrale −70 V × 105 ns. Il modello restituisce
l'uscita elettrica con la polarità del circuito. Il padding di inversione
Laplace viene aggiunto e rimosso nella ricostruzione.

Profili e opzioni
-----------------

I JSON in ``lab_uw/instrumentation/profiles`` provengono senza modifiche
da ``configs/`` della consegna. ``Configuration.from_dict`` carica la
fisica dei due montaggi. ``Pulse(**profile["source"])`` legge il comando
separatamente. ``metadata`` conserva la provenienza e la scala di confronto.

* ``reference_Q80`` è il riferimento esplorativo ``coupled_Q80_peak2``
  di ``fondo_e_trapezio/refinement.json``. Usa PIC255, Qm 80, colla
  elastica con G circa 1,231 GPa e spessori Tx/Rx di 50,00/15,77 µm.
  Le resistenze complessive Tx/Rx sono 64,61/122,32 Ω. I parametri
  della colla e dei circuiti sono efficaci. I valori nominali PIC255
  (densità 7800 kg/m³, d15 550 pm/V, k15 0,66, permittività relativa
  libera 1750, Qm 80, tangente di perdita 0,02) sono attribuiti
  dall'archivio a PI Ceramic, catalogo PI_CAT125E_R3. Il segno è
  assegnato dalla convenzione descritta in ``SIGN_CONVENTION.md``.
* ``nominal_50`` è il controllo storico a quadro e 50 Ω con i valori
  h e G trasferiti dallo studio ``velocita_acciaio_echi/report.json``.
* ``lateral_mechanical`` e ``lateral_electrical`` conservano le ipotesi
  esplorative a sei coordinate ``lateral6_a0.03`` e ``visible6_a0.03``
  dello studio ``modi_laterali``. La seconda include la retroazione
  elettrica reciproca attraverso la carica. Frequenze e pesi sono
  parametri efficaci.

``Mount`` richiede h e G per ciascun lato. ``adhesive_law`` può sostituire
il modulo elastico con un modulo elastico esplicito, Kelvin–Voigt
:math:`G=G_0+s\eta` o Zener
:math:`G=G_0+(G_\infty-G_0)s\tau/(1+s\tau)`.
``ceramic_law`` seleziona la legge operativa
:math:`c_E=c_{E0}(1+s/(Q_m\omega_r))` o ``causal_constant_Q``
con :math:`c_E=c_{E0}(s/\omega_r)^\alpha/\cos(\pi\alpha/2)` e
:math:`\alpha=(2/\pi)\arctan(1/Q_m)`. La perdita dielettrica usa
una legge di Debye. ``backing`` ammette faccia libera, massa rigida,
contatto fisso o contatto elastico/viscoso in serie con massa.
``Pulse`` ammette anche ``rectangle`` e ``legacy_5ns``. I fronti esponenziali
storici con tempi 10–90% sono disponibili in ``pulses.edge_source``.
Le formulazioni indipendenti in SI restano in ``reference_si`` e
``mechanics_si`` per confronti numerici.

Esempio e verifica
------------------

Dalla radice del checkout, eseguire il blocco con ``poetry run python``.
La ricostruzione usa la firma esplicita di ``response_from_cache``,
un passo di 10 ns e gli istanti richiesti sulla griglia FFT.

.. code-block:: python

   import json
   from pathlib import Path

   import numpy as np

   from lab_uw.instrumentation import Configuration, Pulse, response_from_cache

   profiles = Path("lab_uw/instrumentation/profiles")
   profile = json.loads((profiles / "reference_Q80.json").read_text())
   config = Configuration.from_dict(profile)
   pulse = Pulse(**profile["source"])
   clock_s = np.arange(1500, 1871) * 1e-8
   fixture = Path("tests/fixtures/instrumentation/steel_mobility.npz")
   with np.load(fixture) as cache:
       voltage_V = response_from_cache(
           cache, clock_s, config, pulse, apply_analysis_filter=True
       )
   gain = profile["metadata"]["observation_gain_100ns"]
   comparison_V = gain * voltage_V
   print(np.max(np.abs(voltage_V)), np.max(np.abs(comparison_V)))

``apply_analysis_filter=True`` riproduce il filtro storico di confronto
0,1–6 MHz. Passare ``False`` per la ricostruzione senza quel filtro.
Le proprietà ``band_hz``, ``band_order`` e ``filter_sampling_hz`` sono
necessarie solo quando il filtro è attivo. Un ``ValueError`` elenca
le chiavi mancanti. Il passo e gli istanti della ricostruzione
dipendono dalla griglia della cache e dall'asse richiesto.
``voltage_transfer(s, mobility, config)`` restituisce il trasferimento
fisico complesso su ingressi espliciti, con ``s`` in s⁻¹, ``s != 0``,
``Re(s) >= 0`` e ``mobility.shape == (len(s), 2, 2)``. Il guadagno
dell'esempio proviene dal fit sul 100 ns e si applica una volta alla
tensione di confronto, con lo stesso fattore per le altre durate.
Sorgente, filtro e selezione degli istanti restano scelte indipendenti.
La tolleranza dell'area e la richiesta delle tre chiavi solo a filtro
attivo cambiano deliberatamente il contratto delle configurazioni
personalizzate rispetto al nucleo originale dell'archivio. I quattro
profili completi mantengono gli stessi risultati.

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 poetry run pytest -v -s tests/test_instrumentation.py

I test locali usano solo profili e fixture nel checkout. Il file
``tests/fixtures/instrumentation/README.md`` elenca chiavi, selezioni
e provenienza degli array. L'audit archiviato riporta un errore
dell'1,98% sul modulo del picco del 100 ns, 168,87% sulla forma d'onda
e 127,59° RMS di fase avvolta sul supporto del picco. Restano aperti
fondo, fase, rapporti fra durate e previsione degli echi.

Il benchmark omogeneo sul blocco noto richiede la stessa forza
o trazione con area dichiarata,
stessa osservabile e chiusura meccanica con le due impedenze. La
wavelet storica contiene anche propagazione e ricezione. Il suo
riuso come forzante richiederebbe una conversione fisica esplicita.

C2.1 — Rigenerazione del blocco S da 50 mm
------------------------------------------

Ingressi numerici e provenienza
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

La configurazione del caso è
``configs/reference_validation/pzt_block_s.json``. Il JSON risolve
i percorsi rispetto alla propria directory. Il profilo
``reference_Q80.json`` è quello integrato dalla consegna
``S_identificazione_colla.zip``, con digest fissato nella configurazione.
Il Green è quello della lastra elastica spessa 50 mm, illimitata
lateralmente, con densità 7850 kg/m³ e velocità di taglio e longitudinale
rispettivamente 3143 e 5900 m/s. Le due impronte opposte e coassiali sono
quadrate, allineate e di lato 5 mm. Il loro modo di carico è tangenziale
uniforme. La mobilità converte la forza tangenziale totale in N,
con area 25 mm², in velocità media in m/s. Le parità pari e dispari
sono in m/s/N e la matrice usa l'ordine Tx, Rx.

I montaggi PIC255 con oro e colla e i due circuiti sono quelli distinti
del profilo. Le tacche hanno lo stesso verso tangenziale nel riferimento
di laboratorio e la tensione è elettrodo esterno meno elettrodo incollato.
Il coefficiente shear :math:`e_{15}` conserva segno negativo.
L'ingresso è il Thévenin a −70 V con plateau 10, 100, 250 o 500 ns e
fronti completi di 5,2 e 4,8 ns. L'asse della ricostruzione parte
dall'istante di avvio del comando, con padding numerico di 5 µs
compensato in uscita. Il trasferimento include le reazioni di Tx e Rx.

La quadratura standard usa incremento radiale 5 m⁻¹, limite
60000 m⁻¹ e ordine azimutale 192. Il reticolo FFT usa 65536 campioni
a 5 ns, periodo 327,68 µs, :math:`\sigma=60000\,\mathrm{s}^{-1}`
e i 5243 bin fino al limite di 16 MHz. Il confronto delle tracce
usa l'asse storico 15–18,7 µs a 10 ns. Questi parametri vengono
dalla voce ``standard.numerical`` di
``studies/inputs/provenance.json`` dell'archivio. I digest e
i riferimenti ai file originari sono nel JSON del caso e in
``tests/fixtures/instrumentation/README.md``.
Il comando usa la quadratura SI già presente in
``lab_uw.instrumentation.reference_si.slab_mobility``.

Ingressi sperimentali per il passo successivo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

L'archivio censisce in ``studies/inputs/`` quattro B-scan S
``s_70V_10nm.bscan.tsv``, ``s_70V_100nm.bscan.tsv``,
``s_70V_250nm.bscan.tsv`` e ``s_70V_500nm.bscan.tsv``,
identificati con digest in ``MANIFEST.json``. Il replay storico
documenta per il 100 ns il blocco ``on_bench_STF2``, 100 ripetizioni,
campionamento a 100 MHz e asse a partire da 0,11 µs. L'HDF5 storico
contiene un pacchetto ricevuto. I TSV, le medie, il picking e le
finestre sperimentali restano ingressi di C2.2, separati dal clock
richiesto per il confronto con le fixture numeriche.

Per il confronto sperimentale resta da verificare la coerenza di canale,
trigger e ripetibilità fra le quattro durate. Il profilo usa comando
e fronti nominali. Mancano una misura del comando sotto carico,
una calibrazione indipendente di ADC e fase dell'acquisizione e una
caratterizzazione di impronte effettive, disallineamento, contatti e
cammini laterali del blocco finito. I parametri RC e della colla sono
efficaci e i valori PIC255 sono nominali. La velocità puntuale di un
vibrometro richiede un operatore dedicato.

Comandi e prodotti
~~~~~~~~~~~~~~~~~~

Dalla radice del checkout:

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 poetry run python -m lab_uw.validation.reference pzt-block \
     --config configs/reference_validation/pzt_block_s.json \
     --output /tmp/pzt-block-s

   OPENBLAS_NUM_THREADS=1 poetry run python -m lab_uw.validation.reference pzt-block \
     --config configs/reference_validation/pzt_block_s.json \
     --output /tmp/pzt-block-s-quick --quick

Il comando completo genera tutte le frequenze prima di aprire le
fixture. Con ``--no-compare`` la rigenerazione e la ricostruzione
funzionano in assenza delle fixture. Il comando esegue sempre la
quadratura. La modalità rapida calcola 42 bin, prendendo ogni
128º bin e l'ultimo bin incluso. Mantiene l'asse FFT e pone a zero i
bin omessi. In questa modalità, la tensione è confrontata con una
proiezione della mobilità congelata sugli stessi bin. Il confronto
contro le forme d'onda archiviate complete avviene nella modalità
senza ``--quick``.

``response.npz`` contiene frequenze, bin calcolati, asse di Laplace,
parità, matrice complessa di mobilità, trasferimento accoppiato, clock,
padding e tracce grezze e filtrate. Il filtro analitico bilaterale
0,1–6 MHz è applicato soltanto alle tracce di confronto. Il guadagno
osservativo salvato nel profilo è riportato come metadato e le tensioni
sono salvate senza applicarlo. ``report.json`` include profilo risolto,
convenzioni, configurazione, digest, provenienza effettiva dei moduli e
risultati per ciascuna verifica con relativa soglia. Il comando restituisce
uno stato di errore se il confronto fallisce. Con ``--plot`` salva anche
``pzt_block_s.png``. La modalità numerica non importa grafica.

Il trasferimento di riferimento viene ricalcolato con lo stesso profilo
sulle mobilità approvate. In modalità completa le quattro tracce sono
invece confrontate direttamente con le forme d'onda archiviate.
Le soglie L2 relative sono 2e-12 per mobilità e trasferimento, 3e-11
per le tracce. Il controllo di passività verifica le parti reali delle
due parità sui bin calcolati, con limite inferiore −1e-12 m/s/N.
La reciprocità della matrice è verificata come identità del mapping
di parità. Questi confronti verificano riproducibilità numerica.
Accuratezza scientifica, sensibilità al raffinamento nel dominio
sperimentale e trasferimento al DDS restano aperti.
