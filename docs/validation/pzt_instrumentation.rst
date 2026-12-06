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

Il prossimo collegamento è il benchmark omogeneo sul blocco noto.
Il confronto richiede stessa forza o trazione con area dichiarata,
stessa osservabile e chiusura meccanica con le due impedenze. La
wavelet storica contiene anche propagazione e ricezione. Il suo
riuso come forzante richiederebbe una conversione fisica esplicita.
