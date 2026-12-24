# lab_UW — istruzioni operative

- Verifica branch, HEAD, indice e modifiche locali. Preserva lavoro preesistente
  e stash. Lavora su un intervento circoscritto. Crea commit solo se autorizzati.
- Leggi lo stato operativo e la scheda pertinente in
  [development_plan.md](development_plan.md), unico piano attivo. Amplia la
  lettura solo per verificare una dipendenza, un contratto o un dato. Aggiorna
  la scheda con esito, verifiche e limiti. Evita piani e inventari paralleli.
- Ogni script nella radice espone `main(argv=None)`, usa la libreria e
  mantiene una procedura scientifica leggibile. Gli script non si importano
  fra loro e gli import evitano effetti applicativi.
- Default ed esempi di uno script hanno identiche sezioni, chiavi e ordine,
  anche per opzioni disattivate. Segui la sequenza del piano.

## Object-oriented scientific software design

Design from the scientific domain and intended public usage, applying
Domain-Driven Design, Responsibility-Driven Design and Outside-in Development.

1. Identify objects from the physical and experimental entities represented
   by the software. State their responsibilities and relationships.
2. Inspect and extend existing classes before introducing abstractions.
   Keep alternative mathematical representations with the entity unless they
   have independent ownership and lifecycle. Classes must represent an
   entity with its own responsibilities and invariants.
3. Write the intended public API usage first. Scientific abstractions and
   their public interfaces require explicit approval by the software author
   before implementation.
4. Assign operations and derived quantities to the objects that own their
   inputs and invariants. Specify when derived values are valid and how
   changes to their inputs invalidate them.
5. Keep mathematical kernels independent of CLI, I/O and graphics. Object
   methods may delegate numerical work to reusable kernels. Renderers receive
   explicit scientific data.
6. Prefer explicit domain objects and typed attributes over dictionaries used
   to transport intermediate computational state.
7. Distinguish operations that modify an object in place from operations that
   return a new object.
8. Keep resource management, caching, batching, memory mapping and backend
   configuration behind the relevant public APIs.
9. Avoid generic managers, coordinators, dispatchers, workflow containers,
   classes consisting only of static functions, and classes that merely
   group operations, intermediate results or alternative representations.
10. Use inheritance for genuinely substitutable types. Prefer composition
    for collaborating scientific objects.
11. Never introduce nested function definitions. Define functions at module
    scope and methods at class scope. Avoid lambda and generic state
    containers used as workarounds.
12. Keep one implementation per operation. Migrate callers and verify their
    use before removing superseded implementations, compatibility facades
    and unnecessary forwarding layers.
13. Reducing local cyclomatic complexity must not increase fragmentation
    of the scientific procedure. Extract functions only for independently
    understandable responsibilities.
14. Configuration objects may expose derived properties describing the
    computations required by the requested products. Keep these decisions
    centralized and independent of numerical execution.

A scientist familiar with the experiment must be able to read each root
script's main procedure as an ordered sequence of domain operations and
identify its inputs, transformations, physical assumptions and outputs.

Scientific workflows belong to the external user-facing scripts.
Their scientific sequence must be explicitly readable in those
scripts. The library provides reusable domain objects, numerical
methods and specialized operations.

Configuration owns parameters, validation, paths and derived
computational requirements. It must not orchestrate scientific
execution.

Do not introduce workflow, execution, orchestration, pipeline,
coordinator or equivalent generic modules to relocate the
scientific procedure away from the user-facing scripts.

Retire `lab_uw.workflows` and `lab_uw.execution` incrementally. Never add
modules or dependencies there. Remove each replaced implementation and
its allowances as soon as the last caller migrates. Keep data and plot
modules symmetric by entity and share graphic style centrally.

## Qualità verificabile

| Nuove unità Python | Massimo |
|---|---:|
| Righe fisiche per funzione o metodo, inclusi decoratori, firma e docstring | 80 |
| Definizioni annidate | 0 |
| Righe fisiche per modulo ordinario | 400 |
| Modulo con più classi comportamentali | 600 |
| Modulo con una sola classe comportamentale su almeno il 50% delle righe | 1200 |
| Complessità ciclomatica per funzione (Ruff C901) | 10 |
| Livelli di annidamento di controllo | 3 |

- Applica le soglie anche a test, strumenti e funzioni asincrone. Conta
  tutte le righe del modulo e gli intervalli AST dal primo decoratore
  all'ultima istruzione, incluse righe vuote e commenti interni.
- Conta solo classi direttamente nel corpo del modulo con almeno un metodo
  concreto proprio, anche privato o di classe. Escludi nomi che iniziano
  con `__`, accessori, metodi statici, astratti, overload e corpi limitati
  a costanti, `pass` o `raise`. Escludi prudenzialmente tutte le dataclass
  e le gerarchie riconosciute di Protocol, NamedTuple, TypedDict, enum ed
  eccezioni. Un metodo di servizio può rendere comportamentale un semplice
  record ordinario. Verifica in revisione la responsabilità effettiva.
  Sono vietati classi fittizie, riempitivi e frammentazione artificiale.
- Richiedi revisione esplicita oltre 800 righe di classe o 25 membri
  pubblici distinti. Conta i nomi senza prefisso `_` di metodi, proprietà
  e campi assegnati o annotati direttamente nella classe. Conta una volta
  gli accessori, le ridefinizioni e i nomi ereditati da più basi. Separa
  gli ereditati risolvibili nel repository. Attributi di istanza dinamici,
  import indiretti e basi esterne richiedono revisione manuale.
- Vietate classi locali e definizioni annidate. Definisci i metodi nella
  classe proprietaria. Non assegnare funzioni esterne come metodi, neppure
  tramite alias, `staticmethod`, `classmethod` o `setattr`.
- Per modifiche circoscritte confronta ogni misura strutturale con il
  limite storico per percorso, nome qualificato e regola. Nessun aumento
  è compensabile. L'impronta AST serve solo alla diagnostica. Applica le
  soglie ordinarie a funzioni nuove, rinominate, trasferite o dichiarate
  riscritte.
  Autorizza singole migrazioni di import in `tools/allowances.py` per file,
  funzione, percorso precedente, destinazione e simbolo. Mantieni ordine,
  contesto, livello relativo e alias. Controlla sempre le dipendenze reali.
  Usa `--against` con
  la base concordata per controllare anche gli aumenti delle baseline.

- Usa PEP 8 e PEP 257, nomi descrittivi, type hint sulle API pubbliche e
  Ruff a 88 colonne. Valida ingressi e unità al confine responsabile.
  Evita fallback scientifici silenziosi e soppressioni degli errori.
- Usa il controllo Poetry condiviso con la CI, `poetry run python tools/check.py`,
  e `git diff --check`. Confronta le eccedenze pregresse con la baseline per
  simbolo, senza ampliarla per far passare il candidato. Verifica in revisione
  l'assenza di nuove definizioni annidate e di aggiramenti delle soglie.
  Documenta eventuali deroghe puntuali nella scheda con motivo e verifica.
- Conserva test permanenti per funzionalità e regressioni attuali, con nomi
  descrittivi. Rimuovi le prove temporanee fra revisioni dopo aver preservato
  l'eventuale copertura unica necessaria. Registra esiti, limiti e prove
  consultate separatamente. Distingui equivalenza software e validazione fisica.

- Dichiara le funzioni riscritte in `tool.lab-uw.quality.rewritten-functions`
  di `pyproject.toml`, per percorso e nome qualificato. Il gate applica
  le soglie di funzione e richiede zero definizioni annidate anche in
  presenza di esenzioni pregresse.
- Controlla la direzione degli import, inclusi quelli relativi e locali.
  Nei sorgenti riscritti elimina i cicli tra responsabilità. Conserva una
  misura riproducibile dei difetti preesistenti e blocca quelli nuovi.
- Per la revisione consegna la patch integrale rispetto alla base concordata,
  inclusi file nuovi e cancellati. Indica un percorso reale ingresso → calcolo
  → prodotto con file e simboli, e il codice che sostituisce. Misura righe,
  C901 e annidamento sia nel chiamante sia nei destinatari delle estrazioni.
  Distingui dipendenze statiche e chiamate osservate, prove rieseguite e log
  consultati. La revisione valuta struttura ed equivalenza separatamente.
  Sottoponi variazioni di pacchetti, contratti pubblici o convenzioni
  scientifiche rispetto alla scheda prima di implementarle.

## Contratti scientifici e documentazione

- Prima di modificare un algoritmo scientifico, esplicita il problema
  matematico, le ipotesi, le unità, le coordinate e la metrica. Verifica
  che formule, vincoli e criteri di arresto siano coerenti con il codice.
  Confronta con soluzioni analitiche o riferimenti indipendenti, includendo
  casi limite e controlli negativi. Conserva i controesempi come regressioni
  permanenti. Distingui le correzioni matematiche dall'equivalenza con
  l'implementazione precedente.
- Preserva forward, aggiunto, L-BFGS, salvaguardie, risultati e ripartenze.
  `gamma=0` è L2 quadratica relativa. Il gradiente è di `0.5*J_gamma`.
  STF e finestre globale e locale sono indipendenti. Ogni variazione di
  scala, ritardo, segno, unità o normalizzazione è esplicita e verificata.
  L'ispezione DDS usa il dato effettivamente invertito.
- Conserva i contratti di `run_local_source_receiver_inversion` e
  `run_local_stf_inversion`. Tx e Rx reagiscono meccanicamente sul mezzo.
  La separabilità richiede una verifica.
- Documenta in inglese uso, equazioni effettivamente implementate, unità,
  forme degli array, ipotesi e mutazioni rilevanti. Rendi riproducibili le
  verifiche con configurazioni, fonti, tolleranze e limiti dichiarati.

## Scientific validation experiments

- Keep executable procedures in `validation/<topic>/<experiment>/` and
  scientific documentation in `docs/validation/<topic>/`. Pin the scientific
  source revision and document replay in isolation from the active library.
- Store permanent products exclusively in one
  `results/validation/<topic>/<experiment>.tar.gz` per experiment. Include
  numerical evidence, figures, configuration, provenance and internal
  checksums. Exclude executable procedures, nested archives, scratch
  outputs and extracted copies from the reference payload.
- Use deterministic packaging. Sort paths and normalize ownership,
  permissions and tar and gzip timestamps. Document extraction and integrity
  checks. Verify checksums and byte-identical repacking before submission.
  Ordinary tests and CI must never regenerate committed archives.
- Report synthetic recovery, numerical accuracy and experimental validity
  separately. Distinguish reproducible quantities from timing observations.

## Verification sufficiency and resource economy

Use the smallest verification set sufficient to establish the
specific mathematical, numerical or software property under review.

Prefer analytical solutions, invariants, boundary cases and targeted
counterexamples over large randomized campaigns.

Ordinary per-intervention budgets for additional verification:

- 10 analytical cases.
- 10 boundary and failure cases.
- 100 randomized samples with a fixed seed.
- 10 independent numerical reference comparisons.
- 10 additional full forward simulations.
- 4 additional complete synthetic inversions.
- 5 new permanent test cases.
- 5 CPU minutes of additional exploratory computations.

These are ceilings, not targets. Existing test suites and explicitly
approved scientific validation campaigns have separate budgets.

Before exceeding a budget, explain the unresolved question, why
the existing evidence is insufficient, the proposed experiment
and its estimated computational cost. Obtain author approval.

Do not repeat unchanged verification campaigns when reliable
evidence already exists and the relevant implementation is unchanged.

During development, run targeted tests. Reserve the complete
ordinary suite for final integration verification, normally once
per commit candidate.

Permanent tests must protect public contracts, mathematical
invariants, supported user functionality or significant demonstrated
regressions.

Retire development-only migration checks, temporary equivalence
comparisons and redundant tests after verification. Never remove
unique scientific or functional coverage without explicit review.

Report separately:
- Tests executed and evidence reused.
- New permanent tests and their justification.
- Temporary numerical experiments and computational cost.
- Remaining uncertainty.

Keep reports concise. Avoid repeating unchanged repository status,
previously approved results and unrelated historical information.

Ordinary report limits:
- Design proposal: 600 words.
- Implementation: 400 words.
- Correction: 200 words.
- Review without findings: 150 words.
- Commit closure: 100 words.

Approved code excerpts, equations and necessary scientific results
are excluded from these limits.

## Design by contract and verification by counterexample

For every new or substantially rewritten stateful scientific object,
Phase A must identify:

- The scientific meaning and ownership of its state.
- Preconditions and postconditions of state-changing operations.
- Invariants that must survive each operation.
- Permitted mutations and required immutability.
- Behavior after rejection, failure, interruption and restoration,
  where applicable.

Before implementation, derive the smallest deterministic
counterexamples capable of falsifying these contracts.

Prefer one-node algebraic examples, limiting cases and short
sequences of state transitions over full simulations.

For stateful numerical algorithms, explicitly consider:

- Successful update.
- Rejected update.
- Failure during an update.
- Repeated operation.
- Serialization and restoration.
- Preservation of inactive parameters and accepted state.

Select only applicable cases. Do not generate exhaustive
combinations or additional documentation files.

Phase A must describe the proposed checks and expected outcomes.
Phase B must execute the relevant minimal checks before expensive
regression comparisons.

Numerical equivalence with a previous implementation cannot
substitute for independent verification of these contracts.

These checks remain subject to the existing verification economy
rules. Retain permanent tests only for fundamental invariants and
significant demonstrated defects.

## Architecture map

Keep `docs/architecture.html` aligned with `development_plan.md` whenever
responsibilities, scientific contracts or intervention status change.
Use Git for completed revisions and the plan for future work. After a
commit, reconcile its hash at the next documentation update. Never
invent a pending hash. Summarize scope, replacements and residual limits
without maintaining a second plan. Preserve offline use, commit selection,
object highlighting and reverse lookup.

For status-only updates, verify consistency with
development_plan.md by static inspection.
Do not launch browsers or rebuild Sphinx.

Verify interactive behavior only when modifying the
map's rendering, navigation or JavaScript logic.
