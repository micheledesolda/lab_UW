# lab_UW — sviluppo continuo

## Ambito delle modifiche

- Verifica Git; preserva modifiche locali, indice e stash. Un intervento verificabile alla volta; commit solo se autorizzati.
- Usa solo `refactoring_plan.md` e `validation_development_plan.md`, secondo il compito. Aggiorna la scheda pertinente; niente piani, audit o inventari paralleli.
- Il refactoring conserva comportamento e prodotti. Cambi scientifici o dei contratti sono espliciti e verificati separatamente.

## Architettura e contenimento della crescita

- Ogni operazione ha una sola implementazione. Riusa il proprietario esistente. Nuovi moduli richiedono responsabilità distinte, riuso concreto o separazione di dipendenze: la lunghezza, da sola, non basta.
- I kernel numerici non dipendono da CLI, workflow, lettori o grafica. I workflow compongono API; gli ingressi utente gestiscono configurazione. La grafica riceve risultati espliciti.
- Nessuna lettura applicativa, grafica, processo o modifica globale all'import. Il calcolo senza figure non inizializza la grafica.
- Usa funzioni per calcoli senza stato, classi per stato e invarianti coesi. Preferisci composizione; evita gerarchie profonde, classi contenitore e deleghe senza responsabilità propria.
- Define functions at module scope and methods at class scope.
  Do not define functions inside functions or methods. Make their
  dependencies explicit. Do not substitute lambdas or generic state
  containers merely to bypass this rule.
- Gli helper di un solo modulo restano privati. Riusa lettura, preparazione e renderer; non duplicare percorsi per aggiungere opzioni.
- Migra i chiamanti e rimuovi implementazioni sostituite e facciate storiche. Niente copie `updated`, `patched`, `vN` o codice commentato. La sola assenza di chiamanti interni non autorizza il ritiro di funzionalità utente.

## Stile e contratti Python

- PEP 8 e PEP 257; identificatori, docstring e documentazione d'uso in inglese. Un formatter: Ruff, 88 caratteri. Non riformattare file estranei al delta.
- Nomi descrittivi e type hint sulle API pubbliche. Documenta contratto, unità, forme degli array e ipotesi; commenta le scelte, senza ripetere il codice.
- Riduci duplicazioni e ramificazioni, non la leggibilità: niente istruzioni compresse, abbreviazioni criptiche o wrapper per aggirare metriche.
- Valida al confine responsabile, secondo l'operazione. Niente vincoli condivisi più restrittivi del necessario, fallback scientifici silenziosi, `except BaseException` o errori soppressi. Una correzione risolve la causa; non nasconde il difetto con valori predefiniti.

## Soglie e applicazione progressiva

Le seguenti sono soglie di progetto per le nuove unità di produzione:

| Misura | Soglia |
|---|---:|
| Funzione o metodo | 80 righe fisiche, firma e docstring incluse |
| Modulo | 400 righe fisiche |
| Complessità ciclomatica per funzione | 10, regola Ruff C901 |
| Annidamento di controllo | 3 livelli all'interno della funzione |

- Le deroghe identificano simbolo, motivo e verifica nella scheda esistente. Niente suddivisioni artificiali, esclusioni globali o soppressioni immotivate.
- Le eccedenze esistenti non peggiorano senza motivazione puntuale; le nuove funzioni rispettano le soglie. Niente riscritture estranee al compito.
- Oltre 15 metodi pubblici o 25 totali riesamina la classe. Nessun tetto rigido di 100 righe: non creare classi di sola delega.
- Centralizza configurazione in `pyproject.toml`; usa gli stessi controlli locali e in CI. Misura le eccedenze pregresse per file/simbolo e blocca nuovi peggioramenti; non azzerare la base. Non dichiarare automatici controlli ancora assenti.

## Invarianti scientifiche e verifiche

- Preserva forward, aggiunto, L-BFGS, salvaguardie, risultati e ripartenze. `gamma=0`: L2 quadratica relativa; gradiente di `0.5*J_gamma`.
- STF e finestre globale/locale restano indipendenti. Niente normalizzazioni, guadagni, ritardi, segni o unità cambiati implicitamente. L'ispezione usa il dato effettivamente invertito.
- Conserva `run_local_source_receiver_inversion` e `run_local_stf_inversion` nei rispettivi contratti. Tx e Rx non sono assunti separabili; entrambi esercitano reazione meccanica.
- `visual_ispection_standard.py` mantiene un solo blocco `USER CONFIGURATION`; il DDS usa la stessa API di ispezione.
- Usa Poetry: controlli di qualità disponibili, test pertinenti e `git diff --check`. Verifica equivalenza nel refactoring e coerenza numerica se cambia la derivata. Equivalenza software e validazione fisica restano distinte.
- Riepilogo breve: cambi, rimozioni, saldo delle righe applicative con motivo della crescita, verifiche ed evidenze riusate, limiti. Nessun test speculare all'implementazione o campagna sui percorsi invariati. Il censimento dei 35 moduli resta nello storico.
