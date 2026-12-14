# lab_UW — istruzioni operative

- Verifica branch, HEAD, indice e modifiche locali. Preserva lavoro preesistente
  e stash. Lavora su un intervento circoscritto. Crea commit solo se autorizzati.
- Leggi lo stato operativo e la scheda pertinente in
  [development_plan.md](development_plan.md), unico piano attivo. Amplia la
  lettura solo per verificare una dipendenza, un contratto o un dato. Aggiorna
  la scheda con esito, verifiche e limiti. Evita piani e inventari paralleli.
- Gli script stabili nella radice leggono configurazioni esterne e invocano
  la libreria. Kernel indipendenti da CLI, I/O e grafica. I workflow compongono
  API e la grafica usa dati espliciti. Gli import evitano letture applicative,
  inizializzazione grafica, processi e modifiche globali. Conserva il blocco
  utente dell'ispezione esistente fino alla migrazione verificata.
- Una sola implementazione per operazione. Usa proprietari riconoscibili,
  dipendenze esplicite e helper privati. Definisci le funzioni a livello di
  modulo e i metodi nella classe. Evita definizioni annidate, lambda e
  contenitori generici introdotti come espedienti. Estrai moduli solo per
  responsabilità, riuso concreto o confini di dipendenza. Dopo aver migrato i
  chiamanti, rimuovi il codice sostituito e le facciate storiche. Prima di
  ritirare una funzionalità verifica gli usi, anche se mancano chiamanti interni.

## Qualità verificabile

| Nuove unità di produzione | Massimo |
|---|---:|
| Righe fisiche per funzione o metodo, inclusi decoratori, firma e docstring | 80 |
| Righe fisiche per modulo | 400 |
| Complessità ciclomatica per funzione (Ruff C901) | 10 |
| Livelli di annidamento di controllo | 3 |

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

## Contratti scientifici e documentazione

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
