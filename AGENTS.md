# Istruzioni per lab_UW

- Controlla lo stato Git e consulta `refactoring_plan.md` per il refactoring o `validation_development_plan.md` per la validazione numerica. Preserva le modifiche preesistenti e affronta un solo intervento circoscritto alla volta.
- Mantieni Python leggibile, dipendenze esplicite e una sola implementazione per operazione. Evita copie `updated`, `patched` o `vN`.
- Tieni gli helper privati nel modulo che li usa. Estrai un modulo separato quando serve a un riuso effettivo o a un confine di dipendenza concreto.
- Da R021, il perimetro di compatibilità è il repository corrente. I pickle storici possono essere rigenerati. Dopo la migrazione dei chiamanti interni elimina i moduli originari completamente trasferiti, incluse le facciate usate solo per compatibilità storica.
- A ogni consegna elenca i file originari eliminati e indica quanti dei 35 moduli censiti restano nella radice di `lab_uw`.
- Mantieni in `visual_ispection_standard.py` un unico blocco `USER CONFIGURATION` con le opzioni operative e di esportazione. Il workflow DDS passa le proprie opzioni all’API condivisa.
- Conserva le funzionalità disabilitate o senza chiamanti interni, salvo una decisione esplicita sulla loro rimozione.
- Preserva forward, aggiunto, L-BFGS e relative salvaguardie, risultati e checkpoint.
- Mantieni `gamma=0` come L2 quadratico relativo e preserva il gradiente di `0.5*J_gamma`.
- Mantieni indipendenti STF, finestra globale e finestra locale. Evita nuove rinormalizzazioni implicite.
- Preserva l’ispezione del dato effettivamente invertito.
- Conserva `run_local_source_receiver_inversion` e `run_local_stf_inversion` senza assumere la separabilità PZT.
- Usa Poetry e controlli pertinenti. Registra esiti e limiti nel piano dell’intervento. I contratti scientifici e i workflow sono riportati in entrambi i piani.
