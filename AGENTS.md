# Istruzioni per lab_UW

- Consulta `refactoring_plan.md` e lo stato Git prima di intervenire. Preserva le modifiche preesistenti e affronta un solo intervento circoscritto alla volta.
- Mantieni Python leggibile, dipendenze esplicite e una sola implementazione per operazione. Evita copie `updated`, `patched` o `vN`.
- Conserva le funzionalità disabilitate o senza chiamanti interni, salvo una decisione esplicita sulla loro rimozione.
- Preserva forward, aggiunto, L-BFGS e relative salvaguardie, risultati e checkpoint.
- Mantieni `gamma=0` come L2 quadratico relativo e preserva il gradiente di `0.5*J_gamma`.
- Mantieni indipendenti STF, finestra globale e finestra locale. Evita nuove rinormalizzazioni implicite.
- Preserva l’ispezione del dato effettivamente invertito.
- Conserva `run_local_source_receiver_inversion` e `run_local_stf_inversion` senza assumere la separabilità PZT.
- Usa Poetry e controlli pertinenti. Registra esiti e limiti nel piano unico e consulta le sezioni 15–16 per il workflow e la validazione scientifica.
