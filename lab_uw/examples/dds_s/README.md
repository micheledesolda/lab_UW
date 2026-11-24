# Esempio DDS S · run-in

L’esempio di `r0072suw03anhdol_6035` contiene la B-scan originale
`waves/002_runin_S.bscan.tsv` con 9.232 onde S. Il file
`mechanical/window.tsv` contiene il segmento meccanico originale
con i due trigger di sincronizzazione. Il workflow DDS abbina
9.179 onde fra 3268,65 e 4186,45 s. La cartella include anche la STF
`s_70V_100nm` e i metadati dei tre blocchi.

Dalla radice del repository, genera le diagnostiche e salva la
preselezione con il comando standard:

```sh
poetry run python local_optimization_FWI_velocity_1D.py
```

I risultati sono in `example_output/dds_s/runin/`. Le figure
dell’ispezione sono in
`images/adaptive_noise/mechanical_selection_inspection/002_runin_S/`. L’archivio
NPZ, il CSV delle decisioni e le figure in `initial_comparisons/` si
trovano sotto
`adaptive_noise/adaptive_noise_preselection/002_runin_S.bscan/`.

Per avviare l’inversione globale e locale con lo stesso comando, imposta
`record_selection.preselection.mode` a `run` in
`configs/experiments/dds.json`. Per ripartire direttamente dall’archivio
generato, imposta `inspection.mode` a `off`, `preselection.mode` a
`from_npz` e `preselection.input_npz` al percorso seguente, relativo al
control file.

```text
../../example_output/dds_s/runin/adaptive_noise/adaptive_noise_preselection/002_runin_S.bscan/S_adaptive_selected.npz
```

Per scegliere un altro intervallo, modifica
`record_selection.mechanical.interval_s` in modalità `fixed`. Per
sceglierlo dalla finestra grafica, usa `choose` con `interval_s` a
`null`. Dopo il salvataggio puoi usare `reuse`.
