# lab_UW
Manage and analyze ultrasonic wave data for rock mechanics experiments. This repository offers tools for efficient data handling, comprehensive analysis, and visualization. Explore documentation for easy setup and integration into Python workflows. Contributions are welcome!

## Avviare un esperimento DDS

```bash
poetry run python local_optimization_FWI_velocity_1D.py --validate-config
poetry run python local_optimization_FWI_velocity_1D.py --config percorso/dds.json
```

Il [control file DDS](configs/experiments/dds.json) è l’esempio completo e
il default. Il [formato e i comandi](docs/experiment_control.md) spiegano
come copiarlo, scegliere il profilo P/S e selezionare i file senza
perdere la corrispondenza con la sincronizzazione meccanica.
