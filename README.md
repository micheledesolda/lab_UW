# lab_UW
Manage and analyze ultrasonic wave data for rock mechanics experiments. This repository offers tools for efficient data handling, comprehensive analysis, and visualization. Explore documentation for easy setup and integration into Python workflows. Contributions are welcome!

## Avviare un esperimento DDS

```bash
poetry run python local_optimization_FWI_velocity_1D.py --validate-config
poetry run python local_optimization_FWI_velocity_1D.py --config percorso/dds.json
```

Il [control file DDS](configs/experiments/dds.json) predefinito carica
l’[esempio reale S incluso nel pacchetto](lab_uw/examples/dds_s/README.md).
Il blocco `record_selection` riunisce scelta dei record, figure e
preselezione. La guida dell’esempio spiega come generare le figure, scegliere
l’intervallo e avviare l’inversione. Il
[formato del control file](docs/experiment_control.md) descrive anche
i profili e la sincronizzazione degli esperimenti personali.

## Validazione numerica DDS

Il [metodo S10938](docs/validation/s10938_method.rst) descrive il problema
sintetico, la discretizzazione e i confronti. La
[procedura di riproduzione](docs/validation/s10938_reproduction.rst)
parte dagli ingressi distribuiti e rigenera anche le figure.
