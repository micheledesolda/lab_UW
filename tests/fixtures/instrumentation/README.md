# Provenienza delle fixture PZT

Consegna `S_identificazione_colla.zip`, schema layout 1, sorgenti storici v45.
SHA-256 dello ZIP ricevuto
`fee532ac7a828627fb336a395ae8f9e9155a677b8ab75702a0db0d75a2e2b447`.
Il manifest registra separatamente lo SHA-256 dello ZIP storico antecedente.

`steel_mobility.npz` conserva solo `dt_ns`, `nfft`, `laplace_sigma`,
`frequency_hz`, `mobility_even` e `mobility_odd` di
`studies/inputs/green_standard.npz`. I 5243 bin originali servono alla
ricostruzione con lo stesso riempimento FFT. SHA-256 della sorgente
`6dcda69607c2abcf7eef602c32c11ea535fc40764221f547eb905a466780ce4c`.

In `waveforms.npz`, i tempi trapezoidali provengono da `clock_us`
moltiplicato per 10⁻⁶. Le quattro righe per profilo sono le tensioni
simulate archiviate per 10, 100, 250 e 500 ns, prima della scala
di osservazione. Il controllo nominale conserva le righe 10, 100
e 250 ns solo negli intervalli inclusivi 15–22, 47–54 e 79–86 µs
sull'asse originale, convertito in secondi dopo la selezione.
I percorsi seguenti sono relativi a `studies/fit_spettro_100ns`.

| Fixture | File e campo originali | SHA-256 del file originale |
|---|---|---|
| `trapezoid_time_s` | `altezze_spettrali/results.npz`, `clock_us` | `656b869d39c2be26ad169fd099df2696b6935363dea71847b362d6faabc54332` |
| `reference_Q80` | `fondo_e_trapezio/refinement.npz`, `coupled_Q80_peak2_voltage_V` | `fd40b9789def68069b9b12bac4a9c77a1398776a61fa15d8515898825af3cf83` |
| `lateral_mechanical` | `modi_laterali/results.npz`, `lateral6_a0.03_voltage_V` | `f2e9b412eb2359ba75e55b7ea1e3357630a93ae7bc701295d24dcdb122cd175f` |
| `lateral_electrical` | `modi_laterali/electrical_overlap.npz`, `visible6_a0.03_voltage_V` | `30531301999255b62a8f65581fab31697a3aac8330fdced492d81f41b6be500e` |
| `nominal_time_s`, `nominal_50` | `velocita_acciaio_echi/results.npz`, `standard_time_us`, `standard_voltage_rx_V` | `c54a2f2926b7a621449dd1cd1602b80f28b677c1d00b86e621afe668e79f29ba` |
