# Worst-case robustness of the distilled rain-map student (chapter 11)

This folder asks what an attacker who controls the **link data** can do to chapter 11's student: the U-Net in
`raintwin/distill.py` that turns link and station maps (Gothenburg, OpenMRG, 2 km, 5 min) into the rain map of a
teacher, here the RCP product (`cache/ch11_RCP_s{0,1,2}.pt`, the 3 seeds averaged). Goal throughout: **miss heavy
rain**, i.e. cells the clean student puts at >= 5 mm/h read below 5 mm/h. Three attacks: test-time **evasion**,
training-time **poisoning**, and **model extraction**, where the attacker copies the student with the project's own
distillation code (`distill.train`). The code imports `raintwin` and reads the FieldSense cube; it changes nothing
outside `worst_case_robustness/`. Chapter 11 contains no attack experiments; this is a separate worst-case analysis of its model.

**All numbers here are a small run** (CPU, ~1.5 h): 100 attacked test steps, defenses trained 10 epochs (the
project trains 25), copies and poisoned students trained 6 epochs, one seed. Full commands are under "How to run".

## Key results

**Clean models** on the gauges of the 10 test events (chapter 11's hourly score, `results/evasion_clean.csv`):

| model | hourly NRMSE | correlation | bias |
|---|---|---|---|
| project (cached, 3 seeds x 25 epochs) | 1.019 | 0.856 | -0.4 % |
| control (re-trained here, 10 epochs, no defense) | 1.097 | 0.831 | -0.6 % |
| noise training (1 mm/h) | 1.173 | 0.822 | +7.8 % |
| worst-case training (1 mm/h, PGD-3) | 1.110 | 0.844 | **-16.2 %** |

**Evasion**: share of heavy cells pushed below 5 mm/h (`results/evasion.csv`; 100 test steps with heavy rain,
~10,000-17,000 heavy cells; eps in mm/h on the link rain of covered cells):

| model | attack | eps 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|
| project | random noise, free | 0.029 | 0.063 | 0.171 | 0.269 |
| project | PGD-20, free | 0.173 | 0.276 | **0.446** | 0.576 |
| project | PGD-20, physical | 0.145 | 0.242 | **0.418** | 0.557 |
| noise training | PGD-20, physical | 0.127 | 0.225 | 0.425 | 0.581 |
| worst-case training | PGD-20, physical | 0.096 | 0.178 | 0.346 | 0.479 |
| worst-case training | transfer from control, physical | 0.082 | 0.160 | 0.334 | 0.471 |

![evasion](results/evasion.png)

- A worst-case 2 mm/h change in the link rain hides 28 % of the heavy cells; random noise of the same size, 6 %.
  At 5 mm/h the attack lowers the rain on heavy cells by 31 % on average (8.3 -> 5.7 mm/h).
- The physical constraints (8 x 8 km blocks, bounded change between 5-min lags, range, 0.1 mm/h grid) cost the
  attacker little (0.446 -> 0.418 at eps 5): the student responds to smooth, large-scale changes of the link map.
- **Defenses barely help, and cost accuracy.** Noise training does not lower the attack at all (0.425 vs 0.368 for
  the like-for-like control, physical eps 5); worst-case training lowers it by only 2 points against the control
  (0.346 vs 0.368; 7 points against the 25-epoch project model), and the clean student then under-reads rain by 16 %. Under-reading is
  exactly the attacker's goal, so here worst-case training gives the attacker part of what they want for free.
- **Gradient masking checks**: success grows with eps for every model; PGD >= FGSM >= random; transfer from the
  control never beats white-box. With eps 50 mm/h (PGD-60), 64 % of heavy cells are missed on the project model,
  more than zeroing every covered link cell (54 %, `results/evasion_ceiling_covered.json`). Zeroing the **whole** link
  map, including the interpolated cells away from the links, hides 95 %: the student leans on the link map everywhere,
  and an attacker who controls links moves the interpolated cells too, so the covered-cell attack understates the risk.

**Model extraction** (`results/extraction.csv`; copies trained with `distill.train`, 6 epochs; 600 test steps for
agreement, 100 heavy steps for transfer):

| answer returned | queries | map correlation (log1p) | wet/dry agreement | transfer, eps 2 | transfer, eps 5 |
|---|---|---|---|---|---|
| wet / dry only | 100 | 0.781 | 0.565 | 0.206 | 0.397 |
| map | 100 | 0.896 | 0.871 | 0.206 | 0.398 |
| map | 400 | 0.927 | 0.881 | 0.200 | 0.393 |
| map | all 2,437 | **0.976** | 0.942 | 0.260 | 0.445 |
| map + seed spread | all 2,437 | 0.981 | 0.944 | 0.257 | 0.440 |
| wet / dry only | all 2,437 | 0.646 | 0.958 | 0.125 | 0.245 |
| *white-box PGD on the victim* | - | - | - | *0.291* | *0.475* |
| *no model: lower every link value by eps* | - | - | - | *0.206* | *0.397* |
| *random noise on the victim* | - | - | - | *0.067* | *0.203* |

(free setting; the physical setting is within 3 points, see the CSV)

- **Copying works**: with the training and validation inputs as queries, `distill.train` produces a copy whose maps
  correlate 0.98 with the victim's. That is the project's own teacher-student pipeline, used without permission.
- **But for this goal the copy is barely needed.** "Lower every link value by eps" hides as much as a copy built from
  100 or 400 queries (0.206 / 0.397). The student's output rises with link rain, so the attack direction is obvious;
  only the full-budget copy adds a few points (0.26 / 0.45), close to white-box (0.29 / 0.48).
- The seed spread adds nothing (the 3 seeds agree closely); wet / dry answers make a poor copy of the amounts.

**Poisoning** (`results/poisoning.csv`; share of the clean student's heavy cells missed on 1,000 test steps; a clean
student trained with another seed misses **9 %**, the noise floor):

| attack | training steps poisoned | no filter | consistency filter | poison removed |
|---|---|---|---|---|
| crude: link rain x 4 | 10 % | **0.460** | 0.306 | 12 % |
| crude | 30 % | 0.457 | 0.496 | 8 % |
| targeted: link rain x 2 on the heaviest steps | 10 % | 0.333 | 0.399 | 5 % |
| targeted | 30 % | 0.283 | 0.298 | 6 % |
| stealthy: x (1 + a) under the filter's threshold | 10 % | 0.290 | 0.366 | 2 % |
| stealthy | 30 % | 0.272 | 0.318 | 2 % |
| backdoor (trigger on dry steps), trigger at test | 31 steps (all dry ones) | 0.096 | 0.079 | **100 %** |

- **Inflating the link rain in the training period teaches the student to discount the links**, and it then
  under-reads heavy rain when the links are honest: 27-46 % of heavy cells missed against a 9 % floor; overall rain
  falls by 10-15 % (`mean_rain_ratio`).
- **The link-station consistency filter mostly fails.** It removes 2-12 % of the poisoned steps; it helps against crude
  poison at 10 % (0.46 -> 0.31) and does nothing or makes it worse in every other case (dropping hard, honest steps).
- **The backdoor failed** and was caught: the training set is wet steps only, so just 31 dry steps could carry the
  trigger, the trigger did not take, and the filter removed all 31 (links reporting rain where the stations report none).

Settings and seeds: `results/*_settings.json` (step samples seed 0 / 1, query order seed 2, attack seed 0, training
seed 0, poison seed 7).

## Two vocabularies

| In this project | ML security term | What changes |
|---|---|---|
| Sensor noise, missing links, wet antennas (the twin's uncertainty, the coverage masks) | Evasion | The perturbation is chosen by an attacker: worst case, not average. Same size, 4-6x the damage at 1-2 mm/h |
| Filtering links or steps that disagree with their neighbours (stations, radar) | Data sanitization against poisoning | The attacker may stay inside the agreement band (stealthy) or poison steps where all sensors are noisy |
| Distilling the twin into a student (chapter 11), moving it to New York (chapter 12) | Model extraction / distillation | Same mechanism (`distill.train` is reused as is), but query-only access and without permission |

## Threat model

Short version (details: [`threat_model.md`](threat_model.md)):
- **Goal:** heavy rain (>= 5 mm/h) reads lower.
- **Knowledge:** white-box for evasion (worst case); the filter for the stealthy poison; nothing for extraction.
- **Capability:** the link rain entering the link map (evasion, poisoning); queries (extraction). Never the station
  map, the radar, or the teacher's targets.
- **Constraints:** L-inf eps in mm/h. Physical: one value per 8 x 8 km block, change between consecutive lags at most
  eps / 2, link rain >= 0 and <= the training maximum, 0.1 mm/h grid.

## How to run

```bash
cd ~/PycharmProjects/pinn_digital_twins
~/miniforge3/bin/python3 -m worst_case_robustness.run_all            # quick check (~20 min)
~/miniforge3/bin/python3 -m worst_case_robustness.run_all --small    # the reported run (~1.5 h on 8 cores)
~/miniforge3/bin/python3 -m worst_case_robustness.evasion full       # later: 25-epoch defenses, 400 steps, PGD-50 x 3 (hours)
```
Needs the FieldSense cube `data/outputs/_multisensor_nowcasting/openmrg` (read only) and chapter 11's
`cache/teacher_openmrg.npz` and `cache/ch11_RCP_s*.pt`. Weights trained here go to `worst_case_robustness/cache/` (gitignored).

## Limitations

- **Small run**: one seed, 10-epoch defenses and 6-epoch copies / poisoned students (the project uses 25), 100 attacked
  steps. The poisoned students are compared with a clean student of the same 6-epoch recipe, not with the project's.
- The attack perturbs the interpolated link map, not individual links; FieldSense's line IDW is not rebuilt here.
  The covered-cell restriction makes the evasion numbers conservative (zeroing the whole map hides 95 %).
- In poisoning the teacher's RCP target stays clean, although RCP uses the link residuals.
- The backdoor had only 31 dry training steps; it says nothing about a backdoor in a training set with dry periods.
- Only the RCP students were attacked; the radar and twin students and the New York transfer (chapter 12) were not.
- `torch.load` of the cached chapter 11 weights uses pickle (`weights_only=False`): fine for your own cache, a risk for
  weights from elsewhere.

## References

Every paper was checked on arXiv (title and identifier) on 2026-12-22.
- NIST AI 100-2 E2023 (taxonomy and terminology of attacks and mitigations),
  doi:10.6028/NIST.AI.100-2e2023 (E2025 edition: doi:10.6028/NIST.AI.100-2e2025). MITRE ATLAS, https://atlas.mitre.org/
- Goodfellow, Shlens, Szegedy, arXiv:1412.6572 (FGSM). Madry et al., arXiv:1706.06083 (PGD, worst-case training).
- Athalye, Carlini, Wagner, arXiv:1802.00420 (gradient masking).
- Tramèr et al., *Stealing Machine Learning Models via Prediction APIs*, arXiv:1609.02943. Papernot et al.,
  arXiv:1602.02697 (surrogate and transfer). Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*,
  arXiv:1503.02531.
- Steinhardt, Koh, Liang, arXiv:1706.03691; Koh, Steinhardt, Liang, *Stronger Data Poisoning Attacks Break Data
  Sanitization Defenses*, arXiv:1811.00741. Gu et al., *BadNets*, arXiv:1708.06733; Turner et al.,
  *Label-Consistent Backdoor Attacks*, arXiv:1912.02771.
