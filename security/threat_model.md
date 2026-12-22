# Threat model: the distilled rain-map student (chapter 11)

Scope: `raintwin.distill.Student` trained on the RCP product of Gothenburg (OpenMRG), as cached by chapter 11
(`cache/ch11_RCP_s{0,1,2}.pt`, mean of the 3 seeds). Input: link IDW map, link coverage, station map, station
coverage, at t, t-5 and t-10 min (log1p mm/h). Output: a 2 km rain map. Terms: NIST AI 100-2 (evasion, poisoning,
model extraction) and MITRE ATLAS.

| | Evasion | Poisoning | Extraction |
|---|---|---|---|
| **Goal** | miss heavy rain: cells the clean student puts at >= 5 mm/h read below 5 (a flood or drainage warning is not raised) | the same, through training | a working copy of the student (and then the evasion goal on the original) |
| **Knowledge** | white-box (worst case); transfer case: only a copy | the input pipeline and the filter (stealthy) | none of the model |
| **Capability** | changes the link rain that enters the link map, on covered cells, at the three lags | changes the link data of some training steps (10 or 30 %) | sends input maps, reads output maps: wet / dry only, the map, or the map and the seed spread |
| **Cannot** | change the station map, the radar, the coverage masks | change the teacher's target maps (see the simplification below) | see training data or gradients |
| **Constraints** | L-inf budget eps in mm/h; physical: one value per 8 x 8 km block, change between consecutive 5-min lags <= eps / 2, link rain >= 0 and <= the training maximum, on a 0.1 mm/h grid | | a query budget (100, 400, all 2,437 training and validation steps) |

Simplifications to keep in mind:
- The physical attack perturbs the link **map**, smoothly in space, not the individual links before interpolation.
  A real attacker controls links; the map is FieldSense's line IDW of their rain, which this analysis does not rebuild.
- In poisoning, the target RCP map stays clean. RCP adjusts the radar with the link (and station) residuals, so a
  link compromise would move the target a little too; the attack here is therefore clean-target, not clean-label in the
  strict sense.
- The 0.1 mm/h quantization is an assumption.
