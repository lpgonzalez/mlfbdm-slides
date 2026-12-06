<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Play tennis

The classic weather example: 14 days, the weather on each one, and whether
tennis was played. Small enough to build a decision tree by hand, computing
the entropy of each split (topic 02.3).

| Column | Meaning |
|---|---|
| `sky` | `sunny`, `overcast` or `rainy` |
| `temperature` | Temperature in degrees Fahrenheit |
| `humidity` | Relative humidity in % |
| `windy` | `yes` or `no` |
| `play` | Target: `yes` or `no` |

It comes from J. R. Quinlan, *Induction of decision trees*, Machine
Learning 1 (1986), with the numeric temperature and humidity of the version
in I. H. Witten and E. Frank, *Data Mining* (the `weather.numeric` file of
Weka). The original calls the first column *outlook*; here it is `sky`, as
in the course slides.
