# Holdout 2022 looks

Only experiments that pass the noise threshold on dev CV (plus the E0001 reference) are evaluated here.
Model trained on all dev cases (2015-2021, minus the 7 day purge before 2022), scored on the 365 cases of 2022.

| time | exp | commit | dev CV | holdout 2022 |
|---|---|---|---|---|
| 2026-10-27 04:45 | E0001 | dd464cb | cv=0.91588 | holdout=0.93338 |
| 2026-10-27 10:05 | E0012 | nogit | cv=0.97668 | holdout=0.98480 |
