# Third-party code

Parts of this repository are translations to Python of code published by others under the MIT license.
As that license requires, their copyright and permission notices are reproduced below. Each translated
function says in its documentation where it comes from.

| Function in this repository | Original | License |
|---|---|---|
| `multimodal_cycling.ats.comb_filter` | `comb_filter` in `Signal_Processing_Validation/ESG_processing_validation.m`, [bmislab/ReGAIT_ESG](https://github.com/bmislab/ReGAIT_ESG) (Gracia et al., 2026) | MIT (notice 1) |
| `multimodal_cycling.emg_quality.mean_range_z` | `compute_noisy_outliers` in the same file | MIT (notice 1) |
| `multimodal_cycling.ats.tapered_high_pass` | `filters/butter_filt_stabilized.m`, [ime-luebeck/ecg-removal](https://github.com/ime-luebeck/ecg-removal) release 1.1 (Petersen et al., 2020) | MIT (notice 2) |
| `multimodal_cycling.ats.refine_beats` | second stage of `ecg_utils/peak_detection.m`, same toolbox | MIT (notice 2) |
| `multimodal_cycling.ats.build_template` | `template_subtraction/build_template.m`, same toolbox | MIT (notice 2) |
| `multimodal_cycling.ats.adaptive_template_subtraction` | `template_subtraction/adaptive_template_subtraction.m`, same toolbox | MIT (notice 2) |

The first stage of `peak_detection_pan_tompkin.m` of the same toolbox, which derives from the Open Source ECG
Toolbox of R. Sameni under the GNU General Public License, is **not** used or translated here.

The dependencies of `requirements.txt` are installed separately and keep their own licenses (all of them
permissive: BSD, MIT, Apache 2.0 or, for Matplotlib, its own license based on that of the Python Software
Foundation).

## Notice 1: ReGAIT_ESG

```
MIT License

Copyright (c) 2025 Desirée I. Gracia, Eduardo Iáñez, Mario Ortiz, Jose M. Azorin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Notice 2: Cardiac artifact removal toolbox (ecg-removal)

The headers of the translated files carry these copyright lines, each followed by the permission notice
below:

```
Copyright 2021 Institute for Electrical Engineering in Medicine,
University of Luebeck
Eike Petersen
        (butter_filt_stabilized.m)

Copyright 2021 Institute for Electrical Engineering in Medicine,
University of Luebeck
Eike Petersen, Julia Sauer
        (peak_detection.m)

Copyright 2019 Institute for Electrical Engineering in Medicine,
University of Luebeck
Eike Petersen, Julia Sauer
        (build_template.m)

Copyright 2019 Institute for Electrical Engineering in Medicine,
University of Luebeck
Eike Petersen
        (adaptive_template_subtraction.m)

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
