Python code for the mathematical models in

> Miao L, Zhao X, Littleton ES, Mosig RA, Lin W, Koike N, Uriu K, Kojima S.
> 
> Rhythmic transcription of *Per2AS*, a circadian antisense lncRNA, is regulated by both transcriptional interference and the promoter activity.

<!-- TODO: add journal / preprint, year and DOI when available -->

The models describe how the sense transcript *Per2* and its antisense transcript *Per2AS* influence each other in the circadian clock.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib:

```bash
pip install numpy scipy matplotlib
```

The results below were obtained with Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3 and Matplotlib 3.10.0.

## Usage

Each script is self-contained and runs on its own:

```bash
git clone https://github.com/sweetbabyz/per2as.git
cd per2as
python Mbi.py
```

A script prints its results, saves the figure as SVG and PNG in `figures/`, and opens it in a window; close the window to end the script. On a machine without a display, use `MPLBACKEND=Agg python Mbi.py`. 

## Scripts

| Script | Model | Output in `figures/` | Manuscript figure |
|---|---|---|---|
| `M0.py` | M<sub>0</sub> | `Fig6E_M0` | Fig. 6E |
| `MS.py` | M<sub>S</sub> | `Fig6E_MS` | Fig. 6E |
| `MAS.py` | M<sub>AS</sub> | `Fig6E_MAS` | Fig. 6E |
| `Mbi.py` | M<sub>bi</sub> | `Fig6E_Mbi` | Fig. 6E |
| `M0_crisprd.py` | M<sub>0</sub>, no CRISPRd effect | `M0_crisprd` | – |
| `MS_crisprd.py` | M<sub>S</sub> with *f*<sub>x</sub> and *f*<sub>AS</sub> | `MS_crisprd` | Fig. 2E |
| `MAS_crisprd.py` | M<sub>AS</sub> with *f*<sub>x</sub> | `MAS_crisprd` | – |
| `Mbi_crisprd.py` | M<sub>bi</sub> with *f*<sub>x</sub> and *f*<sub>AS</sub> | `Mbi_crisprd` | Fig. 2D |
