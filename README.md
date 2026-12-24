# H I 21 cm Emission from Superdisks in Radio Galaxies

A small spectral-line pipeline for faint, extended neutral hydrogen near bright radio lobes. This is
the topic of my MS thesis at IISc Bangalore, advised by Nirupam Roy.

Superdisks are the wide emission gaps seen between the lobes of some powerful radio galaxies. They
are thought to be large slabs of gas, so 21 cm emission is one way to look for their neutral part.

> Re-implementation. My original thesis files were lost in a drive failure. This code was written
> afresh and runs on a **mock cube**. It contains no telescope data or thesis results.

## Pipeline

1. Fit and subtract the continuum in every pixel, using line-free channels.
2. Find line emission with a smooth-and-clip mask that drops small noise peaks, then grow it to
   include faint edges.
3. Make moment maps: integrated intensity, velocity and dispersion.
4. Measure line flux, H I mass, column density and W50.

```bash
pip install -e ".[dev]"
python -m hisuperdisk --flux 8 --distance 100
pytest
```

![Mock continuum, column density, velocity field and spectrum](figures/mock_superdisk.png)

The mock has two lobes with a rotating gas slab between them. The tests check that the pipeline
recovers the input flux and rotation, and finds nothing when no line is present.

## Relations used

| Quantity | Formula |
|---|---|
| Column density (emission) | N = 1.823e18 ∫T_b dv |
| Column density (absorption) | N = 1.823e18 (T_s / f_c) ∫τ dv |
| H I mass | M = 2.356e5 D² ∫S dv |

Units are cm⁻², K, km/s, Msun, Mpc and Jy. Emission is assumed to be optically thin.

## Limitations

- The mock has Gaussian noise and a Gaussian beam. It has no sidelobes, interference or bandpass
  errors, which often limit real detections beside bright continuum.
- Measured flux depends on the mask: faint edges can be missed, and included noise adds scatter.
- FITS input is not included yet.

## References

- Gopal-Krishna & Wiita 2000, ApJ 529, 189
- Meyer et al. 2017, PASA 34, 52
