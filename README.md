# Hyperspectral Anomaly Detection

Unsupervised hyperspectral anomaly detection (HAD) on a real airborne flight strip
(Leknes). Five detectors are compared: GRX, TRX, IFD, KPCA-RX and KIFD.

Detectors are scored as anomaly *proposers*. A score map is turned into ranked clusters,
and the metric is where a known target's cluster lands in that ranking.

## Layout


datamanager/   preprocessing, tiling, score-map cache
detectors/     RX.py, TRX.py, IFD.py, KRX.py, KIFD.py
evaluation/    evaluate.py (clusters + ranks), labels.py (target boxes)

The three packages import each other (`from datamanager import tiles`), so `Code/` must be
on the path. Either run from `Code/` with `-m`, or add a `thesis.pth` to the venv:

```
python -c "import site, pathlib; pathlib.Path(site.getsitepackages()[1], 'thesis.pth').write_text(str(pathlib.Path('Code').resolve()))"
```

## Running

From `Code/`:

```
python -u -m detectors.KIFD      # or RX, TRX, IFD, KRX
python -u -m evaluation.evaluate
```

A detector caches its score maps to `Output/scores/tile_014_kifd_refined.npy`;
`evaluation.evaluate` reads them back, ranks the clusters and reports the target cluster
rank per tile. Set `DETECTOR` and `VARIANT` there to pick which maps to score.

Configuration is the global block at the top of each file — tiles, seed, and the detector's
own knobs. `detectors/best_configurations.md` lists the published settings.

Target boxes are read from `Output/labels/regions.csv`.

