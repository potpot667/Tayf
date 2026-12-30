Measurements behind `notebooks/08_dataset_audit_and_design.ipynb`. Nothing here writes a training set or touches production files.
Run from the project folder with `PYTHONPATH=.`; results go to `data/ml/dataset_design/`.

- `1`, `2`: Python of the `tayf-torchsig` environment (reads HDF5). `2` needs the two pilot files made by `research/generators/gnuradio_gen.py` and `torchsig_gen.py`:
  `--config research/configs/<tool>_pilot.yaml --classes WBFM,NBFM,OOK,GFSK,AM-DSB[,GFSK@BLE] --out data/ml/dataset_design/<gr|ts>.h5 --set dataset.per_class=160 --set snr.range_db=[6.0,40.0] --set sampling.oversampling=4.0 --set dataset.store_reference=false --workers 4 --keep-going`
- `3` to `8`: Python of the `tayf` environment, in this order (`3` about 2 minutes, the others under a minute each).
