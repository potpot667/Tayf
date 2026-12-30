Experiment 12 (`notebooks/12_dataset_and_classification_experiments.md`). Results in `data/ml/exp12/`, nothing in production files.

Outside signals, whole (65 536 samples), seed 20261228. `<tool>` = `gnuradio` (Python of `radioconda`) or `torchsig` (environment `tayf-torchsig`):

    python research/generators/<tool>_gen.py --config research/configs/<tool>_pilot.yaml --out data/ml/exp12/outside/<gr|ts>_long.h5
      --classes BPSK,QPSK,16QAM,NBFM,AM-DSB,OOK,GFSK,GMSK,2FSK,OFDM,WBFM,8PSK,AM-SSB[,CSS,GMSK@GSM,GFSK@BLE]
      --set dataset.per_class=60 --set dataset.num_samples=65536 --set dataset.seed=20261228 --set snr.range_db=[6.0,40.0]
      --set sampling.oversampling=5.0 --set dataset.store_reference=false --workers 5 --keep-going

Then `1_long_to_npy.py`, and the modules `tayf.ml.bandwidth_eval`, `dataset_v2`, `compare_v2`, `chirp_eval` (each one's first lines say how).

`run_all.sh` does the rest (V2a to V2c, tables, chirp check, plots) and can be started again after an interruption. `6_width_accuracy.py` and `7_distance_check_unit.py` (diagnosis of the distance check) run afterwards.
V2a's WBFM rows hold the metadata value in the unused feature column `airtime` (not one of the 22 features).
