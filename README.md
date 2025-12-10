## How to run

```bash
python src/preprocess.py        # generate train/val/test
python src/train_baseline.py    # train Random Forest baseline
python src/train_mlp.py         # train MLP regression model
python src/plot_results.py      # generate plots
python src/predict_save.py      # save test predictions to CSV
python src/predict_single.py    # run a single-sample prediction demo
