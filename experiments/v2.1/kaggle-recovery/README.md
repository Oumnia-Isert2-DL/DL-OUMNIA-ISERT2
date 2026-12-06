# V2.1 notebook recovery
Source: original uploaded 5g-segmentation-v21-resume.ipynb, training cell (fourth code cell), saved final outputs.
- original notebook is unchanged.
- training_monitor.png is the original embedded final plot, not a recreated curve.
- recovered_epochs_36_40.csv transcribes the displayed table, with its six-decimal rounding. It is not the original history.csv.
- final_summary.txt preserves the final printed summary and success message.
- Exact epoch 35 metrics are not present in the saved table; the plot includes all 40 epochs, but plot values are not substituted for exact numeric data.
- The export cell reports AssertionError: Experiment directory not found. No checkpoint binaries, full history.csv or epoch_metrics.json are contained in this recovery package.
- The earlier transferred private Kaggle dataset and Google Drive backup contain epoch 34 latest.pt and epoch 23 best.pt, according to the earlier verification outputs. Secure those separately.
- Final Test evaluation is pending. Selection is based on Validation, not Test.
