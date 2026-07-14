## File Availability

The original coursework retained the CNN and HOG + MLP model artifacts. The HOG + KNN and HOG + SVM notebooks saved model paths during the original run, but their deployable joblib files were not retained in the repository or coursework Drive folder.

The live browser demo therefore uses:

- the exact original CNN weights;
- the exact original HOG + MLP weights, with the missing scaler reconstructed from original training images;
- compact HOG + KNN and HOG + RBF SVM artifacts rebuilt from the exact notebook recipes and original training images.

See `scripts/export_browser_models.py` and `docs/models/` for the reproducible static export.
