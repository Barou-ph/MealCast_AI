from ml.pipeline import train_and_predict

if __name__ == '__main__':
    metrics, predictions, _ = train_and_predict()
    print('Validation metrics:')
    for key, value in metrics.items():
        print(f'  {key}: {value}')
    print(f"\nSaved {len(predictions):,} forecasts to data/outputs/submission.csv")
