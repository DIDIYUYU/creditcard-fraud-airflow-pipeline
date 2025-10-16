import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import logging


def preprocess_creditcard_data(train_df, test_df):
    """Предобработка данных Credit Card Fraud"""

    logging.info("Начало предобработки данных Credit Card Fraud...")

    # Создаем копии чтобы избежать warnings
    train_processed = train_df.copy()
    test_processed = test_df.copy()

    # Логируем исходные размеры
    logging.info(f"Исходные данные - Train: {train_processed.shape}, Test: {test_processed.shape}")

    # Проверка на пропущенные значения
    missing_train = train_processed.isnull().sum().sum()
    missing_test = test_processed.isnull().sum().sum()
    logging.info(f"Пропущенные значения - Train: {missing_train}, Test: {missing_test}")

    # Заполнение пропущенных значений (если есть)
    if missing_train > 0:
        train_processed.fillna(train_processed.median(numeric_only=True), inplace=True)
    if missing_test > 0:
        test_processed.fillna(test_processed.median(numeric_only=True), inplace=True)

    # Масштабирование признаков (кроме Time, Amount и Class)
    features_to_scale = [col for col in train_processed.columns
                         if col not in ['Time', 'Amount', 'Class']]

    scaler = StandardScaler()

    # Масштабируем тренировочные данные
    train_processed[features_to_scale] = scaler.fit_transform(train_processed[features_to_scale])

    # Масштабируем тестовые данные используя параметры от тренировочных
    test_processed[features_to_scale] = scaler.transform(test_processed[features_to_scale])

    # Дополнительная обработка для Time и Amount если нужно
    # Time - можно преобразовать в часы дня
    train_processed['Time_Hour'] = (train_processed['Time'] // 3600) % 24
    test_processed['Time_Hour'] = (test_processed['Time'] // 3600) % 24

    # Amount - логарифмическое преобразование для уменьшения skewness
    train_processed['Amount_Log'] = np.log1p(train_processed['Amount'])
    test_processed['Amount_Log'] = np.log1p(test_processed['Amount'])

    logging.info(f"После обработки - Train: {train_processed.shape}, Test: {test_processed.shape}")
    logging.info(f"Колонки после обработки: {list(train_processed.columns)}")

    return train_processed, test_processed, {
        'scaler': scaler,
        'scaled_features': features_to_scale,
        'missing_values_handled': missing_train + missing_test
    }