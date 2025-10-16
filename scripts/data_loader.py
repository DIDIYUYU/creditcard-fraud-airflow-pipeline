import pandas as pd
import os
from kaggle.api.kaggle_api_extended import KaggleApi
import logging
from sklearn.model_selection import train_test_split


def download_creditcard_data():
    """Загрузка датасета Credit Card Fraud с Kaggle"""
    try:
        # Настройка Kaggle API
        api = KaggleApi()
        api.authenticate()

        # Скачивание датасета
        dataset_name = "mlg-ulb/creditcardfraud"
        download_path = "/opt/airflow/data/raw"
        os.makedirs(download_path, exist_ok=True)

        logging.info(f"Скачивание датасета {dataset_name}...")
        api.dataset_download_files(dataset_name, path=download_path, unzip=True)

        # Загрузка данных
        data_path = f"{download_path}/creditcard.csv"
        df = pd.read_csv(data_path)

        # Разделение на train/test
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df['Class']  # Важно для несбалансированных данных
        )

        logging.info(f"Данные загружены. Original shape: {df.shape}")
        logging.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")
        logging.info(f"Class distribution - Train: {train_df['Class'].value_counts().to_dict()}")
        logging.info(f"Class distribution - Test: {test_df['Class'].value_counts().to_dict()}")

        return train_df, test_df, df.shape[0]

    except Exception as e:
        logging.error(f"Ошибка при загрузке данных: {e}")
        raise


def save_data_locally(train_df, test_df, path="/opt/airflow/data/processed"):
    """Сохранение данных для передачи между задачами"""
    os.makedirs(path, exist_ok=True)
    train_df.to_csv(f"{path}/train.csv", index=False)
    test_df.to_csv(f"{path}/test.csv", index=False)
    logging.info(f"Данные сохранены в {path}")


def load_data_from_local(path="/opt/airflow/data/processed"):
    """Загрузка данных из локального хранилища"""
    train_df = pd.read_csv(f"{path}/train.csv")
    test_df = pd.read_csv(f"{path}/test.csv")
    return train_df, test_df