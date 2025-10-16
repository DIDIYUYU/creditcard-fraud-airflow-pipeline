from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta  # ← ИМПОРТИРУЕМ timedelta ОТДЕЛЬНО!
import logging
import pandas as pd
import os

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),  # ← ТЕПЕРЬ timedelta ДОСТУПЕН!
    'email_on_failure': False,
}


def download_data():
    """Задача загрузки данных"""
    logging.info("=== 📥 ЗАГРУЗКА ДАННЫХ CREDIT CARD FRAUD ===")
    logging.info("Имитация загрузки данных с Kaggle...")

    # Создаем тестовые данные для демонстрации
    data = {
        'Time': [1, 2, 3, 4, 5],
        'V1': [1.0, -1.5, 2.1, -0.5, 1.2],
        'V2': [0.5, 1.2, -0.8, 1.1, -0.3],
        'Amount': [100.0, 250.5, 50.0, 300.0, 150.0],
        'Class': [0, 1, 0, 0, 1]  # 0 = нормальная, 1 = мошенническая
    }
    df = pd.DataFrame(data)

    # Сохраняем данные
    os.makedirs('/opt/airflow/data', exist_ok=True)
    df.to_csv('/opt/airflow/data/creditcard_sample.csv', index=False)

    logging.info(f"Создан тестовый датасет с {len(df)} записями")
    logging.info(f"Распределение классов: {df['Class'].value_counts().to_dict()}")
    return "download_success"


def preprocess_data():
    """Задача предобработки данных"""
    logging.info("=== 🔧 ПРЕДОБРАБОТКА ДАННЫХ ===")

    # Загружаем данные
    df = pd.read_csv('/opt/airflow/data/creditcard_sample.csv')

    # Простая предобработка
    df_processed = df.copy()
    df_processed['Amount_Normalized'] = (df_processed['Amount'] - df_processed['Amount'].mean()) / df_processed[
        'Amount'].std()

    # Сохраняем обработанные данные
    df_processed.to_csv('/opt/airflow/data/creditcard_processed.csv', index=False)

    logging.info(f"Данные обработаны. Добавлен новый признак 'Amount_Normalized'")
    logging.info(f"Размер данных: {df_processed.shape}")
    return "preprocess_success"


def log_summary():
    """Задача логирования сводки"""
    logging.info("=== 📊 ФИНАЛЬНАЯ СВОДКА ===")

    df = pd.read_csv('/opt/airflow/data/creditcard_processed.csv')

    summary = {
        'total_records': len(df),
        'fraud_cases': df['Class'].sum(),
        'normal_cases': len(df) - df['Class'].sum(),
        'fraud_percentage': (df['Class'].sum() / len(df)) * 100,
        'features_count': df.shape[1]
    }

    logging.info("СВОДКА ДАННЫХ:")
    for key, value in summary.items():
        logging.info(f"  {key}: {value}")

    logging.info("=== ✅ ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН ===")
    return "summary_success"


with DAG(
        'creditcard_fraud_pipeline',
        default_args=default_args,
        description='Пайплайн для обработки данных мошенничества с кредитными картами',
        schedule_interval=None,
        catchup=False,
        tags=['creditcard', 'fraud', 'data_processing'],
) as dag:
    start = DummyOperator(task_id='start_pipeline')

    download_task = PythonOperator(
        task_id='download_creditcard_data',
        python_callable=download_data,
    )

    preprocess_task = PythonOperator(
        task_id='preprocess_creditcard_data',
        python_callable=preprocess_data,
    )

    summary_task = PythonOperator(
        task_id='log_dataset_summary',
        python_callable=log_summary,
    )

    # Добавляем задачу для проверки файлов
    check_files_task = BashOperator(
        task_id='check_generated_files',
        bash_command='ls -la /opt/airflow/data/ && echo "=== Файлы созданы успешно ==="',
    )

    end = DummyOperator(task_id='end_pipeline')

    start >> download_task >> preprocess_task >> summary_task >> check_files_task >> end