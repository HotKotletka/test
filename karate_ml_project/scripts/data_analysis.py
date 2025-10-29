# Дополнительные функции анализа
import pandas as pd

def calculate_training_load(data):
    """Расчет тренировочной нагрузки"""
    data['training_load'] = data['avg_hr'] * data['duration_min'] / 60
    return data

def detect_anomalies(data):
    """Обнаружение аномальных показателей"""
    avg_hr_mean = data['avg_hr'].mean()
    avg_hr_std = data['avg_hr'].std()
    
    data['hr_anomaly'] = abs(data['avg_hr'] - avg_hr_mean) > 2 * avg_hr_std
    return data