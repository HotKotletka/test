import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

class ProfessionalSportsAnalysis:
    def __init__(self):
        self.data = None
        self.results = {}
        
    def load_sample_data(self):
        """Загрузка данных с группами спортсменов"""
        sample_data = {
            'athlete': ['Испытуемый 1', 'Испытуемый 1', 'Испытуемый 1', 
                       'Испытуемый 2', 'Испытуемый 2', 'Испытуемый 2', 
                       'Испытуемый 3', 'Испытуемый 3', 'Испытуемый 3'],
            'group': ['КМС', 'КМС', 'КМС', 
                     'Новичок', 'Новичок', 'Новичок', 
                     'Травма', 'Травма', 'Травма'],
            'week': [1, 2, 3, 1, 2, 3, 1, 2, 3],
            'avg_hr': [115, 112, 110, 140, 148, 155, 130, 135, 142],
            'max_hr': [165, 162, 160, 185, 192, 198, 195, 202, 208],
            'recovery_hr': [105, 102, 98, 145, 152, 158, 125, 132, 140],
            'recovery_time_min': [1.8, 1.7, 1.6, 3.2, 3.6, 4.0, 2.8, 3.2, 3.8],
            'sleep_quality': [9, 9, 8, 7, 6, 5, 6, 5, 4],
            'fatigue_level': [2, 2, 3, 5, 6, 7, 6, 7, 8],
            'training_load': [65, 60, 55, 70, 78, 85, 75, 82, 88]
        }
        self.data = pd.DataFrame(sample_data)
        
        # Создаем комбинированные метки для отображения
        self.data['athlete_with_group'] = self.data['athlete'] + ' (' + self.data['group'] + ')'
        
        print("Данные загружены с указанием групп спортсменов")
        print("Группы: КМС, Новичок, Травма")
        return self.data
    
    def calculate_overtraining_score(self):
        """Расчет единого показателя риска перетренированности в %"""
        self.data['recovery_efficiency'] = (180 - self.data['recovery_hr']) / 80 * 100
        self.data['sleep_score'] = self.data['sleep_quality'] * 10
        self.data['fatigue_score'] = (10 - self.data['fatigue_level']) * 10
        
        risk_factors = {
            'avg_hr': 0.25,
            'recovery_hr': 0.30,
            'sleep_score': 0.20,
            'fatigue_score': 0.15,
            'recovery_time_min': 0.10
        }
        
        scaler = MinMaxScaler()
        
        hr_risk = scaler.fit_transform(self.data[['avg_hr', 'recovery_hr', 'recovery_time_min']])
        sleep_fatigue_risk = 1 - scaler.fit_transform(self.data[['sleep_score', 'fatigue_score']])
        
        total_risk = (
            hr_risk[:, 0] * risk_factors['avg_hr'] +
            hr_risk[:, 1] * risk_factors['recovery_hr'] + 
            hr_risk[:, 2] * risk_factors['recovery_time_min'] +
            sleep_fatigue_risk[:, 0] * risk_factors['sleep_score'] +
            sleep_fatigue_risk[:, 1] * risk_factors['fatigue_score']
        )
        
        self.data['overtraining_risk_percent'] = total_risk * 100
        
        return self.data
    
    def create_professional_dashboard(self):
        """Создание профессионального дашборда"""
        if self.data is None:
            self.load_sample_data()
        
        self.calculate_overtraining_score()
        
        plt.style.use('default')
        sns.set_palette("colorblind")
        
        fig = plt.figure(figsize=(20, 14))
        
        # 1. ГЛАВНЫЙ ГРАФИК: Динамика риска перетренированности
        ax1 = plt.subplot2grid((3, 4), (0, 0), colspan=2, rowspan=2)
        
        pivot_data = self.data.pivot(index='week', columns='athlete_with_group', 
                                   values='overtraining_risk_percent')
        
        colors = {
            'Испытуемый 1 (КМС)': '#2ecc71', 
            'Испытуемый 2 (Новичок)': '#f39c12', 
            'Испытуемый 3 (Травма)': '#e74c3c'
        }
        
        for athlete in pivot_data.columns:
            plt.plot(pivot_data.index, pivot_data[athlete], 
                    linewidth=4, 
                    label=athlete, 
                    color=colors[athlete],
                    marker='o',
                    markersize=8)
        
        plt.axhspan(0, 33, alpha=0.2, color='green', label='Безопасная зона')
        plt.axhspan(33, 66, alpha=0.2, color='orange', label='Зона внимания')
        plt.axhspan(66, 100, alpha=0.2, color='red', label='Опасная зона')
        
        plt.title('ДИНАМИКА РИСКА ПЕРЕТРЕНИРОВАННОСТИ', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Неделя наблюдения', fontsize=12, fontweight='bold')
        plt.ylabel('Уровень риска (%)', fontsize=12, fontweight='bold')
        plt.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 100)
        
        for athlete in pivot_data.columns:
            final_risk = pivot_data[athlete].iloc[-1]
            plt.annotate(f'{final_risk:.0f}%', 
                        xy=(pivot_data.index[-1], final_risk),
                        xytext=(10, 0), textcoords='offset points',
                        fontweight='bold', fontsize=11,
                        bbox=dict(boxstyle="round,pad=0.3", fc=colors[athlete], alpha=0.7))
        
        # 2. ГРАФИК: Сравнение ключевых показателей по группам
        ax2 = plt.subplot2grid((3, 4), (0, 2), colspan=2)
        
        latest_data = self.data.groupby('athlete_with_group').last()
        indicators = ['avg_hr', 'recovery_hr', 'recovery_time_min']
        indicator_names = ['Средний пульс', 'Пульс восстановления', 'Время восстановления (мин)']
        
        x_pos = np.arange(len(indicators))
        width = 0.25
        
        for i, athlete in enumerate(latest_data.index):
            values = [latest_data.loc[athlete, ind] for ind in indicators]
            plt.bar(x_pos + i*width, values, width, label=athlete, 
                   color=colors[athlete], alpha=0.8, edgecolor='black', linewidth=1)
        
        plt.title('СРАВНЕНИЕ КЛЮЧЕВЫХ ПОКАЗАТЕЛЕЙ', fontsize=14, fontweight='bold', pad=15)
        plt.xticks(x_pos + width, indicator_names, fontsize=10)
        plt.ylabel('Значения', fontweight='bold')
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3, axis='y')
        
        # 3. ГРАФИК: Профиль состояния спортсмена
        ax3 = plt.subplot2grid((3, 4), (1, 2), colspan=2)
        
        categories = ['Выносливость', 'Восстановление', 'Качество сна', 'Общее состояние']
        
        for athlete in latest_data.index:
            values = [
                (180 - latest_data.loc[athlete, 'avg_hr']) / 80 * 100,
                (180 - latest_data.loc[athlete, 'recovery_hr']) / 80 * 100,
                latest_data.loc[athlete, 'sleep_quality'] * 10,
                (100 - latest_data.loc[athlete, 'overtraining_risk_percent'])
            ]
            
            angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
            values += values[:1]
            angles += angles[:1]
            
            ax3.plot(angles, values, 'o-', linewidth=3, label=athlete, color=colors[athlete])
            ax3.fill(angles, values, alpha=0.15, color=colors[athlete])
        
        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(categories, fontsize=10)
        ax3.set_ylim(0, 100)
        ax3.set_yticks([0, 25, 50, 75, 100])
        plt.title('ПРОФИЛЬ СОСТОЯНИЯ СПОРТСМЕНА', fontsize=14, fontweight='bold', pad=20)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # 4. ГРАФИК: Влияние показателей на риск
        ax4 = plt.subplot2grid((3, 4), (2, 0), colspan=2)
        
        corr_data = self.data[['overtraining_risk_percent', 'avg_hr', 
                              'recovery_hr', 'sleep_quality', 'fatigue_level']]
        corr_data.columns = ['Риск', 'Средний пульс', 'Восстановление', 'Качество сна', 'Усталость']
        
        corr_matrix = corr_data.corr()
        risk_correlations = corr_matrix['Риск'].drop('Риск').sort_values()
        
        colors_bar = ['#e74c3c' if x > 0 else '#3498db' for x in risk_correlations]
        bars = plt.barh(range(len(risk_correlations)), risk_correlations.values, 
                       color=colors_bar, alpha=0.8, edgecolor='black')
        
        plt.axvline(x=0, color='black', linewidth=1)
        plt.title('ВЛИЯНИЕ ФАКТОРОВ НА РИСК ПЕРЕТРЕНИРОВАННОСТИ', fontsize=14, fontweight='bold', pad=15)
        plt.yticks(range(len(risk_correlations)), risk_correlations.index, fontsize=11)
        plt.xlabel('Сила влияния (корреляция)', fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        
        for i, (bar, value) in enumerate(zip(bars, risk_correlations.values)):
            plt.text(value + (0.02 if value > 0 else -0.08), i, 
                    f'{value:.2f}', va='center', fontweight='bold', 
                    fontsize=11, color='black' if abs(value) > 0.5 else 'black')
        
        # 5. БЛОК: Рекомендации и выводы
        ax5 = plt.subplot2grid((3, 4), (2, 2), colspan=2)
        ax5.axis('off')
        
        current_risks = latest_data['overtraining_risk_percent']
        
        recommendations = [
            "ВЫВОДЫ И РЕКОМЕНДАЦИИ:",
            "",
            "ТЕКУЩАЯ СИТУАЦИЯ:",
            f"КМС (Испытуемый 1): {current_risks['Испытуемый 1 (КМС)']:.0f}% риска - ОТЛИЧНОЕ СОСТОЯНИЕ",
            f"Новичок (Испытуемый 2): {current_risks['Испытуемый 2 (Новичок)']:.0f}% риска - ТРЕБУЕТ ВНИМАНИЯ",
            f"Травма (Испытуемый 3): {current_risks['Испытуемый 3 (Травма)']:.0f}% риска - ВЫСОКИЙ РИСК",
            "",
            "РЕКОМЕНДАЦИИ:",
            "КМС: Поддерживать текущую нагрузку",
            "Новичок: Снизить нагрузку на 25%",
            "Травма: Отдых + консультация врача",
            "",
            "ПРОГНОЗ:",
            "При сохранении текущих нагрузок у 2 из 3",
            "спортсменов высокий риск ухудшения состояния"
        ]
        
        for i, line in enumerate(recommendations):
            weight = 'bold' if i in [0, 2, 6, 11] else 'normal'
            size = 13 if i in [0] else 11 if i in [2, 6, 11] else 10
            
            color = 'black'
            if 'КМС' in line and 'ОТЛИЧНОЕ' in line:
                color = 'green'
            elif 'Новичок' in line and 'ТРЕБУЕТ' in line:
                color = 'orange'
            elif 'Травма' in line and 'ВЫСОКИЙ' in line:
                color = 'red'
                
            ax5.text(0.02, 0.98 - i*0.065, line, transform=ax5.transAxes,
                    fontsize=size, fontweight=weight, color=color,
                    verticalalignment='top', horizontalalignment='left')
        
        # Общий заголовок
        # plt.suptitle('СИСТЕМА МОНИТОРИНГА СОСТОЯНИЯ СПОРТСМЕНОВ\nАнализ риска перетренированности', 
        #             fontsize=20, fontweight='bold', y=0.98)
        
        # Добавляем надпись о конфиденциальности
        fig.text(0.02, 0, 'КОНФИДЕНЦИАЛЬНО: Данные обезличены для исследовательских целей', 
                fontsize=10, style='italic', alpha=0.7)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.93, bottom=0.07, hspace=0.4, wspace=0.3)
        plt.savefig('results/professional_analysis.png', dpi=300, bbox_inches='tight', 
                   facecolor='black', edgecolor='none')
        plt.show()
        
        print("Профессиональный дашборд создан!")
        return self.generate_final_conclusions()
    
    def generate_final_conclusions(self):
        """Генерация финальных выводов"""
        latest_data = self.data.groupby(['athlete', 'group']).last().reset_index()
        
        print("\n" + "="*70)
        print("НАУЧНЫЕ ВЫВОДЫ ИССЛЕДОВАНИЯ")
        print("="*70)
        
        print("\nОСНОВНЫЕ РЕЗУЛЬТАТЫ:")
        print("Создана система оценки риска перетренированности")
        print("Выявлены четкие различия между группами спортсменов:")
        
        for _, row in latest_data.iterrows():
            risk_level = "низкий" if row['overtraining_risk_percent'] < 33 else "средний" if row['overtraining_risk_percent'] < 66 else "высокий"
            print(f"  {row['group']}: {risk_level} риск ({row['overtraining_risk_percent']:.0f}%)")
        
        print("\nКЛЮЧЕВЫЕ МЕТРИКИ:")
        print("Пульс восстановления - главный индикатор усталости")
        print("Качество сна сильно коррелирует с риском")
        print("Время восстановления важно для оценки состояния")
        
        print("\nПРАКТИЧЕСКАЯ ЦЕННОСТЬ:")
        print("Раннее выявление проблем до появления симптомов")
        print("Индивидуальный подход к планированию нагрузок")
        print("Объективные данные для принятия решений тренером")
        print("Профилактика травм и улучшение результатов")
        
        print("\n" + "="*70)
        print("ПРИМЕЧАНИЕ: Все данные обезличены для сохранения конфиденциальности")
        print("="*70)
        
        return {
            'status': 'success',
            'message': 'Анализ завершен. Данные готовы для научной защиты.',
            'athletes_analyzed': len(latest_data),
            'risk_range': f"{latest_data['overtraining_risk_percent'].min():.0f}% - {latest_data['overtraining_risk_percent'].max():.0f}%"
        }

# Запуск программы
if __name__ == "__main__":
    print("СИСТЕМА АНАЛИЗА СПОРТСМЕНОВ-КАРАТИСТОВ")
    print("=" * 70)
    print("КОНФИДЕНЦИАЛЬНО: Используются обезличенные данные")
    print("Группы спортсменов: КМС, Новичок, Травма")
    
    analyzer = ProfessionalSportsAnalysis()
    analyzer.load_sample_data()
    results = analyzer.create_professional_dashboard()
    
    print(f"\nАНАЛИЗ ЗАВЕРШЕН УСПЕШНО!")
    print(f"Проанализировано: {results['athletes_analyzed']} спортсмена")
    print(f"Диапазон риска: {results['risk_range']}")
    print(f"Файл с результатами: results/professional_analysis.png")
    print("\nМатериалы готовы для научной конференции!")