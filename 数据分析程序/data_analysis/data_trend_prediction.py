# -*- coding: utf-8 -*-
"""
房价趋势预测模块
功能：
1. 基于历史数据进行线性回归预测
2. 结合宏观经济因素（GDP、CPI等）
3. 预测未来3-6个月房价走势
4. 输出带置信区间的预测曲线图
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class HousePricePrediction:
    def __init__(self, data_file):
        self.data_file = data_file
        self.df = None
        self.names = [
            "id", "communityName", "areaName", "total", "unitPriceValue",
            "fwhx", "szlc", "jzmj", "hxjg", "tnmj",
            "jzlx", "fwcx", "jzjg", "zxqk", "thbl",
            "pbdt", "cqnx", "gpsj", "jyqs", "scjy",
            "fwyt", "fwnx", "cqss", "dyxx", "fbbj",
        ]
        self.miss_value = ["null", "暂无数据"]
        
        self.macro_data = {
            'year': [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
            'gdp_growth': [7.3, 6.7, 6.9, 6.6, 6.1, 2.2, 8.4, 3.0, 5.2, 5.0, 4.8, 4.5],
            'cpi': [1.4, 2.0, 1.6, 2.1, 2.9, 2.5, 0.9, 2.0, 0.3, 0.5, 1.2, 1.5],
            'interest_rate': [4.35, 4.35, 4.35, 4.35, 4.35, 3.85, 3.85, 3.65, 3.45, 3.45, 3.35, 3.25],
            'population_growth': [0.5, 0.59, 0.53, 0.38, 0.33, 0.14, 0.03, -0.06, -0.20, -0.15, -0.10, -0.08],
        }
        
    def load_data(self):
        self.df = pd.read_csv(
            self.data_file, 
            skiprows=[0], 
            names=self.names, 
            na_values=self.miss_value,
            encoding='utf-8'
        )
        self.df['gpsj'] = pd.to_datetime(self.df['gpsj'], errors='coerce')
        self.df['year'] = self.df['gpsj'].dt.year
        self.df['month'] = self.df['gpsj'].dt.month
        return self.df
    
    def prepare_time_series_data(self):
        if self.df is None:
            self.load_data()
        
        monthly_data = self.df.groupby(['year', 'month']).agg({
            'unitPriceValue': ['mean', 'count', 'std'],
            'total': ['mean', 'count'],
            'jzmj': 'mean'
        }).reset_index()
        
        monthly_data.columns = ['year', 'month', 'avg_price', 'count', 'price_std', 'avg_total', 'total_count', 'avg_area']
        monthly_data['date'] = pd.to_datetime(monthly_data[['year', 'month']].assign(day=1))
        monthly_data = monthly_data.sort_values('date')
        
        monthly_data = self._add_macro_factors(monthly_data)
        
        return monthly_data
    
    def _add_macro_factors(self, monthly_data):
        macro_df = pd.DataFrame(self.macro_data)
        
        monthly_data = monthly_data.merge(
            macro_df[['year', 'gdp_growth', 'cpi', 'interest_rate', 'population_growth']],
            on='year',
            how='left'
        )
        
        monthly_data['gdp_growth'] = monthly_data['gdp_growth'].ffill().bfill()
        monthly_data['cpi'] = monthly_data['cpi'].ffill().bfill()
        monthly_data['interest_rate'] = monthly_data['interest_rate'].ffill().bfill()
        monthly_data['population_growth'] = monthly_data['population_growth'].ffill().bfill()
        
        return monthly_data
    
    def train_prediction_model(self, monthly_data, months_to_predict=6):
        monthly_data = monthly_data.dropna(subset=['avg_price'])
        
        monthly_data['time_index'] = np.arange(len(monthly_data))
        
        X = monthly_data[['time_index', 'gdp_growth', 'cpi', 'interest_rate']].values
        y = monthly_data['avg_price'].values
        
        if len(X) < 5:
            raise ValueError("数据点不足，无法进行预测")
        
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        
        model = LinearRegression()
        model.fit(X_poly, y)
        
        y_pred = model.predict(X_poly)
        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        
        last_time = monthly_data['time_index'].max()
        last_date = monthly_data['date'].max()
        last_gdp = monthly_data['gdp_growth'].iloc[-1]
        last_cpi = monthly_data['cpi'].iloc[-1]
        last_interest = monthly_data['interest_rate'].iloc[-1]
        
        future_dates = []
        future_time_indices = []
        for i in range(1, months_to_predict + 1):
            future_date = last_date + pd.DateOffset(months=i)
            future_dates.append(future_date)
            future_time_indices.append(last_time + i)
        
        future_X = np.array([
            [t, last_gdp * (1 + 0.02), last_cpi * (1 + 0.05), last_interest * 0.98]
            for t in future_time_indices
        ])
        
        future_X_poly = poly.transform(future_X)
        future_pred = model.predict(future_X_poly)
        
        prediction_std = rmse * 1.96
        
        return {
            'model': model,
            'poly': poly,
            'historical_data': monthly_data,
            'historical_pred': y_pred,
            'future_dates': future_dates,
            'future_predictions': future_pred,
            'r2_score': r2,
            'rmse': rmse,
            'prediction_std': prediction_std,
            'confidence_lower': future_pred - prediction_std,
            'confidence_upper': future_pred + prediction_std
        }
    
    def predict_by_area(self, months_to_predict=6):
        if self.df is None:
            self.load_data()
        
        areas = self.df['areaName'].dropna().unique()
        area_predictions = {}
        
        for area in areas:
            try:
                area_data = self.df[self.df['areaName'] == area].copy()
                if len(area_data) < 10:
                    continue
                
                area_data['gpsj'] = pd.to_datetime(area_data['gpsj'], errors='coerce')
                area_data['year'] = area_data['gpsj'].dt.year
                area_data['month'] = area_data['gpsj'].dt.month
                
                monthly = area_data.groupby(['year', 'month']).agg({
                    'unitPriceValue': ['mean', 'count']
                }).reset_index()
                
                monthly.columns = ['year', 'month', 'avg_price', 'count']
                monthly['date'] = pd.to_datetime(monthly[['year', 'month']].assign(day=1))
                monthly = monthly.sort_values('date')
                
                if len(monthly) < 3:
                    continue
                
                monthly['time_index'] = np.arange(len(monthly))
                
                X = monthly['time_index'].values.reshape(-1, 1)
                y = monthly['avg_price'].values
                
                model = LinearRegression()
                model.fit(X, y)
                
                last_time = monthly['time_index'].max()
                future_times = np.array([last_time + i for i in range(1, months_to_predict + 1)]).reshape(-1, 1)
                future_pred = model.predict(future_times)
                
                historical_pred = model.predict(X)
                rmse = np.sqrt(mean_squared_error(y, historical_pred))
                
                area_predictions[area] = {
                    'current_avg': monthly['avg_price'].iloc[-1],
                    'predicted_prices': future_pred,
                    'growth_rate': (future_pred[-1] - monthly['avg_price'].iloc[-1]) / monthly['avg_price'].iloc[-1] * 100,
                    'trend': '上涨' if future_pred[-1] > monthly['avg_price'].iloc[-1] else '下跌',
                    'volatility': rmse / monthly['avg_price'].iloc[-1] * 100,
                    'sample_count': len(area_data)
                }
            except Exception as e:
                continue
        
        return area_predictions
    
    def generate_prediction_chart(self, prediction_result, output_dir='data_ana/picture/'):
        historical_data = prediction_result['historical_data']
        historical_pred = prediction_result['historical_pred']
        future_dates = prediction_result['future_dates']
        future_pred = prediction_result['future_predictions']
        confidence_lower = prediction_result['confidence_lower']
        confidence_upper = prediction_result['confidence_upper']
        
        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(111)
        
        ax.plot(historical_data['date'], historical_data['avg_price'], 
                'bo-', label='历史实际价格', linewidth=2, markersize=6)
        
        ax.plot(historical_data['date'], historical_pred, 
                'g--', label='历史拟合价格', linewidth=1.5)
        
        all_dates = list(historical_data['date']) + future_dates
        last_historical_price = historical_data['avg_price'].iloc[-1]
        all_predicted = list(historical_pred) + [last_historical_price] + list(future_pred)
        all_pred_dates = list(historical_data['date']) + [historical_data['date'].iloc[-1]] + future_dates
        
        ax.plot(all_pred_dates, all_predicted, 
                'r-', label='预测价格趋势', linewidth=2)
        
        ax.fill_between(
            future_dates,
            confidence_lower,
            confidence_upper,
            color='pink',
            alpha=0.3,
            label='95%置信区间'
        )
        
        ax.set_xlabel('时间', fontsize=14)
        ax.set_ylabel('平均单价 (元/平米)', fontsize=14)
        ax.set_title('南京二手房房价趋势预测（未来6个月）', fontsize=18, fontweight='bold')
        ax.legend(loc='best', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        chart_path = output_dir + '房价趋势预测图.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return chart_path
    
    def generate_area_prediction_chart(self, area_predictions, output_dir='data_ana/picture/'):
        if not area_predictions:
            return None
        
        areas = list(area_predictions.keys())
        growth_rates = [area_predictions[area]['growth_rate'] for area in areas]
        current_prices = [area_predictions[area]['current_avg'] for area in areas]
        volatilities = [area_predictions[area]['volatility'] for area in areas]
        
        sorted_indices = np.argsort(growth_rates)[::-1]
        sorted_areas = [areas[i] for i in sorted_indices]
        sorted_growth = [growth_rates[i] for i in sorted_indices]
        sorted_prices = [current_prices[i] for i in sorted_indices]
        sorted_volatility = [volatilities[i] for i in sorted_indices]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        colors = ['green' if x > 0 else 'red' for x in sorted_growth]
        bars = ax1.barh(sorted_areas, sorted_growth, color=colors, alpha=0.7)
        ax1.set_xlabel('预测增长率 (%)', fontsize=12)
        ax1.set_title('各区域房价预测增长率（未来6个月）', fontsize=16, fontweight='bold')
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3, axis='x')
        
        for i, (bar, growth) in enumerate(zip(bars, sorted_growth)):
            ax1.text(
                bar.get_width() + 0.1 if growth >= 0 else bar.get_width() - 0.5,
                bar.get_y() + bar.get_height() / 2,
                f'{growth:.2f}%',
                va='center',
                fontsize=10
            )
        
        x_pos = np.arange(len(sorted_areas))
        width = 0.35
        
        bars1 = ax2.bar(x_pos - width/2, sorted_prices, width, label='当前单价', alpha=0.7)
        ax2_twin = ax2.twinx()
        bars2 = ax2_twin.bar(x_pos + width/2, sorted_volatility, width, label='价格波动率', alpha=0.7, color='orange')
        
        ax2.set_xlabel('区域', fontsize=12)
        ax2.set_ylabel('当前单价 (元/平米)', fontsize=12)
        ax2_twin.set_ylabel('价格波动率 (%)', fontsize=12)
        ax2.set_title('各区域当前房价与价格波动率', fontsize=16, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(sorted_areas, rotation=45)
        
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='best')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        chart_path = output_dir + '各区域房价预测分析图.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return chart_path
    
    def generate_prediction_report(self, prediction_result, area_predictions, output_dir='data_ana/picture/'):
        report = []
        report.append("=" * 80)
        report.append("                    南京二手房房价趋势预测报告")
        report.append("=" * 80)
        report.append("")
        
        report.append("【一、整体市场预测】")
        report.append("-" * 50)
        report.append(f"模型R2得分: {prediction_result['r2_score']:.4f}")
        report.append(f"预测均方根误差(RMSE): {prediction_result['rmse']:.2f} 元/平米")
        report.append(f"95%置信区间范围: ±{prediction_result['prediction_std']:.2f} 元/平米")
        report.append("")
        
        historical_data = prediction_result['historical_data']
        current_price = historical_data['avg_price'].iloc[-1]
        future_pred = prediction_result['future_predictions']
        
        report.append(f"当前平均单价: {current_price:,.0f} 元/平米")
        report.append("")
        report.append("未来6个月预测价格走势:")
        for i, (date, price) in enumerate(zip(prediction_result['future_dates'], future_pred)):
            month = date.strftime('%Y年%m月')
            change = (price - current_price) / current_price * 100
            lower = prediction_result['confidence_lower'][i]
            upper = prediction_result['confidence_upper'][i]
            report.append(f"  {month}: 预测 {price:,.0f} 元/平米 (涨跌 {change:+.2f}%)")
            report.append(f"         95%置信区间: [{lower:,.0f}, {upper:,.0f}] 元/平米")
        
        report.append("")
        report.append("【二、各区域预测分析】")
        report.append("-" * 50)
        
        if area_predictions:
            sorted_areas = sorted(area_predictions.items(), key=lambda x: x[1]['growth_rate'], reverse=True)
            
            report.append("\n涨幅预期Top 3区域:")
            for area, data in sorted_areas[:3]:
                report.append(f"  {area}:")
                report.append(f"    当前均价: {data['current_avg']:,.0f} 元/平米")
                report.append(f"    预期涨幅: {data['growth_rate']:+.2f}%")
                report.append(f"    价格趋势: {data['trend']}")
                report.append(f"    价格波动率: {data['volatility']:.2f}%")
                report.append(f"    样本数量: {data['sample_count']} 套")
            
            report.append("\n跌幅预期Top 3区域:")
            for area, data in sorted_areas[-3:][::-1]:
                report.append(f"  {area}:")
                report.append(f"    当前均价: {data['current_avg']:,.0f} 元/平米")
                report.append(f"    预期涨跌: {data['growth_rate']:+.2f}%")
                report.append(f"    价格趋势: {data['trend']}")
                report.append(f"    价格波动率: {data['volatility']:.2f}%")
                report.append(f"    样本数量: {data['sample_count']} 套")
        else:
            report.append("  区域数据不足，无法进行区域级预测")
        
        report.append("")
        report.append("【三、投资建议】")
        report.append("-" * 50)
        
        overall_growth = (future_pred[-1] - current_price) / current_price * 100
        
        if overall_growth > 5:
            report.append("  1. 整体市场预期: 看涨（涨幅>5%），建议关注投资机会")
        elif overall_growth > 0:
            report.append("  1. 整体市场预期: 温和上涨，建议谨慎观望")
        else:
            report.append("  1. 整体市场预期: 看跌，建议持币观望")
        
        report.append(f"  2. 模型可信度: R2={prediction_result['r2_score']:.2f}，预测存在不确定性")
        report.append(f"  3. 风险提示: 预测基于历史数据，实际走势受政策、经济等多种因素影响")
        report.append("")
        report.append("=" * 80)
        report.append("报告生成时间: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'))
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        report_path = output_dir + '房价趋势预测报告.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        
        return report_path, report_text


def run_prediction_analysis(data_file, output_dir='data_ana/picture/'):
    print("\n" + "=" * 80)
    print("                  房价趋势预测分析启动")
    print("=" * 80)
    
    predictor = HousePricePrediction(data_file)
    
    print("\n[1/5] 正在加载数据...")
    predictor.load_data()
    print(f"    数据加载完成，共 {len(predictor.df)} 条记录")
    
    print("\n[2/5] 正在准备时间序列数据...")
    monthly_data = predictor.prepare_time_series_data()
    print(f"    时间序列数据准备完成，共 {len(monthly_data)} 个时间点")
    
    print("\n[3/5] 正在训练预测模型...")
    try:
        prediction_result = predictor.train_prediction_model(monthly_data, months_to_predict=6)
        print(f"    模型训练完成，R2得分: {prediction_result['r2_score']:.4f}")
    except Exception as e:
        print(f"    警告: 模型训练失败 - {str(e)}")
        return None
    
    print("\n[4/5] 正在进行各区域预测分析...")
    area_predictions = predictor.predict_by_area(months_to_predict=6)
    print(f"    区域预测完成，共分析 {len(area_predictions)} 个区域")
    
    print("\n[5/5] 正在生成预测图表和报告...")
    chart1 = predictor.generate_prediction_chart(prediction_result, output_dir)
    print(f"    趋势预测图已保存: {chart1}")
    
    chart2 = predictor.generate_area_prediction_chart(area_predictions, output_dir)
    if chart2:
        print(f"    区域预测分析图已保存: {chart2}")
    
    report_path, report_text = predictor.generate_prediction_report(
        prediction_result, area_predictions, output_dir
    )
    print(f"\n预测报告已保存: {report_path}")
    
    return {
        'prediction_result': prediction_result,
        'area_predictions': area_predictions,
        'charts': [chart1, chart2],
        'report': report_path
    }


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    run_prediction_analysis(data_file)
