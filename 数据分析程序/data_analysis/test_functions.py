# -*- coding: utf-8 -*-
"""
功能测试脚本 - 验证所有新增功能是否正常运行
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("                功能测试: 新增投资分析模块")
print("=" * 80)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
output_dir = "data_ana\\picture\\"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n" + "-" * 60)
print("测试 1: 房价趋势预测模块")
print("-" * 60)

try:
    from data_trend_prediction import HousePricePrediction
    
    print("\n[1.1] 初始化预测器...")
    predictor = HousePricePrediction(data_file)
    
    print("[1.2] 加载数据...")
    predictor.load_data()
    print(f"      数据加载完成，共 {len(predictor.df)} 条记录")
    
    print("[1.3] 准备时间序列数据...")
    monthly_data = predictor.prepare_time_series_data()
    print(f"      时间序列数据: {len(monthly_data)} 个时间点")
    
    print("[1.4] 训练预测模型...")
    prediction_result = predictor.train_prediction_model(monthly_data, months_to_predict=6)
    print(f"      模型R2得分: {prediction_result['r2_score']:.4f}")
    print(f"      预测均方根误差: {prediction_result['rmse']:.2f}")
    
    print("[1.5] 区域预测分析...")
    area_predictions = predictor.predict_by_area(months_to_predict=6)
    print(f"      分析了 {len(area_predictions)} 个区域")
    
    print("[1.6] 生成预测图表...")
    chart1 = predictor.generate_prediction_chart(prediction_result, output_dir)
    print(f"      趋势预测图已保存: {chart1}")
    
    chart2 = predictor.generate_area_prediction_chart(area_predictions, output_dir)
    if chart2:
        print(f"      区域预测分析图已保存: {chart2}")
    
    print("\n[1.7] 生成预测报告...")
    report_path, report_text = predictor.generate_prediction_report(
        prediction_result, area_predictions, output_dir
    )
    print(f"      报告已保存: {report_path}")
    
    print("\n[OK] 房价趋势预测模块测试通过!")
    
except Exception as e:
    print(f"\n[FAIL] 房价趋势预测模块测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "-" * 60)
print("测试 2: 投资回报分析模块")
print("-" * 60)

try:
    from data_investment_analysis import InvestmentAnalysis
    
    print("\n[2.1] 初始化分析器...")
    analyzer = InvestmentAnalysis(data_file)
    
    print("[2.2] 加载数据...")
    analyzer.load_data()
    print(f"      数据加载完成，共 {len(analyzer.df)} 条记录")
    
    print("[2.3] 计算租金收益率...")
    area_stats = analyzer.calculate_rent_yield()
    print(f"      计算了 {len(area_stats)} 个区域的租金收益率")
    
    print("[2.4] 计算投资回报指标...")
    area_stats = analyzer.calculate_investment_metrics(area_stats)
    print("      投资回报指标计算完成")
    
    print("[2.5] 评估投资风险...")
    area_stats = analyzer.calculate_risk_score(area_stats)
    print("      风险评估完成")
    
    print("[2.6] 模拟投资情景...")
    scenarios = analyzer.simulate_investment_scenarios(area_stats)
    print(f"      生成了 {len(scenarios)} 个情景")
    
    print("[2.7] 生成投资图表...")
    chart_paths = analyzer.generate_investment_charts(area_stats, scenarios, output_dir)
    for path in chart_paths:
        print(f"      图表已保存: {path}")
    
    print("\n[2.8] 生成投资报告...")
    report_path, report_text = analyzer.generate_investment_report(
        area_stats, scenarios, output_dir
    )
    print(f"      报告已保存: {report_path}")
    
    print("\n[OK] 投资回报分析模块测试通过!")
    
except Exception as e:
    print(f"\n[FAIL] 投资回报分析模块测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "-" * 60)
print("测试 3: 市场热度分析模块")
print("-" * 60)

try:
    from data_market_heat import MarketHeatAnalysis
    
    print("\n[3.1] 初始化分析器...")
    heat_analyzer = MarketHeatAnalysis(data_file)
    
    print("[3.2] 加载数据...")
    heat_analyzer.load_data()
    print(f"      数据加载完成，共 {len(heat_analyzer.df)} 条记录")
    
    print("[3.3] 计算挂牌热度...")
    area_stats = heat_analyzer.calculate_listing_heat()
    print("      挂牌热度计算完成")
    
    print("[3.4] 计算价格动能...")
    area_stats = heat_analyzer.calculate_price_momentum(area_stats)
    print("      价格动能计算完成")
    
    print("[3.5] 计算区域活跃度...")
    area_stats = heat_analyzer.calculate_activity_indicators(area_stats)
    print("      区域活跃度计算完成")
    
    print("[3.6] 计算综合热度指数...")
    area_stats = heat_analyzer.calculate_comprehensive_heat_index(area_stats)
    print("      综合热度指数计算完成")
    
    print("[3.7] 计算时间序列热度...")
    time_series_heat = heat_analyzer.calculate_time_series_heat()
    print(f"      时间序列数据: {len(time_series_heat)} 个时间点")
    
    print("[3.8] 生成热度图表...")
    chart_paths = heat_analyzer.generate_heat_charts(area_stats, time_series_heat, output_dir)
    for path in chart_paths:
        print(f"      图表已保存: {path}")
    
    print("\n[3.9] 生成热度报告...")
    report_path, report_text = heat_analyzer.generate_heat_report(
        area_stats, time_series_heat, output_dir
    )
    print(f"      报告已保存: {report_path}")
    
    print("\n[OK] 市场热度分析模块测试通过!")
    
except Exception as e:
    print(f"\n[FAIL] 市场热度分析模块测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("                      全部功能测试完成!")
print("=" * 80)

print("\n【生成的文件清单】")
import glob
chart_files = glob.glob(os.path.join(output_dir, "*.png"))
report_files = glob.glob(os.path.join(output_dir, "*.txt"))

print(f"\n图表文件 ({len(chart_files)} 个):")
for f in chart_files:
    print(f"  - {os.path.basename(f)}")

print(f"\n报告文件 ({len(report_files)} 个):")
for f in report_files:
    print(f"  - {os.path.basename(f)}")

print("\n" + "=" * 80)
