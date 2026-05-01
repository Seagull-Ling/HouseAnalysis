# -*- coding: utf-8 -*-
"""
南京二手房数据分析系统 - 主程序
功能整合：
1. 基础数据分析与可视化
2. K-means聚类分析
3. 房价趋势预测
4. 投资回报分析
5. 市场热度分析
"""

import os
import sys
import pandas as pd
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def print_banner():
    print("\n" + "=" * 80)
    print("                南京二手房数据分析系统 v2.0")
    print("=" * 80)
    print("  【基础功能】")
    print("    1. 数据加载与统计")
    print("    2. 基础数据分析与可视化")
    print("    3. K-means聚类分析")
    print("")
    print("  【新增功能 - 投资分析】")
    print("    4. 房价趋势预测 (线性回归 + 宏观因素 + 置信区间)")
    print("    5. 投资回报分析 (租金收益率 + 投资价值评估)")
    print("    6. 市场热度分析 (综合热度指数 + 时间趋势)")
    print("    7. 一键运行全部投资分析")
    print("")
    print("  【其他】")
    print("    0. 退出系统")
    print("=" * 80)
    print("")

def load_data_summary(data_file):
    print("\n" + "-" * 50)
    print("正在加载数据并进行基础统计...")
    print("-" * 50)
    
    names = [
        "id", "communityName", "areaName", "total", "unitPriceValue",
        "fwhx", "szlc", "jzmj", "hxjg", "tnmj",
        "jzlx", "fwcx", "jzjg", "zxqk", "thbl",
        "pbdt", "cqnx", "gpsj", "jyqs", "scjy",
        "fwyt", "fwnx", "cqss", "dyxx", "fbbj",
    ]
    miss_value = ["null", "暂无数据"]
    
    try:
        df = pd.read_csv(data_file, skiprows=[0], names=names, na_values=miss_value, encoding='utf-8')
        
        print(f"\n【数据概览】")
        print(f"  总记录数: {len(df)} 条")
        print(f"  总列数: {len(df.columns)} 列")
        print(f"  数据缺失率: {df.isna().sum().sum() / (len(df)*len(df.columns))*100:.2f}%")
        
        print(f"\n【数值型字段统计】")
        numeric_cols = ['total', 'unitPriceValue', 'jzmj']
        for col in numeric_cols:
            print(f"  {col}:")
            print(f"    样本数: {df[col].count()}")
            print(f"    平均值: {df[col].mean():.2f}")
            print(f"    中位数: {df[col].median():.2f}")
            print(f"    标准差: {df[col].std():.2f}")
            print(f"    最小值: {df[col].min():.2f}")
            print(f"    最大值: {df[col].max():.2f}")
        
        print(f"\n【区域分布】")
        area_count = df['areaName'].value_counts()
        area_stats = df.groupby('areaName').agg({
            'unitPriceValue': 'mean',
            'total': 'mean',
            'jzmj': 'mean'
        })
        area_stats['count'] = area_count
        area_stats = area_stats.sort_values('count', ascending=False)
        
        print(f"{'区域':<10} {'房源数':<10} {'均价(元/㎡)':<15} {'总价(万)':<12} {'面积(㎡)':<10}")
        print("-" * 65)
        for area, row in area_stats.iterrows():
            print(f"{area:<10} {int(row['count']):<10} {row['unitPriceValue']:<15.0f} {row['total']:<12.2f} {row['jzmj']:<10.2f}")
        
        print(f"\n【小区数量】")
        print(f"  涉及小区总数: {df['communityName'].nunique()} 个")
        
        return df
        
    except Exception as e:
        print(f"  数据加载失败: {str(e)}")
        return None

def run_basic_visualization():
    print("\n" + "-" * 50)
    print("正在运行基础数据分析与可视化...")
    print("-" * 50)
    print("  说明: 基础可视化包含以下内容:")
    print("  - 各区域平均单价、平均建筑面积分析")
    print("  - 各区域房源数量统计")
    print("  - 单价最高Top10/Top20分析")
    print("  - 房屋户型、装修、建筑类型占比分析")
    print("  - 房屋朝向分布分析")
    print("  - 总价/单价与建筑面积散点图")
    print("  - 各区域单价/总价箱线图")
    print("")
    
    try:
        exec(open('data_ana/test_ana.py', encoding='utf-8').read())
        print("  基础可视化分析完成!")
        print("  图表保存在: data_ana/picture/ 目录下")
    except Exception as e:
        print(f"  基础可视化运行出错: {str(e)}")
        print("  尝试运行备用脚本...")
        try:
            exec(open('data_ana/price_and_area.py', encoding='utf-8').read())
            print("  价格与面积分析完成!")
        except Exception as e2:
            print(f"  价格与面积分析也出错: {str(e2)}")

def run_cluster_analysis():
    print("\n" + "-" * 50)
    print("正在运行K-means聚类分析...")
    print("-" * 50)
    print("  说明: 聚类分析包含以下内容:")
    print("  - 根据SSE值选择最优k值")
    print("  - K-means聚类算法实现")
    print("  - 聚类结果可视化（散点图）")
    print("  - 聚类分组统计")
    print("  - 生成地图可视化JS文件")
    print("")
    
    try:
        exec(open('data_cluster/run.py', encoding='utf-8').read())
        print("  K-means聚类分析完成!")
        print("  结果保存在: data_cluster/result/ 目录下")
    except Exception as e:
        print(f"  聚类分析运行出错: {str(e)}")

def run_price_prediction(data_file, output_dir='data_ana/picture/'):
    print("\n" + "-" * 50)
    print("正在运行房价趋势预测分析...")
    print("-" * 50)
    print("  说明: 房价趋势预测包含以下内容:")
    print("  - 基于历史数据的线性回归模型")
    print("  - 结合GDP、CPI、利率、人口增长等宏观因素")
    print("  - 预测未来6个月房价走势")
    print("  - 95%置信区间计算")
    print("  - 各区域单独预测分析")
    print("  - 生成预测曲线图和详细报告")
    print("")
    
    try:
        from data_trend_prediction import run_prediction_analysis
        result = run_prediction_analysis(data_file, output_dir)
        print("\n  房价趋势预测分析完成!")
        return result
    except Exception as e:
        print(f"  房价趋势预测运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def run_investment_analysis(data_file, output_dir='data_ana/picture/'):
    print("\n" + "-" * 50)
    print("正在运行投资回报分析...")
    print("-" * 50)
    print("  说明: 投资回报分析包含以下内容:")
    print("  - 静态/动态租金收益率计算")
    print("  - 投资回报测算（首付、贷款、月供）")
    print("  - 年化投资回报率、投资回收期")
    print("  - 多维度风险评估（风险评分、风险等级）")
    print("  - 情景模拟（乐观/基准/悲观三种情景）")
    print("  - 综合投资价值指数")
    print("  - 生成分析图表和详细报告")
    print("")
    
    try:
        from data_investment_analysis import run_investment_analysis
        result = run_investment_analysis(data_file, output_dir)
        print("\n  投资回报分析完成!")
        return result
    except Exception as e:
        print(f"  投资回报分析运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def run_market_heat(data_file, output_dir='data_ana/picture/'):
    print("\n" + "-" * 50)
    print("正在运行市场热度分析...")
    print("-" * 50)
    print("  说明: 市场热度分析包含以下内容:")
    print("  - 挂牌热度分析（挂牌数量相对占比）")
    print("  - 价格动能分析（价格变化趋势）")
    print("  - 价格水平分析（平均单价、高价房源占比）")
    print("  - 区域活跃度分析（小区密度、新挂牌比例）")
    print("  - 综合热度指数计算（加权评分体系）")
    print("  - 热度等级分类（火热/活跃/温和/冷清/低迷）")
    print("  - 时间趋势分析")
    print("  - 生成可视化图表和详细报告")
    print("")
    
    try:
        from data_market_heat import run_market_heat_analysis
        result = run_market_heat_analysis(data_file, output_dir)
        print("\n  市场热度分析完成!")
        return result
    except Exception as e:
        print(f"  市场热度分析运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def run_all_investment_analysis(data_file, output_dir='data_ana/picture/'):
    print("\n" + "=" * 80)
    print("              一键运行全部投资分析功能")
    print("=" * 80)
    
    results = {}
    
    print("\n[1/3] 房价趋势预测...")
    results['prediction'] = run_price_prediction(data_file, output_dir)
    
    print("\n[2/3] 投资回报分析...")
    results['investment'] = run_investment_analysis(data_file, output_dir)
    
    print("\n[3/3] 市场热度分析...")
    results['market_heat'] = run_market_heat(data_file, output_dir)
    
    print("\n" + "=" * 80)
    print("              全部投资分析功能运行完成!")
    print("=" * 80)
    
    all_charts = []
    all_reports = []
    
    if results.get('prediction'):
        all_charts.extend(results['prediction'].get('charts', []))
        all_reports.append(results['prediction'].get('report'))
    
    if results.get('investment'):
        all_charts.extend(results['investment'].get('charts', []))
        all_reports.append(results['investment'].get('report'))
    
    if results.get('market_heat'):
        all_charts.extend(results['market_heat'].get('charts', []))
        all_reports.append(results['market_heat'].get('report'))
    
    print(f"\n【生成的图表文件】({len(all_charts)} 个)")
    for chart in all_charts:
        if chart:
            print(f"  - {chart}")
    
    print(f"\n【生成的报告文件】({len(all_reports)} 个)")
    for report in all_reports:
        if report:
            print(f"  - {report}")
    
    return results

def main():
    data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    output_dir = "data_ana\\picture\\"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    while True:
        print_banner()
        
        try:
            choice = input("请选择要运行的功能 (输入数字 0-7): ").strip()
            
            if choice == '0':
                print("\n感谢使用南京二手房数据分析系统!")
                print("系统已退出。")
                break
            
            elif choice == '1':
                load_data_summary(data_file)
            
            elif choice == '2':
                run_basic_visualization()
            
            elif choice == '3':
                run_cluster_analysis()
            
            elif choice == '4':
                run_price_prediction(data_file, output_dir)
            
            elif choice == '5':
                run_investment_analysis(data_file, output_dir)
            
            elif choice == '6':
                run_market_heat(data_file, output_dir)
            
            elif choice == '7':
                run_all_investment_analysis(data_file, output_dir)
            
            else:
                print("\n无效的选择，请输入 0-7 之间的数字。")
            
            input("\n按回车键继续...")
            
        except KeyboardInterrupt:
            print("\n\n用户中断操作，系统退出。")
            break
        except Exception as e:
            print(f"\n发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            input("\n按回车键继续...")

if __name__ == '__main__':
    main()
