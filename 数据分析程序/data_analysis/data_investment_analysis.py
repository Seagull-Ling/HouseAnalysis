# -*- coding: utf-8 -*-
"""
投资回报分析模块
功能：
1. 计算租金收益率
2. 分析价格增长趋势
3. 评估投资价值
4. 模拟不同区域的投资情况
5. 给出投资建议和风险评估
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class InvestmentAnalysis:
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
        
        self.rent_yield_data = {
            '区域': ['鼓楼', '玄武', '秦淮', '建邺', '雨花台', '栖霞', '江宁', '浦口', '六合', '溧水', '高淳'],
            '租金单价(元/月/㎡)': [85, 80, 78, 75, 60, 55, 50, 40, 30, 25, 22],
            '空置率(%)': [3, 3.5, 3.2, 3.8, 4.5, 5, 5.5, 6, 7, 7.5, 8],
        }
        
        self.investment_params = {
            'loan_rate': 0.042,
            'down_payment_ratio': 0.3,
            'property_tax_rate': 0.005,
            'maintenance_cost_ratio': 0.01,
            'property_appreciation_rate': 0.03,
            'years_to_hold': 5,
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
        return self.df
    
    def calculate_rent_yield(self, area_stats=None):
        if self.df is None:
            self.load_data()
        
        rent_df = pd.DataFrame(self.rent_yield_data)
        
        area_stats = self.df.groupby('areaName').agg({
            'unitPriceValue': ['mean', 'median', 'std', 'count'],
            'total': ['mean', 'median'],
            'jzmj': 'mean'
        }).reset_index()
        
        area_stats.columns = ['areaName', 'avg_price', 'median_price', 'price_std', 'count', 'avg_total', 'median_total', 'avg_area']
        
        area_stats = area_stats.merge(rent_df, left_on='areaName', right_on='区域', how='left')
        
        area_stats['月度租金收入'] = area_stats['租金单价(元/月/㎡)'] * area_stats['avg_area']
        area_stats['年度租金收入'] = area_stats['月度租金收入'] * 12 * (1 - area_stats['空置率(%)'] / 100)
        
        area_stats['总房价'] = area_stats['avg_total'] * 10000
        
        area_stats['静态租金收益率(%)'] = (area_stats['年度租金收入'] / area_stats['总房价']) * 100
        
        area_stats['动态租金收益率(%)'] = area_stats['静态租金收益率(%)'] + self.investment_params['property_appreciation_rate'] * 100
        
        return area_stats
    
    def calculate_investment_metrics(self, area_stats):
        loan_rate = self.investment_params['loan_rate']
        down_payment_ratio = self.investment_params['down_payment_ratio']
        years_to_hold = self.investment_params['years_to_hold']
        
        area_stats['首付金额(万元)'] = area_stats['avg_total'] * down_payment_ratio
        
        area_stats['贷款金额(万元)'] = area_stats['avg_total'] * (1 - down_payment_ratio)
        
        monthly_rate = loan_rate / 12
        total_months = years_to_hold * 12
        area_stats['月供(元)'] = (area_stats['贷款金额(万元)'] * 10000 * monthly_rate * (1 + monthly_rate)**total_months) / \
                                   ((1 + monthly_rate)**total_months - 1)
        
        area_stats['年度还贷总额(万元)'] = area_stats['月供(元)'] * 12 / 10000
        
        area_stats['年度净现金流(万元)'] = area_stats['年度租金收入'] / 10000 - area_stats['年度还贷总额(万元)']
        
        area_stats['投资回收期(年)'] = (area_stats['首付金额(万元)'] / 
                                    np.where(area_stats['年度净现金流(万元)'] > 0, 
                                             area_stats['年度净现金流(万元)'], 
                                             np.nan))
        
        area_stats['年化投资回报率(%)'] = (area_stats['动态租金收益率(%)'] * area_stats['总房价'] / 100 + 
                                       (area_stats['总房价'] * self.investment_params['property_appreciation_rate'])) / \
                                      (area_stats['首付金额(万元)'] * 10000) * 100
        
        return area_stats
    
    def calculate_risk_score(self, area_stats):
        risk_factors = []
        
        for idx, row in area_stats.iterrows():
            risk_score = 0
            
            if pd.notna(row.get('price_std', 0)) and pd.notna(row.get('avg_price', 0)):
                cv = row['price_std'] / row['avg_price'] if row['avg_price'] > 0 else 0
                if cv > 0.3:
                    risk_score += 2
                elif cv > 0.2:
                    risk_score += 1
            
            if pd.notna(row.get('count', 0)):
                if row['count'] < 100:
                    risk_score += 2
                elif row['count'] < 300:
                    risk_score += 1
            
            if pd.notna(row.get('空置率(%)', 0)):
                if row['空置率(%)'] > 6:
                    risk_score += 2
                elif row['空置率(%)'] > 4:
                    risk_score += 1
            
            if pd.notna(row.get('静态租金收益率(%)', 0)):
                if row['静态租金收益率(%)'] < 1.5:
                    risk_score += 2
                elif row['静态租金收益率(%)'] < 2.5:
                    risk_score += 1
            
            if risk_score <= 2:
                risk_level = '低风险'
                risk_color = 'green'
            elif risk_score <= 4:
                risk_level = '中风险'
                risk_color = 'yellow'
            else:
                risk_level = '高风险'
                risk_color = 'red'
            
            risk_factors.append({
                'risk_score': risk_score,
                'risk_level': risk_level,
                'risk_color': risk_color
            })
        
        risk_df = pd.DataFrame(risk_factors)
        area_stats = pd.concat([area_stats.reset_index(drop=True), risk_df], axis=1)
        
        return area_stats
    
    def simulate_investment_scenarios(self, area_stats):
        scenarios = []
        
        for idx, row in area_stats.iterrows():
            area_name = row['areaName']
            
            base_total = row['avg_total']
            
            scenario_optimistic = {
                '区域': area_name,
                '情景': '乐观',
                '房价涨幅(%)': 8,
                '租金涨幅(%)': 5,
                '空置率(%)': max(1, row['空置率(%)'] * 0.7),
                '预期收益(万元)': base_total * 0.08 + row['静态租金收益率(%)'] / 100 * base_total,
                '总回报率(%)': (8 + row['静态租金收益率(%)']) * 1.2,
            }
            
            scenario_base = {
                '区域': area_name,
                '情景': '基准',
                '房价涨幅(%)': 3,
                '租金涨幅(%)': 2,
                '空置率(%)': row['空置率(%)'],
                '预期收益(万元)': base_total * 0.03 + row['静态租金收益率(%)'] / 100 * base_total,
                '总回报率(%)': (3 + row['静态租金收益率(%)']),
            }
            
            scenario_pessimistic = {
                '区域': area_name,
                '情景': '悲观',
                '房价涨幅(%)': -5,
                '租金涨幅(%)': -2,
                '空置率(%)': min(15, row['空置率(%)'] * 1.3),
                '预期收益(万元)': base_total * (-0.05) + row['静态租金收益率(%)'] / 100 * base_total,
                '总回报率(%)': (-5 + row['静态租金收益率(%)']),
            }
            
            scenarios.extend([scenario_optimistic, scenario_base, scenario_pessimistic])
        
        return pd.DataFrame(scenarios)
    
    def generate_investment_charts(self, area_stats, scenarios, output_dir='data_ana/picture/'):
        chart_paths = []
        
        area_stats_sorted = area_stats.sort_values('静态租金收益率(%)', ascending=False)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        ax1 = axes[0, 0]
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(area_stats_sorted)))
        bars1 = ax1.barh(area_stats_sorted['areaName'], area_stats_sorted['静态租金收益率(%)'], color=colors, alpha=0.8)
        ax1.set_xlabel('静态租金收益率 (%)', fontsize=12)
        ax1.set_title('各区域静态租金收益率排名', fontsize=16, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        for bar in bars1:
            width = bar.get_width()
            ax1.text(width + 0.05, bar.get_y() + bar.get_height()/2, f'{width:.2f}%', va='center', fontsize=10)
        
        ax2 = axes[0, 1]
        colors2 = plt.cm.Blues(np.linspace(0.4, 0.8, len(area_stats_sorted)))
        bars2 = ax2.barh(area_stats_sorted['areaName'], area_stats_sorted['年化投资回报率(%)'], color=colors2, alpha=0.8)
        ax2.set_xlabel('年化投资回报率 (%)', fontsize=12)
        ax2.set_title('各区域年化投资回报率排名', fontsize=16, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        for bar in bars2:
            width = bar.get_width()
            ax2.text(width + 0.05, bar.get_y() + bar.get_height()/2, f'{width:.2f}%', va='center', fontsize=10)
        
        ax3 = axes[1, 0]
        risk_colors = {'低风险': 'green', '中风险': 'orange', '高风险': 'red'}
        colors3 = [risk_colors.get(level, 'gray') for level in area_stats_sorted['risk_level']]
        bars3 = ax3.barh(area_stats_sorted['areaName'], area_stats_sorted['risk_score'], color=colors3, alpha=0.8)
        ax3.set_xlabel('风险评分 (越高风险越大)', fontsize=12)
        ax3.set_title('各区域投资风险评分', fontsize=16, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        for i, (bar, level) in enumerate(zip(bars3, area_stats_sorted['risk_level'])):
            width = bar.get_width()
            ax3.text(width + 0.1, bar.get_y() + bar.get_height()/2, level, va='center', fontsize=10)
        
        ax4 = axes[1, 1]
        top_areas = area_stats_sorted['areaName'].head(5)
        scenarios_top = scenarios[scenarios['区域'].isin(top_areas)]
        
        x_pos = np.arange(len(top_areas))
        width = 0.25
        
        for i, scenario in enumerate(['乐观', '基准', '悲观']):
            scenario_data = scenarios_top[scenarios_top['情景'] == scenario]
            scenario_data = scenario_data.set_index('区域').reindex(top_areas)
            ax4.bar(x_pos + i*width, scenario_data['总回报率(%)'], width, label=scenario, alpha=0.8)
        
        ax4.set_xlabel('区域', fontsize=12)
        ax4.set_ylabel('总回报率 (%)', fontsize=12)
        ax4.set_title('Top5区域不同情景下的投资回报', fontsize=16, fontweight='bold')
        ax4.set_xticks(x_pos + width)
        ax4.set_xticklabels(top_areas)
        ax4.legend(title='情景')
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        chart_path1 = output_dir + '投资回报分析图.png'
        plt.savefig(chart_path1, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths.append(chart_path1)
        
        fig2, ax = plt.subplots(figsize=(14, 8))
        
        area_stats_sorted['投资价值指数'] = (
            area_stats_sorted['年化投资回报率(%)'] / (area_stats_sorted['risk_score'] + 1)
        )
        area_stats_sorted = area_stats_sorted.sort_values('投资价值指数', ascending=False)
        
        colors4 = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(area_stats_sorted)))
        bars4 = ax.bar(area_stats_sorted['areaName'], area_stats_sorted['投资价值指数'], color=colors4, alpha=0.8)
        
        ax.set_xlabel('区域', fontsize=12)
        ax.set_ylabel('投资价值指数 (回报率/风险)', fontsize=12)
        ax.set_title('各区域综合投资价值指数排名', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45)
        
        for bar in bars4:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.1, f'{height:.2f}', ha='center', fontsize=10)
        
        plt.tight_layout()
        chart_path2 = output_dir + '投资价值指数图.png'
        plt.savefig(chart_path2, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths.append(chart_path2)
        
        return chart_paths
    
    def generate_investment_report(self, area_stats, scenarios, output_dir='data_ana/picture/'):
        report = []
        report.append("=" * 80)
        report.append("                    南京二手房投资价值评估报告")
        report.append("=" * 80)
        report.append("")
        
        report.append("【一、投资分析参数设置】")
        report.append("-" * 50)
        report.append(f"  贷款利率: {self.investment_params['loan_rate']*100:.1f}%")
        report.append(f"  首付比例: {self.investment_params['down_payment_ratio']*100:.0f}%")
        report.append(f"  预期房产年涨幅: {self.investment_params['property_appreciation_rate']*100:.0f}%")
        report.append(f"  持有年限: {self.investment_params['years_to_hold']}年")
        report.append(f"  持有成本（物业费+维护）: {self.investment_params['maintenance_cost_ratio']*100:.1f}%/年")
        report.append("")
        
        report.append("【二、各区域租金收益率分析】")
        report.append("-" * 50)
        
        area_stats_sorted = area_stats.sort_values('静态租金收益率(%)', ascending=False)
        
        report.append("\n静态租金收益率排名 (从高到低):")
        report.append(f"{'区域':<10} {'均价(万)':<12} {'静态收益率(%)':<15} {'动态收益率(%)':<15} {'风险等级':<10}")
        report.append("-" * 65)
        for _, row in area_stats_sorted.iterrows():
            report.append(
                f"{row['areaName']:<10} "
                f"{row['avg_total']:<12.1f} "
                f"{row['静态租金收益率(%)']:<15.2f} "
                f"{row['动态租金收益率(%)']:<15.2f} "
                f"{row['risk_level']:<10}"
            )
        
        report.append("")
        report.append("【三、投资回报测算】")
        report.append("-" * 50)
        
        report.append("\n基于基准情景分析 (假设持有5年):")
        report.append(f"{'区域':<10} {'首付(万)':<12} {'贷款(万)':<12} {'月供(元)':<12} {'年化回报(%)':<15} {'回收期(年)':<12}")
        report.append("-" * 75)
        for _, row in area_stats_sorted.iterrows():
            payback = f"{row['投资回收期(年)']:.1f}" if pd.notna(row['投资回收期(年)']) else "无法回收"
            report.append(
                f"{row['areaName']:<10} "
                f"{row['首付金额(万元)']:<12.1f} "
                f"{row['贷款金额(万元)']:<12.1f} "
                f"{row['月供(元)']:<12.0f} "
                f"{row['年化投资回报率(%)']:<15.2f} "
                f"{payback:<12}"
            )
        
        report.append("")
        report.append("【四、情景模拟分析】")
        report.append("-" * 50)
        
        top_areas = area_stats_sorted['areaName'].head(5).tolist()
        scenarios_top = scenarios[scenarios['区域'].isin(top_areas)]
        
        report.append("\nTop5区域不同情景下的投资回报:")
        report.append(f"{'区域':<10} {'情景':<10} {'房价涨幅(%)':<12} {'总回报率(%)':<15} {'预期收益(万)':<12}")
        report.append("-" * 65)
        for area in top_areas:
            area_scenarios = scenarios_top[scenarios_top['区域'] == area]
            for _, row in area_scenarios.iterrows():
                report.append(
                    f"{row['区域']:<10} "
                    f"{row['情景']:<10} "
                    f"{row['房价涨幅(%)']:<12.1f} "
                    f"{row['总回报率(%)']:<15.2f} "
                    f"{row['预期收益(万元)']:<12.1f}"
                )
        
        report.append("")
        report.append("【五、投资建议】")
        report.append("-" * 50)
        
        best_yield_area = area_stats_sorted.iloc[0]
        best_return_area = area_stats_sorted.sort_values('年化投资回报率(%)', ascending=False).iloc[0]
        low_risk_areas = area_stats_sorted[area_stats_sorted['risk_level'] == '低风险']
        
        report.append(f"\n1. 租金收益率最高区域: {best_yield_area['areaName']}")
        report.append(f"   - 静态收益率: {best_yield_area['静态租金收益率(%)']:.2f}%")
        report.append(f"   - 平均总价: {best_yield_area['avg_total']:.1f}万元")
        report.append(f"   - 风险等级: {best_yield_area['risk_level']}")
        
        report.append(f"\n2. 投资回报率最高区域: {best_return_area['areaName']}")
        report.append(f"   - 年化投资回报率: {best_return_area['年化投资回报率(%)']:.2f}%")
        report.append(f"   - 首付金额: {best_return_area['首付金额(万元)']:.1f}万元")
        
        if len(low_risk_areas) > 0:
            report.append(f"\n3. 低风险投资区域:")
            for _, row in low_risk_areas.iterrows():
                report.append(f"   - {row['areaName']}: 收益率 {row['静态租金收益率(%)']:.2f}%, 风险评分 {row['risk_score']}")
        
        report.append("")
        report.append("【六、风险提示】")
        report.append("-" * 50)
        report.append("  1. 市场风险: 房价受政策、经济形势等因素影响，存在下跌可能")
        report.append("  2. 流动性风险: 二手房变现周期较长，急售可能折价")
        report.append("  3. 政策风险: 房产税、限购政策等可能影响投资收益")
        report.append("  4. 利率风险: 贷款利率上升会增加持有成本")
        report.append("  5. 空置风险: 实际空置率高于预期会减少租金收入")
        report.append("")
        report.append("=" * 80)
        report.append("报告生成时间: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'))
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        report_path = output_dir + '投资价值分析报告.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        
        return report_path, report_text


def run_investment_analysis(data_file, output_dir='data_ana/picture/'):
    print("\n" + "=" * 80)
    print("                  投资回报分析启动")
    print("=" * 80)
    
    analyzer = InvestmentAnalysis(data_file)
    
    print("\n[1/6] 正在加载数据...")
    analyzer.load_data()
    print(f"    数据加载完成，共 {len(analyzer.df)} 条记录")
    
    print("\n[2/6] 正在计算租金收益率...")
    area_stats = analyzer.calculate_rent_yield()
    print(f"    租金收益率计算完成，共分析 {len(area_stats)} 个区域")
    
    print("\n[3/6] 正在计算投资回报指标...")
    area_stats = analyzer.calculate_investment_metrics(area_stats)
    print("    投资回报指标计算完成")
    
    print("\n[4/6] 正在评估投资风险...")
    area_stats = analyzer.calculate_risk_score(area_stats)
    print("    风险评估完成")
    
    print("\n[5/6] 正在模拟投资情景...")
    scenarios = analyzer.simulate_investment_scenarios(area_stats)
    print(f"    情景模拟完成，共 {len(scenarios)} 个情景")
    
    print("\n[6/6] 正在生成图表和报告...")
    chart_paths = analyzer.generate_investment_charts(area_stats, scenarios, output_dir)
    for path in chart_paths:
        print(f"    图表已保存: {path}")
    
    report_path, report_text = analyzer.generate_investment_report(
        area_stats, scenarios, output_dir
    )
    print(f"\n投资报告已保存: {report_path}")
    
    return {
        'area_stats': area_stats,
        'scenarios': scenarios,
        'charts': chart_paths,
        'report': report_path
    }


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    run_investment_analysis(data_file)
