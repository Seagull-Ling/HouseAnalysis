# -*- coding: utf-8 -*-
"""
市场热度分析模块
功能：
1. 构建热度指标（挂牌数量、价格变化、区域活跃度）
2. 综合指数计算
3. 图表展示
4. 市场热度趋势分析
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class MarketHeatAnalysis:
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
        
        self.heat_weights = {
            'listing_count': 0.25,
            'price_momentum': 0.30,
            'turnover_rate': 0.20,
            'high_price_ratio': 0.15,
            'new_listing_ratio': 0.10,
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
    
    def calculate_listing_heat(self, area_stats=None):
        if self.df is None:
            self.load_data()
        
        total_listings = len(self.df)
        avg_listings_per_area = total_listings / self.df['areaName'].nunique()
        
        area_stats = self.df.groupby('areaName').agg({
            'id': 'count',
            'unitPriceValue': ['mean', 'median', 'std', 'min', 'max'],
            'total': ['mean', 'median'],
            'jzmj': 'mean',
            'communityName': 'nunique',
        }).reset_index()
        
        area_stats.columns = [
            'areaName', 'listing_count', 
            'avg_price', 'median_price', 'price_std', 'min_price', 'max_price',
            'avg_total', 'median_total', 'avg_area',
            'community_count'
        ]
        
        area_stats['listing_ratio'] = area_stats['listing_count'] / total_listings * 100
        
        area_stats['listing_heat_score'] = (area_stats['listing_count'] / avg_listings_per_area) * 50
        
        return area_stats
    
    def calculate_price_momentum(self, area_stats):
        if self.df is None:
            self.load_data()
        
        overall_avg_price = self.df['unitPriceValue'].mean()
        
        monthly_data = self.df.groupby(['areaName', 'year', 'month']).agg({
            'unitPriceValue': ['mean', 'count']
        }).reset_index()
        
        monthly_data.columns = ['areaName', 'year', 'month', 'monthly_avg_price', 'monthly_count']
        
        area_price_trend = []
        for area in area_stats['areaName'].unique():
            area_monthly = monthly_data[monthly_data['areaName'] == area].sort_values(['year', 'month'])
            
            if len(area_monthly) >= 1:
                latest_price = area_monthly['monthly_avg_price'].iloc[-1]
            else:
                latest_price = None
            
            if len(area_monthly) >= 2:
                if len(area_monthly) >= 3:
                    earlier_price = area_monthly['monthly_avg_price'].iloc[-3]
                else:
                    earlier_price = area_monthly['monthly_avg_price'].iloc[0]
                
                price_momentum = (latest_price - earlier_price) / earlier_price * 100
            else:
                price_momentum = 0
            
            area_price_trend.append({
                'areaName': area,
                'price_momentum': price_momentum,
                'latest_price': latest_price
            })
        
        price_trend_df = pd.DataFrame(area_price_trend)
        
        area_stats = area_stats.merge(price_trend_df, on='areaName', how='left')
        
        max_momentum = area_stats['price_momentum'].abs().max()
        if max_momentum > 0:
            area_stats['price_momentum_score'] = (
                (area_stats['price_momentum'] / max_momentum * 0.5 + 0.5) * 50
            )
        else:
            area_stats['price_momentum_score'] = 25
        
        area_stats['price_level_score'] = (area_stats['avg_price'] / overall_avg_price) * 30
        
        area_stats['price_volatility'] = area_stats['price_std'] / area_stats['avg_price'] * 100
        
        return area_stats
    
    def calculate_activity_indicators(self, area_stats):
        if self.df is None:
            self.load_data()
        
        avg_community_count = self.df['communityName'].nunique() / self.df['areaName'].nunique()
        
        area_stats['community_density'] = area_stats['listing_count'] / area_stats['community_count']
        
        overall_high_price = self.df['unitPriceValue'].quantile(0.75)
        
        high_price_data = []
        for area in area_stats['areaName'].unique():
            area_data = self.df[self.df['areaName'] == area]
            high_price_count = len(area_data[area_data['unitPriceValue'] >= overall_high_price])
            high_price_ratio = high_price_count / len(area_data) * 100 if len(area_data) > 0 else 0
            
            recent_days = 30
            latest_date = area_data['gpsj'].max()
            if pd.notna(latest_date):
                recent_listings = len(area_data[area_data['gpsj'] >= (latest_date - pd.Timedelta(days=recent_days))])
                new_listing_ratio = recent_listings / len(area_data) * 100 if len(area_data) > 0 else 0
            else:
                new_listing_ratio = 0
            
            high_price_data.append({
                'areaName': area,
                'high_price_ratio': high_price_ratio,
                'new_listing_ratio': new_listing_ratio,
            })
        
        high_price_df = pd.DataFrame(high_price_data)
        
        area_stats = area_stats.merge(high_price_df, on='areaName', how='left')
        
        max_new_listing = area_stats['new_listing_ratio'].replace(0, np.nan).max()
        if pd.isna(max_new_listing) or max_new_listing == 0:
            max_new_listing = 1
        
        area_stats['activity_score'] = (
            (area_stats['community_density'] / area_stats['community_density'].max()) * 30 +
            (area_stats['high_price_ratio'] / area_stats['high_price_ratio'].max()) * 40 +
            (area_stats['new_listing_ratio'] / max_new_listing) * 30
        )
        
        return area_stats
    
    def calculate_comprehensive_heat_index(self, area_stats):
        max_listing = area_stats['listing_heat_score'].max()
        max_price_momentum = area_stats['price_momentum_score'].max()
        max_price_level = area_stats['price_level_score'].max()
        max_activity = area_stats['activity_score'].max()
        
        area_stats['normalized_listing'] = (area_stats['listing_heat_score'] / max_listing) * 100
        area_stats['normalized_price_momentum'] = (area_stats['price_momentum_score'] / max_price_momentum) * 100
        area_stats['normalized_price_level'] = (area_stats['price_level_score'] / max_price_level) * 100
        area_stats['normalized_activity'] = (area_stats['activity_score'] / max_activity) * 100
        
        area_stats['comprehensive_heat_index'] = (
            area_stats['normalized_listing'] * self.heat_weights['listing_count'] +
            area_stats['normalized_price_momentum'] * self.heat_weights['price_momentum'] +
            area_stats['normalized_price_level'] * self.heat_weights['high_price_ratio'] +
            area_stats['normalized_activity'] * self.heat_weights['turnover_rate']
        )
        
        def classify_heat_level(index):
            if index >= 80:
                return '火热', 'red'
            elif index >= 60:
                return '活跃', 'orange'
            elif index >= 40:
                return '温和', 'yellow'
            elif index >= 20:
                return '冷清', 'lightblue'
            else:
                return '低迷', 'gray'
        
        heat_levels = area_stats['comprehensive_heat_index'].apply(classify_heat_level)
        area_stats[['heat_level', 'heat_color']] = pd.DataFrame(heat_levels.tolist(), index=area_stats.index)
        
        return area_stats
    
    def calculate_time_series_heat(self):
        if self.df is None:
            self.load_data()
        
        monthly_overall = self.df.groupby(['year', 'month']).agg({
            'id': 'count',
            'unitPriceValue': 'mean',
            'total': 'mean',
        }).reset_index()
        
        monthly_overall.columns = ['year', 'month', 'listing_count', 'avg_price', 'avg_total']
        monthly_overall['date'] = pd.to_datetime(monthly_overall[['year', 'month']].assign(day=1))
        monthly_overall = monthly_overall.sort_values('date')
        
        monthly_overall['price_momentum'] = monthly_overall['avg_price'].pct_change() * 100
        
        max_listings = monthly_overall['listing_count'].max()
        max_price = monthly_overall['avg_price'].max()
        
        monthly_overall['listing_index'] = (monthly_overall['listing_count'] / max_listings) * 100
        monthly_overall['price_index'] = (monthly_overall['avg_price'] / max_price) * 100
        
        monthly_overall['overall_heat_index'] = (
            monthly_overall['listing_index'] * 0.4 +
            monthly_overall['price_index'] * 0.6
        )
        
        return monthly_overall
    
    def generate_heat_charts(self, area_stats, time_series_heat, output_dir='data_ana/picture/'):
        chart_paths = []
        
        area_stats_sorted = area_stats.sort_values('comprehensive_heat_index', ascending=False)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        ax1 = axes[0, 0]
        heat_colors = {
            '火热': '#FF4444',
            '活跃': '#FF8844',
            '温和': '#FFDD44',
            '冷清': '#44AAFF',
            '低迷': '#AAAAAA'
        }
        colors1 = [heat_colors.get(level, '#888888') for level in area_stats_sorted['heat_level']]
        bars1 = ax1.barh(area_stats_sorted['areaName'], area_stats_sorted['comprehensive_heat_index'], color=colors1, alpha=0.8)
        ax1.set_xlabel('综合热度指数 (0-100)', fontsize=12)
        ax1.set_title('各区域综合市场热度排名', fontsize=16, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.axvline(x=50, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        
        for i, (bar, level) in enumerate(zip(bars1, area_stats_sorted['heat_level'])):
            width = bar.get_width()
            ax1.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f} ({level})', va='center', fontsize=10)
        
        ax2 = axes[0, 1]
        indicators = ['normalized_listing', 'normalized_price_momentum', 'normalized_price_level', 'normalized_activity']
        indicator_names = ['挂牌热度', '价格动能', '价格水平', '活跃度']
        
        top_5_areas = area_stats_sorted['areaName'].head(5)
        x_pos = np.arange(len(top_5_areas))
        width = 0.2
        
        for i, (ind, name) in enumerate(zip(indicators, indicator_names)):
            values = []
            for area in top_5_areas:
                values.append(area_stats_sorted[area_stats_sorted['areaName'] == area][ind].iloc[0])
            ax2.bar(x_pos + i*width, values, width, label=name, alpha=0.8)
        
        ax2.set_xlabel('区域', fontsize=12)
        ax2.set_ylabel('标准化指数', fontsize=12)
        ax2.set_title('Top5区域各维度热度指标对比', fontsize=16, fontweight='bold')
        ax2.set_xticks(x_pos + width*1.5)
        ax2.set_xticklabels(top_5_areas)
        ax2.legend(title='热度维度')
        ax2.grid(True, alpha=0.3, axis='y')
        
        ax3 = axes[1, 0]
        time_series_heat_sorted = time_series_heat.sort_values('date')
        
        ax3_twin = ax3.twinx()
        
        line1 = ax3.plot(time_series_heat_sorted['date'], time_series_heat_sorted['overall_heat_index'], 
                         'b-o', linewidth=2, markersize=6, label='综合热度指数')
        ax3.set_xlabel('时间', fontsize=12)
        ax3.set_ylabel('综合热度指数', fontsize=12, color='blue')
        ax3.tick_params(axis='y', labelcolor='blue')
        ax3.grid(True, alpha=0.3)
        
        bars2 = ax3_twin.bar(time_series_heat_sorted['date'], time_series_heat_sorted['listing_count'], 
                             alpha=0.4, color='orange', width=15, label='挂牌数量')
        ax3_twin.set_ylabel('挂牌数量', fontsize=12, color='orange')
        ax3_twin.tick_params(axis='y', labelcolor='orange')
        
        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3_twin.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc='best')
        ax3.set_title('市场热度时间趋势', fontsize=16, fontweight='bold')
        
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        ax4 = axes[1, 1]
        scatter = ax4.scatter(
            area_stats_sorted['listing_count'], 
            area_stats_sorted['avg_price'],
            s=area_stats_sorted['comprehensive_heat_index'] * 5,
            c=area_stats_sorted['comprehensive_heat_index'],
            cmap='RdYlGn_r',
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5
        )
        
        ax4.set_xlabel('挂牌数量 (套)', fontsize=12)
        ax4.set_ylabel('平均单价 (元/平米)', fontsize=12)
        ax4.set_title('各区域热度气泡图（大小=热度，颜色=热度指数）', fontsize=16, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        for i, row in area_stats_sorted.iterrows():
            ax4.annotate(row['areaName'], 
                        (row['listing_count'], row['avg_price']),
                        fontsize=9,
                        ha='center',
                        va='center')
        
        plt.colorbar(scatter, ax=ax4, label='综合热度指数')
        
        plt.tight_layout()
        chart_path1 = output_dir + '市场热度分析图.png'
        plt.savefig(chart_path1, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths.append(chart_path1)
        
        fig2, ax = plt.subplots(figsize=(14, 8))
        
        bottom = np.zeros(len(area_stats_sorted))
        for ind, name in zip(indicators, indicator_names):
            values = area_stats_sorted[ind].values
            ax.bar(area_stats_sorted['areaName'], values, bottom=bottom, label=name, alpha=0.8)
            bottom += values
        
        ax.set_xlabel('区域', fontsize=12)
        ax.set_ylabel('热度贡献值', fontsize=12)
        ax.set_title('各区域热度构成分析（堆叠图）', fontsize=16, fontweight='bold')
        ax.legend(title='热度维度')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        chart_path2 = output_dir + '热度构成分析图.png'
        plt.savefig(chart_path2, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths.append(chart_path2)
        
        return chart_paths
    
    def generate_heat_report(self, area_stats, time_series_heat, output_dir='data_ana/picture/'):
        report = []
        report.append("=" * 80)
        report.append("                    南京二手房市场热度分析报告")
        report.append("=" * 80)
        report.append("")
        
        report.append("【一、热度指标权重说明】")
        report.append("-" * 50)
        report.append("  综合市场热度指数由以下维度加权计算：")
        report.append(f"    - 挂牌热度: {self.heat_weights['listing_count']*100:.0f}% (挂牌数量相对占比)")
        report.append(f"    - 价格动能: {self.heat_weights['price_momentum']*100:.0f}% (价格变化趋势)")
        report.append(f"    - 价格水平: {self.heat_weights['high_price_ratio']*100:.0f}% (高价房源占比)")
        report.append(f"    - 区域活跃度: {self.heat_weights['turnover_rate']*100:.0f}% (小区密度、新挂牌比例)")
        report.append("")
        
        report.append("【二、各区域综合热度排名】")
        report.append("-" * 50)
        
        area_stats_sorted = area_stats.sort_values('comprehensive_heat_index', ascending=False)
        
        report.append(f"\n{'排名':<5} {'区域':<10} {'热度指数':<12} {'热度等级':<10} {'挂牌数':<10} {'均价(元/㎡)':<12}")
        report.append("-" * 65)
        for i, (_, row) in enumerate(area_stats_sorted.iterrows(), 1):
            report.append(
                f"{i:<5} "
                f"{row['areaName']:<10} "
                f"{row['comprehensive_heat_index']:<12.1f} "
                f"{row['heat_level']:<10} "
                f"{row['listing_count']:<10} "
                f"{row['avg_price']:<12.0f}"
            )
        
        report.append("")
        report.append("【三、各维度热度详情】")
        report.append("-" * 50)
        
        report.append("\n1. 挂牌热度分析 (挂牌数量相对占比):")
        listing_sorted = area_stats_sorted.sort_values('listing_heat_score', ascending=False)
        for i, (_, row) in enumerate(listing_sorted.iterrows(), 1):
            if i <= 3:
                report.append(f"   第{i}名: {row['areaName']} - 挂牌 {row['listing_count']} 套 (占比 {row['listing_ratio']:.1f}%)")
        
        report.append("\n2. 价格动能分析 (近期价格变化趋势):")
        momentum_sorted = area_stats_sorted.sort_values('price_momentum', ascending=False)
        report.append(f"   价格上涨最快区域: {momentum_sorted.iloc[0]['areaName']} (+{momentum_sorted.iloc[0]['price_momentum']:.2f}%)")
        if momentum_sorted.iloc[-1]['price_momentum'] < 0:
            report.append(f"   价格下跌最快区域: {momentum_sorted.iloc[-1]['areaName']} ({momentum_sorted.iloc[-1]['price_momentum']:.2f}%)")
        
        report.append("\n3. 价格水平分析 (平均单价):")
        price_sorted = area_stats_sorted.sort_values('avg_price', ascending=False)
        for i, (_, row) in enumerate(price_sorted.iterrows(), 1):
            if i <= 3:
                report.append(f"   第{i}高价区域: {row['areaName']} - 均价 {row['avg_price']:,.0f} 元/平米")
        
        report.append("\n4. 区域活跃度分析:")
        activity_sorted = area_stats_sorted.sort_values('activity_score', ascending=False)
        for i, (_, row) in enumerate(activity_sorted.iterrows(), 1):
            if i <= 3:
                report.append(f"   第{i}活跃区域: {row['areaName']} - 活跃度评分 {row['activity_score']:.1f}")
        
        report.append("")
        report.append("【四、市场热度等级分布】")
        report.append("-" * 50)
        
        heat_level_count = area_stats_sorted['heat_level'].value_counts()
        heat_level_order = ['火热', '活跃', '温和', '冷清', '低迷']
        
        for level in heat_level_order:
            if level in heat_level_count.index:
                count = heat_level_count[level]
                areas = area_stats_sorted[area_stats_sorted['heat_level'] == level]['areaName'].tolist()
                report.append(f"  {level} ({count}个区域): {', '.join(areas)}")
        
        report.append("")
        report.append("【五、时间趋势分析】")
        report.append("-" * 50)
        
        latest_heat = time_series_heat.iloc[-1]['overall_heat_index']
        if len(time_series_heat) >= 2:
            previous_heat = time_series_heat.iloc[-2]['overall_heat_index']
            heat_change = latest_heat - previous_heat
            heat_trend = '上升' if heat_change > 0 else '下降' if heat_change < 0 else '持平'
            report.append(f"  最新综合热度指数: {latest_heat:.1f}")
            report.append(f"  较上期变化: {heat_change:+.1f} ({heat_trend})")
        
        max_heat_date = time_series_heat.loc[time_series_heat['overall_heat_index'].idxmax(), 'date']
        max_heat_value = time_series_heat['overall_heat_index'].max()
        min_heat_date = time_series_heat.loc[time_series_heat['overall_heat_index'].idxmin(), 'date']
        min_heat_value = time_series_heat['overall_heat_index'].min()
        
        report.append(f"  历史最高热度: {max_heat_value:.1f} ({max_heat_date.strftime('%Y-%m')})")
        report.append(f"  历史最低热度: {min_heat_value:.1f} ({min_heat_date.strftime('%Y-%m')})")
        
        report.append("")
        report.append("【六、市场热度解读与建议】")
        report.append("-" * 50)
        
        hot_areas = area_stats_sorted[area_stats_sorted['heat_level'].isin(['火热', '活跃'])]
        cold_areas = area_stats_sorted[area_stats_sorted['heat_level'].isin(['冷清', '低迷'])]
        
        if len(hot_areas) > 0:
            report.append("\n【热门区域特征】")
            for _, row in hot_areas.iterrows():
                report.append(f"  - {row['areaName']} ({row['heat_level']}): ")
                report.append(f"    挂牌 {row['listing_count']} 套, 均价 {row['avg_price']:,.0f} 元/平米")
                report.append(f"    价格动能: {row['price_momentum']:+.2f}%, 高价房源占比: {row['high_price_ratio']:.1f}%")
            
            report.append("\n  建议: 热门区域市场活跃度高，但需注意价格风险，关注成交量与价格的匹配度。")
        
        if len(cold_areas) > 0:
            report.append("\n【冷清区域特征】")
            for _, row in cold_areas.iterrows():
                report.append(f"  - {row['areaName']} ({row['heat_level']}): ")
                report.append(f"    挂牌 {row['listing_count']} 套, 均价 {row['avg_price']:,.0f} 元/平米")
            
            report.append("\n  建议: 冷清区域可能存在价格洼地，适合长期布局，但需关注流动性风险。")
        
        report.append("")
        report.append("【七、风险提示】")
        report.append("-" * 50)
        report.append("  1. 热度指数为相对指标，反映市场活跃度，不直接等同于投资价值")
        report.append("  2. 高热度区域可能伴随价格泡沫风险，需谨慎判断")
        report.append("  3. 低热度区域可能存在流动性不足问题，变现难度较大")
        report.append("  4. 热度指数受数据样本量影响，样本较少的区域结果可能存在偏差")
        report.append("")
        report.append("=" * 80)
        report.append("报告生成时间: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'))
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        report_path = output_dir + '市场热度分析报告.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        
        return report_path, report_text


def run_market_heat_analysis(data_file, output_dir='data_ana/picture/'):
    print("\n" + "=" * 80)
    print("                  市场热度分析启动")
    print("=" * 80)
    
    analyzer = MarketHeatAnalysis(data_file)
    
    print("\n[1/6] 正在加载数据...")
    analyzer.load_data()
    print(f"    数据加载完成，共 {len(analyzer.df)} 条记录")
    
    print("\n[2/6] 正在计算挂牌热度...")
    area_stats = analyzer.calculate_listing_heat()
    print("    挂牌热度计算完成")
    
    print("\n[3/6] 正在计算价格动能...")
    area_stats = analyzer.calculate_price_momentum(area_stats)
    print("    价格动能计算完成")
    
    print("\n[4/6] 正在计算区域活跃度...")
    area_stats = analyzer.calculate_activity_indicators(area_stats)
    print("    区域活跃度计算完成")
    
    print("\n[5/6] 正在计算综合热度指数...")
    area_stats = analyzer.calculate_comprehensive_heat_index(area_stats)
    time_series_heat = analyzer.calculate_time_series_heat()
    print("    综合热度指数计算完成")
    
    print("\n[6/6] 正在生成图表和报告...")
    chart_paths = analyzer.generate_heat_charts(area_stats, time_series_heat, output_dir)
    for path in chart_paths:
        print(f"    图表已保存: {path}")
    
    report_path, report_text = analyzer.generate_heat_report(
        area_stats, time_series_heat, output_dir
    )
    print(f"\n市场热度报告已保存: {report_path}")
    
    return {
        'area_stats': area_stats,
        'time_series_heat': time_series_heat,
        'charts': chart_paths,
        'report': report_path
    }


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    run_market_heat_analysis(data_file)
