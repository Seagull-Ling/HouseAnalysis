# -*- coding: utf-8 -*-
"""
测试脚本 - 验证所有模块是否可以正常导入
"""

import sys
import os
print("=" * 60)
print("测试: 模块导入验证")
print("=" * 60)

print("\n[1] 检查当前工作目录...")
print(f"    当前目录: {os.getcwd()}")

print("\n[2] 测试基础库导入...")
try:
    import numpy as np
    print(f"    numpy 版本: {np.__version__}")
except ImportError as e:
    print(f"    numpy 导入失败: {e}")

try:
    import pandas as pd
    print(f"    pandas 版本: {pd.__version__}")
except ImportError as e:
    print(f"    pandas 导入失败: {e}")

try:
    import matplotlib
    print(f"    matplotlib 版本: {matplotlib.__version__}")
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    print("    matplotlib.pyplot 导入成功")
except ImportError as e:
    print(f"    matplotlib 导入失败: {e}")

try:
    import sklearn
    print(f"    sklearn 版本: {sklearn.__version__}")
    from sklearn.linear_model import LinearRegression
    print("    sklearn.linear_model 导入成功")
except ImportError as e:
    print(f"    sklearn 导入失败: {e}")

try:
    import scipy
    print(f"    scipy 版本: {scipy.__version__}")
except ImportError as e:
    print(f"    scipy 导入失败: {e}")

print("\n[3] 测试数据文件...")
data_file = "data_file\\ershoufang-clean-utf8-v1.1.csv"
if os.path.exists(data_file):
    print(f"    数据文件存在: {data_file}")
    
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
        print(f"    数据加载成功: {len(df)} 条记录")
        print(f"    涉及区域: {df['areaName'].nunique()} 个")
        print(f"    涉及小区: {df['communityName'].nunique()} 个")
        print(f"    平均单价: {df['unitPriceValue'].mean():.0f} 元/平米")
        print(f"    平均总价: {df['total'].mean():.2f} 万元")
        print(f"    平均面积: {df['jzmj'].mean():.2f} 平米")
    except Exception as e:
        print(f"    数据加载失败: {e}")
else:
    print(f"    数据文件不存在: {data_file}")

print("\n[4] 测试自定义模块导入...")

try:
    from data_trend_prediction import HousePricePrediction
    print("    data_trend_prediction 导入成功")
except ImportError as e:
    print(f"    data_trend_prediction 导入失败: {e}")

try:
    from data_investment_analysis import InvestmentAnalysis
    print("    data_investment_analysis 导入成功")
except ImportError as e:
    print(f"    data_investment_analysis 导入失败: {e}")

try:
    from data_market_heat import MarketHeatAnalysis
    print("    data_market_heat 导入成功")
except ImportError as e:
    print(f"    data_market_heat 导入失败: {e}")

print("\n" + "=" * 60)
print("测试完成!")
print("=" * 60)
