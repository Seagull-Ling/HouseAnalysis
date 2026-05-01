# -*- coding: utf-8 -*-
"""
测试基础功能修复
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("测试: 基础功能修复验证")
print("=" * 60)

print("\n[1] 测试 pandas Series.concat (替代已废弃的 Series.append)")
try:
    import pandas as pd
    import numpy as np
    
    s1 = pd.Series([1, 2, 3], index=['a', 'b', 'c'])
    s2 = pd.Series([4, 5], index=['d', 'e'])
    
    result = pd.concat([s1, s2])
    print(f"    pd.concat 测试成功: {list(result)}")
except Exception as e:
    print(f"    pd.concat 测试失败: {e}")

print("\n[2] 测试 numpy float (替代已废弃的 np.float)")
try:
    arr = np.array([1, 2, 3])
    result = arr.astype(float)
    print(f"    float 转换测试成功: {result.dtype}")
except Exception as e:
    print(f"    float 转换测试失败: {e}")

print("\n[3] 测试基础可视化脚本 (test_ana.py)")
try:
    import matplotlib
    matplotlib.use('Agg')
    
    filename = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    names = [
        "id","communityName","areaName","total","unitPriceValue",
        "fwhx","szlc","jzmj","hxjg","tnmj",
        "jzlx","fwcx","jzjg","zxqk","thbl",
        "pbdt","cqnx","gpsj","jyqs","scjy",
        "fwyt","fwnx","cqss","dyxx","fbbj",
    ]
    miss_value = ["null","暂无数据"]
    
    df = pd.read_csv(filename,skiprows=[0],names=names,na_values=miss_value)
    print(f"    数据加载成功: {len(df)} 条记录")
    
    count_fwhx = df['fwhx'].value_counts()[:10]
    count_other_fwhx = pd.Series({"其他":df['fwhx'].value_counts()[10:].count()})
    count_fwhx = pd.concat([count_fwhx, count_other_fwhx])
    print(f"    户型占比分析成功: {len(count_fwhx)} 个类别")
    
    count_fwcx = df["fwcx"].value_counts()[:15]
    count_other_fwcx = pd.Series({"其他":df['fwcx'].value_counts()[15:].count()})
    count_fwcx = pd.concat([count_fwcx, count_other_fwcx])
    print(f"    朝向分布分析成功: {len(count_fwcx)} 个类别")
    
    print("    [OK] 基础可视化逻辑测试通过!")
    
except Exception as e:
    print(f"    基础可视化测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n[4] 测试聚类分析脚本 (run.py)")
try:
    import sys
    sys.path.append("data_cluster")
    
    from data_cluster.kmeans import KMeansClassifier
    
    filename = "data_file\\ershoufang-clean-utf8-v1.1.csv"
    names = [
        "id","communityName","areaName","total","unitPriceValue",
        "fwhx","szlc","jzmj","hxjg","tnmj",
        "jzlx","fwcx","jzjg","zxqk","thbl",
        "pbdt","cqnx","gpsj","jyqs","scjy",
        "fwyt","fwnx","cqss","dyxx","fbbj",
    ]
    miss_value = ["null","暂无数据"]
    
    df = pd.read_csv(filename,skiprows=[0],names=names,na_values=miss_value)
    
    df_latlng = pd.read_csv("data_file\\latlng.csv",skiprows=[0],names=["did","communityName","id","lat","lng"])
    del df_latlng["did"]
    del df_latlng["communityName"]
    df_merge = pd.merge(df,df_latlng,on="id")
    
    data_cluster = df_merge[["id","total","unitPriceValue","jzmj","lat","lng"]]
    data_cluster = data_cluster.dropna()
    data_cluster = data_cluster.loc[data_cluster["jzmj"] < 500] 
    data_cluster = data_cluster.loc[data_cluster["total"] < 3000]
    
    arr_cluster = np.array(data_cluster).astype(float)
    print(f"    数据转换成功: {arr_cluster.shape}")
    print(f"    数据类型: {arr_cluster.dtype}")
    
    print("    [OK] 聚类分析数据准备测试通过!")
    
except Exception as e:
    print(f"    聚类分析测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("所有基础功能修复测试完成!")
print("=" * 60)
