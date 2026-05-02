# -*- coding: utf-8 -*-
"""
南京二手房分析系统 - Flask后端
"""

import os
from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt

app = Flask(__name__)

# 配置
app.config['SECRET_KEY'] = 'house_analysis_secret_key_2024'
app.config['DATA_PATH'] = os.path.join(os.path.dirname(__file__), '原始数据及清洗后的数据', '清洗后的数据')
app.config['LATLNG_PATH'] = os.path.join(os.path.dirname(__file__), '数据分析程序', 'data_analysis', 'data_file')

# 全局数据
house_data = None
latlng_data = None
merged_data = None

def load_data():
    """加载数据"""
    global house_data, latlng_data, merged_data
    
    # 加载二手房数据
    house_file = os.path.join(app.config['DATA_PATH'], 'ershoufang-clean-utf8-v1.1.csv')
    names = [
        "id", "communityName", "areaName", "total", "unitPriceValue",
        "fwhx", "szlc", "jzmj", "hxjg", "tnmj",
        "jzlx", "fwcx", "jzjg", "zxqk", "thbl",
        "pbdt", "cqnx", "gpsj", "jyqs", "scjy",
        "fwyt", "fwnx", "cqss", "dyxx", "fbbj"
    ]
    miss_value = ["null", "暂无数据"]
    house_data = pd.read_csv(house_file, skiprows=[0], names=names, na_values=miss_value)
    
    # 加载经纬度数据
    latlng_file = os.path.join(app.config['LATLNG_PATH'], 'latlng.csv')
    latlng_data = pd.read_csv(latlng_file)
    
    # 合并数据
    merged_data = pd.merge(house_data, latlng_data[['id', 'lat', 'lng']], on='id', how='inner')
    
    # 数据预处理
    # 处理总价和单价
    merged_data['total'] = pd.to_numeric(merged_data['total'], errors='coerce')
    merged_data['unitPriceValue'] = pd.to_numeric(merged_data['unitPriceValue'], errors='coerce')
    merged_data['jzmj'] = pd.to_numeric(merged_data['jzmj'], errors='coerce')
    
    # 填充缺失值
    merged_data['total'] = merged_data['total'].fillna(merged_data['total'].median())
    merged_data['unitPriceValue'] = merged_data['unitPriceValue'].fillna(merged_data['unitPriceValue'].median())
    merged_data['jzmj'] = merged_data['jzmj'].fillna(merged_data['jzmj'].median())
    
    # 提取户型信息
    def extract_rooms(huxing):
        try:
            if pd.isna(huxing):
                return 0
            # 提取室的数量
            import re
            match = re.search(r'(\d+)室', str(huxing))
            if match:
                return int(match.group(1))
            return 0
        except:
            return 0
    
    merged_data['rooms'] = merged_data['fwhx'].apply(extract_rooms)
    
    print(f"数据加载完成，共 {len(merged_data)} 条有效记录")

def haversine(lon1, lat1, lon2, lat2):
    """
    计算两点之间的距离（公里）
    """
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371
    return c * r

# 路由
@app.route('/')
def index():
    """首页"""
    return render_template('index.html')

@app.route('/map')
def map_view():
    """地图看房页面"""
    return render_template('map.html')

@app.route('/recommendation')
def recommendation():
    """个性化推荐页面"""
    return render_template('recommendation.html')

@app.route('/dashboard')
def dashboard():
    """数据仪表盘页面"""
    return render_template('dashboard.html')

# API接口
@app.route('/api/houses', methods=['GET'])
def get_houses():
    """获取房源列表"""
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        
        # 筛选条件
        area = request.args.get('area', '')
        min_price = request.args.get('min_price', '')
        max_price = request.args.get('max_price', '')
        min_area = request.args.get('min_area', '')
        max_area = request.args.get('max_area', '')
        rooms = request.args.get('rooms', '')
        
        filtered = merged_data.copy()
        
        if area:
            filtered = filtered[filtered['areaName'] == area]
        if min_price:
            filtered = filtered[filtered['total'] >= float(min_price)]
        if max_price:
            filtered = filtered[filtered['total'] <= float(max_price)]
        if min_area:
            filtered = filtered[filtered['jzmj'] >= float(min_area)]
        if max_area:
            filtered = filtered[filtered['jzmj'] <= float(max_area)]
        if rooms:
            filtered = filtered[filtered['rooms'] == int(rooms)]
        
        # 分页
        total = len(filtered)
        start = (page - 1) * per_page
        end = start + per_page
        
        result = filtered.iloc[start:end].to_dict('records')
        
        # 处理NaN值
        for item in result:
            for key, value in item.items():
                if pd.isna(value):
                    item[key] = None
        
        return jsonify({
            'success': True,
            'data': result,
            'total': total,
            'page': page,
            'per_page': per_page
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/areas', methods=['GET'])
def get_areas():
    """获取所有区域"""
    try:
        areas = merged_data['areaName'].dropna().unique().tolist()
        return jsonify({'success': True, 'data': areas})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/map/houses', methods=['GET'])
def get_map_houses():
    """获取地图上的房源"""
    try:
        # 筛选条件
        area = request.args.get('area', '')
        min_price = request.args.get('min_price', '')
        max_price = request.args.get('max_price', '')
        min_lat = request.args.get('min_lat', '')
        max_lat = request.args.get('max_lat', '')
        min_lng = request.args.get('min_lng', '')
        max_lng = request.args.get('max_lng', '')
        center_lat = request.args.get('center_lat', '')
        center_lng = request.args.get('center_lng', '')
        radius = request.args.get('radius', '')
        
        filtered = merged_data.copy()
        
        if area:
            filtered = filtered[filtered['areaName'] == area]
        if min_price:
            filtered = filtered[filtered['total'] >= float(min_price)]
        if max_price:
            filtered = filtered[filtered['total'] <= float(max_price)]
        
        # 地图框选筛选
        if min_lat and max_lat and min_lng and max_lng:
            filtered = filtered[
                (filtered['lat'] >= float(min_lat)) &
                (filtered['lat'] <= float(max_lat)) &
                (filtered['lng'] >= float(min_lng)) &
                (filtered['lng'] <= float(max_lng))
            ]
        
        # 距离筛选
        if center_lat and center_lng and radius:
            center_lat = float(center_lat)
            center_lng = float(center_lng)
            radius = float(radius)
            
            # 计算距离
            filtered['distance'] = filtered.apply(
                lambda row: haversine(center_lng, center_lat, row['lng'], row['lat']),
                axis=1
            )
            filtered = filtered[filtered['distance'] <= radius]
        
        # 限制返回数量
        if len(filtered) > 1000:
            filtered = filtered.sample(1000)
        
        # 选择需要的字段
        result = filtered[['id', 'communityName', 'areaName', 'total', 'unitPriceValue', 
                           'jzmj', 'fwhx', 'lat', 'lng']].to_dict('records')
        
        # 处理NaN值
        for item in result:
            for key, value in item.items():
                if pd.isna(value):
                    item[key] = None
        
        return jsonify({'success': True, 'data': result, 'count': len(result)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/recommendation', methods=['GET', 'POST'])
def get_recommendation():
    """获取个性化推荐"""
    try:
        if request.method == 'POST':
            data = request.get_json()
        else:
            data = request.args
        
        # 用户偏好
        budget_min = data.get('budget_min', 0)
        budget_max = data.get('budget_max', 1000)
        preferred_areas = data.get('areas', [])
        preferred_rooms = data.get('rooms', [])
        
        # 转换类型
        budget_min = float(budget_min) if budget_min else 0
        budget_max = float(budget_max) if budget_max else 1000
        
        # 基础筛选
        filtered = merged_data.copy()
        
        # 价格筛选
        filtered = filtered[
            (filtered['total'] >= budget_min) &
            (filtered['total'] <= budget_max)
        ]
        
        # 区域筛选
        if preferred_areas and len(preferred_areas) > 0:
            filtered = filtered[filtered['areaName'].isin(preferred_areas)]
        
        # 户型筛选
        if preferred_rooms and len(preferred_rooms) > 0:
            preferred_rooms = [int(r) for r in preferred_rooms]
            filtered = filtered[filtered['rooms'].isin(preferred_rooms)]
        
        # 评分系统
        def calculate_score(row):
            score = 0
            
            # 价格评分（越接近预算中间值越高）
            price_mid = (budget_min + budget_max) / 2
            price_diff = abs(row['total'] - price_mid)
            price_range = budget_max - budget_min
            if price_range > 0:
                price_score = max(0, 100 - (price_diff / price_range) * 100)
                score += price_score * 0.4
            else:
                score += 40
            
            # 面积评分（适中面积）
            area = row['jzmj']
            if 70 <= area <= 120:
                score += 20
            elif 50 <= area < 70 or 120 < area <= 150:
                score += 10
            else:
                score += 5
            
            # 户型评分
            rooms = row['rooms']
            if 2 <= rooms <= 3:
                score += 20
            elif rooms == 1 or rooms == 4:
                score += 10
            else:
                score += 5
            
            # 单价合理性
            unit_price = row['unitPriceValue']
            avg_unit_price = filtered['unitPriceValue'].mean()
            if unit_price < avg_unit_price:
                score += 20
            else:
                score += 10
            
            return score
        
        if len(filtered) > 0:
            filtered['score'] = filtered.apply(calculate_score, axis=1)
            filtered = filtered.sort_values('score', ascending=False)
            
            # 取前20个
            result = filtered.head(20).to_dict('records')
            
            # 处理NaN值
            for item in result:
                for key, value in item.items():
                    if pd.isna(value):
                        item[key] = None
        else:
            result = []
        
        return jsonify({
            'success': True,
            'data': result,
            'count': len(result)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/similar/<int:house_id>', methods=['GET'])
def get_similar_houses(house_id):
    """获取相似房源"""
    try:
        # 找到目标房源
        target = merged_data[merged_data['id'] == house_id]
        
        if len(target) == 0:
            return jsonify({'success': False, 'error': '房源不存在'})
        
        target = target.iloc[0]
        
        # 相似性评分
        def similarity_score(row):
            score = 0
            
            # 区域相同
            if row['areaName'] == target['areaName']:
                score += 30
            
            # 价格接近
            price_diff = abs(row['total'] - target['total'])
            price_range = max(target['total'] * 0.3, 50)
            if price_diff <= price_range:
                score += 30 * (1 - price_diff / price_range)
            
            # 面积接近
            area_diff = abs(row['jzmj'] - target['jzmj'])
            area_range = max(target['jzmj'] * 0.3, 20)
            if area_diff <= area_range:
                score += 20 * (1 - area_diff / area_range)
            
            # 户型相同
            if row['rooms'] == target['rooms']:
                score += 20
            
            return score
        
        # 排除自身
        others = merged_data[merged_data['id'] != house_id].copy()
        
        # 计算相似度
        others['similarity'] = others.apply(similarity_score, axis=1)
        
        # 排序取前10
        similar = others.sort_values('similarity', ascending=False).head(10)
        
        result = similar.to_dict('records')
        
        # 处理NaN值
        for item in result:
            for key, value in item.items():
                if pd.isna(value):
                    item[key] = None
        
        return jsonify({
            'success': True,
            'data': result,
            'target': {
                'id': int(target['id']),
                'communityName': target['communityName'],
                'areaName': target['areaName'],
                'total': float(target['total']),
                'jzmj': float(target['jzmj'])
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/dashboard/stats', methods=['GET'])
def get_dashboard_stats():
    """获取仪表盘统计数据 - 支持筛选"""
    try:
        # 获取筛选参数
        area = request.args.get('area', '')
        min_price = request.args.get('min_price', '')
        max_price = request.args.get('max_price', '')
        min_area = request.args.get('min_area', '')
        max_area = request.args.get('max_area', '')
        
        # 应用筛选
        filtered = merged_data.copy()
        
        if area:
            filtered = filtered[filtered['areaName'] == area]
        if min_price:
            filtered = filtered[filtered['total'] >= float(min_price)]
        if max_price:
            filtered = filtered[filtered['total'] <= float(max_price)]
        if min_area:
            filtered = filtered[filtered['jzmj'] >= float(min_area)]
        if max_area:
            filtered = filtered[filtered['jzmj'] <= float(max_area)]
        
        # 如果筛选后没有数据，返回空结果
        if len(filtered) == 0:
            return jsonify({
                'success': True,
                'data': {
                    'overview': {
                        'total_houses': 0,
                        'avg_price': 0,
                        'avg_unit_price': 0,
                        'avg_area': 0
                    },
                    'area_stats': [],
                    'price_distribution': {},
                    'area_distribution': {},
                    'room_distribution': {}
                }
            })
        
        # 基本统计
        total_houses = len(filtered)
        avg_price = filtered['total'].mean()
        avg_unit_price = filtered['unitPriceValue'].mean()
        avg_area = filtered['jzmj'].mean()
        
        # 区域统计
        area_stats = filtered.groupby('areaName').agg({
            'id': 'count',
            'total': 'mean',
            'unitPriceValue': 'mean',
            'jzmj': 'mean'
        }).reset_index()
        
        area_stats.columns = ['area', 'count', 'avg_total', 'avg_unit_price', 'avg_area']
        area_stats = area_stats.sort_values('count', ascending=False)
        
        # 价格分布
        price_bins = [0, 100, 200, 300, 400, 500, 600, 800, 1000, float('inf')]
        price_labels = ['0-100万', '100-200万', '200-300万', '300-400万', '400-500万', 
                       '500-600万', '600-800万', '800-1000万', '1000万以上']
        
        filtered['price_range'] = pd.cut(filtered['total'], bins=price_bins, labels=price_labels)
        price_distribution = filtered['price_range'].value_counts().sort_index().to_dict()
        
        # 面积分布
        area_bins = [0, 50, 70, 90, 120, 150, 200, float('inf')]
        area_labels = ['0-50㎡', '50-70㎡', '70-90㎡', '90-120㎡', '120-150㎡', '150-200㎡', '200㎡以上']
        
        filtered['area_range'] = pd.cut(filtered['jzmj'], bins=area_bins, labels=area_labels)
        area_distribution = filtered['area_range'].value_counts().sort_index().to_dict()
        
        # 户型分布
        room_distribution = filtered['rooms'].value_counts().sort_index().to_dict()
        room_distribution = {str(k): v for k, v in room_distribution.items() if 1 <= k <= 5}
        
        return jsonify({
            'success': True,
            'data': {
                'overview': {
                    'total_houses': int(total_houses),
                    'avg_price': round(float(avg_price), 2) if pd.notna(avg_price) else 0,
                    'avg_unit_price': round(float(avg_unit_price), 2) if pd.notna(avg_unit_price) else 0,
                    'avg_area': round(float(avg_area), 2) if pd.notna(avg_area) else 0
                },
                'area_stats': area_stats.to_dict('records'),
                'price_distribution': price_distribution,
                'area_distribution': area_distribution,
                'room_distribution': room_distribution
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/dashboard/chart', methods=['GET'])
def get_chart_data():
    """获取图表数据 - 支持筛选"""
    try:
        chart_type = request.args.get('type', 'area_price')
        area = request.args.get('area', '')
        min_price = request.args.get('min_price', '')
        max_price = request.args.get('max_price', '')
        min_area = request.args.get('min_area', '')
        max_area = request.args.get('max_area', '')
        
        # 应用筛选
        filtered = merged_data.copy()
        
        if area:
            filtered = filtered[filtered['areaName'] == area]
        if min_price:
            filtered = filtered[filtered['total'] >= float(min_price)]
        if max_price:
            filtered = filtered[filtered['total'] <= float(max_price)]
        if min_area:
            filtered = filtered[filtered['jzmj'] >= float(min_area)]
        if max_area:
            filtered = filtered[filtered['jzmj'] <= float(max_area)]
        
        # 如果筛选后没有数据
        if len(filtered) == 0:
            return jsonify({'success': True, 'data': []})
        
        if chart_type == 'area_price':
            # 区域平均价格
            data = filtered.groupby('areaName').agg({
                'total': 'mean',
                'unitPriceValue': 'mean',
                'id': 'count'
            }).reset_index()
            
            data.columns = ['area', 'avg_total', 'avg_unit_price', 'count']
            data = data.sort_values('avg_unit_price', ascending=False)
            
            return jsonify({
                'success': True,
                'data': data.to_dict('records')
            })
        
        elif chart_type == 'price_trend':
            # 价格分布
            bins = [0, 100, 200, 300, 400, 500, 600, 800, 1000, float('inf')]
            labels = ['0-100', '100-200', '200-300', '300-400', '400-500', 
                     '500-600', '600-800', '800-1000', '1000+']
            
            filtered['price_bin'] = pd.cut(filtered['total'], bins=bins, labels=labels)
            distribution = filtered['price_bin'].value_counts().sort_index()
            
            return jsonify({
                'success': True,
                'data': [{'range': k, 'count': int(v)} for k, v in distribution.items()]
            })
        
        elif chart_type == 'room_distribution':
            # 户型分布
            distribution = filtered['rooms'].value_counts().sort_index()
            distribution = distribution[(distribution.index >= 1) & (distribution.index <= 5)]
            
            return jsonify({
                'success': True,
                'data': [{'rooms': int(k), 'count': int(v)} for k, v in distribution.items()]
            })
        
        elif chart_type == 'scatter':
            # 总价与面积散点图
            sample = filtered.sample(min(500, len(filtered)))
            data = sample[['total', 'jzmj', 'unitPriceValue', 'areaName']].to_dict('records')
            
            return jsonify({
                'success': True,
                'data': data
            })
        
        else:
            return jsonify({'success': False, 'error': '未知图表类型'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# 初始化数据
with app.app_context():
    load_data()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
