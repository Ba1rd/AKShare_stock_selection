import datetime
import akshare as ak
import pandas as pd
import numpy as np
from predictor import Predictor
import random
import logging
import sys
import time

# --- 日志配置 ---
# 控制台日志记录器
console_logger = logging.getLogger('console')
console_logger.setLevel(logging.INFO)
# 防止因重复加载模块而多次添加handler
if not console_logger.handlers:
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    console_logger.addHandler(console_handler)

# 文件日志记录器 (只记录关键结果)
file_logger = logging.getLogger('file')
file_logger.setLevel(logging.INFO)
# 防止因重复加载模块而多次添加handler
if not file_logger.handlers:
    file_handler = logging.FileHandler("evaluation.log", mode='w', encoding='utf-8')
    # 日志文件只记录纯粹的消息，不带格式
    file_handler.setFormatter(logging.Formatter('%(message)s'))
    file_logger.addHandler(file_handler)
# --- 日志配置结束 ---

__evaluator_version__ = "v1.0 - 2025-10-16"

def get_stock_list(from_file="stock_codes.txt"):
    """从文件中获取股票列表"""
    console_logger.info(f"正在从文件 {from_file} 中获取股票列表...")
    try:
        with open(from_file, 'r') as f:
            stock_codes = [line.strip() for line in f]
        console_logger.info(f"成功从文件加载 {len(stock_codes)} 只股票。")
        return stock_codes
    except FileNotFoundError:
        console_logger.error(f"错误: 股票代码文件 '{from_file}' 未找到。")
        console_logger.error("请先运行 generate_stock_list.py 来生成该文件。")
        return []
    except Exception as e:
        console_logger.error(f"读取股票列表文件时发生错误: {e}")
        return []

def fetch_full_history(symbol: str, start_date="20180101", retries=5, delay=15):
    """获取单只股票的完整日线数据, 包含重试机制"""
    for attempt in range(retries):
        try:
            end_date = datetime.datetime.now().strftime("%Y%m%d")
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
            if df is None or df.empty:
                # 如果第一次就返回空，可能这只股票确实没有数据
                if attempt == 0:
                    console_logger.warning(f"股票 {symbol} 未返回任何数据。")
                return None
            
            df = df.rename(columns={
                "日期": "date", "开盘": "open", "收盘": "close", 
                "最高": "high", "最低": "low", "成交量": "volume"
            })
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            return df  # 成功获取数据
        except Exception as e:
            console_logger.warning(f"获取 {symbol} 数据失败 (尝试 {attempt + 1}/{retries}): {e}")
            if attempt < retries - 1:
                # Exponential backoff with jitter
                backoff_delay = delay * (2 ** attempt) + random.uniform(0, 3)
                console_logger.info(f"将在 {backoff_delay:.2f} 秒后重试...")
                time.sleep(backoff_delay)
            else:
                console_logger.error(f"获取 {symbol} 行情数据失败，已达最大重试次数。")
                return None

def run_evaluation(total_stocks=20, predictions_per_stock=5):
    """
    执行评估流程：
    1. 随机选取N只股票
    2. 对每只股票，随机选取M个历史日期
    3. 在每个历史日期，用其之前的数据训练模型，并预测该日后一天的涨跌
    4. 对比预测结果和真实结果，计算准确率
    """
    stock_list = get_stock_list()
    if not stock_list:
        return

    selected_stocks = random.sample(stock_list, min(total_stocks, len(stock_list)))
    
    total_predictions = 0
    correct_predictions = 0
    predictor = None  # 确保 predictor 变量总是被定义
    
    predictor_version = Predictor().getVersion()

    console_logger.info(f"")
    console_logger.info(f"开始评估 Predictor 内核版本: {predictor_version}")
    console_logger.info(f"评估框架版本: {__evaluator_version__}")
    console_logger.info(f"将从 {len(selected_stocks)} 只股票中进行测试，每只股票测试 {predictions_per_stock} 次。")
    console_logger.info(f"")

    for i, symbol in enumerate(selected_stocks):
        console_logger.info(f"--- [{i+1}/{total_stocks}] 正在处理股票: {symbol} ---")
        
        # 1. 获取历史数据
        df_raw = fetch_full_history(symbol)
        if df_raw is None or len(df_raw) < 100: # 数据太少无法进行有意义的测试
            console_logger.warning(f"股票 {symbol} 数据不足，跳过。")
            continue

        # 2. 特征工程
        predictor_for_feature = Predictor()
        df_featured = predictor_for_feature.add_features(df_raw)
        
        if len(df_featured) < predictions_per_stock + 20: # 确保有足够的数据点来采样
            console_logger.warning(f"股票 {symbol} 特征化后数据不足，跳过。")
            continue

        # 3. 随机选择预测日期点
        # 必须在 (20, len-2) 之间选择，确保前面有数据训练，后面有真实值
        sample_indices = random.sample(range(20, len(df_featured) - 1), predictions_per_stock)

        for j, idx in enumerate(sample_indices):
            test_date = df_featured.loc[idx, 'date']
            assert isinstance(test_date, pd.Timestamp)
            # console_logger.info(f"  ({j+1}/{predictions_per_stock}) 测试日期点: {test_date.strftime('%Y-%m-%d')}")

            # 4. 准备训练集和预测集
            df_train = df_featured.iloc[:idx]
            df_for_predict = df_featured.iloc[:idx+1]
            
            # 5. 训练模型
            predictor = Predictor()
            predictor.fit(df_train)

            # 6. 预测
            prob = predictor.predict(df_for_predict)
            prediction_is_up = 1 if prob > 0.5 else 0

            # 7. 获取真实结果
            actual_is_up = df_featured.loc[idx, 'target_up_next']

            # 8. 对比结果
            is_correct = (prediction_is_up == actual_is_up)
            if is_correct:
                correct_predictions += 1
            total_predictions += 1
            
            # 根据用户反馈，移除详细的单次预测日志
            # console_logger.info(f"    预测上涨概率: {prob:.4f} -> {'上涨' if prediction_is_up else '下跌'}")
            # console_logger.info(f"    实际结果: {'上涨' if actual_is_up else '下跌'}")
            # console_logger.info(f"    结果: {'正确' if is_correct else '错误'}")

    # 9. 计算并输出最终结果
    accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0

    # --- 特征重要性 (来自最后一个训练的模型) ---
    # 'predictor' is the last trained model instance from the loop
    if predictor is not None and predictor.model is not None:
        console_logger.info("")
        console_logger.info("--- 特征重要性 (来自最后一个训练的模型) ---")
        try:
            feature_importances = predictor.model.feature_importances_
            feature_names = predictor.feature_cols
            importance_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importances})
            importance_df = importance_df.sort_values(by='importance', ascending=False).reset_index(drop=True)
            
            # 格式化输出
            importance_str = importance_df.to_string()
            console_logger.info(importance_str)
            
            # 记录到日志文件
            file_logger.info("\n--- 特征重要性 ---\n" + importance_str)

        except Exception as e:
            console_logger.error(f"无法获取特征重要性: {e}")
    
    # 输出到控制台
    console_logger.info("")
    console_logger.info("--- 评估完成 ---")
    console_logger.info(f"总预测次数: {total_predictions}")
    console_logger.info(f"正确次数: {correct_predictions}")
    console_logger.info(f"内核预测能力 (准确率): {accuracy:.2f}%")

    # 记录到日志文件
    test_end_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    file_logger.info(f"\n\n测试时间: {test_end_time}")
    file_logger.info(f"内核版本: {predictor_version}")
    file_logger.info(f"内核预测能力 (准确率): {accuracy:.2f}%")


if __name__ == "__main__":
    run_evaluation()
