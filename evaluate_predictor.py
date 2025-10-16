import datetime
import akshare as ak
import pandas as pd
import numpy as np
from predictor import Predictor
import random
import logging
import sys

# --- 日志配置 ---
log_file = "evaluation.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)
# --- 日志配置结束 ---

__evaluator_version__ = "v1.0 - 2025-10-16"

def get_stock_list():
    """获取所有A股股票列表"""
    logger.info("正在获取A股所有股票列表...")
    try:
        stock_df = ak.stock_zh_a_spot_em()
        logger.info(f"成功获取 {len(stock_df)} 只股票。")
        return stock_df['代码'].tolist()
    except Exception as e:
        logger.error(f"获取股票列表失败: {e}")
        # 返回一个备用的小列表以便测试
        return ['600000', '000001', '300001', '600519', '000858']

def fetch_full_history(symbol: str, start_date="20180101"):
    """获取单只股票的完整日线数据"""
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
            return None
        
        df = df.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close", 
            "最高": "high", "最低": "low", "成交量": "volume"
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        return df
    except Exception as e:
        logger.error(f"获取 {symbol} 行情数据失败: {e}")
        return None

def run_evaluation(total_stocks=10, predictions_per_stock=10):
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

    logger.info(f"")
    logger.info(f"开始评估 Predictor 内核版本: {Predictor().getVersion()}")
    logger.info(f"评估框架版本: {__evaluator_version__}")
    logger.info(f"将从 {len(selected_stocks)} 只股票中进行测试，每只股票测试 {predictions_per_stock} 次。")
    logger.info(f"")

    for i, symbol in enumerate(selected_stocks):
        logger.info(f"--- [{i+1}/{total_stocks}] 正在处理股票: {symbol} ---")
        
        # 1. 获取历史数据
        df_raw = fetch_full_history(symbol)
        if df_raw is None or len(df_raw) < 100: # 数据太少无法进行有意义的测试
            logger.warning(f"股票 {symbol} 数据不足，跳过。")
            continue

        # 2. 特征工程
        predictor_for_feature = Predictor()
        df_featured = predictor_for_feature.add_features(df_raw)
        
        if len(df_featured) < predictions_per_stock + 20: # 确保有足够的数据点来采样
            logger.warning(f"股票 {symbol} 特征化后数据不足，跳过。")
            continue

        # 3. 随机选择预测日期点
        # 必须在 (20, len-2) 之间选择，确保前面有数据训练，后面有真实值
        sample_indices = random.sample(range(20, len(df_featured) - 1), predictions_per_stock)

        for j, idx in enumerate(sample_indices):
            test_date = df_featured.loc[idx, 'date']
            assert isinstance(test_date, pd.Timestamp)
            logger.info(f"  ({j+1}/{predictions_per_stock}) 测试日期点: {test_date.strftime('%Y-%m-%d')}")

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
            
            logger.info(f"    预测上涨概率: {prob:.4f} -> {'上涨' if prediction_is_up else '下跌'}")
            logger.info(f"    实际结果: {'上涨' if actual_is_up else '下跌'}")
            logger.info(f"    结果: {'正确' if is_correct else '错误'}")

    # 9. 计算并输出最终结果
    accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0
    logger.info("")
    logger.info("--- 评估完成 ---")
    logger.info(f"总预测次数: {total_predictions}")
    logger.info(f"正确次数: {correct_predictions}")
    logger.info(f"内核预测能力 (准确率): {accuracy:.2f}%")


if __name__ == "__main__":
    run_evaluation()
