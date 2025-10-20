import akshare as ak
import pandas as pd

def generate_stock_list_file(output_file="stock_codes.txt"):
    """
    获取所有A股股票列表，并过滤掉ST、*ST和已退市的股票，然后保存到文件。
    """
    try:
        # 获取所有A股的代码和名称
        stock_info_df = ak.stock_info_a_code_name()

        # 过滤掉名称中包含 "ST" 或 "退" 的股票
        # 这些通常是风险警示股或已退市股票
        filtered_df = stock_info_df[
            ~stock_info_df['name'].str.contains('ST|退', na=False)
        ]

        # 提取股票代码
        stock_codes = filtered_df['code']

        # 保存到文件
        stock_codes.to_csv(output_file, index=False, header=False)
        print(f"成功获取 {len(stock_codes)} 只股票代码，并保存到文件: {output_file}")

    except Exception as e:
        print(f"获取股票列表时发生错误: {e}")

if __name__ == "__main__":
    generate_stock_list_file()
