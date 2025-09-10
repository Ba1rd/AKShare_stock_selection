import sys

print("当前 Python 可执行文件路径：", sys.executable)
print("当前 Python 版本：", sys.version)

try:
    import akshare
    print("✅ akshare 已安装，可以正常导入")
except ImportError:
    print("❌ akshare 未安装")

try:
    import mplfinance
    print("✅ mplfinance 已安装，可以正常导入")
except ImportError:
    print("❌ mplfinance 未安装")
